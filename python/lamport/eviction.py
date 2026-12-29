"""Engine eviction policies for prefix-block caches (decision 0024).

A cache holds whole prefix blocks, each identified by the hash of its prefix (so a block's
parent, the block before it in a prompt, is fixed). A request **touches** its cached leading
blocks when it is looked up, and **stores** all its blocks once its prefill is done; then the
cache evicts down to its capacity. The policies follow each engine's source:

- ``lru`` (vLLM, SGLang's default, LMCache): least recently used first. A request uses its
  blocks tail first, so a prompt's head is the most recent and its tail goes first, as vLLM
  frees a request's blocks in reverse and LMCache records keys in reverse. SGLang evicts only
  leaves of its radix tree; under LRU that evicts exactly the same blocks, since a block is
  never more recent than its parent.
- ``lfu`` and ``slru`` (SGLang ``--radix-eviction-policy``): only blocks with no cached child
  are evicted, lowest priority first. A block's count goes up once for each request that
  stores it. LFU ranks by (count, last use); SLRU by (count >= 2, last use).
- ``arc`` (LMCache): adaptive replacement (Megiddo and Modha, FAST '03), as LMCache's policy
  runs it: ghost lists of evicted keys move the target size of the recent list, and an
  eviction takes the recent list's oldest key when that list is at or above its target.

A ``watermark`` ``(trigger, ratio)`` adds LMCache's batch eviction: once more than ``trigger``
of the capacity is held, ``ratio`` of the held blocks are evicted at once (LMCache's defaults
are 0.8 and 0.2). Without one, a cache evicts only what exceeds its capacity.

Everything here is deterministic: ties go to the earlier use.
"""

from __future__ import annotations

import heapq
import math
from collections import OrderedDict
from collections.abc import Sequence

POLICIES = ("lru", "lfu", "slru", "arc")
# SGLang's SLRU: a block is protected once this many requests have stored it.
SLRU_PROTECTED = 2


class Cache:
    """A prefix-block cache of ``capacity`` blocks under one policy."""

    def __init__(self, capacity: int, watermark: tuple[float, float] | None = None) -> None:
        if capacity < 0:
            raise ValueError("a cache's capacity can't be negative")
        if watermark is not None and not (0 < watermark[0] <= 1 and 0 < watermark[1] <= 1):
            raise ValueError("a watermark's trigger and ratio must be in (0, 1]")
        self.capacity, self.watermark = capacity, watermark

    def __contains__(self, block: int) -> bool:
        raise NotImplementedError

    def __len__(self) -> int:
        raise NotImplementedError

    def touch(self, blocks: Sequence[int]) -> None:
        """A lookup served ``blocks`` (cached leading blocks of a prompt)."""
        raise NotImplementedError

    def _store(self, blocks: Sequence[int]) -> None:
        raise NotImplementedError

    def _evict(self) -> None:
        """Evict one block."""
        raise NotImplementedError

    def match(self, blocks: Sequence[int]) -> int:
        """How many of ``blocks``' leading blocks are cached."""
        k = 0
        for b in blocks:
            if b not in self:
                break
            k += 1
        return k

    def store(self, blocks: Sequence[int]) -> None:
        """``blocks`` (a whole prompt, in order) are now cached; evict to fit."""
        self._store(blocks)
        while len(self) > self.capacity:
            self._evict()
        if self.watermark is not None and len(self) > self.watermark[0] * self.capacity:
            for _ in range(math.ceil(self.watermark[1] * len(self))):
                self._evict()


class LRU(Cache):
    def __init__(self, capacity: int, watermark: tuple[float, float] | None = None) -> None:
        super().__init__(capacity, watermark)
        self._order: OrderedDict[int, None] = OrderedDict()  # most recent last

    def __contains__(self, block: int) -> bool:
        return block in self._order

    def __len__(self) -> int:
        return len(self._order)

    def touch(self, blocks: Sequence[int]) -> None:
        self._store(blocks)

    def _store(self, blocks: Sequence[int]) -> None:
        for b in reversed(blocks):
            self._order.pop(b, None)
            self._order[b] = None

    def _evict(self) -> None:
        self._order.popitem(last=False)


class _Leaves(Cache):
    """Evict the lowest-priority block that has no cached child (SGLang's radix eviction)."""

    def __init__(self, capacity: int, watermark: tuple[float, float] | None = None) -> None:
        super().__init__(capacity, watermark)
        self._parent: dict[int, int | None] = {}
        self._kids: dict[int, int] = {}  # cached children per cached block
        self._count: dict[int, int] = {}
        self._last: dict[int, int] = {}
        self._heap: list[tuple[tuple[int, int], int]] = []
        self._t = 0

    def _key(self, b: int) -> tuple[int, int]:
        raise NotImplementedError

    def __contains__(self, block: int) -> bool:
        return block in self._kids

    def __len__(self) -> int:
        return len(self._kids)

    def _push(self, b: int) -> None:
        heapq.heappush(self._heap, (self._key(b), b))

    def touch(self, blocks: Sequence[int]) -> None:
        self._t += 1
        for b in blocks:
            self._last[b] = self._t
        for b in blocks:
            if not self._kids[b]:
                self._push(b)

    def _store(self, blocks: Sequence[int]) -> None:
        self._t += 1
        parent = None
        for b in blocks:
            self._count[b] = self._count.get(b, 0) + 1
            self._last[b] = self._t
            if b not in self._kids:
                self._kids[b] = 0
                self._parent[b] = parent
                if parent is not None:
                    self._kids[parent] += 1
            parent = b
        for b in blocks:
            if not self._kids[b]:
                self._push(b)

    def _evict(self) -> None:
        while True:
            key, b = heapq.heappop(self._heap)
            # Entries go stale when a block is used again, gains a child or is evicted.
            if b in self._kids and not self._kids[b] and key == self._key(b):
                break
        del self._kids[b]
        p = self._parent.pop(b)
        if p is not None:
            self._kids[p] -= 1
            if not self._kids[p]:
                self._push(p)


class LFU(_Leaves):
    def _key(self, b: int) -> tuple[int, int]:
        return self._count[b], self._last[b]


class SLRU(_Leaves):
    def _key(self, b: int) -> tuple[int, int]:
        return int(self._count[b] >= SLRU_PROTECTED), self._last[b]


class ARC(Cache):
    """LMCache's ARC: ``T1`` (seen once) and ``T2`` (seen again) hold the cached blocks;
    ``B1`` and ``B2`` remember blocks evicted from each."""

    def __init__(self, capacity: int, watermark: tuple[float, float] | None = None) -> None:
        super().__init__(capacity, watermark)
        self._t1: OrderedDict[int, None] = OrderedDict()
        self._t2: OrderedDict[int, None] = OrderedDict()
        self._b1: OrderedDict[int, None] = OrderedDict()
        self._b2: OrderedDict[int, None] = OrderedDict()
        self._target = 0.0  # target size of T1

    def __contains__(self, block: int) -> bool:
        return block in self._t1 or block in self._t2

    def __len__(self) -> int:
        return len(self._t1) + len(self._t2)

    def touch(self, blocks: Sequence[int]) -> None:
        for b in reversed(blocks):
            if b in self._t1:
                del self._t1[b]
                self._t2[b] = None
            elif b in self._t2:
                self._t2.move_to_end(b)

    def _store(self, blocks: Sequence[int]) -> None:
        c = self.capacity
        for b in reversed(blocks):
            if b in self._t1:
                del self._t1[b]
                self._t2[b] = None
            elif b in self._t2:
                self._t2.move_to_end(b)
            elif b in self._b1:
                self._target = min(c, self._target + max(1.0, len(self._b2) / len(self._b1)))
                del self._b1[b]
                self._t2[b] = None
            elif b in self._b2:
                self._target = max(0.0, self._target - max(1.0, len(self._b1) / len(self._b2)))
                del self._b2[b]
                self._t2[b] = None
            else:
                self._t1[b] = None
            self._trim()

    def _trim(self) -> None:
        c = self.capacity
        while len(self._t1) + len(self._b1) > c and self._b1:
            self._b1.popitem(last=False)
        while len(self) + len(self._b1) + len(self._b2) > 2 * c and (self._b1 or self._b2):
            (self._b2 or self._b1).popitem(last=False)

    def _evict(self) -> None:
        if self._t1 and (len(self._t1) >= int(self._target) or not self._t2):
            b, _ = self._t1.popitem(last=False)
            self._b1[b] = None
        else:
            b, _ = self._t2.popitem(last=False)
            self._b2[b] = None
        self._trim()


def make(policy: str, capacity: int, watermark: tuple[float, float] | None = None) -> Cache:
    """A cache of ``capacity`` blocks under ``policy`` (one of :data:`POLICIES`)."""
    kinds = {"lru": LRU, "lfu": LFU, "slru": SLRU, "arc": ARC}
    if policy not in kinds:
        raise ValueError(f"unknown eviction policy {policy!r}; expected one of {POLICIES}")
    return kinds[policy](capacity, watermark)
