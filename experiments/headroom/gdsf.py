"""GDSF eviction for an engine's CPU KV tier (``kv-policy.md`` §2). Experiment only.

Moved out of the product by decision 0009: Q3-GPU measured 11-54% fewer CPU-tier hits than ARC
(``docs/headroom-report.md``). Kept so the Q3-GPU results reproduce.

Each cached block ``g`` gets a priority ``H(g) = L + f(g) * S(g) / size(g)``:

- ``S(g)``: the saving of one hit, i.e. recomputing the block's tokens minus restoring them,
  looked up in a table the controller publishes from the cost model (one cost model, principle
  2). The saving grows with the block's position in its prefix, because recompute attention
  grows with context.
- ``f(g)``: a decayed hit count (half-life in accesses), so recency and frequency both count.
- ``L``: the inflation value. On each eviction ``L`` becomes the evicted ``H``, which ages
  everything left (Cao and Irani's GreedyDual-Size).

The victim is the minimum ``H``. Deletion from the heap is lazy: stale entries are skipped when
they surface.

Complexity: insert, hit and evict are O(log n) amortised. Memory: one dict entry and one live
heap entry per block (≤ 64 B of payload per block, within the §2 budget, excluding Python object
headers; the native fallback named in §2 removes those).
"""

from __future__ import annotations

import heapq
import math
from collections.abc import Callable, Hashable
from dataclasses import dataclass

SavingFn = Callable[[int], float]
"""Saving of one hit for a block at a prefix position (in blocks), seconds."""


@dataclass(slots=True)
class _Entry:
    priority: float
    freq: float
    last: int  # access counter at the last touch (for decay)
    position: int
    size: int
    version: int


class GDSFCache:
    """A capacity-bounded set of KV blocks with GDSF eviction.

    ``capacity`` and ``size`` are in the same unit (blocks or bytes). ``saving(position)`` is the
    seconds saved by one hit on a block at that prefix position. ``half_life`` is in accesses.
    """

    def __init__(self, capacity: int, saving: SavingFn, half_life: float = 10_000.0):
        if capacity <= 0:
            raise ValueError("capacity must be > 0")
        self.capacity = capacity
        self.used = 0
        self._saving = saving
        self._decay = math.log(2.0) / half_life
        self._inflation = 0.0
        self._clock = 0
        self._entries: dict[Hashable, _Entry] = {}
        self._heap: list[tuple[float, int, Hashable]] = []

    def __contains__(self, key: Hashable) -> bool:
        return key in self._entries

    def __len__(self) -> int:
        return len(self._entries)

    def _priority(self, e: _Entry) -> float:
        return self._inflation + e.freq * self._saving(e.position) / e.size

    def _push(self, key: Hashable, e: _Entry) -> None:
        e.version += 1
        e.priority = self._priority(e)
        heapq.heappush(self._heap, (e.priority, e.version, key))

    def hit(self, key: Hashable) -> bool:
        """Record an access; returns whether the block was cached."""
        self._clock += 1
        e = self._entries.get(key)
        if e is None:
            return False
        e.freq = e.freq * math.exp(-self._decay * (self._clock - e.last)) + 1.0
        e.last = self._clock
        self._push(key, e)
        return True

    def insert(self, key: Hashable, position: int, size: int = 1) -> list[Hashable]:
        """Add a block (no-op if present, apart from a hit); returns the evicted keys."""
        if key in self._entries:
            self.hit(key)
            return []
        if size > self.capacity:
            return [key]  # cannot be cached at all
        evicted: list[Hashable] = []
        while self.used + size > self.capacity:
            evicted.append(self._evict())
        self._clock += 1
        e = _Entry(0.0, 1.0, self._clock, position, size, 0)
        self._entries[key] = e
        self.used += size
        self._push(key, e)
        return evicted

    def remove(self, key: Hashable) -> None:
        """Drop a block (e.g. promoted back to GPU); its heap entry goes stale."""
        e = self._entries.pop(key, None)
        if e is not None:
            self.used -= e.size

    def _evict(self) -> Hashable:
        while self._heap:
            priority, version, key = heapq.heappop(self._heap)
            e = self._entries.get(key)
            if e is None or e.version != version:
                continue  # stale (lazy deletion)
            self._inflation = priority
            del self._entries[key]
            self.used -= e.size
            return key
        raise RuntimeError("evict from an empty cache")  # pragma: no cover
