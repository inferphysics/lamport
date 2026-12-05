"""Baseline KV-cache policies for Q3-GPU (unit-size blocks), with GDSFCache's interface:
``hit(key) -> bool``, ``insert(key, position) -> evicted``, ``remove(key)``, ``in``.

- ``LRUCache``: the GPU prefix cache in vLLM v1 (not pluggable).
- ``ARCCache``: Adaptive Replacement Cache (Megiddo and Modha, FAST 2003), the strongest of
  vLLM's built-in CPU-offload eviction orders, so the baseline gets the best of them.
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Hashable


class LRUCache:
    def __init__(self, capacity: int):
        self.capacity = capacity
        self._d: OrderedDict[Hashable, None] = OrderedDict()

    def __contains__(self, key: Hashable) -> bool:
        return key in self._d

    def __len__(self) -> int:
        return len(self._d)

    def hit(self, key: Hashable) -> bool:
        if key in self._d:
            self._d.move_to_end(key)
            return True
        return False

    def insert(self, key: Hashable, position: int = 0, size: int = 1) -> list[Hashable]:
        if key in self._d:
            self._d.move_to_end(key)
            return []
        self._d[key] = None
        evicted = []
        while len(self._d) > self.capacity:
            evicted.append(self._d.popitem(last=False)[0])
        return evicted

    def remove(self, key: Hashable) -> None:
        self._d.pop(key, None)


class ARCCache:
    """ARC over unit-size blocks: T1 (seen once), T2 (seen twice+), ghosts B1/B2, target p."""

    def __init__(self, capacity: int):
        self.c = capacity
        self.p = 0.0
        self.t1: OrderedDict[Hashable, None] = OrderedDict()
        self.t2: OrderedDict[Hashable, None] = OrderedDict()
        self.b1: OrderedDict[Hashable, None] = OrderedDict()
        self.b2: OrderedDict[Hashable, None] = OrderedDict()

    def __contains__(self, key: Hashable) -> bool:
        return key in self.t1 or key in self.t2

    def __len__(self) -> int:
        return len(self.t1) + len(self.t2)

    def hit(self, key: Hashable) -> bool:
        if key in self.t1:
            del self.t1[key]
            self.t2[key] = None
            return True
        if key in self.t2:
            self.t2.move_to_end(key)
            return True
        return False

    def _replace(self, key: Hashable, evicted: list[Hashable]) -> None:
        if self.t1 and (len(self.t1) > self.p or (key in self.b2 and len(self.t1) == self.p)):
            old = self.t1.popitem(last=False)[0]
            self.b1[old] = None
        else:
            old = self.t2.popitem(last=False)[0]
            self.b2[old] = None
        evicted.append(old)

    def insert(self, key: Hashable, position: int = 0, size: int = 1) -> list[Hashable]:
        if self.hit(key):
            return []
        evicted: list[Hashable] = []
        if key in self.b1:
            self.p = min(self.c, self.p + max(len(self.b2) / max(len(self.b1), 1), 1))
            self._replace(key, evicted)
            del self.b1[key]
            self.t2[key] = None
            return evicted
        if key in self.b2:
            self.p = max(0.0, self.p - max(len(self.b1) / max(len(self.b2), 1), 1))
            self._replace(key, evicted)
            del self.b2[key]
            self.t2[key] = None
            return evicted
        if len(self.t1) + len(self.b1) == self.c:
            if len(self.t1) < self.c:
                self.b1.popitem(last=False)
                self._replace(key, evicted)
            else:
                evicted.append(self.t1.popitem(last=False)[0])
        elif len(self.t1) + len(self.b1) < self.c:
            total = len(self.t1) + len(self.t2) + len(self.b1) + len(self.b2)
            if total >= self.c:
                if total == 2 * self.c:
                    self.b2.popitem(last=False)
                self._replace(key, evicted)
        self.t1[key] = None
        return evicted

    def remove(self, key: Hashable) -> None:
        self.t1.pop(key, None)
        self.t2.pop(key, None)
