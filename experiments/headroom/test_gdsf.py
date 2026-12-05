"""GDSF cache: GreedyDual-Size behaviour, aging, capacity, lazy deletion, cost per operation."""

from __future__ import annotations

import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))

from gdsf import GDSFCache


def test_keeps_high_saving_blocks() -> None:
    # Saving grows with prefix position: deep blocks are worth more than shallow ones.
    c = GDSFCache(capacity=3, saving=lambda pos: 1.0 + pos)
    for pos in range(3):
        c.insert(("a", pos), pos)
    evicted = c.insert(("b", 10), 10)
    assert evicted == [("a", 0)]  # the cheapest to recompute goes first


def test_frequency_protects_and_aging_releases() -> None:
    c = GDSFCache(capacity=2, saving=lambda pos: 1.0, half_life=1e9)
    c.insert("hot", 0)
    for _ in range(5):
        c.hit("hot")
    c.insert("cold", 0)
    assert c.insert("new", 0) == ["cold"]
    # Inflation ages "hot": a stream of new blocks eventually evicts it.
    evicted = []
    for i in range(20):
        evicted += c.insert(f"n{i}", 0)
    assert "hot" in evicted


def test_capacity_and_sizes() -> None:
    c = GDSFCache(capacity=10, saving=lambda pos: 1.0)
    c.insert("big", 0, size=8)
    c.insert("x", 0, size=2)
    assert c.used == 10
    assert c.insert("y", 0, size=3) != []
    assert c.used <= 10
    assert c.insert("huge", 0, size=11) == ["huge"]
    with pytest.raises(ValueError):
        GDSFCache(capacity=0, saving=lambda pos: 1.0)


def test_remove_leaves_no_ghost() -> None:
    c = GDSFCache(capacity=2, saving=lambda pos: 1.0)
    c.insert("a", 0)
    c.insert("b", 0)
    c.remove("a")
    assert "a" not in c and c.used == 1
    assert c.insert("c", 0) == []  # room freed; stale heap entry is skipped later
    assert c.insert("d", 0) in (["b"], ["c"])


def test_operation_cost_is_logarithmic() -> None:
    """Budget sanity (kv-policy.md §2 targets < 100 us p99 per step in the engine): mean cost per
    insert+evict at 200k resident blocks stays in the low microseconds in CPython."""
    c = GDSFCache(capacity=200_000, saving=lambda pos: 1.0 + 0.01 * pos)
    for i in range(200_000):
        c.insert(i, i % 64)
    t = time.perf_counter()
    for i in range(200_000, 250_000):
        c.insert(i, i % 64)
        c.hit(i - 1000)
    per_op = (time.perf_counter() - t) / 100_000
    assert per_op < 20e-6, per_op
