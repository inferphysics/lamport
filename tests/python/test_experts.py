"""Balanced expert placement (EPLB-style): replicas on distinct devices, full slots, shares that
sum to one, and a busiest device no worse than contiguous blocks."""

from __future__ import annotations

import numpy as np
import pytest
from lamport.reference.costmodel import balanced_experts


def _zipf(e: int, k: int, s: float, seed: int) -> np.ndarray:
    w = 1.0 / np.arange(1, e + 1) ** s
    p = np.minimum(k * w / w.sum(), 1.0)
    np.random.default_rng(seed).shuffle(p)
    return np.asarray(p * k / p.sum())


@pytest.mark.parametrize(("e", "ep", "r", "s"), [(128, 8, 8, 1.2), (128, 8, 0, 0.8),
                                                 (256, 32, 32, 1.0), (64, 4, 12, 1.4)])  # fmt: skip
def test_balanced_invariants(e: int, ep: int, r: int, s: float) -> None:
    p = _zipf(e, 8, s, 0)
    held = balanced_experts(p, ep, r)
    assert all(len(g) == (e + r) // ep for g in held)
    shares = np.zeros(e)
    for g in held:
        assert len({x for x, _ in g}) == len(g), "two replicas of one expert on a device"
        for x, sh in g:
            shares[x] += sh
    assert np.allclose(shares, 1.0)
    load = max(sum(p[x] * sh for x, sh in g) for g in held)
    contiguous = max(float(np.sum(b)) for b in np.array_split(p, ep))
    assert load <= contiguous + 1e-12
    assert load >= p.sum() / ep - 1e-12


def test_replication_flattens_a_hot_expert() -> None:
    p = np.full(16, 0.2)
    p[0] = 1.0  # one hot expert; top_k = 4
    no_rep = max(sum(p[x] * s for x, s in g) for g in balanced_experts(p, 4, 0))
    with_rep = max(sum(p[x] * s for x, s in g) for g in balanced_experts(p, 4, 4))
    assert with_rep < no_rep


def test_rejects_indivisible_slots() -> None:
    with pytest.raises(ValueError, match="divide"):
        balanced_experts(np.full(10, 0.8), 4, 1)
