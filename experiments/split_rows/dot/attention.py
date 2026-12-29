"""Check the streamed attention recurrence on synthetic data with finite E4M3 operands.

This exercises formats, masks, transposes and scale placement. It is not a
measurement of checkpoint accuracy or of a physical exponential unit.
"""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import NDArray

Array = NDArray[np.float64]
CODES = np.arange(127)
GRID = np.where(
    CODES < 8,
    CODES,
    (8 + CODES % 8) << np.maximum(0, CODES // 8 - 1),
).astype(np.float64)
CUTS = 0.5 * (GRID[:-1] + GRID[1:])


def encode(x: Array, scale: int) -> NDArray[np.int64]:
    """Return signed units of 2**(scale-9). Round ties to even and saturate."""
    u = np.ldexp(np.abs(x), 9 - scale)
    lo = np.searchsorted(CUTS, u)
    hi = np.searchsorted(CUTS, u, side="right")
    which = np.where(lo % 2 == 0, lo, hi)
    return np.copysign(GRID[which], x).astype(np.int64)


def dot(x: NDArray[np.int64], y: NDArray[np.int64], scale_sum: int) -> NDArray[np.float32]:
    assert x.shape[1] == y.shape[0] == 128
    return np.ldexp((x @ y).astype(np.float64), scale_sum - 18).astype(np.float32)


def streamed(q: Array, k: Array, v: Array) -> tuple[Array, Array]:
    """One request, eight query heads sharing a single set of K and V."""
    assert q.shape == (8, 128) and k.shape == v.shape == (4097, 128)
    x, keys, values = (encode(z, -6) for z in (q, k, v))
    peak = np.full((8, 1), -np.inf, dtype=np.float32)
    den = np.zeros_like(peak)
    num = np.zeros((8, 128), dtype=np.float32)
    moved = np.zeros_like(peak, dtype=np.int64)
    for i in range(0, 4097, 128):
        live = min(128, 4097 - i)
        # Poison the padding so a mask mistake cannot silently add zero values.
        key = np.full((128, 128), 448 * 512, dtype=np.int64)
        val = key.copy()
        key[:live] = keys[i : i + live]
        val[:live] = values[i : i + live]
        scores = dot(x, key.T, -12) * np.float32(1 / math.sqrt(128))
        scores[:, live:] = -np.inf
        new = np.maximum(peak, scores.max(axis=1, keepdims=True))
        moved += new > peak
        correction = np.exp(peak - new)
        # Model half-precision score inputs to exp and round its result to half.
        delta = (scores - new).astype(np.float16)
        weights = np.exp(delta.astype(np.float32)).astype(np.float16)
        probs = encode(weights.astype(np.float64), -8)
        assert not probs[:, live:].any()
        # Apply the same quantization to both numerator and denominator.
        mass = np.ldexp(probs.sum(axis=1, keepdims=True).astype(np.float32), -17)
        num = num * correction + dot(probs, val, -14)
        den = den * correction + mass
        peak = new
    assert np.all(den > 0) and np.isfinite(num).all()
    return (num / den).astype(np.float64), moved.astype(np.float64)


def direct(q: Array, k: Array, v: Array) -> Array:
    scores = np.einsum("ij,kj->ik", q, k) / math.sqrt(128)
    weights = np.exp(scores - scores.max(axis=1, keepdims=True))
    out: Array = np.einsum("ik,kj->ij", weights / weights.sum(axis=1, keepdims=True), v)
    return out


def compare() -> tuple[float, float, float, float]:
    assert np.all(GRID[:-1] < GRID[1:]) and GRID[0] == 0 and GRID[-1] == 448 * 512
    assert np.array_equal(encode(-GRID / 512, 0), -GRID)
    ties = np.arange(len(CUTS))
    assert np.array_equal(encode(CUTS / 512, 0), GRID[ties + (ties % 2)])
    gen = np.random.Generator(np.random.PCG64(885))
    q = gen.standard_normal((8, 128))
    k = gen.standard_normal((4097, 128))
    v = gen.standard_normal((4097, 128))
    out, changed = streamed(q, k, v)
    ref = direct(q, k, v)
    assert np.min(changed) >= 1 and np.max(changed) >= 2
    # All-constant values test that the numerator and denominator stay aligned.
    v.fill(0.75)
    same, _ = streamed(q, k, v)
    # A large final score should displace all previous values. Only one
    # position in the last window is live, even though padding has a larger key.
    q.fill(1.0)
    k.fill(0.0)
    k[-1].fill(4.0)
    v[-1].fill(-1.5)
    last, changes = streamed(q, k, v)
    assert np.all(changes == 2)
    return (
        float(np.sqrt(np.mean((out - ref) ** 2))),
        float(np.max(np.abs(out - ref))),
        float(np.max(np.abs(same - 0.75))),
        float(np.max(np.abs(last + 1.5))),
    )


if __name__ == "__main__":
    print("RMSE, max, constant error, masked last error", *compare())
