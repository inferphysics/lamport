"""Colocated sizing at the occupied batch (decision 0021, #357): the slot wait, the fixed point
of the decoding batch, and agreement with the serving simulator."""

from __future__ import annotations

import math
from pathlib import Path

import pytest
from lamport import disagg

ROOT = Path(__file__).resolve().parents[2]
H100X8 = ROOT / "machines" / "h100x8-nvlink.yaml"
LLAMA8 = ROOT / "models" / "llama-3.1-8b"


def test_slot_wait_is_erlang_c() -> None:
    # One slot, exponential holding times: M/M/1, wait = rho / (1 - rho) * hold.
    assert disagg.slot_wait(1, 0.5, 1.0, 1.0) == pytest.approx(1.0)
    # Two slots at load 1: Erlang C = 1/3, wait = C * hold / (c - a).
    assert disagg.slot_wait(2, 1.0, 3.0, 1.0) == pytest.approx(1.0)
    # Deterministic holding halves the wait (Allen-Cunneen, (1 + 0) / 2).
    assert disagg.slot_wait(2, 1.0, 3.0, 0.0) == pytest.approx(0.5)
    assert disagg.slot_wait(8, 0.0, 1.0, 1.0) == 0.0
    assert disagg.slot_wait(8, 8.0, 1.0, 1.0) == math.inf
    waits = [disagg.slot_wait(32, a, 1.0, 1.0) for a in (8.0, 16.0, 24.0, 30.0, 31.5)]
    assert waits == sorted(waits) and waits[0] < 1e-6 < waits[-1]


def _sizer(workload: str, batch: int) -> disagg.Sizer:
    s = disagg.Sizer(LLAMA8, H100X8, ROOT / "workloads" / f"{workload}.yaml",
                     ttft_target_s=2.0, tpot_target_s=0.05, prefix_cache=False)  # fmt: skip
    s.batches = lambda: [batch]  # type: ignore[method-assign]
    return s


def _decoding(pool: disagg.Pool) -> float:
    return float(pool.detail.split("(")[1].split()[0])


def test_steps_are_priced_at_the_decoding_batch() -> None:
    # Long prompts, batch 128: prefill limits the rate long before the slots fill, so far fewer
    # than 128 requests decode, and TPOT is under the full batch's decode step.
    s = _sizer("mooncake-conversation", 128)
    lay = s.colocated(4)
    assert lay is not None
    pool = lay.pools["colocated"]
    n = _decoding(pool)
    assert 1 <= n < 64
    per_instance = lay.requests_per_s / lay.instances["colocated"]
    assert pool.tpot_s is not None
    assert per_instance * s.len.output_mean * pool.tpot_s == pytest.approx(n, rel=1e-3)  # Little
    got = s.decode_plan(4, 128)
    assert got is not None
    full, _ = disagg._wall(s.cm, got[1], s.batch_state(128))
    at_n, _ = disagg._wall(s.cm, got[1], s.batch_state(round(n)))
    assert at_n < pool.tpot_s and at_n < full


def test_small_batch_counts_slot_residency() -> None:
    # Batch 8 on agent traffic: requests decoding plus those prefilling fill the slots, so the
    # decoding batch stays below 8 and the slot wait shows in TTFT.
    s = _sizer("mooncake-toolagent", 8)
    lay = s.colocated(1)
    assert lay is not None
    pool = lay.pools["colocated"]
    assert _decoding(pool) < 8
    assert "slot wait" in pool.detail
    assert pool.ttft_s is not None and pool.ttft_s <= 2.0 + 1e-9


CASES = [("mooncake-conversation", 128, 4), ("mooncake-toolagent", 8, 1)]


@pytest.mark.parametrize(("workload", "batch", "devices"), CASES)
def test_simulated_ttft_meets_the_target_at_the_planned_rate(
    workload: str, batch: int, devices: int
) -> None:
    # At the analytic rate the simulator's mean TTFT sits near the 2 s target, not far below
    # it (the old full-batch pricing gave 0.7 s at batch 128) or far above (7.9 s at batch 8 on
    # Mooncake conversation).
    s = _sizer(workload, batch)
    lay = s.colocated(devices)
    assert lay is not None
    sim = disagg.simulate_layout(s, lay, requests=2000, iterations=1)
    ttft = sim["at_analytic_rate"]["ttft"]["mean"]
    assert 0.4 * 2.0 <= ttft <= 1.3 * 2.0
