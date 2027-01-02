"""A decode pool skips batch sizes its search can't win with, for the same answer (#365)."""

from __future__ import annotations

from pathlib import Path

import pytest
from lamport import disagg

ROOT = Path(__file__).resolve().parents[2]
LLAMA8 = ROOT / "models" / "llama-3.1-8b"
CODE = ROOT / "workloads" / "azure-code-2023.yaml"


def _every_batch(s: disagg.Sizer, d: int) -> disagg.Pool | None:
    """``decode_pool`` as it was: search every batch, keep the best rate within the target."""
    best = None
    for b in s.batches():
        got = s.decode_plan(d, b)
        if got is None:
            continue
        r, _ = got
        tpot = float(r["ir"]["prediction"]["tpot_s"])
        if s.tpot is not None and tpot > s.tpot:
            continue
        rate = b / (tpot * s.len.output_mean)
        if best is None or rate > best.rate:
            best = disagg.Pool(d, disagg._split(r), rate, tpot_s=tpot, detail=f"batch {b}",
                               batch=b)  # fmt: skip
    return best


@pytest.mark.parametrize(("machine", "tpot", "sizes"), [
    ("h100x8-nvlink", 0.020, (1, 2, 4, 8)),
    ("h100x8-nvlink", 0.004, (1, 2, 4, 8)),  # tight: the largest batches miss the target
    ("sn40l-8", 0.020, (1,)),
])  # fmt: skip
def test_same_pool_with_fewer_searches(machine: str, tpot: float, sizes: tuple[int, ...]) -> None:
    def sizer() -> disagg.Sizer:
        return disagg.Sizer(LLAMA8, ROOT / "machines" / f"{machine}.yaml", CODE,
                            ttft_target_s=0.3, tpot_target_s=tpot)  # fmt: skip

    lazy, full = sizer(), sizer()
    for d in sizes:
        assert lazy.decode_pool(d) == _every_batch(full, d)
    assert len(lazy._decode) < len(full._decode)
    # Every floor is at most the TPOT the search found at that batch.
    for (d, b), got in full._decode.items():
        floor = lazy.decode_floor(d, b)
        tight = lazy.decode_floor(d, b, float("inf"))  # the LP relaxation on every split
        if got is not None:
            found = float(got[0]["ir"]["prediction"]["tpot_s"])
            assert floor is not None and floor <= found
            assert tight is not None and floor <= tight <= found


def test_capacity_aware_floor_rules_out_spilled_decode_without_a_search() -> None:
    """Llama-3.1-70B on one or two SN40L sockets spills its weights to DDR. The cheap floor
    ignores capacity (a few ms) and can't rule any batch out at a 30 ms target; the LP
    relaxation (hundreds of ms on one socket) rules out every batch, so the pool is known
    infeasible with no plan search at all (#365)."""
    s = disagg.Sizer(ROOT / "models" / "llama-3.1-70b", ROOT / "machines" / "sn40l-8.yaml", CODE,
                     ttft_target_s=2.0, tpot_target_s=0.030)  # fmt: skip
    for d in (1, 2):
        assert s.decode_pool(d) is None
        cheap = s.decode_floor(d, s.batches()[-1])
        assert cheap is not None and cheap < 0.030  # the old floor would have searched
    assert s._decode == {}


class _NoColocSkip(disagg.Sizer):
    def coloc_misses_tpot(self, d: int, b: int) -> bool:
        return False


@pytest.mark.parametrize(("machine", "tpot", "sizes"), [
    ("h100x8-nvlink", 0.020, (1, 2, 4, 8)),
    ("h100x8-nvlink", 0.004, (1, 2, 4, 8)),  # tight: large batches can't meet it colocated
])  # fmt: skip
def test_colocated_skip_keeps_the_layout(machine: str, tpot: float, sizes: tuple[int, ...]) -> None:
    """A colocated batch is skipped only when no plan at that batch can meet the TPOT target
    at any occupancy its pricing uses; the best colocated layout is unchanged (#365)."""
    args = (LLAMA8, ROOT / "machines" / f"{machine}.yaml", CODE)
    lazy = disagg.Sizer(*args, ttft_target_s=0.3, tpot_target_s=tpot)
    full = _NoColocSkip(*args, ttft_target_s=0.3, tpot_target_s=tpot)
    for d in sizes:
        assert lazy.colocated(d) == full.colocated(d)
    assert len(lazy._decode) <= len(full._decode)


def test_colocated_skip_needs_no_search_when_weights_spill() -> None:
    """Llama-3.1-70B on one SN40L socket: no colocated batch can reach 30 ms, so the
    colocated layout is ruled out without a plan search (#365)."""
    s = disagg.Sizer(ROOT / "models" / "llama-3.1-70b", ROOT / "machines" / "sn40l-8.yaml", CODE,
                     ttft_target_s=2.0, tpot_target_s=0.030)  # fmt: skip
    assert s.colocated(1) is None
    assert s._decode == {}
