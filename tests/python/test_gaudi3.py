"""Trust check for ``machines/gaudi3x8-roce.yaml`` against published Intel Gaudi 3 benchmarks.

Reference points (primary vendor documentation, Optimum-Habana FP8 inference on Intel Gaudi 3):
  https://www.intel.com/content/www/us/en/developer/platform/gaudi/model-performance.html

Static-batch end-to-end throughput is evaluated uncalibrated (default efficiencies, nominal 3.7 TB/s
HBM bandwidth; nothing tuned to pass): batched prefill (``batch * step([], isl)`` so self-attention
scales as ``batch * isl^2`` rather than ``(batch * isl)^2``) plus Simpson-integrated decode over
``osl - 1`` output steps. Band: +-20% (same uncalibrated trust-check band as
``docs/headroom-test.md`` §3).
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from lamport import _core, machine

ROOT = Path(__file__).resolve().parents[2]
GAUDI3 = ROOT / "machines" / "gaudi3x8-roce.yaml"

# (case_id, model, tp, isl, osl, batch, published_output_tok_s)
PUBLISHED_CASES = [
    ("70b-tp8-128-2048", "llama-3.1-70b", 8, 128, 2048, 768, 21044.0),
    ("70b-tp8-2048-128", "llama-3.1-70b", 8, 2048, 128, 512, 2183.0),
    ("70b-tp2-2048-128", "llama-3.1-70b", 2, 2048, 128, 223, 650.0),
    ("8b-tp1-128-128", "llama-3.1-8b", 1, 128, 128, 1536, 23922.0),
]
BAND = 0.20


def _static_batch_output_tok_s(
    model: str, tp: int, isl: int, osl: int, batch: int
) -> tuple[bool, float]:
    cm = _core.CostModel(str(ROOT / "models" / model / "config.json"), str(GAUDI3), "{}")
    plan = json.dumps(
        {
            "tp": tp,
            "pp": 1,
            "dp": 1,
            "weight_format": "fp8",
            "kv_format": "fp8",
            "act_format": "bf16",
            "default_placement": {"hbm": 1.0},
            "placement": {"kv": {"hbm": 1.0}},
        }
    )

    def step(contexts: list[float], prefill: int = 0) -> dict[str, object]:
        st = {"contexts": contexts, "prefill_tokens": prefill, "prefill_context": 0}
        result: dict[str, object] = json.loads(cm.step(plan, json.dumps(st)))
        return result

    pf = step([], isl)
    n = osl - 1
    lo = step([float(isl + 1)] * batch)
    mid = step([float(isl + 1 + n / 2)] * batch)
    hi = step([float(isl + n)] * batch)
    feasible = bool(pf["feasible"] and lo["feasible"] and mid["feasible"] and hi["feasible"])
    t_pf = float(pf["cycle"]) * batch  # type: ignore[arg-type]
    t_dec = n * (float(lo["cycle"]) + 4 * float(mid["cycle"]) + float(hi["cycle"])) / 6  # type: ignore[arg-type]
    return feasible, (batch * osl) / (t_pf + t_dec)


def test_gaudi3_validates_and_reproduces_vendor_totals() -> None:
    check = machine.check(GAUDI3)
    assert check.ok, [str(i) for i in check.issues]
    assert check.weakest_confidence == "vendor_doc"
    data = machine.load(GAUDI3).data
    assert data["device_count"] == 8
    assert data["topology"][0]["bytes_per_s"] == pytest.approx(525e9)
    assert data["topology"][0]["link_bytes_per_s"] == pytest.approx(75e9)


@pytest.mark.parametrize(
    ("case_id", "model", "tp", "isl", "osl", "batch", "published_tok_s"),
    PUBLISHED_CASES,
    ids=[c[0] for c in PUBLISHED_CASES],
)
def test_gaudi3_published_inference_trust_check(
    case_id: str,
    model: str,
    tp: int,
    isl: int,
    osl: int,
    batch: int,
    published_tok_s: float,
) -> None:
    feasible, predicted = _static_batch_output_tok_s(model, tp, isl, osl, batch)
    assert feasible, f"{case_id}: configuration must fit in 128 GB HBM2e per card"
    rel_err = predicted / published_tok_s - 1.0
    assert abs(rel_err) <= BAND, (
        f"{case_id}: predicted {predicted:.0f} tok/s vs published {published_tok_s:.0f} tok/s "
        f"({rel_err:+.1%}, outside +-{BAND:.0%} band)"
    )
