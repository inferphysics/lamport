"""The KV hand-off between machines (#230): the connector's fixed cost per request, re-blocking
on arrival, and layer-wise streaming that overlaps prefill."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import pytest
from lamport import _core, disagg
from lamport.cli import main

ROOT = Path(__file__).resolve().parents[2]
H100X8 = ROOT / "machines" / "h100x8-nvlink.yaml"
SN40L8 = ROOT / "machines" / "sn40l-8.yaml"
LLAMA8 = ROOT / "models" / "llama-3.1-8b"
WORKLOAD = ROOT / "workloads" / "azure-code-2023.yaml"
LINK = (10e-6, 25e9)


def _hs(handoff: disagg.Handoff, **kw: Any) -> disagg.HeteroSizer:
    return disagg.HeteroSizer(LLAMA8, H100X8, SN40L8, WORKLOAD, link=LINK, handoff=handoff,
                              ttft_target_s=0.3, tpot_target_s=0.02, **kw)  # fmt: skip


@pytest.fixture(scope="module")
def plain() -> disagg.HeteroSizer:
    return _hs(disagg.Handoff())


def _wire(s: disagg.Sizer, prompt: float, p: int, d: int) -> float:
    return (prompt * s.kv_bytes_per_token + s.state_bytes) / (min(p, d) * LINK[1])


def test_connector_overhead_is_added_per_request(plain: disagg.HeteroSizer) -> None:
    base = plain.prefill.transfer_s(1000, 1, 2)
    assert base == pytest.approx(LINK[0] + _wire(plain.prefill, 1000, 1, 2))
    hs = _hs(disagg.Handoff(overhead_s=2e-3))
    assert hs.prefill.transfer_s(1000, 1, 2) == pytest.approx(base + 2e-3)
    with pytest.raises(ValueError, match="overhead"):
        _hs(disagg.Handoff(overhead_s=-1.0))


def test_layerwise_hides_what_the_remaining_prefill_covers() -> None:
    hs = _hs(disagg.Handoff(layerwise=True))
    s = hs.prefill
    w, n = _wire(s, 4000, 1, 2), s.layers
    assert n == 32  # Llama-3.1-8B
    # No prefill time given: nothing to overlap with.
    assert s.transfer_s(4000, 1, 2) == pytest.approx(LINK[0] + w)
    # A long prefill hides all but one layer's share.
    assert s.transfer_s(4000, 1, 2, 10.0) == pytest.approx(LINK[0] + w / n)
    # A short one hides only (L - 1) / L of its own time.
    short = w / 4
    assert s.transfer_s(4000, 1, 2, short) == pytest.approx(LINK[0] + w - short * (n - 1) / n)
    # The pool sees the overlap: lower mean hand-off, so the TTFT slack is larger.
    plain = _hs(disagg.Handoff())
    lw, pl = hs.prefill.prefill_pool(1, 2), plain.prefill.prefill_pool(1, 2)
    assert lw is not None and pl is not None and lw.rate >= pl.rate


def test_relayout_reads_and_writes_the_kv_again(plain: disagg.HeteroSizer) -> None:
    hs = _hs(disagg.Handoff(relayout=True))
    assert plain.arrival_s(1000, 2) == 0.0
    t = hs.arrival_s(1000, 2)
    assert t == pytest.approx(hs.relayout_s(1000, 2)) and t > 0
    rate = disagg._seconds_per_kv_byte(hs.decode, 2)
    assert t == pytest.approx(1000 * 2 * hs.decode.kv_bytes_per_token * rate)
    assert hs.prefill.transfer_s(1000, 1, 2) == pytest.approx(
        plain.prefill.transfer_s(1000, 1, 2) + t
    )


def test_relayout_adds_to_a_format_conversion() -> None:
    fp8 = {"weight_format": "fp8", "kv_format": "fp8"}
    bf16 = {"weight_format": "bf16", "kv_format": "bf16"}
    hs = _hs(disagg.Handoff(relayout=True), formats=fp8, decode_formats=bf16)
    assert hs.arrival_s(1000, 2) == pytest.approx(
        hs.kv_conversion_s(1000, 2) + hs.relayout_s(1000, 2)
    )


def test_paired_simulation_with_layerwise_hand_off() -> None:
    hs = _hs(disagg.Handoff(layerwise=True, overhead_s=1e-3))
    lay = hs.paired(1, 2)
    assert lay is not None
    sim = disagg.simulate_paired(hs, lay, requests=150, iterations=2)
    assert sim["simulated_requests_per_s"] >= 0.0


def test_the_record_carries_the_hand_off() -> None:
    hs = _hs(disagg.Handoff(overhead_s=1.5e-3, relayout=True, layerwise=True))
    lay = hs.paired(1, 2)
    assert lay is not None
    rec = disagg.paired_deployment(hs, lay)
    link = rec["links"][0]
    assert (link["overhead_s"], link["relayout"], link["layerwise"]) == (1.5e-3, True, True)
    counts = {}
    for m in (H100X8, SN40L8):
        text, sha = _core.load_machine(str(m))
        counts[sha] = int(json.loads(text)["device_count"])
    bad = copy.deepcopy(rec)
    bad["links"][0]["overhead_s"] = -1.0
    with pytest.raises(ValueError, match="connector overhead"):
        _core.validate_deployment(json.dumps(bad), json.dumps(counts))


def test_cli(capsys: pytest.CaptureFixture[str]) -> None:
    base = ["pd", "--model", str(LLAMA8), "--machine", str(H100X8), "--workload", str(WORKLOAD),
            "--ttft-target-ms", "300", "--tpot-target-ms", "20"]  # fmt: skip
    assert main([*base, "--decode-machine", str(SN40L8), "--link-bytes-per-s", "25GB/s",
                 "--link-overhead-us", "1500", "--kv-relayout", "--kv-layerwise"]) == 0  # fmt: skip
    out = capsys.readouterr().out
    assert "connector 1.50 ms per request, KV re-blocked on arrival, layer-wise" in out
    assert main([*base, "--kv-layerwise"]) == 2
    assert "needs --decode-machine" in capsys.readouterr().err
