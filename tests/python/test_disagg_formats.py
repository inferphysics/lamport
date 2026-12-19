"""Per-role formats in ``lamport pd --decode-machine`` (#229): each machine keeps its own weight
and KV formats. When the KV formats differ, the KV crosses in the prefill format and the decode
machine converts it, charged at the bandwidth of the tiers its plan keeps KV in."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest
from lamport import _core, disagg
from lamport.cli import main

ROOT = Path(__file__).resolve().parents[2]
H100X8 = ROOT / "machines" / "h100x8-nvlink.yaml"
H200X8 = ROOT / "machines" / "h200x8-nvlink.yaml"
SN40L8 = ROOT / "machines" / "sn40l-8.yaml"
LLAMA8 = ROOT / "models" / "llama-3.1-8b"
WORKLOAD = ROOT / "workloads" / "azure-code-2023.yaml"
LINK = (10e-6, 50e9)
FP8 = {"weight_format": "fp8", "kv_format": "fp8"}
BF16 = {"weight_format": "bf16", "kv_format": "bf16"}


def _hs(decode: Path, pre: dict[str, str], dec: dict[str, str]) -> disagg.HeteroSizer:
    return disagg.HeteroSizer(LLAMA8, H100X8, decode, WORKLOAD, link=LINK, formats=pre,
                              decode_formats=dec, ttft_target_s=0.3,
                              tpot_target_s=0.02)  # fmt: skip


@pytest.fixture(scope="module")
def fp8_to_bf16() -> disagg.HeteroSizer:
    return _hs(SN40L8, FP8, BF16)


def test_each_machine_keeps_its_formats(fp8_to_bf16: disagg.HeteroSizer) -> None:
    hs = fp8_to_bf16
    assert hs.kv_conversion == {"from": "fp8", "to": "bf16", "lossy": False}
    assert hs.prefill.base["kv_format"] == "fp8" and hs.decode.base["kv_format"] == "bf16"
    # The KV crosses in the prefill format: half the BF16 bytes.
    assert hs.prefill.kv_bytes_per_token == pytest.approx(hs.decode.kv_bytes_per_token / 2)
    lay = hs.paired(1, 2)
    assert lay is not None
    assert lay.pools["prefill"].split and lay.pools["decode"].split
    r = hs.run()
    assert r["formats"] == {"prefill": FP8, "decode": BF16}
    assert r["kv_conversion"]["from"] == "fp8"


def test_conversion_is_charged_on_the_decode_machine(fp8_to_bf16: disagg.HeteroSizer) -> None:
    hs = fp8_to_bf16
    s = hs.prefill
    conv = hs.kv_conversion_s(1000, 2)
    assert conv > 0
    bare = LINK[0] + (1000 * s.kv_bytes_per_token + s.state_bytes) / (1 * LINK[1])
    assert s.transfer_s(1000, 1, 2) == pytest.approx(bare + conv)
    # Bytes read (FP8) plus written (BF16), through the decode plan's KV tiers.
    pool = hs.decode.decode_pool(2)
    assert pool is not None and pool.batch is not None
    ir = hs.decode.decode_plan(2, pool.batch)[0]["ir"]  # type: ignore[index]
    tiers = {t["name"]: t["path"] for t in hs.decode.m["device"]["tiers"]}
    bw = {p["id"]: float(p["read_bytes_per_s"]) for p in hs.decode.m["device"]["paths"]}
    groups = [g for g in ir["placement"] if g["classes"].get("kv")]
    layers = sum(g["layers"]["end"] - g["layers"]["start"] for g in groups)
    per_byte = sum((g["layers"]["end"] - g["layers"]["start"]) * f / bw[tiers[t]]
                   for g in groups for t, f in g["classes"]["kv"].items()) / layers / 2  # fmt: skip
    per_token = s.kv_bytes_per_token + hs.decode.kv_bytes_per_token
    assert conv == pytest.approx(1000 * per_token * per_byte)
    # Same formats: nothing to convert.
    assert _hs(SN40L8, BF16, BF16).kv_conversion is None


def test_lossy_conversion_is_flagged() -> None:
    assert _hs(H200X8, BF16, FP8).kv_conversion == {"from": "bf16", "to": "fp8", "lossy": True}


def test_formats_the_decode_machine_cant_hold_are_refused() -> None:
    with pytest.raises(ValueError, match="no tier that holds KV in fp8"):
        _hs(SN40L8, BF16, FP8)  # SN40L's file holds KV in BF16 only
    with pytest.raises(ValueError, match="can't convert KV in fp4"):
        _hs(H200X8, BF16, {"weight_format": "bf16", "kv_format": "fp4"})


def test_the_record_carries_the_conversion(fp8_to_bf16: disagg.HeteroSizer) -> None:
    hs = fp8_to_bf16
    lay = hs.paired(1, 2)
    assert lay is not None
    rec = disagg.paired_deployment(hs, lay)
    assert rec["links"][0]["kv_conversion"] == {"from": "fp8", "to": "bf16"}
    counts = {}
    for m in (H100X8, SN40L8):
        text, sha = _core.load_machine(str(m))
        counts[sha] = int(json.loads(text)["device_count"])

    def check(r: dict[str, object]) -> None:
        _core.validate_deployment(json.dumps(r), json.dumps(counts))

    check(rec)
    bad = copy.deepcopy(rec)
    del bad["links"][0]["kv_conversion"]
    with pytest.raises(ValueError, match="no KV conversion"):
        check(bad)
    bad = copy.deepcopy(rec)
    bad["links"][0]["kv_conversion"]["to"] = "fp16"
    with pytest.raises(ValueError, match="doesn't match"):
        check(bad)


def test_cli(capsys: pytest.CaptureFixture[str]) -> None:
    base = ["pd", "--model", str(LLAMA8), "--machine", str(H100X8), "--workload", str(WORKLOAD),
            "--ttft-target-ms", "300", "--tpot-target-ms", "20", "--weights", "fp8",
            "--kv", "fp8"]  # fmt: skip
    assert main([*base, "--decode-machine", str(SN40L8), "--link-bytes-per-s", "50GB/s",
                 "--decode-weights", "bf16", "--decode-kv", "bf16"]) == 0  # fmt: skip
    assert "KV converted fp8 -> bf16 on the decode machine" in capsys.readouterr().out
    assert main([*base, "--decode-kv", "bf16"]) == 2
    assert "needs --decode-machine" in capsys.readouterr().err
