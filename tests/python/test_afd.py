"""``lamport afd``: attention-FFN disaggregation, on one machine or across two."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest
from lamport import afd
from lamport.cli import main

ROOT = Path(__file__).resolve().parents[2]
H100X8 = ROOT / "machines" / "h100x8-nvlink.yaml"
CORSAIR = ROOT / "machines" / "corsair-2card-bridged.yaml"
QWEN = ROOT / "models" / "qwen3-30b-a3b"
FP8 = {"weight_format": "fp8", "kv_format": "fp8"}


@pytest.fixture(scope="module")
def planner() -> afd.AfdPlanner:
    return afd.AfdPlanner(QWEN, H100X8, concurrency=64, context=2048.0, formats=FP8)


def test_step_is_the_pipeline_formula(planner: afd.AfdPlanner) -> None:
    """Per layer: the slowest stage once per micro-batch, never less than one micro-batch's
    path; plus the attention side's head and host time."""
    for r, a, f, m in [(2, 2, 4, 1), (2, 2, 4, 2), (4, 1, 4, 3)]:
        c = planner.candidate(r, a, f, m)
        assert c is not None
        hold = math.ceil(64 / r)
        at = planner._side("attention", a, hold, math.ceil(hold / m))
        ff = planner._side("ffn", f, math.ceil(64 / m), math.ceil(64 / m))
        assert at is not None and ff is not None
        tc = planner._transfer(math.ceil(64 / m), min(r * a, f))
        want = sum(max(m * max(x, y, tc), x + tc + y)
                   for x, y in zip(at.layer_s, ff.layer_s, strict=True)) + at.extra_s  # fmt: skip
        assert c.tpot_s == pytest.approx(want, rel=1e-12)
        assert c.throughput_tok_s == pytest.approx(64 / c.tpot_s)
        assert c.devices == r * a + f <= 8
        assert c.transfer_s == pytest.approx(tc * len(at.layer_s))
    assert planner.candidate(4, 2, 4, 1) is None  # 12 devices on an 8-device machine


def test_run_takes_the_best_of_every_layout(planner: afd.AfdPlanner) -> None:
    r = planner.run()
    every = [c for a in planner.sizes for f in planner.ffn_sizes for m in planner.microbatches
             for n in range(1, planner._room(a, f) + 1)
             if (c := planner.candidate(n, a, f, m)) is not None]  # fmt: skip
    assert r["evaluated"] == len(every) > 10
    assert r["afd"]["tpot_s"] == pytest.approx(min(c.tpot_s for c in every))
    assert r["colocated"]["devices"] == 8 and r["colocated"]["tpot_s"] > 0
    assert r["ratio"] == pytest.approx(r["colocated"]["tpot_s"] / r["afd"]["tpot_s"])
    assert r["verdict"] in ("colocate", "disaggregate attention and FFN")
    assert "no launch settings" in afd.report(r)


def test_two_machines(tmp_path: Path) -> None:
    """Attention instances fit the first machine and the FFN the second; the link is the one
    given, and a faster link never makes a layout slower."""
    kw = {"concurrency": 64, "context": 2048.0, "formats": FP8, "ffn_machine": H100X8}
    slow = afd.AfdPlanner(QWEN, CORSAIR, link=(5e-6, 16e9), **kw)  # type: ignore[arg-type]
    fast = afd.AfdPlanner(QWEN, CORSAIR, link=(5e-6, 256e9), **kw)  # type: ignore[arg-type]
    r = slow.run()
    assert r["machines"] == ["corsair-2card-bridged", "h100x8-nvlink"]
    assert r["devices"] == [16, 8] and r["transfer"]["source"] == "given link"
    assert {c["machine"] for c in r["colocated_each"]} == set(r["machines"])
    for c in r["top"]:
        assert c["attention_instances"] * c["attention_devices"] <= 16
        assert c["ffn_devices"] <= 8
    best = r["top"][0]
    args = (best["attention_instances"], best["attention_devices"], best["ffn_devices"],
            best["microbatches"])  # fmt: skip
    a, b = slow.candidate(*args), fast.candidate(*args)
    assert a is not None and b is not None and b.tpot_s <= a.tpot_s
    with pytest.raises(ValueError, match="link between them"):
        afd.AfdPlanner(QWEN, CORSAIR, concurrency=8, context=1.0, ffn_machine=H100X8)
    with pytest.raises(ValueError, match="LoRA"):
        afd.AfdPlanner(QWEN, H100X8, concurrency=8, context=1.0,
                       formats={"weight_format": "bf16", "kv_format": "bf16",
                                "lora": {"adapters": 1, "rank": 8}})  # fmt: skip


def test_cli(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out = tmp_path / "afd.json"
    base = ["afd", "--model", str(QWEN), "--machine", str(CORSAIR), "--concurrency", "32",
            "--context", "1024", "--weights", "fp8", "--kv", "fp8",
            "--microbatches", "1,2"]  # fmt: skip
    assert main([*base, "--ffn-machine", str(H100X8), "--link-bytes-per-s", "64GB/s",
                 "-o", str(out)]) == 0  # fmt: skip
    text = capsys.readouterr().out
    assert "attention on corsair-2card-bridged" in text and "AFD best" in text
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["schema"] == "afd-v1" and data["transfer"]["bytes_per_s"] == 64e9
    assert data["transfer"]["latency_s"] == pytest.approx(5e-6)
    assert main([*base, "--ffn-machine", str(H100X8)]) == 2
    assert "needs --link-bytes-per-s" in capsys.readouterr().err


def test_the_layout_is_a_deployment_record(planner: afd.AfdPlanner) -> None:
    """#284: an AFD layout is a ``deployment-v2`` record with ``attention`` and ``ffn`` roles,
    each half's plan, and an activations link each way; the exporters refuse it."""
    import copy  # noqa: PLC0415
    import json  # noqa: PLC0415

    from lamport import _core, orchestrators  # noqa: PLC0415

    planner.run()
    best = planner.best
    assert best is not None
    rec = afd.deployment(planner, best)
    assert rec["kind"] == "afd"
    att, ffn = rec["roles"]
    assert (att["kind"], ffn["kind"]) == ("attention", "ffn")
    assert att["instances"] == best.attention_instances
    assert att["devices_per_instance"] == best.attention_devices
    assert ffn["devices_per_instance"] == best.ffn_devices
    assert ffn["first_device"] == best.attention_instances * best.attention_devices
    assert rec["prediction"]["tpot_s"] == pytest.approx(best.tpot_s)
    assert rec["prediction"]["concurrency"] == 64
    assert {(link["from"], link["to"], link["carries"]) for link in rec["links"]} == {
        ("attention", "ffn", "activations"), ("ffn", "attention", "activations")}  # fmt: skip
    assert "workload" not in rec and "requests_per_s" not in rec["prediction"]

    text, sha = _core.load_machine(str(H100X8))
    counts = json.dumps({sha: int(json.loads(text)["device_count"])})
    assert json.loads(_core.validate_deployment(json.dumps(rec), counts)) == rec  # round trip
    bad = copy.deepcopy(rec)
    bad["links"].pop()
    with pytest.raises(ValueError, match="activations link each way"):
        _core.validate_deployment(json.dumps(bad), counts)
    bad = copy.deepcopy(rec)
    del bad["prediction"]["tpot_s"]
    with pytest.raises(ValueError, match="concurrency, context and tpot_s"):
        _core.validate_deployment(json.dumps(bad), counts)
    with pytest.raises(orchestrators.ExportError, match="aren't exported yet"):
        orchestrators.dynamo(rec, orchestrators.Options(model="Qwen/Qwen3-30B-A3B"))
