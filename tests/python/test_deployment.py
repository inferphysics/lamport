"""``deployment-v1`` (decision 0015, #227): every role of a deployment, the machine it runs on,
and the links between machines. Records come from ``lamport pd`` and are validated in Rust
(``Deployment::validate``, ``check_devices``) before they are written."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import jsonschema
import pytest
from lamport import _core, disagg
from lamport.cli import main

ROOT = Path(__file__).resolve().parents[2]
H100X8 = ROOT / "machines" / "h100x8-nvlink.yaml"
SN40L8 = ROOT / "machines" / "sn40l-8.yaml"
LLAMA8 = ROOT / "models" / "llama-3.1-8b"
WORKLOAD = ROOT / "workloads" / "azure-code-2023.yaml"
SCHEMA = json.loads((ROOT / "schemas" / "deployment-v1.json").read_text(encoding="utf-8"))


def _counts(*machines: Path) -> dict[str, int]:
    out = {}
    for m in machines:
        text, sha = _core.load_machine(str(m))
        out[sha] = int(json.loads(text)["device_count"])
    return out


def _validate(rec: dict[str, Any], *machines: Path) -> dict[str, Any]:
    out: dict[str, Any] = json.loads(
        _core.validate_deployment(json.dumps(rec), json.dumps(_counts(*machines)))
    )
    return out


@pytest.fixture(scope="module")
def single() -> dict[str, dict[str, Any]]:
    """A disaggregated and a colocated record on one machine."""
    s = disagg.Sizer(LLAMA8, H100X8, WORKLOAD, ttft_target_s=0.3, tpot_target_s=0.008)
    s.run()
    out = {}
    for kind in ("disaggregated", "colocated"):
        lay = s.best[kind]
        assert lay is not None
        out[kind] = disagg.deployment(s, lay)
    return out


@pytest.fixture(scope="module")
def paired() -> dict[str, Any]:
    hs = disagg.HeteroSizer(LLAMA8, H100X8, SN40L8, WORKLOAD, link=(10e-6, 50e9),
                            ttft_target_s=0.3, tpot_target_s=0.02)  # fmt: skip
    lay = hs.paired(2, 2)
    assert lay is not None
    return disagg.paired_deployment(hs, lay)


def test_records_match_the_schema_and_their_layouts(
    single: dict[str, dict[str, Any]], paired: dict[str, Any]
) -> None:
    for rec in (*single.values(), paired):
        jsonschema.validate(rec, SCHEMA)
        cap = {r["name"]: r["instances"] * r["requests_per_s_per_instance"] for r in rec["roles"]}
        assert rec["prediction"]["requests_per_s"] == pytest.approx(min(cap.values()))
        assert rec["prediction"]["binding_role"] == min(cap, key=lambda k: cap[k])
        for r in rec["roles"]:
            s = r["plan"]["split"]
            assert r["devices_per_instance"] == s["tp"] * s["dp"] * s["pp"]
            assert r["plan"]["schema"] == "plan-v1"


def test_roles_name_their_machines(
    single: dict[str, dict[str, Any]], paired: dict[str, Any]
) -> None:
    dis = single["disaggregated"]
    pre, dec = dis["roles"]
    # One machine: decode starts after the prefill instances; the KV link is the machine's.
    assert dec["first_device"] == pre["instances"] * pre["devices_per_instance"]
    assert dis["links"][0]["source"] == "machine_topology"
    assert {r["plan"]["provenance"]["machine"] for r in dis["roles"]} == {"h100x8-nvlink"}
    assert [r["name"] for r in single["colocated"]["roles"]] == ["colocated"]
    assert single["colocated"]["links"] == []
    # Two machines: each role on its own, the link as given.
    machines = [r["plan"]["provenance"]["machine"] for r in paired["roles"]]
    assert machines == ["h100x8-nvlink", "sn40l-8"]
    link = {"from": "prefill", "to": "decode", "carries": "kv", "bytes_per_s": 50e9,
            "latency_s": 10e-6, "source": "given", "overhead_s": 0.0, "relayout": False,
            "layerwise": False}  # fmt: skip
    assert paired["links"] == [link]


def _bad(rec: dict[str, Any], *machines: Path, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        _validate(rec, *machines)


def test_inconsistent_records_are_refused(
    single: dict[str, dict[str, Any]], paired: dict[str, Any]
) -> None:
    dis = single["disaggregated"]
    assert _validate(dis, H100X8)["kind"] == "disaggregated"
    r = copy.deepcopy(dis)
    r["roles"][1]["name"] = "prefill"
    _bad(r, H100X8, match="same name")
    r = copy.deepcopy(dis)
    r["links"] = []
    _bad(r, H100X8, match="KV link")
    r = copy.deepcopy(dis)
    r["roles"][0]["devices_per_instance"] += 1
    _bad(r, H100X8, match="devices per instance")
    r = copy.deepcopy(dis)
    r["roles"][1]["first_device"] = 0
    _bad(r, H100X8, match="overlap")
    r = copy.deepcopy(dis)
    r["roles"][1]["instances"] += 8
    _bad(r, H100X8, match="its machine has 8")
    r = copy.deepcopy(dis)
    r["roles"][1]["plan"]["provenance"]["config_sha256"] = "0" * 64
    _bad(r, H100X8, match="different models")
    r = copy.deepcopy(dis)
    r["links"][0]["bytes_per_s"] = 0.0
    _bad(r, H100X8, match="positive bandwidth")
    r = copy.deepcopy(dis)
    r["kind"] = "colocated"
    _bad(r, H100X8, match="needs roles")
    r = copy.deepcopy(dis)
    r["kind"] = "paired"
    _bad(r, H100X8, match="two different machines")
    r = copy.deepcopy(paired)
    r["kind"] = "disaggregated"
    _bad(r, H100X8, SN40L8, match="share one machine")
    r = copy.deepcopy(single["colocated"])
    r["prediction"]["binding_role"] = "decode"
    _bad(r, H100X8, match="binding role")
    _bad(paired, H100X8, match="no device count")  # the decode machine is unknown
    assert _validate(paired, H100X8, SN40L8)["kind"] == "paired"


def test_cli_writes_the_recommended_layout(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    base = ["pd", "--model", str(LLAMA8), "--machine", str(H100X8), "--workload", str(WORKLOAD),
            "--ttft-target-ms", "300", "--tpot-target-ms", "8"]  # fmt: skip
    out = tmp_path / "dep.json"
    assert main([*base, "--deployment", str(out)]) == 0
    assert "(deployment-v1)" in capsys.readouterr().out
    rec = json.loads(out.read_text(encoding="utf-8"))
    jsonschema.validate(rec, SCHEMA)
    assert rec["kind"] == "disaggregated"  # this target's verdict
    assert main([*base, "--deployment", str(out), "--tail"]) == 2
    assert "--deployment" in capsys.readouterr().err
    # Paired, when the verdict is to run each machine separately: nothing written, and why.
    sep = tmp_path / "sep.json"
    assert main([*base[:-1], "20", "--decode-machine", str(SN40L8), "--link-bytes-per-s",
                 "50GB/s", "--deployment", str(sep)]) == 0  # fmt: skip
    assert not sep.exists()
    assert "no deployment record written" in capsys.readouterr().err
