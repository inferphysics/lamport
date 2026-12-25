"""``deployment-v2`` (decisions 0015 and 0018; #227, #281): every role of a deployment, the pool
of machines it runs on, and the links between machines. Records come from ``lamport pd`` and are
validated in Rust (``Deployment::validate``, ``check_devices``) before they are written."""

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
# Pre-0.5.0 lognormal azure-code: its tight-TPOT verdict is "disaggregate" (test fixture).
WORKLOAD = ROOT / "tests" / "python" / "fixtures" / "azure-code-lognormal.yaml"
SCHEMA = json.loads((ROOT / "schemas" / "deployment-v2.json").read_text(encoding="utf-8"))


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
        # The roles' capacities bound the rate; below them the KV link binds (#317).
        rate, least = rec["prediction"]["requests_per_s"], min(cap.values())
        assert rate <= least * (1 + 1e-9)
        assert rec["prediction"].get("binding_link") == "kv" or rate == pytest.approx(least)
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
    # The link's capacity defaults to its per-device rate times the smaller side's 8 devices.
    link = {"id": "kv", "from": "prefill", "to": "decode", "carries": "kv", "bytes_per_s": 50e9,
            "capacity_bytes_per_s": 8 * 50e9, "latency_s": 10e-6, "source": "given",
            "overhead_s": 0.0, "relayout": False, "layerwise": False}  # fmt: skip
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
    _bad(r, H100X8, match="more than the 1 machines")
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
    assert "(deployment-v2)" in capsys.readouterr().out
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


def _v1(rec: dict[str, Any]) -> dict[str, Any]:
    """The same record as ``deployment-v1`` wrote it: no pools."""
    old = copy.deepcopy(rec)
    old["schema"] = "deployment-v1"
    old.pop("pools")
    for r in old["roles"]:
        for key in ("pool", "machine", "per_machine"):
            r.pop(key, None)
    return old


def test_v1_records_are_read_as_one_machine_per_pool(paired: dict[str, Any]) -> None:
    got = _validate(_v1(paired), H100X8, SN40L8)
    assert got["schema"] == "deployment-v2"
    assert [(p["id"], p["count"]) for p in got["pools"]] == [("h100x8-nvlink", 1), ("sn40l-8", 1)]
    assert [r["pool"] for r in got["roles"]] == ["h100x8-nvlink", "sn40l-8"]
    assert got["roles"] == [{**r, "machine": 0} for r in paired["roles"]]


def test_a_role_fills_its_pool_machine_by_machine(single: dict[str, dict[str, Any]]) -> None:
    """Instances fill each machine of the pool in order; a pool too small, a machine the pool
    hasn't got, or two roles meeting on a later machine are refused."""
    rec = copy.deepcopy(single["colocated"])
    role = rec["roles"][0]
    fit = 8 // role["devices_per_instance"]
    role["instances"] = 3 * fit
    _bad(rec, H100X8, match="more than the 1 machines")
    rec["pools"][0]["count"] = 3
    assert _validate(rec, H100X8)["pools"][0]["count"] == 3
    role["machine"] = 1
    _bad(rec, H100X8, match="more than the 3 machines")
    role["machine"] = 3
    _bad(rec, H100X8, match="starts on machine 3")
    role["machine"] = 0
    role["per_machine"] = fit + 1
    _bad(rec, H100X8, match="don't fit a machine")

    dis = copy.deepcopy(single["disaggregated"])
    pre, dec = dis["roles"]
    dis["pools"][0]["count"] = 2
    pre["per_machine"], dec["per_machine"] = pre["instances"], dec["instances"]
    pre["instances"] *= 2
    dec["instances"] *= 2
    assert _validate(dis, H100X8)["kind"] == "disaggregated"
    dec["first_device"] = 0
    _bad(dis, H100X8, match="overlap on machine 0")
    dec["first_device"], dec["machine"] = pre["per_machine"] * pre["devices_per_instance"], 1
    _bad(dis, H100X8, match="more than the 2 machines")


def test_pools_must_match_their_roles(paired: dict[str, Any]) -> None:
    r = copy.deepcopy(paired)
    r["roles"][1]["pool"] = r["roles"][0]["pool"]
    _bad(r, H100X8, SN40L8, match="another machine file")
    r = copy.deepcopy(paired)
    r["roles"][0]["pool"] = "nowhere"
    _bad(r, H100X8, SN40L8, match="missing pool")
    r = copy.deepcopy(paired)
    r["pools"][1]["id"] = r["pools"][0]["id"]
    _bad(r, H100X8, SN40L8, match="same id")
    r = copy.deepcopy(paired)
    r["pools"][0]["count"] = 0
    _bad(r, H100X8, SN40L8, match="no machines")


def test_roles_are_an_id_and_a_kind(paired: dict[str, Any]) -> None:
    """#284: a role's name is its id and its kind says what it does; records without kinds
    read them from the names. Links and the prediction refer to roles by id."""
    rec = copy.deepcopy(paired)
    ids = {"prefill": "gpu-prompts", "decode": "rdu-tokens"}
    for r in rec["roles"]:
        r["name"] = ids[r["kind"]]
    for link in rec["links"]:
        link["from"], link["to"] = ids[link["from"]], ids[link["to"]]
    rec["prediction"]["binding_role"] = ids[rec["prediction"]["binding_role"]]
    got = _validate(rec, H100X8, SN40L8)
    assert [(r["name"], r["kind"]) for r in got["roles"]] == [
        ("gpu-prompts", "prefill"), ("rdu-tokens", "decode")]  # fmt: skip
    old = copy.deepcopy(paired)
    for r in old["roles"]:
        del r["kind"]
    assert [r["kind"] for r in _validate(old, H100X8, SN40L8)["roles"]] == ["prefill", "decode"]
    bad = copy.deepcopy(rec)
    del bad["roles"][0]["kind"]
    _bad(bad, H100X8, SN40L8, match="has no kind")
    bad = copy.deepcopy(rec)
    bad["roles"][1]["kind"] = "prefill"
    _bad(bad, H100X8, SN40L8, match="needs roles of kinds")
