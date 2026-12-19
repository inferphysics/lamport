"""``lamport export`` (#235): a prefill/decode deployment record as NVIDIA Dynamo's
``DynamoGraphDeployment`` and llm-d's ``DisaggregatedSet`` plus router values. Each role with a
vLLM launch runs exactly its arguments; a role without one is plan-only."""

from __future__ import annotations

import copy
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import yaml
from lamport import _core, disagg, orchestrators
from lamport.cli import main

ROOT = Path(__file__).resolve().parents[2]
H100X8 = ROOT / "machines" / "h100x8-nvlink.yaml"
A100X8 = ROOT / "machines" / "a100x8-nvlink.yaml"
LLAMA8 = ROOT / "models" / "llama-3.1-8b"
CODE = ROOT / "workloads" / "azure-code-2023.yaml"
FIX = ROOT / "tests" / "fixtures" / "orchestrators"
MODEL = "meta-llama/Llama-3.1-8B-Instruct"


@pytest.fixture(scope="module")
def records() -> dict[str, Any]:
    """A single-machine disaggregated record with vLLM launches, and a paired one whose decode
    role is plan-only."""
    s = disagg.Sizer(LLAMA8, H100X8, CODE, ttft_target_s=0.3, tpot_target_s=0.008,
                     engines=["vllm"])  # fmt: skip
    s.run()
    lay = s.best["disaggregated"]
    assert lay is not None
    hs = disagg.HeteroSizer(LLAMA8, H100X8, A100X8, CODE, link=(10e-6, 50e9),
                            ttft_target_s=0.3, tpot_target_s=0.02)  # fmt: skip
    pl = hs.paired(2, 2)
    assert pl is not None
    return {
        "sizer": s,
        "dis": disagg.deployment(s, lay),
        "paired": disagg.paired_deployment(hs, pl, ["vllm"], ()),
        "both": disagg.paired_deployment(hs, pl, ["vllm"], ["vllm"]),
    }


def _role(rec: dict[str, Any], name: str) -> dict[str, Any]:
    return next(r for r in rec["roles"] if r["name"] == name)


def _validate(rec: dict[str, Any]) -> None:
    counts = {r["plan"]["provenance"]["machine_sha256"]: 64 for r in rec["roles"]}
    _core.validate_deployment(json.dumps(rec), json.dumps(counts))


def test_records_carry_launches(records: dict[str, Any]) -> None:
    s = records["sizer"]
    for name in ("prefill", "decode"):
        r = _role(records["dis"], name)
        lv = r["launch"]["vllm"]
        assert lv["role"] == name and lv.get("first_device", 0) == r["first_device"]
        assert lv["replicas"] * lv["devices_per_replica"] == (
            r["instances"] * r["devices_per_instance"])  # fmt: skip
    pre = _role(records["dis"], "prefill")
    plan = s.prefill_plan(pre["devices_per_instance"])[1]
    t, _ = disagg.prefill_time(s.cm, plan, s.chunk, s.chunk)
    assert pre["prefill_tokens_per_s"] == pytest.approx(s.chunk / t)
    assert "prefill_tokens_per_s" not in _role(records["dis"], "decode")
    paired = records["paired"]
    assert "vllm" in _role(paired, "prefill")["launch"]
    assert "launch" not in _role(paired, "decode")  # plan-only: no engine for its machine
    assert "vllm" in _role(records["both"], "decode")["launch"]


def test_inconsistent_launches_are_refused(records: dict[str, Any]) -> None:
    cases: dict[str, Callable[[dict[str, Any]], None]] = {
        "replicas": lambda lv: lv.update(replicas=lv["replicas"] + 1),
        "is for role": lambda lv: lv.update(role="decode"),
        "starts at device": lambda lv: lv.update(first_device=lv.get("first_device", 0) + 1),
    }
    for msg, edit in cases.items():
        rec = copy.deepcopy(records["dis"])
        edit(_role(rec, "prefill")["launch"]["vllm"])
        with pytest.raises(ValueError, match=msg):
            _validate(rec)
    rec = copy.deepcopy(records["dis"])
    _role(rec, "prefill")["launch"]["sglang"] = _role(rec, "prefill")["launch"].pop("vllm")
    with pytest.raises(ValueError, match="launches engine"):
        _validate(rec)
    rec = copy.deepcopy(records["dis"])
    _role(rec, "prefill")["prefill_tokens_per_s"] = 0.0
    with pytest.raises(ValueError, match="prefill_tokens_per_s"):
        _validate(rec)


def _paths(doc: Any, at: str = "") -> set[str]:
    """Key paths of a YAML document, list indices dropped."""
    out = set()
    if isinstance(doc, dict):
        for k, v in doc.items():
            p = f"{at}.{k}"
            out.add(p)
            out |= _paths(v, p)
    elif isinstance(doc, list):
        for v in doc:
            out |= _paths(v, f"{at}[]")
    return out


def _free(path: str) -> bool:
    """Leaves whose names are values: labels, annotations, selectors, resource names."""
    leaf_parents = (".labels.", ".annotations.", ".nodeSelector.", ".limits.", ".requests.")
    return any(x in path for x in leaf_parents)


def _upstream(name: str) -> Any:
    return yaml.safe_load((FIX / name).read_text(encoding="utf-8"))


def test_dynamo_follows_upstream(records: dict[str, Any]) -> None:
    rec = records["paired"]
    opts = orchestrators.Options(
        MODEL, images={"prefill": "img:p"},
        node_selectors={"prefill": {"nvidia.com/gpu.product": "NVIDIA-H100-80GB-HBM3"}},
    )  # fmt: skip
    doc, notes = orchestrators.dynamo(rec, opts)
    up = _upstream("dynamo-v1.8.0-vllm-disagg.yaml")
    assert (doc["apiVersion"], doc["kind"]) == (up["apiVersion"], up["kind"])
    # Ours adds labels, node selectors, a plan-only annotation and resource requests; every
    # other field is one upstream's example uses.
    added = {".metadata.labels", ".spec.components[].podTemplate.spec.nodeSelector",
             ".spec.components[].podTemplate.metadata",
             ".spec.components[].podTemplate.metadata.annotations"}  # fmt: skip
    ours = {p for p in _paths(doc) if not _free(p)}
    assert ours <= _paths(up) | added, ours - _paths(up)
    comp = {c["name"]: c for c in doc["spec"]["components"]}
    assert comp["Frontend"]["type"] == "frontend"
    pre, lv = comp["prefill"], _role(rec, "prefill")["launch"]["vllm"]
    c = pre["podTemplate"]["spec"]["containers"][0]
    assert pre["replicas"] == lv["replicas"] and c["image"] == "img:p"
    assert c["args"] == ["--model", MODEL, "--disaggregation-mode", "prefill", *lv["args"]]
    assert c["resources"]["limits"]["nvidia.com/gpu"] == str(lv["devices_per_replica"])
    assert pre["podTemplate"]["spec"]["nodeSelector"] == opts.node_selectors["prefill"]
    dec = comp["decode"]
    d = dec["podTemplate"]["spec"]["containers"][0]
    assert "command" not in d and orchestrators.PLAN_ONLY in dec["podTemplate"]["metadata"][
        "annotations"]  # fmt: skip
    assert d["resources"]["limits"] == {"REPLACE_ACCELERATOR_RESOURCE": "2"}
    assert any("plan-only" in n for n in notes)
    assert not any("proxy" in n for n in notes)  # the orchestrator is the router


def test_llm_d_follows_upstream(records: dict[str, Any]) -> None:
    rec = records["both"]
    files, notes = orchestrators.llm_d(rec, orchestrators.Options(MODEL, name="pd-test"))
    ds, values = files["disaggregatedset.yaml"], files["router-values.yaml"]
    up = _upstream("llm-d-v1.1.0-disaggregatedset.yaml")
    assert (ds["apiVersion"], ds["kind"]) == (up["apiVersion"], up["kind"])
    up_paths = _paths(up)
    ours = {p for p in _paths(ds) if not _free(p)}
    assert ours <= up_paths, ours - up_paths
    roles = {r["name"]: r["spec"] for r in ds["spec"]["roles"]}
    for name in ("prefill", "decode"):
        lv = _role(rec, name)["launch"]["vllm"]
        tpl = roles[name]["leaderWorkerTemplate"]["workerTemplate"]
        assert roles[name]["replicas"] == lv["replicas"]
        assert tpl["metadata"]["labels"]["llm-d.ai/role"] == name
        args = tpl["spec"]["containers"][0]["args"]
        assert args[0] == MODEL and "--tensor-parallel-size" in args
        kv = json.loads(args[args.index("--kv-transfer-config") + 1])
        assert kv["kv_role"] == {"prefill": "kv_producer", "decode": "kv_consumer"}[name]
    dec = roles["decode"]["leaderWorkerTemplate"]["workerTemplate"]["spec"]
    assert dec["initContainers"][0]["name"] == "routing-proxy"
    assert "--port=8200" in dec["containers"][0]["args"]
    up_values = _upstream("llm-d-v1.1.0-router-values.yaml")
    assert set(_paths(values)) <= _paths(up_values)
    cfg = yaml.safe_load(values["router"]["epp"]["pluginsCustomConfig"]["pd-config.yaml"])
    up_cfg = yaml.safe_load(up_values["router"]["epp"]["pluginsCustomConfig"]["pd-config.yaml"])
    assert [p["type"] for p in cfg["plugins"]] == [p["type"] for p in up_cfg["plugins"]]
    assert cfg["schedulingProfiles"] == up_cfg["schedulingProfiles"]
    peak = next(p for p in cfg["plugins"] if p["type"] == "prefix-cache-affinity-filter")
    assert peak["parameters"]["peakPrefillThroughput"] == round(
        _role(rec, "prefill")["prefill_tokens_per_s"])  # fmt: skip
    assert values["router"]["modelServers"]["matchLabels"]["llm-d.ai/guide"] == "pd-test"
    assert any("re-measure" in n for n in notes)


def test_refusals(records: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:
    opts = orchestrators.Options(MODEL)
    colo = {**records["dis"], "kind": "colocated"}
    with pytest.raises(orchestrators.ExportError, match="lamport serve"):
        orchestrators.dynamo(colo, opts)
    rec = copy.deepcopy(records["both"])
    rec["links"][0]["kv_conversion"] = {"from": "bf16", "to": "fp8"}
    with pytest.raises(orchestrators.ExportError, match="one KV format"):
        orchestrators.llm_d(rec, opts)
    rec = copy.deepcopy(records["both"])
    lv = _role(rec, "decode")["launch"]["vllm"]
    lv.update(realisable=False, unrealised=["no such kernel"])
    with pytest.raises(orchestrators.ExportError, match="no such kernel"):
        orchestrators.dynamo(rec, opts)
    # An instance wider than one node of its machine (here: a pretend 0-device node).
    monkeypatch.setattr(orchestrators, "_devices_per_node", lambda _: 0)
    with pytest.raises(orchestrators.ExportError, match="multi-node"):
        orchestrators.dynamo(records["dis"], opts)


def test_cli(records: dict[str, Any], tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    rec = tmp_path / "rec.json"
    rec.write_text(json.dumps(records["paired"]), encoding="utf-8")
    out = tmp_path / "dgd.yaml"
    assert (
        main(
            [
                "export",
                str(rec),
                "--to",
                "dynamo",
                "--model",
                MODEL,
                "-o",
                str(out),
                "--node-selector",
                "prefill=nvidia.com/gpu.product=NVIDIA-H100-80GB-HBM3",
                "--gpu-resource",
                "decode=example.com/accel",
                "--image",
                "prefill=img:p",
            ]
        )
        == 0
    )
    text = out.read_text(encoding="utf-8")
    assert text.startswith("# Generated by lamport export")
    doc = yaml.safe_load(text)
    dec = next(c for c in doc["spec"]["components"] if c["name"] == "decode")
    assert dec["podTemplate"]["spec"]["containers"][0]["resources"]["limits"] == {
        "example.com/accel": "2"}  # fmt: skip
    assert "plan-only" in capsys.readouterr().out
    assert main(["export", str(rec), "--to", "llm-d", "--model", MODEL,
                 "-o", str(tmp_path / "llmd")]) == 0  # fmt: skip
    assert {p.name for p in (tmp_path / "llmd").iterdir()} == {
        "disaggregatedset.yaml",
        "router-values.yaml",
    }
    capsys.readouterr()
    assert (
        main(
            [
                "export",
                str(rec),
                "--to",
                "dynamo",
                "--model",
                MODEL,
                "-o",
                str(out),
                "--node-selector",
                "prefill=nolabel",
            ]
        )
        == 2
    )
    assert "KEY=VALUE" in capsys.readouterr().err
    assert (
        main(
            [
                "export",
                str(rec),
                "--to",
                "dynamo",
                "--model",
                MODEL,
                "-o",
                str(out),
                "--image",
                "router=x",
            ]
        )
        == 2
    )
    assert "ROLE=VALUE" in capsys.readouterr().err
    # pd: engines for a paired layout go into the record.
    base = ["pd", "--model", str(LLAMA8), "--machine", str(H100X8), "--workload", str(CODE),
            "--ttft-target-ms", "300", "--tpot-target-ms", "20"]  # fmt: skip
    assert main([*base, "--decode-machine", str(A100X8), "--link-bytes-per-s", "50GB/s",
                 "--engine", "vllm"]) == 2  # fmt: skip
    assert "--deployment" in capsys.readouterr().err
    assert main([*base, "--decode-engine", "vllm"]) == 2
    assert "needs --decode-machine" in capsys.readouterr().err
