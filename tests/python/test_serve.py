"""``lamport serve``: allow-listed flags and environment, value checks, replicas, overrides,
and the plan -> launch file -> engine command round trip (security.md §4, §9)."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import pytest
import yaml
from lamport import planner, serve
from lamport.cli import main

ROOT = Path(__file__).resolve().parents[2]
WORKLOAD = ROOT / "workloads" / "azure-conv-2023.yaml"

VLLM: dict[str, Any] = {
    "schema": "engine-launch-v1",
    "engine": "vllm",
    "verified_against": "vLLM v0.34.0",
    "replicas": 2,
    "devices_per_replica": 4,
    "args": ["--tensor-parallel-size", "2", "--pipeline-parallel-size", "2",
             "--max-num-seqs", "16", "--dtype", "bfloat16", "--kv-cache-dtype", "fp8_e4m3",
             "--cpu-offload-gb", "3.25"],
    "env": {"VLLM_PP_LAYER_PARTITION": "15,17"},
    "realisable": True,
    "approximations": [],
    "unrealised": [],
    "provenance": {},
}  # fmt: skip


def test_commands_per_replica() -> None:
    cmds = serve.commands(VLLM, "meta-llama/Llama-3.1-8B-Instruct", base_env={})
    assert [c.replica for c in cmds] == [0, 1]
    assert cmds[0].argv[:3] == ["vllm", "serve", "meta-llama/Llama-3.1-8B-Instruct"]
    assert cmds[0].env == {"VLLM_PP_LAYER_PARTITION": "15,17", "CUDA_VISIBLE_DEVICES": "0,1,2,3"}
    assert cmds[1].env["CUDA_VISIBLE_DEVICES"] == "4,5,6,7"
    assert cmds[0].argv[-2:] == ["--port", "8000"] and cmds[1].argv[-2:] == ["--port", "8001"]
    one = serve.commands(VLLM, "m", replica=1, port=9000, base_env={})
    assert len(one) == 1 and one[0].argv[-2:] == ["--port", "9001"]


def test_sglang_command_uses_python_module() -> None:
    launch = {**VLLM, "engine": "sglang", "replicas": 1, "devices_per_replica": 8,
              "args": ["--tp-size", "8", "--attn-dp-size", "2", "--ep-size", "8"],
              "env": {}}  # fmt: skip
    (c,) = serve.commands(launch, "Qwen/Qwen3-30B-A3B", base_env={})
    assert c.argv[1:5] == ["-m", "sglang.launch_server", "--model-path", "Qwen/Qwen3-30B-A3B"]
    assert c.argv[-2:] == ["--port", "30000"]


@pytest.mark.parametrize(
    ("path", "value", "match"),
    [
        (("args",), ["--trust-remote-code"], "allow-listed"),
        (("args",), ["--tensor-parallel-size", "0"], "invalid value"),
        (("args",), ["--tensor-parallel-size", "2; rm -rf /"], "invalid value"),
        (("args",), ["--cpu-offload-gb", "inf"], "invalid value"),
        (("args",), ["--dtype", "bfloat16", "--dtype", "float16"], "twice"),
        (("args",), ["--enable-eplb", "--eplb-config", '{"num_redundant_experts": 8, "x": 1}'],
         "invalid value"),
        (("args",), ["--kv-transfer-config",
                     '{"kv_connector": "NixlConnector", "kv_role": "kv_producer", "x": 1}'],
         "invalid value"),
        (("args",), ["--kv-transfer-config",
                     '{"kv_connector": "LMCacheConnectorV1", "kv_role": "kv_producer"}'],
         "invalid value"),
        (("env",), {"VLLM_NIXL_SIDE_CHANNEL_PORT": "56000000"}, "invalid value"),
        (("role",), "both", "role"),
        (("first_device",), -1, "first_device"),
        (("port",), 70000, "port"),
        (("env",), {"LD_PRELOAD": "/tmp/x.so"}, "allow-listed"),
        (("env",), {"VLLM_PP_LAYER_PARTITION": "16,$(id)"}, "invalid value"),
        (("schema",), "engine-launch-v2", "engine-launch-v1"),
        (("replicas",), 0, "replicas"),
    ],
)  # fmt: skip
def test_rejects_tampered_launch_files(path: tuple[str, ...], value: Any, match: str) -> None:
    bad = copy.deepcopy(VLLM)
    bad[path[0]] = value
    with pytest.raises(serve.LaunchError, match=match):
        serve.validate(bad)


def test_extra_args_may_not_silently_override_the_plan() -> None:
    with pytest.raises(serve.LaunchError, match="override"):
        serve.commands(VLLM, "m", ["--max-num-seqs=64"], base_env={})
    (c, _) = serve.commands(VLLM, "m", ["--max-num-seqs", "64"], allow_override=True, base_env={})
    assert c.argv[-2:] == ["--max-num-seqs", "64"]
    # Flags the plan doesn't set pass through.
    (c, _) = serve.commands(VLLM, "m", ["--api-key", "k"], base_env={})
    assert c.argv[-2:] == ["--api-key", "k"]


def test_preset_visible_devices_need_a_replica() -> None:
    env = {"CUDA_VISIBLE_DEVICES": "2,3,4,5"}
    with pytest.raises(serve.LaunchError, match="--replica"):
        serve.commands(VLLM, "m", base_env=env)
    (c,) = serve.commands(VLLM, "m", replica=0, base_env=env)
    assert "CUDA_VISIBLE_DEVICES" not in c.env


def test_plan_to_serve_round_trip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "plan.json"
    code = main([
        "plan", "--model", str(ROOT / "models" / "qwen3-30b-a3b"),
        "--machine", str(ROOT / "machines" / "h100x8-nvlink.yaml"),
        "--concurrency", "32", "--context", "4096", "--engine", "vllm", "--engine", "sglang",
        "-o", str(out),
    ])  # fmt: skip
    assert code == 0
    ran: list[serve.Command] = []

    def fake_run(c: serve.Command) -> int:
        ran.append(c)
        return 0

    monkeypatch.setattr(serve, "run", fake_run)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    for engine in ("vllm", "sglang"):
        launch = tmp_path / f"plan.{engine}.json"
        serve.load(launch)  # what the planner writes passes the allow-list
        code = main(["serve", str(launch), "--model", "Qwen/Qwen3-30B-A3B", "--", "--api-key", "k"])
        assert code == 0
    assert len(ran) == 2
    assert ran[0].argv[:2] == ["vllm", "serve"] and ran[0].argv[-2:] == ["--api-key", "k"]
    capsys.readouterr()
    assert main(["serve", str(tmp_path / "plan.vllm.json"), "--model", "m", "--dry-run"]) == 0
    assert "vllm serve m" in capsys.readouterr().out


def test_unrealisable_plans_are_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    launch = {**VLLM, "replicas": 1, "realisable": False, "unrealised": ["KV in host memory"]}
    p = tmp_path / "l.json"
    p.write_text(json.dumps(launch), encoding="utf-8")
    monkeypatch.setattr(serve, "run", lambda c: 0)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    assert main(["serve", str(p), "--model", "m"]) == 2
    assert main(["serve", str(p), "--model", "m", "--force"]) == 0


@pytest.mark.parametrize(
    ("model", "machine", "kwargs"),
    [
        ("llama-3.1-70b", "h100-host", {"concurrency": 4, "context": 2048}),  # weight offload
        ("llama-3.1-70b", "h100x8-nvlink", {"concurrency": 64, "context": 4096,
                                            "groups": (1, 2, 4)}),  # pipeline, partition
        ("llama-3.1-8b", "h100x8-nvlink", {"concurrency": 256, "context": 2048}),  # replicas
        ("qwen3-30b-a3b", "h100x8-nvlink", {"workload": str(WORKLOAD),
                                            "redundant_per_rank": (0, 1, 2)}),  # EP, EPLB
        ("llama-4-scout", "h100x8-nvlink", {"workload": str(WORKLOAD)}),  # chunked attention
        # Weight offload of a MoE: the whole-layer MILP over identical layers (timed out before
        # symmetry breaking on the tier choice)
        ("llama-4-scout", "h100x8-nvlink", {"concurrency": 8, "context": 4096, "devices": 2}),
        ("qwen3-next-80b-a3b", "h100x8-nvlink", {"workload": str(WORKLOAD)}),  # linear attention
        ("qwen3.5-27b", "h100x8-nvlink", {"workload": str(WORKLOAD)}),  # dense hybrid GDN
        ("qwen3.5-35b-a3b", "h100x8-nvlink", {"workload": str(WORKLOAD)}),  # MoE hybrid GDN
        ("gemma-3-27b", "h100x8-nvlink", {"workload": str(WORKLOAD)}),  # sandwich norms, windows
        ("gemma-2-9b", "h100-host", {"concurrency": 32, "context": 8192}),
        ("glm-4.5-air", "h100x8-nvlink", {"workload": str(WORKLOAD)}),  # glm4_moe
        ("glm-4.7-flash", "h100x8-nvlink", {"workload": str(WORKLOAD)}),  # glm4_moe_lite (MLA)
    ],
)  # fmt: skip
def test_planner_output_passes_the_allow_list(
    model: str, machine: str, kwargs: dict[str, Any]
) -> None:
    r = planner.plan(
        ROOT / "models" / model,
        ROOT / "machines" / f"{machine}.yaml",
        mode="engine",
        engines=["vllm", "sglang"],
        weight_format="fp8" if model == "llama-3.1-70b" and machine == "h100-host" else "bf16",
        **kwargs,
    )
    assert r is not None
    for launch in r["launch"].values():
        serve.validate(launch)
        for c in serve.commands(launch, "m", base_env={}):
            assert len(c.devices) == launch["devices_per_replica"]


def test_expert_format_is_a_note_not_a_flag() -> None:
    r = planner.plan(
        ROOT / "models" / "gpt-oss-20b", ROOT / "machines" / "h100x8-nvlink.yaml",
        concurrency=16, context=4096, mode="engine", engines=["vllm", "sglang"],
        expert_format="mxfp4",
    )  # fmt: skip
    assert r is not None and r["ir"]["formats"]["experts"] == "mxfp4"
    for launch in r["launch"].values():
        serve.validate(launch)
        assert launch["realisable"]
        assert any("routed experts in" in a for a in launch["approximations"])
        assert "--quantization" not in launch["args"]


@pytest.mark.parametrize(("state_format", "value"), [(None, "bfloat16"), ("fp32", "float32")])
def test_linear_attention_state_format_is_set_on_both_engines(
    state_format: str | None, value: str
) -> None:
    """vLLM keeps Gated DeltaNet state in the model dtype and SGLang in FP32 by default: the
    launch states the plan's format explicitly on both, and only for models that have it."""
    flags = {"vllm": "--mamba-ssm-cache-dtype", "sglang": "--mamba-ssm-dtype"}
    r = planner.plan(
        ROOT / "models" / "qwen3-next-80b-a3b", ROOT / "machines" / "h100x8-nvlink.yaml",
        concurrency=64, context=8192, mode="engine", engines=["vllm", "sglang"],
        state_format=state_format,
    )  # fmt: skip
    assert r is not None
    for launch in r["launch"].values():
        serve.validate(launch)
        assert launch["realisable"]
        args = launch["args"]
        assert args[args.index(flags[launch["engine"]]) + 1] == value
    r = planner.plan(
        ROOT / "models" / "llama-3.1-8b", ROOT / "machines" / "h100x8-nvlink.yaml",
        concurrency=8, context=2048, mode="engine", engines=["vllm", "sglang"],
    )  # fmt: skip
    assert r is not None
    for launch in r["launch"].values():
        assert not set(flags.values()) & set(launch["args"])


@pytest.mark.parametrize("profile", sorted((ROOT / "engines").glob("*/*.yaml")), ids=str)
def test_every_profile_flag_is_allow_listed(profile: Path) -> None:
    """Knob and architecture launch flags reach argv, so ``lamport serve`` must accept them."""
    doc = yaml.safe_load(profile.read_text(encoding="utf-8"))
    flags = [k["flag"] for k in doc.get("knobs", {}).values()]
    flags += [
        launch["flag"]
        for arch in doc.get("architectures", {}).values()
        for launch in arch.get("launch", [])
    ]
    assert flags
    for flag in flags:
        serve._validate_args(doc["engine"], flag)


@pytest.mark.parametrize(
    ("model", "flag"),
    [("gemma-3-27b", "--enable-multimodal"), ("llama-4-scout", "--enable-multimodal")],
)
def test_sglang_serves_images_for_gemma3_and_llama4(model: str, flag: str) -> None:
    """SGLang turns multimodal off for these by default; the plan serves images."""
    r = planner.plan(
        ROOT / "models" / model, ROOT / "machines" / "h100x8-nvlink.yaml",
        mode="engine", engines=["vllm", "sglang"], workload=str(WORKLOAD),
    )  # fmt: skip
    assert r is not None
    assert flag in r["launch"]["sglang"]["args"]
    assert flag not in r["launch"]["vllm"]["args"]
    serve.validate(r["launch"]["sglang"])
