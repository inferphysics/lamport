"""Serving profiles (#565): the shipped ones load, exporters read them, and NVIDIA output is
what it was before profiles existed."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from lamport import _core, orchestrators, serving

ROOT = Path(__file__).resolve().parents[2]


def test_shipped_profiles_load_and_name_real_machines() -> None:
    profiles = serving.shipped(ROOT / "serving")
    assert profiles, "no shipped serving profiles"
    machines = {p.stem for p in (ROOT / "machines").glob("*.yaml")}
    for p in profiles:
        assert p.path.stem == p.name
        assert set(p.machines) <= machines, set(p.machines) - machines
    nv = serving.for_machine("h100x8-nvlink", "vllm", ROOT / "serving")
    assert nv is not None and nv.family == "upstream" and nv.device_resource == "nvidia.com/gpu"
    assert nv.kv_connector == serving.KvConnector("NixlConnector", "cuda", ("UCX",))
    assert serving.for_machine("sn40l-16", "vllm", ROOT / "serving") is None


def test_the_schema_is_checked_in_rust(tmp_path: Path) -> None:
    p = tmp_path / "bad.yaml"
    text = (
        "schema: serving-v1\nname: bad\nmachines: [h100x8-nvlink]\nfamily: vllm-plugin\n"
        "engine: vllm\nsource: {ref: x, confidence: assumed}\n"
    )
    p.write_text(text, encoding="utf-8")
    with pytest.raises(ValueError, match="names its plugin"):
        serving.load(p)
    q = tmp_path / "other.yaml"
    q.write_text(p.read_text(encoding="utf-8").replace("family: vllm-plugin", "family: upstream")
                 .replace("name: bad", "name: wrong"), encoding="utf-8")  # fmt: skip
    with pytest.raises(ValueError, match="file name"):
        _core.load_serving(str(q))


def _profile(tmp_path: Path, **kw: str) -> Path:
    d = tmp_path / "serving"
    d.mkdir(exist_ok=True)
    body = {"schema": "serving-v1", "name": "acme", "machines": ["h100x8-nvlink"],
            "family": "vllm-plugin", "engine": "vllm", "plugin": "vllm-acme",
            "device_resource": "acme.com/npu",
            "kv_connector": {"name": "AcmeConnector", "buffer_device": "npu"},
            "source": {"ref": "test", "confidence": "assumed"}} | kw  # fmt: skip
    (d / "acme.yaml").write_text(json.dumps(body), encoding="utf-8")
    return d


def test_two_profiles_for_one_machine_and_engine_are_refused(tmp_path: Path) -> None:
    d = _profile(tmp_path)
    (d / "nvidia-vllm.yaml").write_bytes((ROOT / "serving" / "nvidia-vllm.yaml").read_bytes())
    with pytest.raises(ValueError, match="several vllm serving profiles"):
        serving.for_machine("h100x8-nvlink", "vllm", d)


def test_exporters_read_the_profile(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    d = _profile(tmp_path)
    monkeypatch.setattr(serving, "serving_dir", lambda: d)
    prof = serving.for_machine("h100x8-nvlink")
    assert prof is not None
    opts = orchestrators.Options("m")
    assert opts.gpu("prefill", False, prof) == "acme.com/npu"
    assert opts.gpu("prefill", True, prof) == "REPLACE_ACCELERATOR_RESOURCE"
    assert orchestrators.Options("m", gpu_resources={"prefill": "x.io/y"}).gpu(
        "prefill", False, prof) == "x.io/y"  # fmt: skip
    role = orchestrators._Role("prefill", 1, 1, ["--tensor-parallel-size", "1"], {},
                               "h100x8-nvlink", profile=prof)  # fmt: skip
    args = orchestrators._llmd_args(role, "m")
    kv = json.loads(args[args.index("--kv-transfer-config") + 1])
    assert kv == {"kv_connector": "AcmeConnector", "kv_role": "kv_producer",
                  "kv_buffer_device": "npu"}  # fmt: skip


def test_nvidia_kv_config_is_unchanged() -> None:
    prof = serving.for_machine("h100x8-nvlink", "vllm", ROOT / "serving")
    for p in (prof, None):
        role = orchestrators._Role("decode", 1, 1, [], {}, "h100x8-nvlink", profile=p)
        args = orchestrators._llmd_args(role, "m")
        kv = json.loads(args[args.index("--kv-transfer-config") + 1])
        assert kv == {"kv_connector": "NixlConnector", "kv_role": "kv_consumer",
                      "kv_buffer_device": "cuda",
                      "kv_connector_extra_config": {"backends": ["UCX"]}}  # fmt: skip
