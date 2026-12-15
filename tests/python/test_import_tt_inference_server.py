"""``lamport calibrate import --from tt-inference-server`` (issue #125): the measured entries in
tt-inference-server's model_performance_reference.json become a public-calibration corpus."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from lamport import importers, public
from lamport.cli import main

ROOT = Path(__file__).resolve().parents[2]


def _entry(isl: int, osl: int, conc: int, prompts: int, **targets: Any) -> dict[str, Any]:
    return {"isl": isl, "osl": osl, "max_concurrency": conc, "num_prompts": prompts,
            "task_type": "text", "targets": targets}  # fmt: skip


def _reference(tmp_path: Path) -> Path:
    measured = {"ttft_ms": 30.0, "tput_user": 125.0, "tput": 120.0, "tolerance": 0.05}
    ref = {
        "meta-llama/Llama-3.1-8B-Instruct": {
            "p300x2": [
                {**_entry(128, 128, 1, 8, measured=measured), "impl": "llama31_8b_qb2"},
                {**_entry(2048, 128, 32, 32, measured={**measured, "tput_user": 80.0}),
                 "impl": "llama31_8b_qb2"},
                _entry(128, 128, 8, 256, theoretical={"ttft_ms": 20, "tput_user": 200}),
                {**_entry(128, 128, 1, 8, measured=measured), "task_type": "image"},
            ],
            "p150x4": [_entry(128, 128, 1, 8, measured=measured)],
        },
        "Qwen/Qwen3-32B": {"p300x2": [_entry(128, 128, 32, 64, measured=measured)]},
        "acme/Unknown-7B": {"p300x2": [_entry(128, 128, 1, 8, measured=measured)]},
    }  # fmt: skip
    path = tmp_path / "model_performance_reference.json"
    path.write_text(json.dumps(ref), encoding="utf-8")
    return path


def _spec(tmp_path: Path) -> Path:
    spec = {"model_specs": {"Qwen/Qwen3-32B": {"P300X2": {"vLLM": {"qwen_impl": {
        "device_model_spec": {"default_impl": True, "vllm_args": {"data_parallel_size": 2},
                              "perf_reference": [{"max_concurrency": 32, "data_parallel": 4}]},
    }}}}}}  # fmt: skip
    path = tmp_path / "release_model_spec.json"
    path.write_text(json.dumps(spec), encoding="utf-8")
    return path


def _import(tmp_path: Path, **kw: Any) -> tuple[list[dict[str, Any]], list[str]]:
    return importers.tt_inference_server(
        _reference(tmp_path), machine="tenstorrent-p300x2", device="p300x2", devices=4,
        models=ROOT / "models", **kw,
    )  # fmt: skip


def test_reads_measured_text_entries_only(tmp_path: Path) -> None:
    rows, skipped = _import(tmp_path)
    tpot = [r for r in rows if r["metric"] == "tpot"]
    assert {(r["model"], r["isl"], r["concurrency"]) for r in tpot} == {
        ("llama-3.1-8b", 128, 1),
        ("llama-3.1-8b", 2048, 32),
        ("qwen3-32b", 128, 32),
    }  # the theoretical entry is not a measurement, and is dropped without a skip line
    assert any("image task" in s for s in skipped)
    assert any("acme/Unknown-7B" in s and "--model-map" in s for s in skipped)
    assert all(r["machine"] == "tenstorrent-p300x2" and r["engine"] == "vllm" for r in rows)


def test_tpot_is_1000_over_tput_user_and_rows_load(tmp_path: Path) -> None:
    rows, _ = _import(tmp_path, source_url="https://example.org/ref.json")
    by_id = {r["id"]: r for r in rows}
    base = "tt-llama-3.1-8b-p300x2-llama31_8b_qb2-i2048-o128-c32"
    assert by_id[base]["value"] == pytest.approx(1000.0 / 80.0)
    assert by_id[f"{base}-ttft"]["value"] == 30.0 and by_id[f"{base}-ttft"]["unit"] == "ms"
    assert by_id[f"{base}-tput"]["unit"] == "tok/s"
    corpus = tmp_path / "c.yaml"
    corpus.write_text(json.dumps({"points": rows}), encoding="utf-8")
    pts = {p.id: p for p in public.load_corpus(corpus)}
    assert pts[base].value == pytest.approx(1.0 / 80.0)
    assert pts[base].source.url == "https://example.org/ref.json"


def test_single_batch_when_every_prompt_starts_together(tmp_path: Path) -> None:
    rows, _ = _import(tmp_path)
    tpot = {(r["model"], r["concurrency"]): r for r in rows if r["metric"] == "tpot"}
    assert tpot[("llama-3.1-8b", 1)]["single_batch"]  # one request at a time
    assert tpot[("llama-3.1-8b", 32)]["single_batch"]  # 32 prompts at concurrency 32
    assert not tpot[("qwen3-32b", 32)]["single_batch"]  # 64 prompts: arrivals during decode


def test_layout_from_the_model_spec(tmp_path: Path) -> None:
    rows, _ = _import(tmp_path)
    qwen = next(r for r in rows if r["model"] == "qwen3-32b" and r["metric"] == "tpot")
    assert (qwen["tp"], qwen.get("dp", 1)) == (4, 1)  # no spec: the whole device, one replica
    rows, _ = _import(tmp_path, spec=_spec(tmp_path))
    qwen = next(r for r in rows if r["model"] == "qwen3-32b" and r["metric"] == "tpot")
    assert (qwen["tp"], qwen["dp"]) == (1, 4)  # perf_reference's data_parallel wins
    llama = next(r for r in rows if r["model"] == "llama-3.1-8b" and r["metric"] == "tpot")
    assert (llama["tp"], llama.get("dp", 1)) == (4, 1)  # not in the spec


def test_layout_must_divide_the_device(tmp_path: Path) -> None:
    rows, skipped = importers.tt_inference_server(
        _reference(tmp_path), machine="tenstorrent-p300x2", device="p300x2", devices=6,
        models=ROOT / "models", spec=_spec(tmp_path),
    )  # fmt: skip
    assert any("doesn't divide 6 devices" in s for s in skipped)
    assert not any(r["model"] == "qwen3-32b" for r in rows)


def test_weight_format_assumed_unless_given(tmp_path: Path) -> None:
    rows, _ = _import(tmp_path)
    assert {r["weight_format"] for r in rows} == {"bf16"}
    assert all("weight format assumed" in r["notes"] for r in rows)
    rows, _ = _import(tmp_path, weight_format="mxint8")
    assert {r["weight_format"] for r in rows} == {"mxint8"}
    assert all("weight format given" in r["notes"] for r in rows)


def test_cli(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out = tmp_path / "tt.yaml"
    assert main(["calibrate", "import", "--from", "tt-inference-server", str(_reference(tmp_path)),
                 "--machine", "tenstorrent-p300x2", "--spec", str(_spec(tmp_path)),
                 "-o", str(out)]) == 0  # fmt: skip
    assert "3 points (9 rows)" in capsys.readouterr().out
    pts = public.load_corpus(out)
    assert {p.machine for p in pts} == {"tenstorrent-p300x2"}
    with pytest.raises(SystemExit, match="--device"):
        main(["calibrate", "import", "--from", "tt-inference-server", str(_reference(tmp_path)),
              "--machine", "h100x8-nvlink"])  # fmt: skip
    with pytest.raises(SystemExit, match=r"one model_performance_reference\.json"):
        main(["calibrate", "import", "--from", "tt-inference-server", "a.json", "b.json",
              "--machine", "tenstorrent-p300x2"])  # fmt: skip
