"""Offline checks for the external ServeRoofline-Bench H100 TP2/TP4 comparison."""

import importlib
import runpy
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml
from lamport import machine, public

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = runpy.run_path(str(ROOT / "experiments/public_calibration/h100_tp.py"))
CORPUS = ROOT / "calibrations/public/corpus/serveroofline-h100-tp-test.yaml"


def test_overlap_counts_decode_union_and_tied_endpoints() -> None:
    overlap = SCRIPT["overlap"]
    assert overlap([(0, 1), (1, 2)], 2) == (1, 0)
    assert overlap([(0, 1), (10, 12), (10, 12)], 2) == (2, 2 / 3)
    with pytest.raises(ValueError, match="stream count"):
        overlap([(0, 2), (1, 3)], 1)


def test_audit_uses_all_requests_and_excludes_client_wait() -> None:
    run = {
        "requests": 2,
        "failed": 0,
        "concurrency": 2,
        "kv_cache_tokens": 38,
        "median_tpot_ms": 1250,
    }
    first = {
        "request": 0,
        "start_time_s": 0,
        "ttft_s": 1,
        "e2el_s": 4,
        "input_tokens": 16,
        "output_tokens": 3,
        "tpot_ms": 1500,
        "itl_s": [3.0],  # two token gaps covered by a single event
    }
    second = dict(
        first,
        request=1,
        start_time_s=1,
        e2el_s=3,
        tpot_ms=1000,
        itl_s=[1.0, 1.0],
        input_tokens=8,
        queue_time_s=99,
        stall=True,
    )
    audit = SCRIPT["audit"]
    lengths, result = audit(run, [second, first])
    assert lengths == [(16, 3), (8, 3)]
    # The actual decode intervals are [1, 4) and [2, 4).
    assert result["full_pct"] == 66.667
    assert result["reasons"] == []
    assert result["kv_screen"] == 38
    assert audit(dict(run, kv_cache_tokens=37), [first, second])[1]["reasons"] == ["KV screen"]
    # [1, 4) and [2, 5) just touch the 50% cutoff, despite two requests in flight.
    _, half = audit(dict(run, median_tpot_ms=1500), [first, dict(first, request=1, start_time_s=1)])
    assert half["full_pct"] == 50 and half["reasons"]
    with pytest.raises(ValueError, match="duplicate"):
        audit(run, [first, first])
    with pytest.raises(ValueError, match="inter-token"):
        audit(run, [first, dict(second, itl_s=[1.0])])
    with pytest.raises(ValueError, match="request TPOT"):
        audit(run, [first, dict(second, tpot_ms=900)])
    with pytest.raises(ValueError, match="run TPOT"):
        audit(dict(run, median_tpot_ms=1000), [first, second])


def test_external_pairs_and_rejected_runs() -> None:
    points = public.load_corpus(CORPUS)
    assert len(points) == 24
    assert {p.model for p in points} == {"gemma-4-26b-a4b", "qwen3-32b"}
    for p in points:
        assert (p.machine, p.engine, p.engine_version) == ("h100x8-nvlink", "vllm", "0.32.0+cu129")
        assert (p.weight_format, p.kv_format, p.dp, p.pp) == ("bf16", "bf16", 1, 1)
        assert (p.metric, p.statistic) == ("tpot", "median")
        assert p.source.url.endswith(f"/{SCRIPT['REV']}/requests/test.parquet")
        assert p.source.evidence == "raw-file"
        assert "requests 0.." in p.notes and "scheduler batch unknown" in p.notes
    keys = {(p.model, p.isl, p.osl, p.concurrency, p.tp) for p in points}
    assert len(keys) == 24
    tp2 = {(m, i, o, c) for m, i, o, c, t in keys if t == 2}
    tp4 = {(m, i, o, c) for m, i, o, c, t in keys if t == 4}
    assert len(tp2) == 12 and tp2 == tp4
    controls = {(p.model, p.tp): p.value for p in points if p.concurrency == 1}
    assert len(controls) == 4
    assert controls["qwen3-32b", 2] == pytest.approx(0.013727070, abs=1e-9)
    assert all(p.isl < 7000 or p.concurrency < 64 for p in points)
    data = yaml.safe_load(CORPUS.read_text(encoding="utf-8"))
    assert data["request_audit"]["measured_requests"] == 5440
    assert data["request_audit"]["requests_with_count_mismatch"] == 897
    excluded = data["excluded"]
    assert [r["server_id"] for r in excluded] == [85, 86, 95, 96]
    assert all(r["run"] == "8k1k_conc64" and r["full_pct"] <= 50 for r in excluded)
    assert excluded[2]["in_flight_peak"] == 64 and excluded[2]["decode_peak"] == 41


def test_replay_without_raw_data() -> None:
    report = subprocess.check_output(
        [sys.executable, "experiments/public_calibration/h100_tp.py"], cwd=ROOT, text=True
    )
    rows = [line.split("\t") for line in report.splitlines() if "\t" in line]
    assert len(rows) == 12
    for row in rows:
        two, four, speedup = [list(map(float, cell.split(" / "))) for cell in row[-3:]]
        for a, b, ratio in zip(two, four, speedup, strict=True):
            assert ratio == pytest.approx(a / b, abs=0.0002)


def test_only_allocated_cards_affect_predictions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The machine file has eight SXMs. Remove the idle ones and compare both predictors."""
    monkeypatch.syspath_prepend(str(ROOT))
    score = importlib.import_module("experiments.hackathon.score")
    name = SCRIPT["MACHINE"]
    profile = ROOT / "machines" / f"{name}.yaml"
    reduced = tmp_path / "machines" / profile.name
    reduced.parent.mkdir()
    spec = yaml.safe_load(profile.read_text(encoding="utf-8"))
    points = public.load_corpus(CORPUS)
    for model in {p.model for p in points}:
        dest = tmp_path / "models" / model / "config.json"
        dest.parent.mkdir(parents=True)
        shutil.copyfile(ROOT / "models" / model / "config.json", dest)

    def predictions(path: Path, calib: Path | None, tp: int) -> list[float]:
        monkeypatch.setattr(score, "ROOT", path.parents[1])
        predictor = score._FilePredictor(machine.load(path).data, calib, name)
        return [predictor.predict(p, np.zeros(0)) for p in points if p.tp == tp]

    for tp in (2, 4):
        spec["device_count"] = spec["topology"][0]["devices"] = tp
        reduced.write_text(yaml.safe_dump(spec), encoding="utf-8")
        for calib in (None, SCRIPT["CALIB"]):
            assert predictions(profile, calib, tp) == predictions(reduced, calib, tp)
