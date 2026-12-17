"""``lamport calibrate import --from furiosa-perf`` (issue #107): furiosa-perf's record.json files
become a public-calibration corpus that ``calibrate public`` fits."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from lamport import importers, machine, public
from lamport.cli import main

ROOT = Path(__file__).resolve().parents[2]


def _record(
    run: Path,
    name: str,
    *,
    conc: int,
    tpot_ms: float,
    ok: bool = True,
    client: str = "vllm-bench",
    kind: str = "baseline",
    parallel: dict[str, int] | None = None,
) -> None:
    """A record.json as furiosa-perf writes it (furiosa_perf/clients/base.py, vllm_bench.py)."""
    d = run / name
    d.mkdir(parents=True)
    rec = {
        "kind": kind, "task": "text", "model": "furiosa-ai/Qwen3-32B-FP8",
        "hardware": "RNGD", "hardware_product": "RNGD", "num_devices": 4,
        "devices": "0,1,2,3", "layout": "", "parallel": parallel or {"tp": 4, "pp": 1, "dp": 1},
        "backend": "furiosa-llm", "backend_version": "2026.4.0", "variant": {},
        "client": client, "client_version": "0.30.0", "name": name,
        "point": {"random-input-len": 1024, "random-output-len": 1024, "max-concurrency": conc},
        "finished": "2026-12-01T00:00:00+00:00",
        "summary": {
            "ok": ok, "fail_reason": "" if ok else "3 of 96 requests failed",
            "Mean TPOT(ms)": tpot_ms, "Median TPOT(ms)": tpot_ms,
            "Median TTFT(s)": 0.4, "Output Throughput(tok/s)": conc * 1000 / tpot_ms,
        },
    }  # fmt: skip
    (d / "record.json").write_text(json.dumps(rec), encoding="utf-8")


def test_import_maps_records_to_corpus_rows(tmp_path: Path) -> None:
    run = tmp_path / "results"
    _record(run, "i1024-o1024-c8", conc=8, tpot_ms=20.0)
    _record(run, "i1024-o1024-c32", conc=32, tpot_ms=29.0)
    _record(run, "i1024-o1024-c64", conc=64, tpot_ms=43.0, ok=False)
    _record(run, "u32", conc=32, tpot_ms=30.0, client="aiperf", kind="scenario")
    rows, skipped = importers.furiosa_perf([run], machine="furiosa-rngd8", models=ROOT / "models")
    assert len(skipped) == 2  # the invalid point and the scenario point
    tpot = [r for r in rows if r["metric"] == "tpot"]
    assert len(tpot) == 2 and len(rows) == 6
    r = tpot[0]
    assert r["model"] == "qwen3-32b" and r["engine"] == "furiosa-llm"
    assert (r["tp"], r["weight_format"], r["kv_format"]) == (4, "fp8", "bf16")
    assert r["source"]["evidence"] == "raw-file"
    # The strict corpus loader accepts what the importer writes.
    out = tmp_path / "corpus.yaml"
    out.write_text(json.dumps({"points": rows}), encoding="utf-8")
    pts = public.load_corpus(out)
    assert {p.metric for p in pts} == {"tpot", "ttft", "throughput"}


def test_pipeline_layout_is_kept(tmp_path: Path) -> None:
    run = tmp_path / "results"
    _record(run, "i1024-o1024-c16", conc=16, tpot_ms=30.0, parallel={"tp": 2, "pp": 2, "dp": 1})
    rows, _ = importers.furiosa_perf([run], machine="furiosa-rngd8", models=ROOT / "models")
    out = tmp_path / "corpus.yaml"
    out.write_text(json.dumps({"points": rows}), encoding="utf-8")
    p = public.load_corpus(out)[0]
    assert (p.tp, p.pp, p.dp) == (2, 2, 1)


def test_unknown_model_needs_a_map(tmp_path: Path) -> None:
    run = tmp_path / "results"
    _record(run, "i1024-o1024-c8", conc=8, tpot_ms=20.0)
    rec = run / "i1024-o1024-c8" / "record.json"
    rec.write_text(rec.read_text().replace("Qwen3-32B-FP8", "EXAONE-4.0-32B-FP8"))
    with pytest.raises(ValueError, match="--model-map"):
        importers.furiosa_perf([run], machine="furiosa-rngd8", models=ROOT / "models")
    rows, _ = importers.furiosa_perf(
        [run], machine="furiosa-rngd8", models=ROOT / "models",
        model_map={"furiosa-ai/EXAONE-4.0-32B-FP8": "qwen3-32b"},
    )  # fmt: skip
    assert rows[0]["model"] == "qwen3-32b"


def test_card_tp_becomes_pe_tp(tmp_path: Path) -> None:
    """On furiosa-rngd8 the device is a PE (8 per card, issue #109): a 4-card TP record is TP 32,
    and the CLI takes the factor from the machine file."""
    m = machine.load(ROOT / "machines" / "furiosa-rngd8.yaml").data
    assert importers.devices_per_card(m) == 8
    assert importers.devices_per_card({"topology": [{"level": "nvlink", "devices": 8}]}) == 1
    run = tmp_path / "results"
    _record(run, "i1024-o1024-c16", conc=16, tpot_ms=30.0, parallel={"tp": 2, "pp": 2, "dp": 1})
    rows, _ = importers.furiosa_perf(
        [run], machine="furiosa-rngd8", models=ROOT / "models", per_card=8
    )
    assert {(r["tp"], r.get("pp", 1), r.get("dp", 1)) for r in rows} == {(16, 2, 1)}
    assert "TP 2 cards = 16 devices" in rows[0]["notes"]
    with pytest.raises(ValueError, match="per_card"):
        importers.furiosa_perf([run], machine="furiosa-rngd8", models=ROOT / "models", per_card=0)


def test_rngd_weights_are_read_from_hbm_not_sram() -> None:
    m = machine.load(ROOT / "machines" / "furiosa-rngd8.yaml").data
    assert public._fast_tier(m)["name"] == "hbm"


def test_import_then_fit_recovers_a_slower_machine(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Records twice as slow as the uncalibrated model: the CLI imports them, and the fit
    brings the error well below the uncalibrated 50%."""
    base = machine.load(ROOT / "machines" / "furiosa-rngd8.yaml").data
    sp = public.space(base, ("bw", "hop", "c0"))
    pr = public.Predictor(ROOT, base, sp)
    run = tmp_path / "results"
    # The records are 4 cards; the CLI imports them as TP 32 in PEs, so predict at that.
    for conc in (1, 4, 16, 32, 64):
        probe = public.Point(
            id="probe", source=public.Source("x", "primary-vendor", "", "raw-file"),
            engine="furiosa-llm", model="qwen3-32b", machine="furiosa-rngd8", tp=32,
            metric="tpot", statistic="mean", value=1.0, concurrency=conc, isl=1024, osl=1024,
            weight_format="fp8",
        )  # fmt: skip
        tpot = 2.0 * pr.predict(probe, np.asarray(sp.start)) * 1e3
        _record(run, f"i1024-o1024-c{conc}", conc=conc, tpot_ms=tpot)
    corpus = tmp_path / "rngd.yaml"
    assert main(["calibrate", "import", str(run), "--machine", "furiosa-rngd8",
                 "-o", str(corpus)]) == 0  # fmt: skip
    assert "5 points" in capsys.readouterr().out
    calib = tmp_path / "rngd.calib.yaml"
    assert main(["calibrate", "public", str(corpus), "--machine", "furiosa-rngd8",
                 "--engine", "furiosa-llm", "-o", str(calib)]) == 0  # fmt: skip
    out = capsys.readouterr().out
    line = next(x for x in out.splitlines() if "median |error|" in x)
    fitted = float(line.split(":")[1].split("%")[0])
    assert fitted < 10.0, out
    assert "50.0% uncalibrated" in line
