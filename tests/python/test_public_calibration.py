"""Public calibration (``lamport calibrate public``): corpus, fit, file round trip."""

from __future__ import annotations

import itertools
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import yaml
from lamport import _core, bench, machine, public, serve
from lamport.cli import main

ROOT = Path(__file__).resolve().parents[2]
H100 = "h100x8-nvlink"
SRC = public.Source("https://example.org/run", "open-benchmark", "2026-01-01", "raw-file")


def test_calibration_on_unified_memory_preserves_mixed_tier_selection() -> None:
    for name, expected in (
        ("m4-pro-20-bf16", "unified"),
        ("gh200", "hbm"),
        ("corsair-1card", "sram"),
    ):
        spec = machine.load(ROOT / "machines" / f"{name}.yaml").data
        assert public.space(spec, ()).tier == expected

    spec = machine.load(ROOT / "machines/m4-pro-20-bf16.yaml").data
    (tier,) = spec["device"]["tiers"]
    tier["uses"] = ["kv"]
    with pytest.raises(ValueError, match="no fast weight tier"):
        public.space(spec, ())


def _point(i: int, **kw: object) -> public.Point:
    base = public.Point(
        id=f"p{i}", source=SRC, engine="vllm", model="llama-3.1-8b", machine=H100, tp=1,
        metric="tpot", statistic="mean", value=1.0, concurrency=8, isl=900, osl=900,
    )  # fmt: skip
    return replace(base, **kw)  # type: ignore[arg-type]


def _grid() -> list[public.Point]:
    pts, i = [], 0
    for model in ("llama-3.1-8b", "llama-3.1-70b"):
        for tp in (2, 4, 8):
            for c in (1, 16, 64):
                url = f"https://example.org/run{i % 4}"
                src = public.Source(url, "open-benchmark", "", "raw-file")
                pts.append(_point(i, model=model, tp=tp, concurrency=c, source=src,
                                  weight_format="fp8"))  # fmt: skip
                i += 1
    return pts


def _synthetic(x_true: np.ndarray, names: tuple[str, ...]) -> list[public.Point]:
    base = machine.load(ROOT / "machines" / f"{H100}.yaml").data
    sp = public.space(base, names)
    pr = public.Predictor(ROOT, base, sp)
    return [replace(p, value=pr.predict(p, x_true)) for p in _grid()]


def test_fit_recovers_known_parameters() -> None:
    names = ("bw", "hop", "c0")
    x_true = np.array([0.72, 1.5e-5, 1.4e-3])
    f = public.fit_points(ROOT, H100, _synthetic(x_true, names), names)
    got = {e.name: e for e in f.estimates}
    # Within 10%: the residual scale is floored at 5% (published numbers are rounded), so the
    # prior still shrinks a weakly-determined parameter such as hop slightly toward its default.
    for n, v in zip(names, x_true, strict=True):
        assert got[n].value == pytest.approx(v, rel=0.10), n
        assert got[n].lo <= got[n].value <= got[n].hi
        assert got[n].identified
    assert np.max(np.abs(f.errors())) < 0.01
    # The uncalibrated model is far off on the same points (bandwidth starts at its cap).
    unc = np.array(f.uncalibrated) / np.array([p.value for p in f.points]) - 1
    assert np.median(unc) < -0.2


def test_parameter_at_its_bound_can_move() -> None:
    """bw starts at 1.0, its cap; a forward step into the clip used to freeze it."""
    names = ("bw",)
    f = public.fit_points(ROOT, H100, _synthetic(np.array([0.6]), names), names)
    assert f.estimates[0].value == pytest.approx(0.6, rel=0.02)


def test_unidentified_parameter_stays_at_prior() -> None:
    names = ("bw", "prefill")  # no point carries prefill work: concurrency-1 medians only
    pts = [replace(p, concurrency=1, statistic="median") for p in _grid()]
    base = machine.load(ROOT / "machines" / f"{H100}.yaml").data
    sp = public.space(base, names)
    pr = public.Predictor(ROOT, base, sp)
    x_true = np.array([0.8, sp.start[1]])
    pts = [replace(p, value=pr.predict(p, x_true)) for p in pts]
    f = public.fit_points(ROOT, H100, pts, names)
    pf = next(e for e in f.estimates if e.name == "prefill")
    assert pf.value == pytest.approx(pf.start, rel=1e-3)
    assert not pf.identified


def test_calibration_file_reproduces_fit(tmp_path: Path) -> None:
    names = ("bw", "hop", "c0")
    pts = _synthetic(np.array([0.8, 2e-5, 1e-3]), names)
    f = public.fit_points(ROOT, H100, pts, names)
    base = machine.load(ROOT / "machines" / f"{H100}.yaml").data
    out = tmp_path / "h100.calib.yaml"
    public.write_calibration(public.to_calibration(f, base), out)
    sp = public.space(base, names)
    pr = public.Predictor(ROOT, base, sp)
    x = np.array([e.value for e in f.estimates])
    p = next(q for q in pts if q.tp == 8 and q.concurrency == 16)
    cfg = str(ROOT / "models" / p.model / "config.json")
    cm = _core.CostModel(cfg, str(ROOT / "machines" / f"{H100}.yaml"), "{}", str(out))
    st = json.dumps({"contexts": [p.isl + p.osl / 2] * p.concurrency})
    got = json.loads(cm.step(public._plan(p, sp.tier), st))["cycle"]
    want = pr.predict(replace(p, statistic="median"), x)
    assert got == pytest.approx(want, rel=1e-12)


def test_static_batch_e2e_is_prefill_plus_decode() -> None:
    base = machine.load(ROOT / "machines" / f"{H100}.yaml").data
    sp = public.space(base, ("bw",))
    pr = public.Predictor(ROOT, base, sp)
    one = pr.predict(_point(0, metric="e2e", concurrency=4, isl=128, osl=1), sp.start)
    long = pr.predict(_point(0, metric="e2e", concurrency=4, isl=128, osl=513), sp.start)
    step = pr.predict(_point(0, concurrency=4, isl=128 + 256, osl=2, statistic="median"),
                      sp.start)  # fmt: skip
    assert long - one == pytest.approx(512 * step, rel=0.02)


def test_mean_includes_prefill_median_does_not() -> None:
    base = machine.load(ROOT / "machines" / f"{H100}.yaml").data
    sp = public.space(base, ("bw",))
    pr = public.Predictor(ROOT, base, sp)
    med = pr.predict(_point(0, concurrency=32, statistic="median"), sp.start)
    mean = pr.predict(_point(0, concurrency=32, statistic="mean"), sp.start)
    assert mean > med
    assert pr.predict(_point(0, concurrency=1), sp.start) == pytest.approx(
        pr.predict(_point(0, concurrency=1, statistic="median"), sp.start)
    )


def test_single_batch_decodes_without_arrivals_and_queues_its_prefills() -> None:
    base = machine.load(ROOT / "machines" / f"{H100}.yaml").data
    sp = public.space(base, ("t0",))
    pr = public.Predictor(ROOT, base, sp)
    x = np.array([0.01])
    p = _point(0, concurrency=32, isl=2048, osl=128)
    single = replace(p, single_batch=True)
    assert pr.predict(single, x) == pytest.approx(
        pr.predict(replace(p, statistic="median"), x), rel=1e-12
    )
    assert pr.predict(p, x) > pr.predict(single, x)
    ttft = replace(single, metric="ttft")
    one = pr.predict(replace(ttft, concurrency=1), x) - 0.01
    assert pr.predict(ttft, x) == pytest.approx(33 / 2 * one + 0.01, rel=1e-12)


def test_corpus_reads_single_batch(tmp_path: Path) -> None:
    (p,) = public.load_corpus(_corpus(tmp_path, single_batch=True))
    assert p.single_batch
    (q,) = public.load_corpus(_corpus(tmp_path))
    assert not q.single_batch


def _corpus(tmp_path: Path, **override: object) -> Path:
    d = {
        "id": "a", "engine": "vllm", "model": "llama-3.1-8b", "machine": H100, "tp": 1,
        "metric": "itl", "value": 6.5, "unit": "ms", "concurrency": 1, "isl": 1000,
        "osl": 1000, "source": {"url": "https://x", "kind": "primary-vendor", "evidence": "page"},
    }  # fmt: skip
    d.update(override)
    path = tmp_path / "c.yaml"
    path.write_text(yaml.safe_dump({"points": [d]}), encoding="utf-8")
    return path


def test_corpus_loads_and_converts_units(tmp_path: Path) -> None:
    (p,) = public.load_corpus(_corpus(tmp_path))
    assert p.value == pytest.approx(6.5e-3)
    assert p.statistic == "mean"


@pytest.mark.parametrize(
    ("override", "match"),
    [
        ({"colour": "red"}, "unknown keys"),
        ({"unit": "tok/s"}, "does not fit"),
        ({"metric": "p99_latency"}, "metric must be"),
        ({"value": -1}, "positive"),
        ({"source": {"url": "u", "kind": "k", "evidence": "snippet"}}, "snippets"),
        ({"tp": 0}, ">= 1"),
    ],
)
def test_corpus_is_strict(tmp_path: Path, override: dict[str, object], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        public.load_corpus(_corpus(tmp_path, **override))


def test_shipped_corpora_and_calibrations_load() -> None:
    corpus = ROOT / "calibrations" / "public" / "corpus"
    for name in ("nim", "amd", "sglang"):  # inferencemax.yaml is downloaded, not shipped
        assert public.load_corpus(corpus / f"{name}.yaml")
    cals = sorted((ROOT / "calibrations" / "public").glob("*.calib.yaml"))
    assert len(cals) >= 7
    for path in cals:
        doc = json.loads(_core.load_calibration(str(path))[0])
        assert doc["schema"] == "calib-v1"
        assert (ROOT / "machines" / f"{doc['machine']}.yaml").exists()
        for f in doc["tier_read_bytes_per_s"].values():
            assert f["lo"] <= f["value"] <= f["hi"]


def test_cli_calibrate_public(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    pts = _synthetic(np.array([0.75, 1e-5, 1e-3]), ("bw", "hop", "c0"))
    rows = [
        {"id": p.id, "engine": p.engine, "model": p.model, "machine": p.machine, "tp": p.tp,
         "metric": p.metric, "value": p.value, "unit": "s", "concurrency": p.concurrency,
         "isl": p.isl, "osl": p.osl, "weight_format": p.weight_format,
         "source": {"url": p.source.url, "kind": p.source.kind, "evidence": "raw-file"}}
        for p in pts
    ]  # fmt: skip
    corpus = tmp_path / "c.yaml"
    corpus.write_text(json.dumps({"points": rows}), encoding="utf-8")
    out = tmp_path / "o.calib.yaml"
    rc = main(["calibrate", "public", str(corpus), "--machine", H100, "--root", str(ROOT),
               "-o", str(out)])  # fmt: skip
    assert rc == 0
    text = capsys.readouterr().out
    assert "18 points from 4 sources" in text
    assert json.loads(_core.load_calibration(str(out))[0])["machine"] == H100


def test_resolve_public_calibration() -> None:
    r = public.resolve("public", H100)
    assert r.path.name == f"{H100}.vllm.calib.yaml" and r.engine == "vllm"
    assert r.accuracy is not None
    text = r.describe()
    assert "held-out benchmark runs" in text and "not your deployment" in text
    assert public.resolve("public:vllm", H100).path == r.path
    with pytest.raises(ValueError, match=r"available: .*h100x8-nvlink\.vllm"):
        public.resolve("public", "corsair-1card")
    with pytest.raises(ValueError, match="no public calibration for h100x8-nvlink on sglang"):
        public.resolve("public:sglang", H100)
    assert public.is_public("public") and public.is_public("public:vllm")
    assert not public.is_public("my.calib.yaml") and not public.is_public(None)


def test_every_shipped_calibration_has_measured_accuracy() -> None:
    d = ROOT / "calibrations" / "public"
    index = json.loads((d / "index.json").read_text(encoding="utf-8"))
    names = {p.name.removesuffix(".calib.yaml") for p in d.glob("*.calib.yaml")}
    assert names == set(index)
    for entry in index.values():
        assert 0 < entry["held_out_run"] < entry["uncalibrated"]


def test_cli_plan_with_public_calibration(capsys: pytest.CaptureFixture[str],
                                          tmp_path: Path) -> None:  # fmt: skip
    rc = main(["plan", "--model", str(ROOT / "models" / "llama-3.1-8b"), "--machine",
               str(ROOT / "machines" / f"{H100}.yaml"), "--concurrency", "4", "--context", "1024",
               "--calibration", "public", "-o", str(tmp_path / "p.json")])  # fmt: skip
    assert rc == 0
    out = capsys.readouterr().out
    assert out.startswith(f"public calibration for {H100} (vllm): TPOT median error")
    assert "(calibrated model," in out
    ir = json.loads((tmp_path / "p.json").read_text(encoding="utf-8"))
    assert ir["provenance"]["calibration"]


def test_ttft_is_chunked_prefill_beside_decoding_requests_plus_overhead() -> None:
    base = machine.load(ROOT / "machines" / f"{H100}.yaml").data
    sp = public.space(base, ("t0",))
    pr = public.Predictor(ROOT, base, sp)
    p = _point(0, metric="ttft", statistic="median", concurrency=4, isl=10000, osl=500, tp=8,
               weight_format="fp8")  # fmt: skip
    cm = pr._cm(p.model, np.array([0.02]))
    plan = public._plan(p, sp.tier)

    def step(prefill: int, start: int) -> float:
        st = {"contexts": [10250.0] * 3, "prefill_tokens": prefill, "prefill_context": start}
        return float(json.loads(cm.step(plan, json.dumps(st)))["cycle"])

    want = step(public.PREFILL_CHUNK, 0) + step(10000 - public.PREFILL_CHUNK,
                                                public.PREFILL_CHUNK) + 0.02  # fmt: skip
    assert pr.predict(p, np.array([0.02])) == pytest.approx(want, rel=1e-12)


def _ttft_grid() -> list[public.Point]:
    pts = []
    for i, (model, tp, c, isl) in enumerate(itertools.product(
            ("llama-3.1-8b", "llama-3.1-70b"), (2, 8), (1, 8), (900, 7000))):  # fmt: skip
        src = public.Source(f"https://example.org/run{i % 3}", "open-benchmark", "", "raw-file")
        pts.append(_point(1000 + i, model=model, tp=tp, concurrency=c, isl=isl, metric="ttft",
                          statistic="median", source=src, weight_format="fp8"))  # fmt: skip
    return pts


def test_prefill_stage_recovers_known_values_with_decode_held() -> None:
    decode = {"bw": 0.8, "hop": 2e-5, "c0": 1e-3}
    base = machine.load(ROOT / "machines" / f"{H100}.yaml").data
    sp = public.space(base, public.PREFILL_PARAMS, decode)
    pr = public.Predictor(ROOT, base, sp)
    truth = np.array([0.35, 0.03])
    pts = [replace(p, value=pr.predict(p, truth)) for p in _ttft_grid()]
    f2 = public.fit_points(ROOT, H100, pts, public.PREFILL_PARAMS, fixed=decode)
    got = {e.name: e.value for e in f2.estimates}
    assert got["prefill"] == pytest.approx(0.35, rel=0.1)
    assert got["t0"] == pytest.approx(0.03, rel=0.1)


def test_calibration_merges_stages_and_leaves_decode_alone() -> None:
    names = ("bw", "hop", "c0")
    f1 = public.fit_points(ROOT, H100, _synthetic(np.array([0.8, 2e-5, 1e-3]), names), names)
    fx = {e.name: e.value for e in f1.estimates}
    base = machine.load(ROOT / "machines" / f"{H100}.yaml").data
    sp = public.space(base, public.PREFILL_PARAMS, fx)
    pr = public.Predictor(ROOT, base, sp)
    pts = [replace(p, value=pr.predict(p, np.array([0.4, 0.02]))) for p in _ttft_grid()]
    f2 = public.fit_points(ROOT, H100, pts, public.PREFILL_PARAMS, fixed=fx)
    alone, both = public.to_calibration(f1, base), public.to_calibration(f1, base, f2)
    for key in ("tier_read_bytes_per_s", "alpha_s", "c0_s"):
        assert both[key] == alone[key]
    assert both["efficiency"]["prefill"]["value"] == pytest.approx(
        next(e.value for e in f2.estimates if e.name == "prefill")
    )
    assert both["efficiency"]["prefill"]["n"] == len(pts)
    assert "t0" not in json.dumps(both)  # reported, never applied
    assert both["data_sha256"] != alone["data_sha256"]


def test_describe_reports_ttft() -> None:
    index = json.loads((ROOT / "calibrations" / "public" / "index.json").read_text("utf-8"))
    for key, entry in index.items():
        mach, eng = key.split(".", 1)
        r = public.resolve(f"public:{eng}", mach)
        text = r.describe()
        if entry["ttft"] and entry["ttft"]["prefill_shipped"]:
            assert "TTFT (prefill calibrated)" in text and "serving overhead" in text
            doc = json.loads(_core.load_calibration(str(r.path))[0])
            assert "prefill" in doc["efficiency"]
        elif entry["ttft"]:
            assert "TTFT: prefill left at the model's default" in text


def test_qwen3_2xh100_guide_commands(capsys: pytest.CaptureFixture[str], tmp_path: Path) -> None:
    """Commands and figures in docs/qwen3-2xh100-guide.md stay reproducible."""
    assert (ROOT / "docs" / "qwen3-2xh100-guide.md").is_file()
    out_plan = tmp_path / "qwen3-2xh100.json"
    rc = main(
        [
            "plan",
            "--model",
            str(ROOT / "models" / "qwen3-30b-a3b"),
            "--machine",
            str(ROOT / "machines" / f"{H100}.yaml"),
            "--devices",
            "2",
            "--workload",
            str(ROOT / "workloads" / "azure-conv-2023.yaml"),
            "--tpot-target-ms",
            "20",
            "--max-model-len",
            "32768",
            "--usd-per-device-hour",
            "2.5",
            "--calibration",
            "public",
            "--engine",
            "vllm",
            "-o",
            str(out_plan),
        ]
    )
    assert rc == 0
    out = capsys.readouterr().out
    assert "4% on held-out benchmark runs, 8% on a held-out model" in out
    assert "split: tp=2 dp=1 pp=1 ep=False groups=1" in out
    assert "16.225 ms/token" in out
    assert "tp=1 dp=2 pp=1 ep=True groups=1: 1.038x" in out
    launch_path = tmp_path / "qwen3-2xh100.vllm.json"
    launch = serve.load(launch_path)
    assert launch["realisable"] is True
    assert launch["args"] == [
        "--tensor-parallel-size",
        "2",
        "--max-num-seqs",
        "64",
        "--max-model-len",
        "32768",
        "--dtype",
        "bfloat16",
        "--kv-cache-dtype",
        "bfloat16",
    ]
    assert main(["serve", str(launch_path), "--model", "Qwen/Qwen3-30B-A3B", "--dry-run"]) == 0
    dry = capsys.readouterr().out.strip()
    assert dry == (
        "CUDA_VISIBLE_DEVICES=0,1 vllm serve Qwen/Qwen3-30B-A3B "
        "--tensor-parallel-size 2 --max-num-seqs 64 --max-model-len 32768 "
        "--dtype bfloat16 --kv-cache-dtype bfloat16 --port 8000"
    )
    base = bench.baseline_launch(launch)
    assert base["args"] == [
        "--tensor-parallel-size",
        "2",
        "--max-model-len",
        "32768",
        "--dtype",
        "bfloat16",
        "--kv-cache-dtype",
        "bfloat16",
    ]
    tied_ep = {
        **launch,
        "args": [
            "--tensor-parallel-size",
            "1",
            "--data-parallel-size",
            "2",
            "--enable-expert-parallel",
            "--max-num-seqs",
            "32",
            "--max-model-len",
            "32768",
            "--dtype",
            "bfloat16",
            "--kv-cache-dtype",
            "bfloat16",
        ],
    }
    serve.validate(tied_ep)


def test_gpustack_a100_pending_runs(tmp_path: Path) -> None:
    """Peak client concurrency cannot establish a running batch for calibration."""
    path = ROOT / "calibrations" / "public" / "corpus" / "sglang.yaml"
    corpus = yaml.safe_load(path.read_text(encoding="utf-8"))
    pending = [r for r in corpus["pending_runs"] if r["id"].startswith("gpustack-a100-")]
    assert len(pending) == 3
    observed = {}
    for run in pending:
        assert run["excluded_reason"] == "unknown_running_batch"
        assert run["max_running_requests"] is None and run["running_batch"] is None
        assert run["peak_outstanding"] == run["successful_requests"] == 1000
        assert "concurrency" not in run and "single_batch" not in run
        assert run["source"]["url"].startswith("https://github.com/gpustack/gpustack/blob/")
        observed[run["model"], run["tp"], run["ep"]] = (
            run["mean_tpot_ms"],
            run["median_ttft_ms"],
            run["output_tokens_per_s"],
        )
    assert observed == {
        ("qwen3-235b-a22b", 8, 1): (235.10, 15_483.85, 2202.21),
        ("glm-4.5-air", 4, 1): (328.21, 14_625.90, 2971.88),
        ("glm-4.5-air", 4, 4): (309.31, 8321.65, 3013.15),
    }

    # The CLI, evaluation and holdout paths share this loader. Removing pending
    # runs must leave every returned Point unchanged, including its source.
    points = public.load_corpus(path)
    assert not any(p.id.startswith("gpustack-a100-") for p in points)
    del corpus["pending_runs"]
    clean = tmp_path / "without_pending.yaml"
    clean.write_text(json.dumps(corpus), encoding="utf-8")
    assert points == public.load_corpus(clean)


def test_sglang_corpus_and_calibrations() -> None:
    pts = public.load_corpus(ROOT / "calibrations" / "public" / "corpus" / "sglang.yaml")
    assert len(pts) >= 100
    by_machine: dict[str, list[public.Point]] = {}
    for p in pts:
        assert p.engine == "sglang"
        assert p.engine_version
        assert p.source.url.startswith("https://")
        assert p.source.evidence in ("page", "raw-file")
        assert (ROOT / "models" / p.model / "config.json").is_file()
        assert (ROOT / "machines" / f"{p.machine}.yaml").is_file()
        by_machine.setdefault(p.machine, []).append(p)

    # Every point in the committed SGLang corpus must be feasible under the base cost model.
    for mach, mpts in by_machine.items():
        base = machine.load(ROOT / "machines" / f"{mach}.yaml").data
        sp = public.space(base, ("bw", "hop", "c0"))
        pr = public.Predictor(ROOT, base, sp)
        for p in mpts:
            assert pr.predict(p, sp.start) > 0

    # B200, H200 and MI300X have multi-model decode points whose corpus-only fits substantially
    # reduce error over uncalibrated. All three are shipped.
    for mach in ("b200x8-nvlink", "h200x8-nvlink", "mi300x8-xgmi"):
        tpot = [p for p in by_machine[mach] if p.metric == "tpot"]
        assert len({p.model for p in tpot}) >= 2
        f = public.fit_points(ROOT, mach, tpot, ("bw", "hop", "c0"))
        uncal = float(
            np.median(np.abs([u / p.value - 1 for u, p in zip(f.uncalibrated, tpot, strict=True)]))
        )
        fitted = float(np.median(np.abs(f.errors())))
        assert fitted < uncal

    # The MI325X and MI355X calibrations use the downloaded corpus. Resolution must
    # work from the shipped files without fetching those benchmark records.
    for mach in ("mi300x8-xgmi", "b200x8-nvlink", "h200x8-nvlink", "mi325x8-xgmi", "mi355x8-xgmi"):
        r = public.resolve("public:sglang", mach)
        assert r.path.name == f"{mach}.sglang.calib.yaml" and r.engine == "sglang"
        assert r.accuracy is not None
        assert r.accuracy["held_out_model"] is not None
        text = r.describe()
        assert f"public calibration for {mach} (sglang):" in text
        assert "held-out benchmark runs" in text and "on a held-out model" in text

    with pytest.raises(ValueError, match="no public calibration for a100x8-nvlink on sglang"):
        public.resolve("public:sglang", "a100x8-nvlink")


def test_trtllm_calibrations() -> None:
    for mach in ("b200x8-nvlink", "h200x8-nvlink"):
        r = public.resolve("public:trtllm", mach)
        assert r.path.name == f"{mach}.trtllm.calib.yaml" and r.engine == "trtllm"
        assert r.accuracy is not None
        assert r.accuracy["held_out_run"] < r.accuracy["uncalibrated"]
        assert r.accuracy["held_out_model"] < r.accuracy["uncalibrated"]
        text = r.describe()
        assert f"public calibration for {mach} (trtllm):" in text
        assert "held-out benchmark runs" in text and "on a held-out model" in text

    with pytest.raises(ValueError, match="no public calibration for h100x8-nvlink on trtllm"):
        public.resolve("public:trtllm", "h100x8-nvlink")


def test_cli_plan_with_sglang_public_calibration(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    rc = main([
        "plan", "--model", str(ROOT / "models" / "llama-4-scout"), "--machine",
        str(ROOT / "machines" / "mi300x8-xgmi.yaml"), "--concurrency", "16", "--context", "2048",
        "--weights", "bf16", "--engine", "sglang", "--calibration", "public",
        "-o", str(tmp_path / "p.json"),
    ])  # fmt: skip
    assert rc == 0
    out = capsys.readouterr().out
    assert out.startswith("public calibration for mi300x8-xgmi (sglang): TPOT median error")
    ir = json.loads((tmp_path / "p.json").read_text(encoding="utf-8"))
    assert ir["provenance"]["calibration"]


def _write_corpus(path: Path, pts: list[public.Point]) -> None:
    rows = [
        {"id": p.id, "engine": p.engine, "model": p.model, "machine": p.machine, "tp": p.tp,
         "metric": p.metric, "statistic": p.statistic, "value": p.value, "unit": "s",
         "concurrency": p.concurrency, "isl": p.isl, "osl": p.osl,
         "weight_format": p.weight_format,
         "source": {"url": p.source.url, "kind": p.source.kind, "evidence": "raw-file"}}
        for p in pts
    ]  # fmt: skip
    path.write_text(json.dumps({"points": rows}), encoding="utf-8")


def test_cli_calibrate_public_json(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    pts = _synthetic(np.array([0.75, 1e-5, 1e-3]), ("bw", "hop", "c0"))
    corpus = tmp_path / "c.yaml"
    _write_corpus(corpus, pts)
    out = tmp_path / "o.calib.yaml"
    rc = main(["calibrate", "public", str(corpus), "--machine", H100, "--root", str(ROOT),
               "-o", str(out), "--json"])  # fmt: skip
    assert rc == 0
    raw_out = capsys.readouterr().out
    data = json.loads(raw_out)
    cal = json.loads(_core.load_calibration(str(out))[0])

    assert data["schema"] == "calib-public-v1"
    assert data["machine"] == H100
    assert data["engine"] == "vllm"
    assert data["points"] == len(pts)
    assert data["dropped_infeasible"] == 0
    assert data["sources"] == 4
    assert data["output"] == str(out)
    assert data["data_sha256"] == cal["data_sha256"]
    assert "prefill" not in data

    assert set(data["estimates"]) == {"bw", "hop", "c0"}
    for est in data["estimates"].values():
        assert isinstance(est["value"], float)
        assert est["lo"] <= est["value"] <= est["hi"]
        assert isinstance(est["start"], float)
        assert isinstance(est["identified"], bool)
    assert data["estimates"]["c0"]["value"] == pytest.approx(cal["c0_s"]["value"])
    assert data["estimates"]["c0"]["lo"] == pytest.approx(cal["c0_s"]["lo"])
    assert data["estimates"]["c0"]["hi"] == pytest.approx(cal["c0_s"]["hi"])

    errors = data["errors"]
    assert "held_out" not in errors
    assert len(errors["points"]) == len(pts)
    pt_abs = [abs(p["error"]) for p in errors["points"]]
    assert errors["in_sample"]["median_abs"] == pytest.approx(float(np.median(pt_abs)))
    assert errors["in_sample"]["max_abs"] == pytest.approx(max(pt_abs))
    assert errors["in_sample"]["median_abs"] < 0.01
    assert errors["uncalibrated"]["median_abs"] > 0.1


def test_cli_calibrate_public_json_held_out_and_prefill(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    decode_truth = np.array([0.8, 2e-5, 1e-3])
    decode_pts = _synthetic(decode_truth, ("bw", "hop", "c0"))
    base = machine.load(ROOT / "machines" / f"{H100}.yaml").data
    decode_map = {"bw": 0.8, "hop": 2e-5, "c0": 1e-3}
    sp = public.space(base, public.PREFILL_PARAMS, decode_map)
    pr = public.Predictor(ROOT, base, sp)
    ttft_pts = [replace(p, value=pr.predict(p, np.array([0.4, 0.025]))) for p in _ttft_grid()]

    corpus = tmp_path / "both.yaml"
    _write_corpus(corpus, decode_pts + ttft_pts)
    out = tmp_path / "both.calib.yaml"
    rc = main(["calibrate", "public", str(corpus), "--machine", H100, "--root", str(ROOT),
               "-o", str(out), "--held-out", "--prefill", "--json"])  # fmt: skip
    assert rc == 0
    data = json.loads(capsys.readouterr().out)
    cal = json.loads(_core.load_calibration(str(out))[0])

    assert data["schema"] == "calib-public-v1"
    held = data["errors"]["held_out"]
    assert len(held["points"]) == len(decode_pts)
    assert held["median_abs"] < 0.05
    assert held["uncalibrated"]["median_abs"] > 0.1

    pf = data["prefill"]
    assert pf["points"] == len(ttft_pts)
    assert set(pf["estimates"]) == {"prefill", "t0"}
    assert pf["estimates"]["prefill"]["value"] == pytest.approx(
        cal["efficiency"]["prefill"]["value"]
    )
    assert pf["estimates"]["t0"]["lo"] <= pf["estimates"]["t0"]["value"]
    assert pf["estimates"]["t0"]["value"] <= pf["estimates"]["t0"]["hi"]
    assert len(pf["errors"]["points"]) == len(ttft_pts)


def test_fit_report_sanitizes_non_finite_floats() -> None:
    p = _point(0, value=0.01)
    bad_est = public.Estimate("bw", float("nan"), 0.5, float("inf"), 1.0, False)
    f = public.Fit(H100, (bad_est,), (p,), (float("nan"),), (0.01,), 1)
    rep = public.fit_report(f, engine="vllm")
    encoded = json.dumps(rep, allow_nan=False)
    decoded = json.loads(encoded)
    assert decoded["schema"] == "calib-public-v1"
    assert decoded["estimates"]["bw"]["value"] is None
    assert decoded["estimates"]["bw"]["hi"] is None
    assert decoded["errors"]["in_sample"]["median_abs"] is None


@pytest.mark.parametrize("action", ["kit", "fit", "import"])
def test_cli_calibrate_json_only_for_public(action: str) -> None:
    with pytest.raises(SystemExit, match="only for 'calibrate public'"):
        main(["calibrate", action, "dummy.yaml", "--json"])


def test_shipped_reads_index_json() -> None:
    d = ROOT / "calibrations" / "public"
    index = json.loads((d / "index.json").read_text(encoding="utf-8"))
    entries = public.shipped(d)
    assert [f"{e.machine}.{e.engine}" for e in entries] == sorted(index)
    for entry in entries:
        assert entry.path.is_file()
        assert entry.accuracy == index[f"{entry.machine}.{entry.engine}"]


def test_cli_calibrate_public_list(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    index_path = ROOT / "calibrations" / "public" / "index.json"
    index = json.loads(index_path.read_text(encoding="utf-8"))
    # Works from outside the repository checkout (falls back to the shipped directory).
    monkeypatch.chdir(tmp_path)
    rc = main(["calibrate", "public", "--list"])
    assert rc == 0
    out = capsys.readouterr().out
    lines = out.strip().splitlines()
    assert len(lines) == len(index) + 1
    assert lines[0].startswith("machine")
    assert "held-out run" in lines[0] and "held-out model" in lines[0]
    for key, entry in index.items():
        machine_name, _, engine = key.rpartition(".")
        row = next(line for line in lines[1:] if line.split()[:2] == [machine_name, engine])
        assert f"{100 * entry['held_out_run']:.0f}%" in row
        assert f"{100 * entry['uncalibrated']:.0f}%" in row
        assert str(entry["points"]) in row
        for ext in entry["external"]:
            assert ext["source"] in row
        if entry["ttft"] and entry["ttft"]["prefill_shipped"]:
            assert f"{100 * entry['ttft']['held_out_run']:.0f}% run" in row
        elif entry["ttft"]:
            assert "default" in row
        else:
            assert "  -  " in row


def test_cli_calibrate_public_list_edge_cases(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    pub = tmp_path / "calibrations" / "public"
    pub.mkdir(parents=True)
    # Missing held_out_model, no ttft, no external.
    (pub / "index.json").write_text(
        json.dumps(
            {
                "a100x8-nvlink.sglang": {
                    "points": 12,
                    "sources": 2,
                    "uncalibrated": 0.4,
                    "held_out_run": 0.08,
                    "held_out_model": None,
                    "external": [],
                    "ttft": None,
                }
            }
        ),
        encoding="utf-8",
    )
    assert main(["calibrate", "public", "--list", "--root", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert "a100x8-nvlink" in out and "sglang" in out and "8%" in out and "40%" in out

    # Empty index.
    (pub / "index.json").write_text("{}", encoding="utf-8")
    assert main(["calibrate", "public", "--list", "--root", str(tmp_path)]) == 0
    assert "no shipped public calibrations found" in capsys.readouterr().out

    # Missing index file.
    (pub / "index.json").unlink()
    with pytest.raises(SystemExit, match="no public calibration index"):
        main(["calibrate", "public", "--list", "--root", str(tmp_path)])


@pytest.mark.parametrize(
    ("argv", "match"),
    [
        (["calibrate", "public", "--list", "some.yaml"], "takes no corpus paths"),
        (["calibrate", "public", "some.yaml", "--list"], "takes no corpus paths"),
        (["calibrate", "public", "--list", "--machine", H100], "cannot be combined"),
        (["calibrate", "public", "--list", "--engine", "vllm"], "cannot be combined"),
        (["calibrate", "public", "--list", "-o", "out.yaml"], "cannot be combined"),
        (["calibrate", "public", "--list", "--prefill"], "cannot be combined"),
        (["calibrate", "public", "--list", "--held-out"], "cannot be combined"),
        (["calibrate", "public", "--list", "--json"], "cannot be combined"),
        (["calibrate", "kit", "--list"], "only for 'calibrate public'"),
        (["calibrate", "public", "--machine", H100], "give at least one corpus path"),
    ],
)
def test_cli_calibrate_public_list_flag_errors(argv: list[str], match: str) -> None:
    with pytest.raises(SystemExit, match=match):
        main(argv)


def test_cli_calibrate_public_options_before_corpus(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Options before positional corpus paths work across Python versions (intermixed args)."""
    pts = _synthetic(np.array([0.75, 1e-5, 1e-3]), ("bw", "hop", "c0"))
    rows = [
        {"id": p.id, "engine": p.engine, "model": p.model, "machine": p.machine, "tp": p.tp,
         "metric": p.metric, "value": p.value, "unit": "s", "concurrency": p.concurrency,
         "isl": p.isl, "osl": p.osl, "weight_format": p.weight_format,
         "source": {"url": p.source.url, "kind": p.source.kind, "evidence": "raw-file"}}
        for p in pts
    ]  # fmt: skip
    corpus = tmp_path / "c.yaml"
    corpus.write_text(json.dumps({"points": rows}), encoding="utf-8")
    out = tmp_path / "o.calib.yaml"
    rc = main(["calibrate", "public", "--machine", H100, "--root", str(ROOT),
               "-o", str(out), str(corpus)])  # fmt: skip
    assert rc == 0
    assert "18 points from 4 sources" in capsys.readouterr().out
    assert json.loads(_core.load_calibration(str(out))[0])["machine"] == H100


@pytest.mark.parametrize(("c", "osl"), [(2, 4), (3, 2), (4, 2), (6, 2), (4, 1)])
def test_replacement_prefills_use_concurrency_slots(c: int, osl: int) -> None:
    # Stagger completions round-robin over one period. Each of the other C-1
    # slots receives one replacement. The tagged request decodes throughout.
    base = machine.load(ROOT / "machines" / f"{H100}.yaml").data
    sp = public.space(base, ("bw",))
    pr = public.Predictor(ROOT, base, sp)
    p = _point(0, concurrency=c, isl=128, osl=osl)
    cm = pr._cm(p.model, sp.start)
    plan = public._plan(p, sp.tier)
    cycles = []
    for phase in range(osl):
        arrivals = len(range(phase, c - 1, osl))
        state = {
            "contexts": [p.isl + osl / 2] * (c - arrivals),
            "prefill_tokens": arrivals * p.isl,
        }
        cycles.append(json.loads(cm.step(plan, json.dumps(state)))["cycle"])
    expected = sum(cycles) / osl
    assert pr.predict(p, sp.start) == pytest.approx(expected, rel=1e-12)
    rate = pr.predict(replace(p, metric="throughput"), sp.start)
    assert rate == pytest.approx(c / expected, rel=1e-12)


def test_replacement_fits_when_an_extra_request_would_exhaust_hbm() -> None:
    # Synthetic memory-boundary case. The prompt and ten decodes fit an 8192-token step.
    p = _point(0, machine="b200x8-nvlink", model="llama-3.1-70b", concurrency=11, isl=8128, osl=256)
    base = machine.load(ROOT / "machines" / f"{p.machine}.yaml").data
    sp = public.space(base, ("bw",))
    pr = public.Predictor(ROOT, base, sp)
    cm = pr._cm(p.model, sp.start)

    def fits(decodes: int, prefill: int) -> bool:
        state = {"contexts": [p.isl + p.osl / 2] * decodes, "prefill_tokens": prefill}
        result = json.loads(cm.step(public._plan(p, sp.tier), json.dumps(state)))
        return bool(result["feasible"])

    assert fits(11, 0)
    assert fits(10, p.isl)
    assert not fits(11, p.isl)
    assert pr.predict(p, sp.start) > 0
    with pytest.raises(ValueError, match="does not fit"):
        pr.predict(replace(p, concurrency=12), sp.start)


def test_sampled_vocabulary_bytes_and_time() -> None:
    # Synthetic B200 with a long prefill. At TP1, the full projection is compute bound,
    # the selected row is read bound. The two vocabulary matrices are untied.
    p = _point(0, machine="b200x8-nvlink", model="llama-3.1-70b", weight_format="fp8")
    base = machine.load(ROOT / "machines" / f"{p.machine}.yaml").data
    sp = public.space(base, ("bw",))
    pr = public.Predictor(ROOT, base, sp)
    cm = pr._cm(p.model, sp.start)
    plan = public._plan(p, sp.tier)
    state = json.dumps({"contexts": [], "prefill_tokens": 8192})
    orig = json.loads(cm.step(plan, state))
    sampled = json.loads(cm.sampled_step(plan, state, 1))
    size = 128256 * 8192
    used = sampled["capacity_used"][sp.tier] - orig["capacity_used"][sp.tier]
    assert used == 2 * size
    compute = base["device"]["compute"]
    peak = compute["peak_flops_per_s"]["fp8"] * compute["efficiency"]["decode"]
    delta = 2 * size / sp.nominal_bw - 2 * 8192 * size / peak
    assert sampled["cycle"] - orig["cycle"] == pytest.approx(delta, abs=1e-12)
    for tokens, count in [(0, 1), (1, 0), (1, 2)]:
        with pytest.raises(ValueError, match="prefill request count"):
            cm.sampled_step(plan, json.dumps({"contexts": [42], "prefill_tokens": tokens}), count)


@pytest.mark.parametrize(
    ("tp", "decodes", "prefill", "prompts"),
    [(1, 3, 0, 0), (2, 5, 0, 0), (4, 0, 32, 2), (8, 3, 64, 4)],
)
def test_sampled_vocabulary_collectives(tp: int, decodes: int, prefill: int, prompts: int) -> None:
    # Both paths read the same BF16 tables. Even the full projection is read bound
    # at these token counts, so the entire difference is the two collectives.
    p = _point(0, machine="b200x8-nvlink", model="llama-3.1-70b", tp=tp)
    base = machine.load(ROOT / "machines" / f"{p.machine}.yaml").data
    sp = public.space(base, ("bw",))
    cm = public.Predictor(ROOT, base, sp)._cm(p.model, sp.start)
    plan = public._plan(p, sp.tier)
    state = json.dumps({"contexts": [42] * decodes, "prefill_tokens": prefill})
    orig = json.loads(cm.step(plan, state))
    sampled = json.loads(cm.sampled_step(plan, state, prompts))

    link = base["topology"][0]
    hop, bw = link["hop_ns"] * 1e-9, link["bytes_per_s"]
    embedding = (decodes + prefill) * 8192 * 2
    reduce = min(2 * (tp - 1) * (hop + embedding / tp / bw), hop + (tp - 1) * embedding / bw)
    logits = (decodes + prompts) * 128256 * 2
    gather = (tp - 1) * (hop + logits / tp / bw)
    assert sampled["cycle"] - orig["cycle"] == pytest.approx(reduce + gather, abs=1e-12)
    assert sampled["capacity_used"] == orig["capacity_used"]


def test_sampling_is_scoped_to_verified_generation() -> None:
    prefix = "https://github.com/SemiAnalysisAI/InferenceX/actions/runs/"
    src = replace(SRC, url=prefix + "18924448230/attempts/2")
    p = _point(0, model="llama-3.1-70b", source=src, weight_format="fp8")
    assert public._samples_last_position(p)
    assert not public._samples_last_position(replace(p, engine="sglang"))
    assert not public._samples_last_position(replace(p, source=SRC))
    assert not public._samples_last_position(replace(p, dp=2))
    assert not public._samples_last_position(replace(p, weight_format="bf16"))
    moe = replace(
        p,
        model="gpt-oss-120b",
        engine_version="vllm/vllm-openai:v0.22.0",
        weight_format="bf16",
        expert_format="mxfp4",
    )
    assert public._samples_last_position(moe)
    assert not public._samples_last_position(replace(moe, engine_version="unknown"))


def test_projection_preserves_prompt_count(monkeypatch: pytest.MonkeyPatch) -> None:
    src = replace(
        SRC, url="https://github.com/SemiAnalysisAI/InferenceX/actions/runs/18924448230/attempts/2"
    )
    p = _point(
        0,
        model="llama-3.1-70b",
        source=src,
        weight_format="fp8",
        concurrency=6,
        isl=512,
        osl=2,
    )
    base = machine.load(ROOT / "machines" / f"{H100}.yaml").data
    sp = public.space(base, ("bw",))
    pr = public.Predictor(ROOT, base, sp)
    calls: list[tuple[int, int, int]] = []

    class Capture:
        def sampled_step(self, _plan: str, payload: str, prompts: int) -> str:
            st = json.loads(payload)
            calls.append((len(st["contexts"]), st["prefill_tokens"], prompts))
            return json.dumps({"cycle": 1.0, "feasible": True})

    monkeypatch.setattr(pr, "_cm", lambda *_: Capture())
    pr.predict(p, sp.start)
    assert calls == [(4, 1024, 2), (3, 1536, 3)]
    calls.clear()
    pr.predict(replace(p, metric="ttft", isl=public.PREFILL_CHUNK + 1), sp.start)
    assert calls == [(5, public.PREFILL_CHUNK, 1), (5, 1, 1)]
    calls.clear()
    pr.predict(replace(p, metric="e2e", osl=1), sp.start)
    assert calls == [(0, 3072, 6)]


@pytest.mark.parametrize("mach", ("b200x8-nvlink", "mi355x8-xgmi"))
def test_native_fp4_machine_fits_layer(mach: str) -> None:
    base = machine.load(ROOT / "machines" / f"{mach}.yaml").data
    assert public.space(base, ("bw", "hop", "c0")).names == ("bw", "hop", "layer")
    assert public.space(base, ("bw", "hop", "layer")).names == ("bw", "hop", "layer")
    assert public.space(base, ("bw", "hop", "c0"), {"layer": 1e-4}).names == ("bw", "hop", "c0")


@pytest.mark.parametrize("mach", ("h100x8-nvlink", "h200x8-nvlink", "mi300x8-xgmi", "mi325x8-xgmi"))
def test_software_dequant_machine_keeps_c0(mach: str) -> None:
    base = machine.load(ROOT / "machines" / f"{mach}.yaml").data
    assert public.space(base, ("bw", "hop", "c0")).names == ("bw", "hop", "c0")


@pytest.mark.parametrize(("mach", "param"), [("b200x8-nvlink", "layer"), ("mi300x8-xgmi", "c0")])
def test_fit_uses_gated_overhead_parameter(mach: str, param: str) -> None:
    base = machine.load(ROOT / "machines" / f"{mach}.yaml").data
    sp = public.space(base, ("bw", "hop", "c0"))
    assert sp.names == ("bw", "hop", param)
    pr = public.Predictor(ROOT, base, sp)
    pts = [replace(p, machine=mach, value=pr.predict(p, sp.start)) for p in _grid()]
    f = public.fit_points(ROOT, mach, pts, ("bw", "hop", "c0"))
    assert [e.name for e in f.estimates] == ["bw", "hop", param]


@pytest.mark.parametrize("key", ("nvfp4", "mxfp4"))
def test_block_scaled_fp4_peak_fits_layer(key: str) -> None:
    base = machine.load(ROOT / "machines" / "b200x8-nvlink.yaml").data
    base["device"]["compute"]["peak_flops_per_s"] = {key: 1.0}
    assert public.space(base, ("bw", "hop", "c0")).names == ("bw", "hop", "layer")


def test_dataflow_machine_keeps_c0() -> None:
    base = machine.load(ROOT / "machines" / "b200x8-nvlink.yaml").data
    base["cost_kind"] = "dataflow"
    assert public.space(base, ("bw", "hop", "c0")).names == ("bw", "hop", "c0")


@pytest.mark.parametrize("mach", ("b200x8-nvlink", "mi355x8-xgmi"))
def test_native_fp4_machine_gate_is_engine_specific(mach: str) -> None:
    base = machine.load(ROOT / "machines" / f"{mach}.yaml").data
    assert public.space(base, ("bw", "hop", "c0"), engine="sglang").names == ("bw", "hop", "c0")
    assert public.space(base, ("bw", "hop", "c0"), engine="vllm").names == ("bw", "hop", "layer")
    assert public.space(base, ("bw", "hop", "c0"), engine="trtllm").names == (
        "bw",
        "hop",
        "layer",
    )


def test_metric_scales_separates_decode_and_ttft_noise() -> None:
    src = public.Source("https://example.test/r1", "open-benchmark", "2026-12-17", "raw-file")

    def _pt(i: int, metric: public.Metric) -> public.Point:
        return public.Point(
            id=f"{metric}-{i}", source=src, engine="vllm", model="llama-3.1-70b",
            machine="h100x8-nvlink", tp=4, metric=metric, statistic="mean",
            value=0.05 if metric == "tpot" else 0.5, concurrency=8, isl=1024, osl=1024,
        )  # fmt: skip

    tpot_pts = [_pt(i, "tpot") for i in range(6)]
    ttft_pts = [_pt(i, "ttft") for i in range(6)]
    r_tpot = np.array([-0.04, -0.02, -0.01, 0.01, 0.02, 0.04])
    r_ttft = np.array([-0.40, -0.25, -0.10, 0.10, 0.25, 0.40])
    # Single-metric group matches scalar MAD / sigma.
    s_only, w_only = public._metric_scales(tpot_pts, r_tpot, 3, robust=True)
    assert np.allclose(s_only, public._mad_scale(r_tpot))
    assert w_only is not None and np.allclose(w_only, public._huber_weights(r_tpot, s_only[0]))
    # Joint decode + TTFT scales each group independently so noisy TTFT does not inflate TPOT scale.
    s_joint, w_joint = public._metric_scales(
        tpot_pts + ttft_pts, np.concatenate([r_tpot, r_ttft]), 5, robust=True
    )
    assert np.allclose(s_joint[:6], public._mad_scale(r_tpot))
    assert np.allclose(s_joint[6:], public._mad_scale(r_ttft))
    assert float(s_joint[6]) > 4.0 * float(s_joint[0])
    assert w_joint is not None and w_joint.shape == (12,)


def test_joint_fit_recovers_decode_and_prefill_under_noisy_ttft() -> None:
    base = machine.load(ROOT / "machines" / "h100x8-nvlink.yaml").data
    sp = public.space(base, public.JOINT_PARAMS, engine="vllm")
    pr = public.Predictor(ROOT, base, sp)
    truth = np.array([0.78, 22e-6, 1.1e-3, 0.45, 0.025])
    pts: list[public.Point] = []
    # Synthetic multi-source TPOT (tight) + TTFT (with 20% alternating noise) points.
    configs = [
        ("s1", "llama-3.1-70b", 4, "fp8", 1, 1024, 1024),
        ("s1", "llama-3.1-70b", 4, "fp8", 4, 1024, 1024),
        ("s1", "llama-3.1-70b", 4, "fp8", 8, 1024, 1024),
        ("s1", "llama-3.1-70b", 4, "fp8", 16, 8192, 1024),
        ("s1", "llama-3.1-70b", 4, "fp8", 32, 1024, 1024),
        ("s1", "llama-3.1-70b", 4, "fp8", 64, 1024, 1024),
        ("s2", "llama-3.1-70b", 8, "fp8", 1, 1024, 1024),
        ("s2", "llama-3.1-70b", 8, "fp8", 4, 1024, 1024),
        ("s2", "llama-3.1-70b", 8, "fp8", 8, 8192, 1024),
        ("s2", "llama-3.1-70b", 8, "fp8", 16, 8192, 1024),
        ("s2", "llama-3.1-70b", 8, "fp8", 32, 1024, 1024),
        ("s2", "llama-3.1-70b", 8, "fp8", 64, 1024, 1024),
        ("s3", "llama-3.1-8b", 1, "fp8", 1, 1024, 1024),
        ("s3", "llama-3.1-8b", 1, "fp8", 4, 1024, 1024),
        ("s3", "llama-3.1-8b", 1, "fp8", 8, 1024, 1024),
        ("s3", "llama-3.1-8b", 1, "fp8", 16, 8192, 1024),
        ("s3", "llama-3.1-8b", 1, "fp8", 32, 1024, 1024),
        ("s3", "llama-3.1-8b", 1, "fp8", 64, 1024, 1024),
    ]
    for i, (src_id, model, tp, fmt, conc, isl, osl) in enumerate(configs):
        src = public.Source(
            f"https://example.test/{src_id}", "open-benchmark", "2026-12-17", "raw-file"
        )
        p_tpot = public.Point(
            id=f"tpot-{i}",
            source=src,
            engine="vllm",
            model=model,
            machine="h100x8-nvlink",
            tp=tp,
            weight_format=fmt,
            kv_format=fmt,
            metric="tpot",
            statistic="mean",
            value=1.0,
            concurrency=conc,
            isl=isl,
            osl=osl,
        )
        pts.append(replace(p_tpot, value=pr.predict(p_tpot, truth)))
        if conc <= public.TTFT_MAX_CONCURRENCY:
            p_ttft = replace(p_tpot, id=f"ttft-{i}", metric="ttft")
            noise = 1.20 if i % 2 == 0 else 1.0 / 1.20
            pts.append(replace(p_ttft, value=pr.predict(p_ttft, truth) * noise))
    fit = public.fit_points(
        ROOT, "h100x8-nvlink", pts, public.JOINT_PARAMS, robust=True, engine="vllm"
    )
    est = {e.name: e.value for e in fit.estimates}
    assert est["bw"] == pytest.approx(0.78, rel=0.05)
    assert est["hop"] == pytest.approx(22e-6, rel=0.10)
    assert est["prefill"] == pytest.approx(0.45, rel=0.10)
