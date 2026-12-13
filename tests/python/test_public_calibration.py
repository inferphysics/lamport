"""Public calibration (``lamport calibrate public``): corpus, fit, file round trip."""

from __future__ import annotations

import itertools
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import yaml
from lamport import _core, machine, public
from lamport.cli import main

ROOT = Path(__file__).resolve().parents[2]
H100 = "h100x8-nvlink"
SRC = public.Source("https://example.org/run", "open-benchmark", "2026-01-01", "raw-file")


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
    for name in ("nim", "amd"):  # inferencemax.yaml is downloaded, not shipped
        assert public.load_corpus(corpus / f"{name}.yaml")
    cals = sorted((ROOT / "calibrations" / "public").glob("*.calib.yaml"))
    assert len(cals) >= 6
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
        r = public.resolve("public", key.split(".")[0])
        text = r.describe()
        if entry["ttft"] and entry["ttft"]["prefill_shipped"]:
            assert "TTFT (prefill calibrated)" in text and "serving overhead" in text
            doc = json.loads(_core.load_calibration(str(r.path))[0])
            assert "prefill" in doc["efficiency"]
        else:
            assert "TTFT: prefill left at the model's default" in text


def test_public_calibration_writes_layer_overhead_and_keeps_uncalibrated_bare(
    tmp_path: Path,
) -> None:
    """Public calibrations carry the GPU per-layer kernel overhead in ``calib-v1`` so the
    loaded file reproduces the fit, while ``Fit.uncalibrated`` still evaluates the bare model."""
    names = ("bw", "hop", "c0")
    pts = _synthetic(np.array([0.8, 1e-5, 5e-4]), names)
    f = public.fit_points(ROOT, H100, pts, names)
    base = machine.load(ROOT / "machines" / f"{H100}.yaml").data
    doc = public.to_calibration(f, base)
    assert doc["overhead_layer_s"]["value"] == pytest.approx(public.PUBLIC_LAYER_S)
    assert doc["overhead_layer_s"]["n"] == 0
    # Bare uncalibrated space uses DEFAULT_LAYER_S (5 us), strictly faster than PUBLIC_LAYER_S.
    unc_sp = public.space(base, ())
    unc_pr = public.Predictor(ROOT, base, unc_sp)
    cal_sp = public.space(base, names)
    cal_pr = public.Predictor(ROOT, base, cal_sp)
    assert unc_pr.predict(pts[0], unc_sp.start) == pytest.approx(f.uncalibrated[0], rel=1e-12)
    assert unc_pr.predict(pts[0], unc_sp.start) < cal_pr.predict(pts[0], cal_sp.start)
    out = tmp_path / "cal.yaml"
    public.write_calibration(doc, out)
    loaded = json.loads(_core.load_calibration(str(out))[0])
    assert loaded["overhead_layer_s"]["value"] == pytest.approx(public.PUBLIC_LAYER_S)


def test_cross_model_transfer_dense_to_moe_on_b200() -> None:
    """A calibration fitted to an 80-layer FP8 dense model at TP=1..8 must transfer to a
    36-layer MXFP4 MoE model without leaking per-layer launch overhead into ``c0``."""
    b200 = "b200x8-nvlink"
    base = machine.load(ROOT / "machines" / f"{b200}.yaml").data
    names = ("bw", "hop", "c0")
    sp = public.space(base, names)
    pr = public.Predictor(ROOT, base, sp)
    x_true = np.array([0.85, 1.0e-5, 2.0e-4])
    train, held = [], []
    i = 0
    for tp in (1, 2, 4, 8):
        for c in (4, 8, 16, 32, 64):
            src = public.Source(f"https://example.org/run{tp}", "open-benchmark", "", "raw-file")
            p_tr = _point(i, machine=b200, model="llama-3.1-70b", tp=tp, concurrency=c,
                          weight_format="fp8", source=src)  # fmt: skip
            train.append(replace(p_tr, value=pr.predict(p_tr, x_true)))
            i += 1
            p_te = _point(i, machine=b200, model="gpt-oss-120b", tp=tp, concurrency=c,
                          weight_format="bf16", expert_format="mxfp4", source=src)  # fmt: skip
            held.append(replace(p_te, value=pr.predict(p_te, x_true)))
            i += 1
    f = public.fit_points(ROOT, b200, train, names)
    x_fit = np.array([e.value for e in f.estimates])
    errs = [abs(pr.predict(p, x_fit) / p.value - 1) for p in held]
    assert float(np.median(errs)) < 0.05


def test_parameter_capped_at_upper_bound_stays_identified() -> None:
    """When ``bw`` converges at its 1.0 ceiling, projecting ``z`` keeps the inward Jacobian
    non-zero so ``bw`` remains identified with a tight lower confidence bound."""
    names = ("bw",)
    f = public.fit_points(ROOT, H100, _synthetic(np.array([1.0]), names), names)
    bw = f.estimates[0]
    assert bw.value == pytest.approx(1.0)
    assert bw.identified
    assert bw.lo > 0.85
