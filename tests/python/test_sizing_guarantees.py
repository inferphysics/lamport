"""Sizing guarantees: confidence-level sizing over calibrated intervals and the exact frontier.

Each claim is checked against something independent of the code under test: published t
quantiles, the existing 95% bracket, a known-truth simulation through the Rust fit, and brute
force over every machine on the grid."""

from __future__ import annotations

import itertools
import json
import random
from pathlib import Path
from typing import Any

import pytest
import yaml
from lamport import _core, machine, report, sizing, tdist
from lamport.cli import main
from test_sizing import CORSAIR, GRID, KW, MODEL, PRICES, _h100_calibration

ROOT = Path(__file__).resolve().parents[2]
HOST = ROOT / "machines" / "h100-host.yaml"
LLAMA8 = ROOT / "models" / "llama-3.1-8b"
SRC = "{ref: test, confidence: assumed}"


def test_t_quantiles_match_published_tables() -> None:
    for p, df, want in [(0.975, 1, 12.706), (0.975, 10, 2.228), (0.975, 30, 2.042),
                        (0.995, 5, 4.032), (0.999, 2, 22.327), (0.9, 4, 1.533),
                        (0.95, 20, 1.725)]:  # fmt: skip
        assert tdist.quantile(p, df) == pytest.approx(want, abs=5e-4)
    assert tdist.quantile(0.025, 7) == pytest.approx(-tdist.quantile(0.975, 7))
    assert tdist.cdf(0.0, 3) == pytest.approx(0.5)
    for df in range(1, 31):  # the Rust table is the rounded exact quantile
        assert tdist.quantile(0.975, df) == pytest.approx(tdist.t975(df), abs=5e-4)
    with pytest.raises(ValueError):
        tdist.quantile(1.0, 3)


def test_confidence_rescales_the_stored_intervals(tmp_path: Path) -> None:
    """Four fitted values carry intervals (HBM bandwidth, decode efficiency, host c0 and c1);
    the per-layer overhead comes from one kind and has none. At joint confidence 0.9 each value
    sits at its one-sided 97.5% bound, which is the slow end of its 95% interval: the bracket's
    pessimistic calibration. Higher confidence moves the bound further."""
    calib = _h100_calibration(tmp_path, noise=0.08)
    m = machine.load(HOST).data
    cal90, b90 = sizing.load_confidence(calib, m, 0.9)
    assert b90.covered == ["tier_read_bytes_per_s.hbm", "efficiency.decode", "c0_s", "c1_s"]
    assert b90.assumed_exact == ["overhead_layer_s"]
    assert b90.per_value_level == pytest.approx(0.975)
    pess = sizing.load_calibration(calib, m, "pessimistic")
    # The stored interval used the Rust table's rounded quantile (3.182 at 3 degrees of freedom);
    # the bound here uses the exact one (3.1824), so it is a hair further out.
    assert cal90.tier_ratio["hbm"] == pytest.approx(pess.tier_ratio["hbm"], rel=1e-4)
    assert cal90.tier_ratio["hbm"] <= pess.tier_ratio["hbm"]
    assert cal90.efficiency == pytest.approx(pess.efficiency, rel=1e-4)
    assert json.loads(cal90.calib_json) == pytest.approx(json.loads(pess.calib_json), rel=1e-4)
    cal95, b95 = sizing.load_confidence(calib, m, 0.95)
    assert b95.per_value_level == pytest.approx(0.9875)
    assert cal95.tier_ratio["hbm"] < cal90.tier_ratio["hbm"]
    for bad in (0.0, 1.0, 1.5):
        with pytest.raises(ValueError, match="strictly between"):
            sizing.load_confidence(calib, m, bad)


def _measurements(kit: dict[str, Any], rng: random.Random, bw: float, eff: float,
                  sigma: float) -> dict[str, Any]:  # fmt: skip
    """Five bandwidth runs and four decode-layer runs with Gaussian timing noise."""
    m = dict(kit)
    m["bandwidth"] = [{"tier": "hbm", "bytes": 4e9,
                       "seconds": 4e9 / (bw * (1 + rng.gauss(0, sigma)))}
                      for _ in range(5)]  # fmt: skip
    m["layers"] = [{"kind": "decode", "flops": f, "peak_flops_per_s": 989.5e12,
                    "seconds": 6e-6 + f / (989.5e12 * eff) + rng.gauss(0, sigma * 1e-4)}
                   for f in (1e11, 5e11, 1e12, 4e12)]  # fmt: skip
    m["steps"], m["collectives"] = [], []
    return m


def test_confidence_bounds_cover_known_truth(tmp_path: Path) -> None:
    """Known-truth simulation through the real Rust fit: draw noisy measurements from a true
    bandwidth and efficiency, fit, and take the joint 90% bound. Both true values must be on
    the fast side of their bounds in at least 90% of trials (Bonferroni is conservative), and
    each one-sided 95% bound must cover its value about 95% of the time (the rescale is
    exact for Gaussian noise)."""
    kit_path = tmp_path / "kit.yaml"
    assert main(["calibrate", "kit", str(HOST), "-o", str(kit_path)]) == 0
    kit = yaml.safe_load(kit_path.read_text(encoding="utf-8"))
    m = machine.load(HOST).data
    bw, eff = 2.5e12, 0.6
    rng = random.Random(20261211)
    trials, joint, bw_ok, eff_ok = 400, 0, 0, 0
    measured, calib = tmp_path / "measured.yaml", tmp_path / "h100-host.calib.yaml"
    for _ in range(trials):
        measured.write_text(yaml.safe_dump(_measurements(kit, rng, bw, eff, 0.05)),
                            encoding="utf-8")  # fmt: skip
        calib.write_text(_core.calibrate_fit(str(measured)), encoding="utf-8")
        cal, b = sizing.load_confidence(calib, m, 0.9)
        assert b.covered == ["tier_read_bytes_per_s.hbm", "efficiency.decode"]
        got_bw = cal.tier_ratio["hbm"] * 3.35e12
        a, e = got_bw <= bw, cal.efficiency["decode"] <= eff
        bw_ok, eff_ok, joint = bw_ok + a, eff_ok + e, joint + (a and e)
    assert joint / trials >= 0.86  # 0.9 minus three Monte Carlo standard errors
    assert abs(bw_ok / trials - 0.95) < 0.035
    assert abs(eff_ok / trials - 0.95) < 0.035


def _hbm_prices(tmp_path: Path) -> sizing.PriceBook:
    prices = tmp_path / "p.yaml"
    prices.write_text(f"schema: prices-v1\ncurrency: x\nper_device: {{price: 100, source: {SRC}}}\n"
                      f"prices:\n  tier.hbm.read_bytes_per_s: {{price: 10, per: 1TB/s, "
                      f"source: {SRC}}}\n  tier.hbm.capacity_bytes: {{price: 0.5, per: 1GB, "
                      f"source: {SRC}}}\n", encoding="utf-8")  # fmt: skip
    return sizing.load_prices(prices)


H100_GRID = {
    "tier.hbm.read_bytes_per_s": [2e12, 3e12, 3.35e12, 4e12, 5e12, 8e12],
    "tier.hbm.capacity_bytes": [24e9, 40e9, 80e9],
}
H100_KW: dict[str, Any] = {"concurrency": 4, "context": 1024.0, "workers": 1}


Row = tuple[float, float, tuple[float, ...]]


def _h100_all(cal: sizing.SizingCalibration | None, prices: sizing.PriceBook) -> list[Row]:
    """(cost, TPOT, values) of every machine on H100_GRID, planned directly."""
    base = machine.load(HOST).data
    plan = json.dumps({"weight_format": "bf16", "kv_format": "bf16", "compute_format": None})
    state = json.dumps({"contexts": [1024.0] * 4})
    rows = []
    for values in itertools.product(*H100_GRID.values()):
        m = base
        for p, v in zip(H100_GRID, values, strict=True):
            m = sizing.vary(m, p, v)
        cm = _core.CostModel.from_machine_json(str(LLAMA8 / "config.json"),
                                               json.dumps(sizing.calibrate_machine(m, cal)),
                                               cal.calib_json if cal else "{}")  # fmt: skip
        best = json.loads(cm.search(plan, state, 1, [1], "hal", True, None, 0))["best"]
        tpot = float("inf") if best is None else best["step"]["tpot"]
        rows.append((sizing.machine_cost(m, prices), tpot, values))
    return rows


def test_cheapest_with_confidence_matches_brute_force(tmp_path: Path) -> None:
    calib = _h100_calibration(tmp_path, noise=0.08)
    prices = _hbm_prices(tmp_path)
    targets = [0.0075, 0.0065, 0.0055, 0.004, 1e-4]
    r = sizing.cheapest_with_confidence(LLAMA8, HOST, H100_GRID, prices, targets,
                                        calibration=calib, confidence=0.95, **H100_KW)  # fmt: skip
    assert r.warnings == []
    m = machine.load(HOST).data
    rob_cal, _ = sizing.load_confidence(calib, m, 0.95)
    est_rows = _h100_all(sizing.load_calibration(calib, m), prices)
    rob_rows = _h100_all(rob_cal, prices)
    dearer = 0
    for a in r.answers:
        t = a.tpot_target_s
        want_e = min((c for c, tp, _ in est_rows if tp <= t), default=None)
        want_r = min((c for c, tp, _ in rob_rows if tp <= t), default=None)
        assert (a.estimate is None) == (want_e is None)
        assert (a.robust is None) == (want_r is None)
        if a.robust is None:
            continue
        assert a.estimate is not None and a.premium is not None
        assert a.robust.cost == pytest.approx(want_r) and a.estimate.cost == pytest.approx(want_e)
        assert a.robust.tpot_s is not None and a.robust.tpot_s <= t
        assert a.robust.cost >= a.estimate.cost
        at = next(tp for _, tp, v in rob_rows if v == a.estimate.values)
        assert a.estimate_at_bound_s == pytest.approx(at)
        # The estimate's machine already meets the target at the bound iff it costs nothing extra.
        assert (at <= t) == (a.premium == pytest.approx(0.0))
        dearer += a.premium > 0
    assert dearer >= 1
    assert r.answers[-1].robust is None  # 0.1 ms is out of reach


def _pareto(rows: list[Row]) -> list[tuple[float, float]]:
    pts = sorted({(c, tp) for c, tp, _ in rows if tp != float("inf")})
    out: list[tuple[float, float]] = []
    for c, tp in pts:  # by cost, then TPOT: keep strictly faster than every cheaper point
        if not out or tp < out[-1][1]:
            if out and out[-1][0] == c:
                out.pop()
            out.append((c, tp))
    return out


def test_frontier_matches_brute_force() -> None:
    """Every Pareto-optimal (cost, TPOT) on the Corsair grid, no more, from fewer plans than
    the grid holds; each point is also the cheapest answer at its own TPOT."""
    prices = sizing.load_prices(PRICES)
    f = sizing.frontier(MODEL, CORSAIR, GRID, prices, workers=1, **KW)  # type: ignore[arg-type]
    assert f.warnings == [] and f.evaluated < f.grid_size
    base = machine.load(CORSAIR).data
    plan = json.dumps({"weight_format": "mxint4", "kv_format": "fp8", "compute_format": None})
    state = json.dumps({"contexts": [2048.0] * 4})
    rows = []
    for values in itertools.product(*GRID.values()):
        m = base
        for p, v in zip(GRID, values, strict=True):
            m = sizing.vary(m, p, v)
        cm = _core.CostModel.from_machine_json(str(MODEL / "config.json"), json.dumps(m))
        best = json.loads(cm.search(plan, state, int(m["device_count"]), [1], "hal", True,
                                    None, 0))["best"]  # fmt: skip
        rows.append((sizing.machine_cost(m, prices),
                     float("inf") if best is None else best["step"]["tpot"], values))  # fmt: skip
    want = _pareto(rows)
    got = [(p.point.cost, p.point.tpot_s) for p in f.points]
    assert len(got) == len(want) >= 3
    for (c, tp), (wc, wt) in zip(got, want, strict=True):
        assert c == pytest.approx(wc, rel=1e-12) and tp == pytest.approx(wt, rel=1e-12)
    for a, b in itertools.pairwise(f.points):
        assert b.point.cost > a.point.cost
        assert a.point.tpot_s is not None and b.point.tpot_s is not None
        assert b.point.tpot_s < a.point.tpot_s
        assert b.per_ms == pytest.approx((b.point.cost - a.point.cost)
                                         / ((a.point.tpot_s - b.point.tpot_s) * 1e3))  # fmt: skip
    assert f.points[0].per_ms is None
    tpots = [p.point.tpot_s for p in f.points if p.point.tpot_s is not None]
    r = sizing.cheapest(MODEL, CORSAIR, GRID, prices, tpots, workers=1, **KW)  # type: ignore[arg-type]
    by_target = {c.tpot_target_s: c.best for c in r.results}
    for fp in f.points:
        assert fp.point.tpot_s is not None
        hit = by_target[fp.point.tpot_s]
        assert hit is not None and hit.cost == pytest.approx(fp.point.cost, rel=1e-12)


def test_bracketed_frontier_flags_match_brute_force(tmp_path: Path) -> None:
    """A point is fragile at an interval end exactly when some machine on the grid is as cheap
    and at least as fast there (one strictly); its TPOT range brackets the estimate."""
    calib = _h100_calibration(tmp_path, noise=0.08)
    prices = _hbm_prices(tmp_path)
    f = sizing.frontier(LLAMA8, HOST, H100_GRID, prices, calibration=calib, bracket=True,
                        **H100_KW)  # fmt: skip
    assert f.bracket and f.warnings == [] and f.points
    m = machine.load(HOST).data
    est = _h100_all(sizing.load_calibration(calib, m), prices)
    want = _pareto(est)
    assert len(f.points) == len(want)
    for fp, (c, tp) in zip(f.points, want, strict=True):
        assert fp.point.cost == pytest.approx(c) and fp.point.tpot_s == pytest.approx(tp)
    bounds: tuple[sizing.Bound, ...] = ("pessimistic", "optimistic")
    ends = {b: _h100_all(sizing.load_calibration(calib, m, b), prices) for b in bounds}
    for fp in f.points:
        p = fp.point
        assert fp.pessimistic_tpot_s is not None and fp.optimistic_tpot_s is not None
        assert p.tpot_s is not None
        assert fp.pessimistic_tpot_s >= p.tpot_s >= fp.optimistic_tpot_s
        for b, rows in ends.items():
            mine = next(tp for _, tp, v in rows if v == p.values)
            dominated = any(c <= p.cost and tp <= mine and (c < p.cost or tp < mine)
                            for c, tp, _ in rows)  # fmt: skip
            assert (b in fp.fragile) == dominated
    with pytest.raises(ValueError, match="needs a calibration"):
        sizing.frontier(LLAMA8, HOST, H100_GRID, prices, bracket=True, **H100_KW)


def test_dominance_rule() -> None:
    """The fragility test: dominated means as cheap and as fast, one of them strictly."""

    def pt(cost: float, tpot: float | None) -> sizing.Point:
        return sizing.Point((cost,), cost, tpot, None, None)

    front = [pt(10, 5e-3), pt(20, 2e-3)]
    assert sizing._dominated(15, 6e-3, front)  # dearer and slower than the first
    assert sizing._dominated(10, 6e-3, front)  # as cheap, slower
    assert sizing._dominated(25, 2e-3, front)  # as fast, dearer
    assert not sizing._dominated(10, 5e-3, front)  # equal: not dominated
    assert not sizing._dominated(15, 3e-3, front)  # between the two
    assert not sizing._dominated(5, 1.0, front)  # cheapest of all
    assert sizing._dominated(30, float("inf"), [pt(10, None)]) is False  # no plan never dominates


def test_cli(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    calib = _h100_calibration(tmp_path, noise=0.08)
    _hbm_prices(tmp_path)
    prices = str(tmp_path / "p.yaml")
    base = ["size", "--model", str(LLAMA8), "--machine", str(HOST), "--prices", prices,
            "--concurrency", "4", "--context", "1024",
            "--vary", "tier.hbm.read_bytes_per_s=2TB/s,3TB/s,3.35TB/s,4TB/s,5TB/s,8TB/s",
            ]  # fmt: skip
    out = tmp_path / "conf.json"
    assert main([*base, "--tpot-target-ms", "6.5", "--calibration", str(calib),
                 "--confidence", "0.95", "-o", str(out)]) == 0  # fmt: skip
    text = capsys.readouterr().out
    assert "confidence >= 0.95" in text and "Bonferroni" in text
    assert "assumed exact (no interval): overhead_layer_s" in text
    assert "over the estimate's" in text and "at the bound" in text
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["bound"]["confidence"] == 0.95 and "prices_sha256" in data
    out = tmp_path / "front.json"
    assert main([*base, "--frontier", "--calibration", str(calib), "--bracket",
                 "-o", str(out)]) == 0  # fmt: skip
    text = capsys.readouterr().out
    assert "exact cost/TPOT frontier" in text and "per ms saved" in text
    assert "across the calibration's intervals" in text
    assert json.loads(out.read_text(encoding="utf-8"))["points"]
    plan = tmp_path / "plan.json"
    assert main(["plan", "--model", str(LLAMA8), "--machine", str(HOST), "--concurrency", "4",
                 "--context", "1024", "-o", str(plan)]) == 0  # fmt: skip
    text = report.build(plan, sizing_path=out, machine_path=HOST)
    assert "## Cost/TPOT frontier" in text and "Cost per ms saved" in text
    assert "Within the intervals" in text and "robust" in text
    text = report.build(plan, sizing_path=tmp_path / "conf.json", machine_path=HOST)
    assert "## Cheapest hardware meeting the targets with confidence ≥ 0.95" in text
    assert "Bonferroni" in text and "Assumed exact (no interval): overhead_layer_s" in text
    assert "misses it" in text or "meets it" in text
    for extra, msg in [
        (["--tpot-target-ms", "6.5", "--confidence", "0.95"], "--confidence needs --calibration"),
        (["--tpot-target-ms", "6.5", "--confidence", "0.95", "--calibration", str(calib),
          "--bracket"], "not both"),
        (["--frontier", "--tpot-target-ms", "6.5"], "--frontier takes no"),
        (["--frontier", "--bracket"], "--bracket needs --calibration"),
    ]:  # fmt: skip
        assert main([*base, *extra]) == 2
        assert msg in capsys.readouterr().err


def test_fast_side_bound_mirrors_the_slow_side(tmp_path: Path) -> None:
    """At joint confidence 0.9 with four intervals, the fast side is the optimistic end of each
    95% interval (up to the t table's rounding); efficiencies never exceed 1."""
    calib = _h100_calibration(tmp_path, noise=0.08)
    m = machine.load(HOST).data
    fast, _ = sizing.load_confidence(calib, m, 0.9, "fast")
    opt = sizing.load_calibration(calib, m, "optimistic")
    est = sizing.load_calibration(calib, m)
    assert fast.tier_ratio["hbm"] == pytest.approx(opt.tier_ratio["hbm"], rel=1e-4)
    assert fast.tier_ratio["hbm"] >= opt.tier_ratio["hbm"] > est.tier_ratio["hbm"]
    assert all(0 < e <= 1 for e in fast.efficiency.values())


@pytest.mark.parametrize("noise", [0.08, 0.01])
def test_certificate_matches_brute_force(tmp_path: Path, noise: float) -> None:
    """``lower`` is the brute-force cheapest machine meeting the target at the fast-side bound,
    so every cheaper machine misses there; the answer is certified exactly when that equals the
    robust cost. Wide intervals leave every target uncertified, narrow ones certify them."""
    calib = _h100_calibration(tmp_path, noise=noise)
    prices = _hbm_prices(tmp_path)
    targets = [0.0075, 0.0065, 0.0055, 0.004, 1e-4]
    r = sizing.cheapest_with_confidence(LLAMA8, HOST, H100_GRID, prices, targets,
                                        calibration=calib, confidence=0.95, **H100_KW)  # fmt: skip
    assert r.warnings == [] and r.joint == pytest.approx(0.9)
    fast, _ = sizing.load_confidence(calib, machine.load(HOST).data, 0.95, "fast")
    rows = _h100_all(fast, prices)
    for a in r.answers:
        want = min((c for c, tp, _ in rows if tp <= a.tpot_target_s), default=None)
        assert (a.lower is None) == (want is None)
        if a.lower is None:
            assert a.robust is None and not a.certified  # a certificate of infeasibility
            continue
        assert a.lower.cost == pytest.approx(want)
        assert all(tp > a.tpot_target_s for c, tp, _ in rows if c < a.lower.cost)
        assert a.robust is not None and a.robust.cost >= a.lower.cost
        assert a.certified == (a.robust.cost == pytest.approx(a.lower.cost))
    reached = [a for a in r.answers if a.robust is not None]
    assert len(reached) == 4
    certified = [a.certified for a in reached]
    assert all(certified) if noise == 0.01 else not any(certified)


def _floor_checks(inv_plan: Any, f: sizing.Floor, at: Any, target: float, tol: float) -> None:
    assert f.above is not None and f.meets is not None
    assert f.meets / f.above <= 1 + tol * 1.0001
    assert inv_plan(at(f.above)) > target  # misses just below the floor ...
    assert inv_plan(at(f.meets)) <= target  # ... and meets at the reported value


def test_floors_are_sound_on_and_off_the_grid(tmp_path: Path) -> None:
    """Each floor's bracket holds when planned directly; every machine on a finer grid, off
    the original one, with less than the floor misses the target; the cheapest machine's slack
    is consistent with the floor; workers don't change the bracket beyond the tolerance."""
    prices = _hbm_prices(tmp_path)
    target, tol = 0.0065, 1e-3
    res = sizing.floors(LLAMA8, HOST, H100_GRID, prices, [target], rel_tol=tol,
                        machines={target: (3.35e12, 24e9)}, **H100_KW)  # fmt: skip
    (r,) = res
    assert r.warnings == [] and r.machine == (3.35e12, 24e9)
    by = {f.param: f for f in r.floors}
    bw, cap = by["tier.hbm.read_bytes_per_s"], by["tier.hbm.capacity_bytes"]
    st = sizing._setup(LLAMA8, HOST, concurrency=4, context=1024.0, weight_format="bf16",
                       kv_format="bf16", compute_format=None, expert_format=None,
                       state_format=None, lora=None, ttft_target_s=None, prompt_tokens=None,
                       workers=1)  # fmt: skip
    inv = sizing._inverse(st, H100_GRID, prices, groups=(1,), mode="hal", cal=None)

    def tpot(v: tuple[float, ...]) -> float:
        t = inv.plan_at(v).tpot_s
        return float("inf") if t is None else t

    _floor_checks(tpot, bw, lambda x: (x, 80e9), target, tol)
    _floor_checks(tpot, cap, lambda x: (8e12, x), target, tol)
    # Off the grid: a finer sweep below the floor never meets the target, even with the other
    # parameter at its largest value.
    for x in (bw.above * 0.999, bw.above * 0.95, 2.5e12, 3.0e12):  # type: ignore[operator]
        if x < bw.above:  # type: ignore[operator]
            assert tpot((x, 80e9)) > target
    # Slack at (3.35 TB/s, 24 GB): bandwidth can shrink to just above its own threshold, which
    # can't be below the floor (fewer resources elsewhere only raise it).
    sl = {f.param: f for f in r.slack}
    s_bw = sl["tier.hbm.read_bytes_per_s"]
    assert s_bw.own == 3.35e12 and s_bw.above is not None and s_bw.meets is not None
    assert s_bw.meets >= bw.above  # type: ignore[operator]
    assert tpot((s_bw.above, 24e9)) > target >= tpot((s_bw.meets, 24e9))
    many = sizing.floors(LLAMA8, HOST, H100_GRID, prices, [target], rel_tol=tol,
                         **(H100_KW | {"workers": 4}))  # fmt: skip
    bw4 = next(f for f in many[0].floors if f.param == "tier.hbm.read_bytes_per_s")
    assert bw4.above is not None and bw4.meets is not None
    assert bw.above < bw4.meets and bw4.above < bw.meets  # type: ignore[operator]
    inv.close()


def test_floor_search_stays_within_the_machine_file_rules(tmp_path: Path) -> None:
    """A loose target is met down to the least bandwidth the machine file allows: HBM must stay
    faster than the 50 GB/s host tier, so the search stops just above it instead of failing."""
    prices = _hbm_prices(tmp_path)
    (r,) = sizing.floors(LLAMA8, HOST, H100_GRID, prices, [10.0], **H100_KW)
    bw = next(f for f in r.floors if f.param == "tier.hbm.read_bytes_per_s")
    assert bw.above is None and bw.meets is not None
    host = next(t for t in machine.load(HOST).data["device"]["tiers"] if t["name"] == "host")
    host_bw = sizing._tier_nominal_bw(machine.load(HOST).data, host)
    assert host_bw < bw.meets <= host_bw * 1.001
    (r,) = sizing.floors(LLAMA8, HOST, H100_GRID, prices, [1e-5], **H100_KW)
    assert all(f.above is None and f.meets is None for f in r.floors)  # out of reach
    with pytest.raises(ValueError, match="needs a calibration"):
        sizing.floors(LLAMA8, HOST, H100_GRID, prices, [1.0], confidence=0.9, **H100_KW)


def test_cli_certificate_and_floors(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    calib = _h100_calibration(tmp_path, noise=0.01)
    _hbm_prices(tmp_path)
    base = ["size", "--model", str(LLAMA8), "--machine", str(HOST),
            "--prices", str(tmp_path / "p.yaml"), "--concurrency", "4", "--context", "1024",
            "--tpot-target-ms", "6.5", "--floors",
            "--vary", "tier.hbm.read_bytes_per_s=2TB/s,3TB/s,3.35TB/s,4TB/s,5TB/s,8TB/s",
            "--vary", "tier.hbm.capacity_bytes=24GB,40GB,80GB"]  # fmt: skip
    out = tmp_path / "conf.json"
    assert main([*base, "--calibration", str(calib), "--confidence", "0.95", "-o", str(out)]) == 0
    text = capsys.readouterr().out
    assert "certificate: with confidence >= 0.9, this is the cheapest machine" in text
    assert "necessary floors" in text and "with confidence >= 0.95" in text
    assert "needs more than" in text
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["floors"][0]["confidence"] == 0.95 and data["answers"][0]["certified"]
    plain = tmp_path / "plain.json"
    assert main([*base, "-o", str(plain)]) == 0
    text = capsys.readouterr().out
    assert "slack at the cheapest machine" in text
    plan = tmp_path / "plan.json"
    assert main(["plan", "--model", str(LLAMA8), "--machine", str(HOST), "--concurrency", "4",
                 "--context", "1024", "-o", str(plan)]) == 0  # fmt: skip
    md = report.build(plan, sizing_path=plain, machine_path=HOST)
    assert "### Necessary floors" in md and "TB/s" in md.split("### Necessary floors")[1]
    md = report.build(plan, sizing_path=out, machine_path=HOST)
    assert "certified (confidence ≥ 0.9)" in md and "### Necessary floors" in md
    no_target = [a for a in base if a not in ("--tpot-target-ms", "6.5")]
    assert main([*no_target, "--frontier"]) == 2
    assert "--floors goes with --tpot-target-ms" in capsys.readouterr().err
