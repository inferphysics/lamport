"""Pre-silicon sizing: parameter paths, monotonic physics, CLI."""

from __future__ import annotations

from itertools import pairwise
from pathlib import Path

import pytest
from lamport import machine, sizing
from lamport.cli import main

ROOT = Path(__file__).resolve().parents[2]
CORSAIR = ROOT / "machines" / "corsair-2card-bridged.yaml"
MODEL = ROOT / "models" / "llama-3.1-8b"


def test_vary_paths_and_units() -> None:
    m = machine.load(CORSAIR).data
    v = sizing.vary(m, "tier.sram.capacity_bytes", sizing.parse_value("x.capacity_bytes", "500MB"))
    assert next(t for t in v["device"]["tiers"] if t["name"] == "sram")["capacity_bytes"] == 5e8
    assert "vendor_totals" not in v and "vendor_totals" in m
    v = sizing.vary(m, "level.bridge.hop_ns", 100.0)
    assert next(lv for lv in v["topology"] if lv["level"] == "bridge")["hop_ns"] == 100.0
    with pytest.raises(ValueError, match="unknown tier"):
        sizing.vary(m, "tier.hbm.capacity_bytes", 1.0)
    with pytest.raises(ValueError):
        sizing.parse_value("tier.sram.capacity_bytes", "5Mb")


def test_more_sram_is_never_slower() -> None:
    rows = sizing.size(
        MODEL, CORSAIR, "tier.sram.capacity_bytes", [125e6, 250e6, 500e6, 1e9],
        concurrency=1, context=4096, weight_format="mxint4", kv_format="fp8",
    )  # fmt: skip
    tpots = [r.tpot_s for r in rows]
    assert all(r.feasible for r in rows)
    assert all(a is not None and b is not None and b <= a * (1 + 1e-9) for a, b in pairwise(tpots))


def test_cli(capsys: pytest.CaptureFixture[str]) -> None:
    code = main([
        "size", "--model", str(MODEL), "--machine", str(CORSAIR),
        "--vary", "level.bridge.bytes_per_s=32GB/s,64GB/s,128GB/s",
        "--concurrency", "1", "--context", "4096", "--weights", "mxint4", "--kv", "fp8",
    ])  # fmt: skip
    assert code == 0
    out = capsys.readouterr().out
    assert "128GB/s" in out and "ms/token" in out


PRICES = ROOT / "prices" / "illustrative-relative.yaml"
GRID = {
    "tier.sram.capacity_bytes": [62.5e6, 250e6, 1e9],
    "tier.lpddr.read_bytes_per_s": [25e9, 50e9, 200e9],
    "level.bridge.devices": [1.0, 2.0],
}
KW = {"concurrency": 4, "context": 2048.0, "weight_format": "mxint4", "kv_format": "fp8"}


def _brute(
    targets: list[float], ttft: tuple[float, int] | None = None
) -> dict[float, tuple[float, tuple[float, ...]] | None]:
    """Plan every machine on GRID directly and take the cheapest meeting each target."""
    import itertools  # noqa: PLC0415
    import json  # noqa: PLC0415

    from lamport import _core  # noqa: PLC0415

    base = machine.load(CORSAIR).data
    prices = sizing.load_prices(PRICES)
    plan = json.dumps({"weight_format": "mxint4", "kv_format": "fp8", "compute_format": None})
    state = json.dumps({"contexts": [2048.0] * 4})
    rows = []
    for values in itertools.product(*GRID.values()):
        m = base
        for p, v in zip(GRID, values, strict=True):
            m = sizing.vary(m, p, v)
        cm = _core.CostModel.from_machine_json(str(MODEL / "config.json"), json.dumps(m))
        limit, prompt = ttft if ttft else (None, 0)
        best = json.loads(
            cm.search(plan, state, int(m["device_count"]), [1], "hal", True, limit, prompt)
        )["best"]
        tpot = float("inf") if best is None else best["step"]["tpot"]
        rows.append((sizing.machine_cost(m, prices), values, tpot))
    out: dict[float, tuple[float, tuple[float, ...]] | None] = {}
    for t in targets:
        ok = sorted((c, v) for c, v, tp in rows if tp <= t)
        out[t] = ok[0] if ok else None
    return out


def test_cheapest_matches_brute_force() -> None:
    """The cost-ordered search with pruning returns the brute-force optimum on every target,
    plans fewer machines than the grid holds, and every one-step-cheaper neighbour misses."""
    targets = [0.05, 0.02, 0.01, 0.005, 1e-4]
    prices = sizing.load_prices(PRICES)
    r = sizing.cheapest(MODEL, CORSAIR, GRID, prices, targets, workers=1, **KW)  # type: ignore[arg-type]
    brute = _brute(targets)
    assert r.warnings == []
    assert r.grid_size == 18 and r.evaluated < r.grid_size
    reached = 0
    for c in r.results:
        want = brute[c.tpot_target_s]
        if want is None:
            assert c.best is None
            continue
        reached += 1
        assert c.best is not None and c.best.tpot_s is not None
        assert c.best.cost == pytest.approx(want[0], rel=1e-12)
        assert c.best.tpot_s <= c.tpot_target_s
        downs = [s for s in c.steps if s.direction == "down"]
        assert all(s.binding and s.cost_delta < 0 for s in downs)
        assert {s.param for s in downs} == set(GRID) - set(c.at_floor)
    assert reached >= 3  # the targets span the grid
    assert brute[1e-4] is None


def test_unreachable_target_plans_only_the_largest_machines() -> None:
    prices = sizing.load_prices(PRICES)
    r = sizing.cheapest(MODEL, CORSAIR, GRID, prices, [1e-6], workers=1, **KW)  # type: ignore[arg-type]
    assert r.results[0].best is None
    assert r.evaluated == len(GRID["level.bridge.devices"])  # one per device count


def test_device_count_parameter() -> None:
    m = machine.load(CORSAIR).data
    v = sizing.vary(m, "level.bridge.devices", 4.0)
    assert v["device_count"] == 32 and m["device_count"] == 16
    assert sizing.value_of(v, "level.bridge.devices") == 4.0
    assert sizing.parse_value("level.bridge.devices", "3") == 3.0
    with pytest.raises(ValueError):
        sizing.parse_value("level.bridge.devices", "0")
    prices = sizing.load_prices(PRICES)
    assert sizing.machine_cost(v, prices) == pytest.approx(2 * sizing.machine_cost(m, prices))


def test_inverse_inputs_are_checked(tmp_path: Path) -> None:
    prices = sizing.load_prices(PRICES)
    for unpriced in ("tier.sram.read_bytes_per_s", "peak.mxint4"):
        with pytest.raises(ValueError, match="no positive price"):
            sizing.cheapest(MODEL, CORSAIR, {unpriced: [1e9]}, prices, [1.0], **KW)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="inverse search varies"):
        sizing.cheapest(MODEL, CORSAIR, {"level.bridge.hop_ns": [100.0]}, prices, [1.0],
                        **KW)  # type: ignore[arg-type]  # fmt: skip
    bad = tmp_path / "p.yaml"
    src = "{ref: a, confidence: assumed}"
    bad.write_text(f"schema: prices-v1\ncurrency: x\nprices:\n  tier.hbm.capacity_bytes: "
                   f"{{price: 1, per: 1GB, source: {src}}}\n")  # fmt: skip
    with pytest.raises(ValueError, match="unknown tier"):
        sizing.cheapest(MODEL, CORSAIR, {"level.bridge.devices": [1.0]},
                        sizing.load_prices(bad), [1.0], **KW)  # type: ignore[arg-type]  # fmt: skip
    bad.write_text(f"schema: prices-v1\ncurrency: x\nprices:\n  level.bridge.devices: "
                   f"{{price: 1, per: '1', source: {src}}}\n")  # fmt: skip
    with pytest.raises(ValueError, match="only capacities"):
        sizing.load_prices(bad)


def test_cli_inverse(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out = tmp_path / "inv.json"
    code = main([
        "size", "--model", str(MODEL), "--machine", str(CORSAIR), "--prices", str(PRICES),
        "--tpot-target-ms", "20,1e-3", "--vary", "tier.sram.capacity_bytes=62.5MB,250MB,1GB",
        "--vary", "level.bridge.devices=1,2", "--concurrency", "4", "--context", "2048",
        "--weights", "mxint4", "--kv", "fp8", "-o", str(out),
    ])  # fmt: skip
    text = capsys.readouterr().out
    assert code == 0
    assert "cheapest machine on a grid of 6" in text and "binding" in text
    assert "no machine on the grid meets it" in text
    assert out.exists() and '"prices_sha256"' in out.read_text()
    code = main([
        "size", "--model", str(MODEL), "--machine", str(CORSAIR), "--tpot-target-ms", "20",
        "--vary", "level.bridge.devices=1,2", "--concurrency", "4", "--context", "2048",
    ])  # fmt: skip
    assert code != 0 and "together" in capsys.readouterr().err


def test_cheapest_with_a_ttft_target_matches_brute_force() -> None:
    """With a TTFT target every answer meets both targets and equals brute force; a tight TTFT
    target makes some TPOT target dearer than without it."""
    targets = [0.05, 0.02, 0.01]
    prices = sizing.load_prices(PRICES)
    free = sizing.cheapest(MODEL, CORSAIR, GRID, prices, targets, **KW)  # type: ignore[arg-type]
    base_ttft = [c.best for c in free.results if c.best is not None]
    assert base_ttft
    # TTFT of each unconstrained answer, then a limit below the largest of them.
    import json  # noqa: PLC0415

    from lamport import _core  # noqa: PLC0415

    plan = json.dumps({"weight_format": "mxint4", "kv_format": "fp8", "compute_format": None})
    state = json.dumps({"contexts": [2048.0] * 4})
    ttfts = []
    for b in base_ttft:
        m = machine.load(CORSAIR).data
        for p, v in zip(GRID, b.values, strict=True):
            m = sizing.vary(m, p, v)
        cm = _core.CostModel.from_machine_json(str(MODEL / "config.json"), json.dumps(m))
        r = json.loads(cm.search(plan, state, int(m["device_count"]), [1], "hal", True, 1e9, 8192))
        ttfts.append(r["best"]["ttft_s"])
    limit = 0.9 * max(ttfts)
    r = sizing.cheapest(MODEL, CORSAIR, GRID, prices, targets, ttft_target_s=limit,
                        prompt_tokens=8192, **KW)  # type: ignore[arg-type]  # fmt: skip
    brute = _brute(targets, (limit, 8192))
    assert r.warnings == [] and r.ttft_target_s == limit and r.prompt_tokens == 8192
    dearer = False
    for c, f in zip(r.results, free.results, strict=True):
        want = brute[c.tpot_target_s]
        if want is None:
            assert c.best is None
            continue
        assert c.best is not None and c.best.ttft_s is not None and c.best.tpot_s is not None
        assert c.best.cost == pytest.approx(want[0], rel=1e-12)
        assert c.best.ttft_s <= limit and c.best.tpot_s <= c.tpot_target_s
        assert f.best is not None and c.best.cost >= f.best.cost
        dearer |= c.best.cost > f.best.cost
    assert dearer or any(c.best is None for c in r.results)


def test_parallel_search_gives_the_same_answers() -> None:
    """Planning several machines at a time changes how many are planned, never the answer."""
    targets = [0.05, 0.02, 0.01, 0.005, 1e-4]
    prices = sizing.load_prices(PRICES)
    one = sizing.cheapest(MODEL, CORSAIR, GRID, prices, targets, workers=1, **KW)  # type: ignore[arg-type]
    many = sizing.cheapest(MODEL, CORSAIR, GRID, prices, targets, workers=4, **KW)  # type: ignore[arg-type]
    assert many.warnings == []
    for a, b in zip(one.results, many.results, strict=True):
        assert (a.best is None) == (b.best is None)
        if a.best is not None and b.best is not None:
            assert a.best.values == b.best.values and a.best.cost == b.best.cost
            assert a.best.tpot_s == b.best.tpot_s
        assert [(s.param, s.direction, s.binding) for s in a.steps] == [
            (s.param, s.direction, s.binding) for s in b.steps
        ]


HOST = ROOT / "machines" / "h100-host.yaml"
LLAMA8 = ROOT / "models" / "llama-3.1-8b"


def _h100_calibration(tmp_path: Path, noise: float = 0.0) -> Path:
    """HBM measured at 2.5 TB/s (datasheet 3.35) and decode efficiency 0.6; ``noise`` spreads
    the bandwidth measurements so the fit has a real interval."""
    import yaml  # noqa: PLC0415

    kit = tmp_path / "kit.yaml"
    assert main(["calibrate", "kit", str(HOST), "-o", str(kit)]) == 0
    m = yaml.safe_load(kit.read_text(encoding="utf-8"))
    spread = (1 - noise, 1 + noise, 1 - noise / 2, 1 + noise / 2)
    m["bandwidth"] = [{"tier": "hbm", "bytes": b, "seconds": b / 2.5e12 * f}
                      for b, f in zip((1e9, 2e9, 4e9, 8e9), spread, strict=True)]  # fmt: skip
    m["layers"] = [{"kind": "decode", "flops": f, "peak_flops_per_s": 989.5e12,
                    "seconds": 6e-6 + f / (989.5e12 * 0.6)}
                   for f in (1e11, 1e12, 4e12)]  # fmt: skip
    m["steps"] = [{"batch": b, "seconds": 0.005 + 4e-6 * b, "predicted_device_seconds": 0.005}
                  for b in (1, 4, 16)]  # fmt: skip
    m["collectives"] = []
    measured, calib = tmp_path / "measured.yaml", tmp_path / "h100-host.calib.yaml"
    measured.write_text(yaml.safe_dump(m), encoding="utf-8")
    assert main(["calibrate", "fit", str(measured), "-o", str(calib)]) == 0
    return calib


def test_calibrated_sizing_matches_calibrated_planning(tmp_path: Path) -> None:
    import json  # noqa: PLC0415

    from lamport import _core  # noqa: PLC0415

    calib = _h100_calibration(tmp_path)
    plan = json.dumps({"weight_format": "bf16", "kv_format": "bf16", "compute_format": None})
    state = json.dumps({"contexts": [1024.0] * 4})
    rust = _core.CostModel(str(LLAMA8 / "config.json"), str(HOST), "{}", str(calib))
    want = json.loads(rust.search(plan, state, 1, [1], "hal"))["best"]["step"]["tpot"]
    rows = sizing.size(LLAMA8, HOST, "tier.hbm.capacity_bytes", [80e9], concurrency=4,
                       context=1024, calibration=calib)  # fmt: skip
    assert rows[0].tpot_s == pytest.approx(want, rel=1e-12)
    plain = sizing.size(LLAMA8, HOST, "tier.hbm.capacity_bytes", [80e9], concurrency=4,
                        context=1024)  # fmt: skip
    assert plain[0].tpot_s is not None and rows[0].tpot_s is not None
    assert 1.2 < rows[0].tpot_s / plain[0].tpot_s < 1.4  # memory-bound: about 3.35 / 2.5


def test_calibration_carries_over_as_a_fraction_of_nominal(tmp_path: Path) -> None:
    m = machine.load(HOST).data
    cal = sizing.load_calibration(_h100_calibration(tmp_path), m)
    assert cal.tier_ratio["hbm"] == pytest.approx(2.5e12 / 3.35e12)
    faster = sizing.vary(m, "tier.hbm.read_bytes_per_s", 6.7e12)
    tiers = {t["name"]: t for t in sizing.calibrate_machine(faster, cal)["device"]["tiers"]}
    assert tiers["hbm"]["read_bytes_per_s"] == pytest.approx(6.7e12 * 2.5 / 3.35)
    assert sizing.calibrate_machine(faster, cal)["device"]["compute"]["efficiency"]["decode"] == (
        pytest.approx(0.6)
    )
    assert "read_bytes_per_s" not in next(t for t in faster["device"]["tiers"]
                                          if t["name"] == "hbm")  # fmt: skip
    with pytest.raises(ValueError, match="calibration is for"):
        sizing.load_calibration(_h100_calibration(tmp_path), machine.load(CORSAIR).data)


def test_calibrated_inverse_sizing_is_never_cheaper_when_slower(tmp_path: Path) -> None:
    calib = _h100_calibration(tmp_path)
    prices = tmp_path / "p.yaml"
    src = "{ref: test, confidence: assumed}"
    prices.write_text(f"schema: prices-v1\ncurrency: x\nper_device: {{price: 100, source: {src}}}\n"
                      f"prices:\n  tier.hbm.read_bytes_per_s: {{price: 10, per: 1TB/s, "
                      f"source: {src}}}\n", encoding="utf-8")  # fmt: skip
    book = sizing.load_prices(prices)
    grid = {"tier.hbm.read_bytes_per_s": [2e12, 3.35e12, 5e12, 8e12]}
    kw = {"concurrency": 4, "context": 1024.0, "workers": 1}
    plain = sizing.cheapest(LLAMA8, HOST, grid, book, [0.006], **kw)  # type: ignore[arg-type]
    cal = sizing.cheapest(LLAMA8, HOST, grid, book, [0.006], calibration=calib, **kw)  # type: ignore[arg-type]
    assert cal.calibration_sha256 is not None and plain.calibration_sha256 is None
    a, b = plain.results[0].best, cal.results[0].best
    assert a is not None and b is not None and b.cost > a.cost  # 75% of nominal needs more
    assert b.tpot_s is not None and b.tpot_s <= 0.006


HBM_GRID = "2TB/s,3TB/s,3.35TB/s,4TB/s,5TB/s,8TB/s"


def test_calibration_bracket_orders_the_answers(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Pessimistic interval ends can only make the cheapest machine dearer, optimistic cheaper."""
    calib = _h100_calibration(tmp_path, noise=0.08)
    m = machine.load(HOST).data
    lo = sizing.load_calibration(calib, m, "pessimistic").tier_ratio["hbm"]
    mid = sizing.load_calibration(calib, m).tier_ratio["hbm"]
    hi = sizing.load_calibration(calib, m, "optimistic").tier_ratio["hbm"]
    assert lo < mid < hi
    prices = tmp_path / "p.yaml"
    src = "{ref: test, confidence: assumed}"
    prices.write_text(f"schema: prices-v1\ncurrency: x\nper_device: {{price: 100, source: {src}}}\n"
                      f"prices:\n  tier.hbm.read_bytes_per_s: {{price: 10, per: 1TB/s, "
                      f"source: {src}}}\n", encoding="utf-8")  # fmt: skip
    book = sizing.load_prices(prices)
    grid = {"tier.hbm.read_bytes_per_s": [2e12, 3e12, 3.35e12, 4e12, 5e12, 8e12]}
    kw = {"concurrency": 4, "context": 1024.0, "workers": 1, "calibration": calib}
    targets = [0.0065, 0.0055]
    res = {b: sizing.cheapest(LLAMA8, HOST, grid, book, targets, calibration_bound=b, **kw)  # type: ignore[arg-type]
           for b in ("pessimistic", "value", "optimistic")}  # fmt: skip
    for i in range(len(targets)):
        costs = [res[b].results[i].best for b in ("pessimistic", "value", "optimistic")]
        assert all(c is not None for c in costs)
        p_, v_, o_ = (c.cost for c in costs if c is not None)
        assert p_ >= v_ >= o_
    assert main(["size", "--model", str(LLAMA8), "--machine", str(HOST), "--prices", str(prices),
                 "--tpot-target-ms", "6.5", "--concurrency", "4", "--context", "1024",
                 "--calibration", str(calib), "--bracket",
                 "--vary", "tier.hbm.read_bytes_per_s=" + HBM_GRID]) == 0  # fmt: skip
    out = capsys.readouterr().out
    assert "calibration bracket" in out and "pessimistic [" in out
    assert main(["size", "--model", str(LLAMA8), "--machine", str(HOST), "--prices", str(prices),
                 "--tpot-target-ms", "6.5", "--concurrency", "4", "--context", "1024", "--bracket",
                 "--vary", "tier.hbm.read_bytes_per_s=2TB/s,3TB/s"]) == 2  # fmt: skip
    assert "needs --calibration" in capsys.readouterr().err


def test_design_cuts_rule_out_machines_and_change_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    """#548: a machine whose TPOT floor (the placement relaxation over every split) misses the
    target is ruled out without planning. The frontier and the cheapest answers are the same
    as with every machine planned, with fewer plans."""
    prices = sizing.load_prices(PRICES)
    targets = [0.05, 0.02, 0.01, 0.005, 1e-4]
    on_f = sizing.frontier(MODEL, CORSAIR, GRID, prices, workers=1, **KW)  # type: ignore[arg-type]
    on_c = sizing.cheapest(MODEL, CORSAIR, GRID, prices, targets, workers=1, **KW)  # type: ignore[arg-type]
    monkeypatch.setenv("LAMPORT_DESIGN_CUTS", "0")
    off_f = sizing.frontier(MODEL, CORSAIR, GRID, prices, workers=1, **KW)  # type: ignore[arg-type]
    off_c = sizing.cheapest(MODEL, CORSAIR, GRID, prices, targets, workers=1, **KW)  # type: ignore[arg-type]
    assert on_f.cut > 0 and off_f.cut == 0 and on_f.evaluated < off_f.evaluated
    assert [p.point for p in on_f.points] == [p.point for p in off_f.points]
    assert [(c.tpot_target_s, c.best) for c in on_c.results] == [
        (c.tpot_target_s, c.best) for c in off_c.results
    ]
    assert on_f.warnings == off_f.warnings == []
