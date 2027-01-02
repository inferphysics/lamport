"""``lamport pd --decode-machine --target-rps`` (#228): the cheapest count of each machine for
a target request rate, against buying only one machine type."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import pytest
from lamport import disagg
from lamport.cli import main

ROOT = Path(__file__).resolve().parents[2]
H100X8 = ROOT / "machines" / "h100x8-nvlink.yaml"
SN40L8 = ROOT / "machines" / "sn40l-8.yaml"
LLAMA8 = ROOT / "models" / "llama-3.1-8b"
WORKLOAD = ROOT / "workloads" / "azure-code-2023.yaml"
RATES = (5.0, 40.0, 300.0)


@pytest.fixture(scope="module")
def hs() -> disagg.HeteroSizer:
    return disagg.HeteroSizer(LLAMA8, H100X8, SN40L8, WORKLOAD, link=(10e-6, 50e9),
                              ttft_target_s=0.3, tpot_target_s=0.02)  # fmt: skip


def _check(row: dict[str, Any], hs: disagg.HeteroSizer, cost: dict[str, float]) -> None:
    per_machine = {"prefill": hs.prefill.n, "decode": hs.decode.n}
    for kind in ("paired", "prefill_machine_only", "decode_machine_only"):
        o = row[kind]
        if o is None:
            continue
        assert o["requests_per_s"] >= row["requests_per_s"] * (1 - 1e-9)
        assert o["cost"] == pytest.approx(sum(cost[m] * k for m, k in o["machines"].items()))
        if kind == "paired":
            for role in ("prefill", "decode"):
                fit = per_machine[role] // o["pools"][role]["devices"]
                # Whole instances per copy, and no copy more than needed.
                assert o["instances"][role] <= o["machines"][role] * fit
                assert o["instances"][role] > (o["machines"][role] - 1) * fit
                assert (o["instances"][role] - 1) * o["pools"][role]["rate"] < row["requests_per_s"]
    priced = {k: row[k]["cost"] for k in ("paired", "prefill_machine_only",
                                          "decode_machine_only") if row[k]}  # fmt: skip
    assert row["cheapest"] == min(priced, key=lambda k: priced[k])


@pytest.mark.parametrize("decode_cost", [100.0, 1e6])
def test_cheapest_mix_follows_the_prices(hs: disagg.HeteroSizer, decode_cost: float) -> None:
    cost = {"prefill": 2400.0, "decode": decode_cost}
    rows = disagg.size_mix(hs, RATES, prefill_cost=cost["prefill"], decode_cost=decode_cost)
    assert [r["requests_per_s"] for r in rows] == list(RATES)
    for row in rows:
        _check(row, hs, cost)
    if decode_cost >= 1e6:  # the decode machine is too dear to buy at all
        assert all(r["cheapest"] == "prefill_machine_only" for r in rows)
    # More traffic never costs less.
    for kind in ("paired", "prefill_machine_only"):
        costs = [r[kind]["cost"] for r in rows if r[kind]]
        assert costs == sorted(costs)


def test_paired_wins_when_decode_machines_are_cheap(hs: disagg.HeteroSizer) -> None:
    rows = disagg.size_mix(hs, (300.0,), prefill_cost=1e6, decode_cost=1.0)
    row = rows[0]
    assert row["cheapest"] in {"paired", "decode_machine_only"}
    assert row["prefill_machine_only"]["cost"] >= 1e6


def test_copies_never_split_an_instance() -> None:
    assert disagg._copies(5, 2, 8) == math.ceil(5 / 4)
    assert disagg._copies(4, 2, 8) == 1
    assert disagg._copies(1, 16, 8) == 0  # can't fit at all


def _prices(tmp: Path, name: str, price: float, currency: str = "relative") -> str:
    p = tmp / f"{name}.yaml"
    p.write_text(f"schema: prices-v1\ndescription: test\ncurrency: {currency}\n"
                 f"per_device:\n  price: {price}\n"
                 "  source: {ref: test, confidence: assumed}\nprices: {}\n",
                 encoding="utf-8")  # fmt: skip
    return str(p)


def test_cli(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    base = ["pd", "--model", str(LLAMA8), "--machine", str(H100X8), "--workload", str(WORKLOAD),
            "--ttft-target-ms", "300", "--tpot-target-ms", "20",
            "--decode-machine", str(SN40L8), "--link-bytes-per-s", "50GB/s"]  # fmt: skip
    a, b = _prices(tmp_path, "a", 300), _prices(tmp_path, "b", 250)
    assert main([*base, "--target-rps", "5,40", "--prices", a, "--decode-prices", b]) == 0
    out = capsys.readouterr().out
    assert "at 5 req/s (cheapest:" in out and "at 40 req/s" in out
    assert main([*base, "--target-rps", "5"]) == 2
    assert "--decode-prices" in capsys.readouterr().err
    usd = _prices(tmp_path, "usd", 250, currency="USD")
    assert main([*base, "--target-rps", "5", "--prices", a, "--decode-prices", usd]) == 2
    assert "different currencies" in capsys.readouterr().err
    single = base[:-4]
    assert main([*single, "--target-rps", "5"]) == 2
    assert "needs --decode-machine" in capsys.readouterr().err


def test_cli_records_the_cheapest_mix(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """``--target-rps R --deployment FILE`` writes the cheapest layout at ``R`` as a
    ``deployment-v2`` record, with the machines it buys as pools (#281)."""
    import json  # noqa: PLC0415

    base = ["pd", "--model", str(LLAMA8), "--machine", str(H100X8), "--workload", str(WORKLOAD),
            "--ttft-target-ms", "300", "--tpot-target-ms", "20",
            "--decode-machine", str(SN40L8), "--link-bytes-per-s", "50GB/s"]  # fmt: skip
    prices = ["--prices", _prices(tmp_path, "a", 300), "--decode-prices", _prices(tmp_path, "b", 1)]
    out = tmp_path / "mix.json"
    assert main([*base, "--target-rps", "300", *prices, "--deployment", str(out)]) == 0
    assert "deployment-v2" in capsys.readouterr().out
    rec = json.loads(out.read_text())
    assert rec["schema"] == "deployment-v2"
    assert rec["prediction"]["requests_per_s"] >= 300 * (1 - 1e-9)
    assert sum(p["count"] for p in rec["pools"]) > 2  # several machines of a type
    assert main([*base, "--target-rps", "5,40", *prices, "--deployment", str(out)]) == 2
    assert "one --target-rps rate" in capsys.readouterr().err
    assert main([*base, "--target-rps", "5", *prices, "--deployment", str(out),
                 "--engine", "vllm"]) == 2  # fmt: skip
    assert "plan-only" in capsys.readouterr().err


def test_records_carry_cost_and_availability(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Decision 0018, step 5: a sized mix's record prices its pools and adds them up, and
    ``--available`` caps the machines a mix may buy (and is checked in the record)."""
    import copy  # noqa: PLC0415
    import json  # noqa: PLC0415

    from lamport import _core  # noqa: PLC0415

    base = ["pd", "--model", str(LLAMA8), "--machine", str(H100X8), "--workload", str(WORKLOAD),
            "--ttft-target-ms", "300", "--tpot-target-ms", "20",
            "--decode-machine", str(SN40L8), "--link-bytes-per-s", "50GB/s"]  # fmt: skip
    prices = ["--prices", _prices(tmp_path, "a", 300), "--decode-prices", _prices(tmp_path, "b", 1)]
    out = tmp_path / "mix.json"
    assert main([*base, "--target-rps", "300", *prices, "--deployment", str(out)]) == 0
    capsys.readouterr()
    rec = json.loads(out.read_text())
    total = sum(p["count"] * p["machine_cost"] for p in rec["pools"])
    assert rec["cost"]["total"] == pytest.approx(total)
    assert rec["cost"]["per_request_per_s"] == pytest.approx(
        total / rec["prediction"]["requests_per_s"])  # fmt: skip
    assert {p["currency"] for p in rec["pools"]} == {"relative"}

    # Too few machines: fewer copies than the cheapest layout needs changes or refuses it.
    most = max(p["count"] for p in rec["pools"])
    capped = tmp_path / "capped.json"
    code = main([*base, "--target-rps", "300", *prices, "--deployment", str(capped),
                 "--available", str(most - 1), "--decode-available", str(most - 1)])  # fmt: skip
    capsys.readouterr()
    if code == 0:
        got = json.loads(capped.read_text())
        assert all(p["count"] <= p["available"] == most - 1 for p in got["pools"])
    else:
        assert code == 2

    counts = {}
    for m in (H100X8, SN40L8):
        text, sha = _core.load_machine(str(m))
        counts[sha] = int(json.loads(text)["device_count"])

    def check(r: dict[str, Any]) -> None:
        _core.validate_deployment(json.dumps(r), json.dumps(counts))

    bad = copy.deepcopy(rec)
    bad["pools"][0]["available"] = bad["pools"][0]["count"] - 1
    with pytest.raises(ValueError, match="available"):
        check(bad)
    bad = copy.deepcopy(rec)
    bad["cost"]["total"] *= 2
    with pytest.raises(ValueError, match="isn't its pools'"):
        check(bad)
    bad = copy.deepcopy(rec)
    del bad["pools"][0]["machine_cost"]
    with pytest.raises(ValueError, match="every pool priced"):
        check(bad)


def test_cli_price_map_and_entry_price(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """``--price-map`` and ``--entry-price`` on two machines (#544, #547): the outer solve over
    both machines' layouts, with machine counts that don't depend on price."""
    import json  # noqa: PLC0415

    base = ["pd", "--model", str(LLAMA8), "--machine", str(H100X8), "--workload", str(WORKLOAD),
            "--ttft-target-ms", "300", "--tpot-target-ms", "20",
            "--decode-machine", str(SN40L8), "--link-bytes-per-s", "50GB/s"]  # fmt: skip
    prices = [
        "--prices",
        _prices(tmp_path, "a", 300),
        "--decode-prices",
        _prices(tmp_path, "b", 250),
    ]
    out = tmp_path / "price.json"
    assert main([*base, "--target-rps", "40", *prices, "--price-map", "decode=0:5000",
                 "--entry-price", "decode", "-o", str(out)]) == 0  # fmt: skip
    text = capsys.readouterr().out
    assert "cheapest fleet by decode machine price" in text and "decode entry price" in text
    m, e = json.loads(out.read_text())["mix"]["price"]
    assert m["certified"] and e["certified"] and m["pieces"]
    counts = [p["machines"]["decode"] for p in m["pieces"]]
    assert counts == sorted(counts, reverse=True)
    if e["entry_price"] is not None and e["entry_price"] < 5000:
        inside = [p["hi"] for p in m["pieces"] if p["machines"]["decode"] > 0]
        assert e["entry_price"] == pytest.approx(max(inside), rel=1e-9)
    assert main([*base, "--target-rps", "5,40", *prices, "--entry-price", "decode"]) == 2
    assert "one --target-rps rate" in capsys.readouterr().err
    assert main(["pd", "--model", str(LLAMA8), "--machine", str(H100X8), "--workload",
                 str(WORKLOAD), "--entry-price", "decode"]) == 2  # fmt: skip
    assert "--decode-machine" in capsys.readouterr().err
