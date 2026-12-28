"""Offline integrity checks for the Tesla T4 Colab Challenge 2 calibration run."""

import csv
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parents[2] / "experiments" / "t4_colab_calib"


def test_t4_fit_heldout_disjoint_and_exact_tokens() -> None:
    fit_pts = yaml.safe_load((HERE / "fit.yaml").read_text(encoding="utf-8"))["points"]
    ho_pts = yaml.safe_load((HERE / "heldout.yaml").read_text(encoding="utf-8"))["points"]
    assert len(fit_pts) == 9
    assert len(ho_pts) == 10
    fit_keys = {(p["model"], p["concurrency"], p["isl"], p["osl"]) for p in fit_pts}
    ho_keys = {(p["model"], p["concurrency"], p["isl"], p["osl"]) for p in ho_pts}
    assert fit_keys.isdisjoint(ho_keys)
    # Disjoint on BOTH concurrency and prompt length
    assert {p["concurrency"] for p in fit_pts}.isdisjoint({p["concurrency"] for p in ho_pts})
    assert {p["isl"] for p in fit_pts}.isdisjoint({p["isl"] for p in ho_pts})
    for csv_name in ("raw_fit.csv", "raw_heldout.csv", "raw_crossmodel.csv"):
        with (HERE / csv_name).open(encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        timed = [r for r in rows if r["phase"] == "timed"]
        assert timed
        for r in timed:
            assert int(r["prompt_tokens"]) == int(r["isl"])
            assert int(r["completion_tokens"]) == int(r["osl"])
