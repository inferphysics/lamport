"""Run the entire evidence chain on CPU, including a separate standard-library calculation."""

import json
import subprocess
import sys
from statistics import median

import pytest
from audit import closed, diagnostic, frozen
from design import HERE
from figure import render


@pytest.fixture(scope="module")
def standalone():
    raw = subprocess.check_output([sys.executable, HERE / "independent.py", HERE])
    return json.loads(raw)


def test_every_cli_file(standalone):
    measured = closed(HERE, frozen(HERE))
    for row, independent in zip(measured["pairs"], standalone["throughput"], strict=True):
        assert [row["ratio"], *row["published_ci95"]] == pytest.approx(independent, abs=1e-10)


def test_all_interactions(standalone):
    clock = diagnostic(HERE)
    other = standalone["clock"]
    result = clock["assessment"]
    assert result["median_ms"] == pytest.approx(other["median_ms"], abs=1e-9)
    assert result["sign_interval_ms"] == pytest.approx(other["sign_interval_ms"], abs=1e-9)
    assert result["sham_ms"] == pytest.approx([other["blocks_ms"][k][0] for k in (0, -1)])
    for index, field in enumerate(("ttft_ms", "request_queue_time_ms")):
        values = [r[index] for r in other["blocks_ms"][1:-1]]
        assert clock["contrasts"][field] == pytest.approx(values, abs=1e-9)
    assert median(clock["contrasts"]["request_queue_time_ms"]) == pytest.approx(
        other["median_queue_ms"], abs=1e-9
    )


def test_audit_rejects_one_ulp_and_count_changes():
    import math

    from lamport import bench
    from replay_sums import comparison_matches, summary_matches

    pair = json.loads((HERE / "ab.json").read_text())
    base = pair["baseline"]
    rows = [bench.Record(**r) for r in base["records"]]
    summary = base["summary"]
    summary["requests"] -= 1
    with pytest.raises(AssertionError):
        summary_matches(summary, rows)
    summary["requests"] += 1
    token = summary["tpot_s"]
    token["mean"] = math.nextafter(token["mean"], math.inf)
    with pytest.raises(AssertionError):
        summary_matches(summary, rows)
    metric = pair["comparison"]["metrics"]["output_tok_s"]
    metric["ratio"] = math.nextafter(metric["ratio"], math.inf)
    with pytest.raises(AssertionError):
        comparison_matches(pair["comparison"], base, pair["plan"])


def test_figure():
    assert render(diagnostic(HERE)) + "\n" == (HERE / "arrivals.svg").read_text()
