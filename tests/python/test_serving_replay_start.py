"""A measured prefill burst starts with every client available."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from unittest.mock import patch

import pytest
from lamport import public
from lamport import simulate as sim

SCRIPT = Path(__file__).resolve().parents[2] / "experiments" / "public_calibration" / "serving.py"


def test_warmup_cannot_stagger_measured_prefills() -> None:
    spec = importlib.util.spec_from_file_location("serving", SCRIPT)
    assert spec and spec.loader
    serving = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(serving)
    point = public.Point(
        id="burst", source=public.Source("https://example.org", "open-benchmark",
                                        "2026-01-01", "raw-file"),
        engine="vllm", model="llama-3.1-8b", machine="h100x8-nvlink", tp=1,
        metric="tpot", statistic="mean", value=1.0, concurrency=2, isl=900, osl=900,
    )  # fmt: skip
    # An uneven warm-up would release one client well before the other if the
    # measured requests were part of the same closed loop.
    warm = [sim.Req(0.0, 10, n) for n in (2, 2, 2, 30)]
    batch = [sim.Req(0.0, 5000, 2) for _ in range(20)]
    with patch.object(serving, "requests", return_value=warm + batch) as draw:
        result = serving.replay(point, None)
    draw.assert_called_once_with(900, 900, 24, seed=serving.run_seed(point.id))
    assert batch[0].arrival == batch[1].arrival == 0.0
    # Both arrive together, but two 5,000-token prompts exceed the 8,192-token budget.
    assert batch[0].first_token is not None and batch[1].first_token is not None
    assert batch[0].first_token < batch[1].first_token
    assert all(r.finish is not None for r in batch)
    duration = max(r.finish or 0.0 for r in batch)
    assert result["tput_per_gpu"] == pytest.approx(40 / duration)
