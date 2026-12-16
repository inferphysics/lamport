"""The serving replay behind Challenge 3 draws the same requests in every process (issue #79)."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "experiments" / "public_calibration" / "serving.py"

PROBE = """
import importlib.util, sys
spec = importlib.util.spec_from_file_location("serving", sys.argv[1])
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
reqs = mod.requests(1024, 1024, 24, seed=mod.run_seed("inferencemax-run-12345"))
print([(r.prompt, r.output) for r in reqs])
"""


def _draw(hash_seed: str) -> str:
    env = {**os.environ, "PYTHONHASHSEED": hash_seed}
    out = subprocess.run(
        [sys.executable, "-c", PROBE, str(SCRIPT)],
        capture_output=True,
        text=True,
        check=True,
        env=env,
    )
    return out.stdout


def test_replay_lengths_do_not_depend_on_the_process_hash_seed() -> None:
    draws = {_draw(s) for s in ("0", "1", "2")}
    assert len(draws) == 1, "request lengths changed with PYTHONHASHSEED"
