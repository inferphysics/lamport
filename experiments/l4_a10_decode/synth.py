"""SYNTHETIC DATA ONLY. Nothing here is a measurement of any GPU.

Makes fake run folders from Lamport's cost model plus noise, to test the pipeline offline.
Adapted from ../rtx5060ti/synth.py (#513). `synth.py CARD OUT` writes one fake run into OUT.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import tempfile
from pathlib import Path

import numpy as np
import replay
from cards import CARDS, Card
from collect import BLOCKS, FIELDS, GRID, HERE, STEPS, design, save_json
from lamport import _core

# Invented truth: 90% of the nominal read rate, and step terms near #513's fit. The real cards
# decide the real values.
READ_SHARE, TRUE_C0, TRUE_C1 = 0.9, 0.7e-3, 0.2e-3
PLAN = json.dumps({
    "tp": 1, "pp": 1, "dp": 1, "weight_format": "fp16", "kv_format": "fp16",
    "act_format": "bf16", "default_placement": {"gddr": 1.0},
    "placement": {"kv": {"gddr": 1.0}},
})  # fmt: skip


def true_model(card: Card, bw: float, tmp: Path):
    reads = [{"tier": "gddr", "bytes": bw, "seconds": 1.0} for _ in range(2)]
    doc = {"machine": card.machine, "environment": "SYNTHETIC", "bandwidth": reads}
    replay.save(tmp / "true.yaml", doc)
    (tmp / "true.calib.yaml").write_text(_core.calibrate_fit(str(tmp / "true.yaml")))
    machine = str(replay.machine_path(card))
    return _core.CostModel(str(replay.CONFIG), machine, "{}", str(tmp / "true.calib.yaml"))


def generate(card: Card, out: Path, noise: float = 0.01, seed: int = 1) -> None:
    """noise: relative, drawn once per timing."""
    out = out.resolve()
    if out == HERE or HERE in out.parents:
        raise ValueError("synthetic data must stay outside the experiment folder")
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    bw = READ_SHARE * card.nominal_gb_s * 1e9
    device: dict[tuple[int, int], float] = {}
    with tempfile.TemporaryDirectory() as directory:
        model = true_model(card, bw, Path(directory))
        for split in GRID:
            with (out / f"{split}.csv").open("w", encoding="ascii", newline="") as f:
                writer = csv.DictWriter(f, FIELDS, lineterminator="\n")
                writer.writeheader()
                for block in range(1, BLOCKS + 1):
                    prompts, batches = design(split, block)
                    for pp, pl in ((pp, pl) for pp in prompts for pl in batches):
                        ctx = 256 * math.ceil((pp + STEPS) / 256)  # llama.cpp's padding
                        if (ctx, pl) not in device:
                            state = json.dumps({"contexts": [ctx] * pl})
                            device[ctx, pl] = json.loads(model.step(PLAN, state))["stage_times"][0]
                        step = device[ctx, pl] + TRUE_C0 + TRUE_C1 * pl
                        tg = step * STEPS * (1 + noise * rng.standard_normal())
                        pre = pl * pp / 30000
                        writer.writerow(dict(zip(FIELDS, [
                            block, pp, STEPS, pl, pl * (pp + STEPS), pre, pl * pp / pre, tg,
                            pl * STEPS / tg, pre + tg, pl * (pp + STEPS) / (pre + tg),
                        ], strict=True)))  # fmt: skip
    reads = {
        str(mib): [
            1000 * mib * 1024**2 / bw * (1 + noise * rng.standard_normal()) for _ in "x" * 11
        ]
        for mib in card.read_mib
    }
    save_json(out / "probe.json", {"synthetic": True, "read_mib_ms": reads})
    save_json(out / "run.json", {"driver": "none", "started_utc": "2000-01-01T00:00:00Z"})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("card", choices=list(CARDS))
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    generate(CARDS[args.card], args.out)
    print(f"wrote SYNTHETIC files to {args.out}")


if __name__ == "__main__":
    main()
