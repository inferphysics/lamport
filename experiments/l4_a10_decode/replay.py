"""Fit, freeze, then score one card: `replay.py fit CARD`, `freeze CARD`, `heldout CARD`.

Adapted from ../rtx5060ti/replay.py (#513), which adapts ../rtx4060_laptop (#356). `freeze` only
hashes the held-out CSV. Its values are parsed by `heldout`, which refuses unless that file, the
calibration and its inputs still match. `heldout` writes the main points (batch up to 16) to
heldout.yaml and the others to heldout-above16.yaml. Files live in the card's folder unless
--data or --out say otherwise.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics as stats
import tempfile
from pathlib import Path

import yaml
from cards import CARDS, Card
from collect import (
    BLOCKS,
    FIELDS,
    HERE,
    MAIN_MAX_BATCH,
    SPLITS,
    STEPS,
    WARM,
    check_rows,
    save_json,
    sha256_file,
    utc,
)
from lamport import _core, public

ROOT = HERE.parents[1]
MODEL = "qwen3-0.6b-base"
CONFIG = ROOT / "models" / MODEL / "config.json"
SOURCE = "https://github.com/inferphysics/lamport/blob/main/experiments/l4_a10_decode"


def machine_path(card: Card) -> Path:
    return ROOT / "machines" / f"{card.machine}.yaml"


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="ascii"))


def synthetic(data: Path) -> bool:
    """True for synth.py output. Those files must never pass as measurements."""
    return load(data / "probe.json").get("synthetic", False)


def observations(
    split: str, data: Path, blocks: int = BLOCKS
) -> dict[tuple[int, int], list[float]]:
    prompts, batches = SPLITS[split]
    groups = {(pp, pl): [] for pp in prompts for pl in batches}
    with (data / f"{split}.csv").open(encoding="ascii", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != FIELDS:
            raise ValueError(f"{split}: unexpected columns")
        rows = list(reader)
    if len(rows) != blocks * (len(prompts) + 1) * len(batches):
        raise ValueError(f"{split}: wrong number of rows")
    for block in range(1, blocks + 1):
        current = [row for row in rows if int(row["block"]) == block]
        check_rows(current, split, block)
        for row in current:
            if int(row["pp"]) != WARM:
                groups[int(row["pp"]), int(row["pl"])].append(float(row["t_tg"]) / STEPS)
    return groups


def point(card: Card, split: str, pp: int, pl: int, times: list[float], data: Path) -> dict:
    fake = "SYNTHETIC-" if synthetic(data) else ""
    return {
        "id": f"{fake}{card.key}-{split}-c{pl}-p{pp}",
        "source": {
            "url": f"{SOURCE}/{card.key}/{fake}{split}.csv",
            "kind": "open-benchmark",
            "date": load(data / "run.json")["started_utc"][:10],
            "evidence": "raw-file",
        },
        "engine": "llama.cpp",
        "engine_version": "b13708",
        "model": MODEL,
        "machine": card.machine,
        "tp": 1,
        "weight_format": "fp16",
        "kv_format": "fp16",
        "single_batch": True,
        "concurrency": pl,
        "isl": pp,
        "osl": STEPS,
        "metric": "tpot",
        "statistic": "median",
        "value": stats.median(times),
        "unit": "s",
    }


def save(path: Path, data: object) -> None:
    path.write_text(yaml.safe_dump(data, sort_keys=False, width=180), encoding="utf-8")


def predict(card: Card, calibration: str | None, p) -> tuple[float, float]:
    model = _core.CostModel(str(CONFIG), str(machine_path(card)), "{}", calibration)
    state = {"contexts": [p.isl + p.osl / 2] * p.concurrency}
    step = json.loads(model.step(public._plan(p, "gddr"), json.dumps(state)))
    if not step["feasible"] or len(step["stage_times"]) != 1:
        raise ValueError(f"{p.id}: expected one feasible resident stage")
    device = step["stage_times"][0]
    if not math.isclose(step["cycle"], device + step["t_cpu"]):
        raise ValueError("unexpected overlap")
    return device, step["cycle"]


def kit(card: Card, points, tmp: Path, data: Path) -> dict:
    """The input of `lamport calibrate fit`: the probe's reads and the fit points."""
    run = load(data / "run.json")
    env = f"Linux x64 on {run.get('host', 'Modal')}, NVIDIA {run['driver']}, "
    env += "llama.cpp b13708 CUDA 13.5, F16 GGUF, f16 KV, FA on"
    doc = {
        "machine": card.machine,
        "environment": ("SYNTHETIC, not a measurement. " if synthetic(data) else "") + env,
        "bandwidth": [
            {"tier": "gddr", "bytes": int(mib) * 1024**2, "seconds": ms / 1000}
            for mib, samples in load(data / "probe.json")["read_mib_ms"].items()
            for ms in samples
        ],
    }
    bw, calib = tmp / "bw.yaml", tmp / "bw.calib.yaml"
    save(bw, doc)
    calib.write_text(_core.calibrate_fit(str(bw)), encoding="utf-8")
    doc["steps"] = [
        {
            "batch": p.concurrency,
            "seconds": p.value,
            "predicted_device_seconds": predict(card, str(calib), p)[0],
        }
        for p in points
    ]
    return doc


def calib_path(card: Card, out: Path) -> Path:
    return out / f"{card.machine}.calib.yaml"


def frozen(card: Card, data: Path, out: Path) -> dict[str, str]:
    files = [data / name for name in ("fit.csv", "heldout.csv", "probe.json", "run.json")]
    files += [out / "measurements.yaml", calib_path(card, out), machine_path(card)]
    return {p.name: sha256_file(p) for p in files}


def check_freeze(card: Card, data: Path, out: Path) -> None:
    """Refuse to go near the held-out values unless everything still matches freeze.json."""
    record = out / "freeze.json"
    if not record.is_file() or load(record)["sha256"] != frozen(card, data, out):
        raise SystemExit("freeze first; an input, heldout.csv or the calibration differs")


def report(card: Card, points, groups, calib: Path) -> None:
    print("C   ISL   ms/step  MAD ms    base ms   fit ms   signed error")
    for p in points:
        base, fitted = predict(card, None, p)[1], predict(card, str(calib), p)[1]
        mad = stats.median(abs(t - p.value) for t in groups[p.isl, p.concurrency])
        print(
            f"{p.concurrency:2d} {p.isl:4d} {1000 * p.value:9.4f} {1000 * mad:7.4f}"
            f" {1000 * base:10.4f} {1000 * fitted:8.4f} {fitted / p.value - 1:+10.2%}"
        )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=["fit", "freeze", "heldout"])
    parser.add_argument("card", choices=list(CARDS))
    parser.add_argument("--data", type=Path, help="folder with the collected files")
    parser.add_argument("--out", type=Path, help="folder for the fit and the score")
    args = parser.parse_args(argv)
    card, split = CARDS[args.card], args.step
    data = (args.data or HERE / card.key).resolve()
    out = (args.out or data).resolve()
    if synthetic(data) and any(p == HERE or HERE in p.parents for p in (data, out)):
        parser.error("synthetic data must stay outside the experiment folder")
    out.mkdir(exist_ok=True, parents=True)
    calib, record = calib_path(card, out), out / "freeze.json"
    if split == "fit" and record.exists():
        parser.error(f"already frozen: {record}")
    if split == "freeze":
        if record.exists():
            parser.error(f"already frozen: {record}")
        save_json(record, {"utc": utc(), "sha256": frozen(card, data, out)})
        print(record.read_text())
        return
    if split == "heldout":
        check_freeze(card, data, out)
    groups = observations(split, data)
    with tempfile.TemporaryDirectory() as temporary:
        tmp = Path(temporary)

        def corpus(path: Path, keys):
            rows = [point(card, split, *key, groups[key], data) for key in keys]
            save(path, {"points": rows})
            return public.load_corpus(path)

        if split == "fit":
            points = corpus(tmp / "fit.yaml", groups)
            save(out / "measurements.yaml", kit(card, points, tmp, data))
            fitted = _core.calibrate_fit(str(out / "measurements.yaml"))
            calib.write_text(fitted, encoding="utf-8")
            return
        main = [key for key in groups if key[1] <= MAIN_MAX_BATCH]
        above = [key for key in groups if key[1] > MAIN_MAX_BATCH]
        print("Main held-out points, batch up to 16")
        report(card, corpus(out / "heldout.yaml", main), groups, calib)
        print("Reported apart, batch above 16")
        report(card, corpus(out / "heldout-above16.yaml", above), groups, calib)


if __name__ == "__main__":
    main()
