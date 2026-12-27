"""Collect or replay follow-up free VRAM snapshots. Only collection imports PyTorch."""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime
from pathlib import Path
from statistics import median

from protocol import DEVICE, SEEDS
from replay import HERE, Series, load, require


def footprint(requests: int) -> int:
    """Llama-3.2-3B, BF16, tied embeddings. Count weights and 4096-token KV only."""
    path = HERE.parents[1] / "models" / "llama-3.2-3b" / "config.json"
    cfg = json.loads(path.read_text(encoding="utf-8"))
    h, d = cfg["hidden_size"], cfg["head_dim"]
    layers, kv = cfg["num_hidden_layers"], cfg["num_key_value_heads"] * d
    require(cfg["tie_word_embeddings"] and cfg["num_attention_heads"] * d == h, "model")
    require(not cfg["attention_bias"] and not cfg["mlp_bias"], "bias")
    block = h * (2 * h + 2 * kv + 3 * cfg["intermediate_size"]) + 2 * h
    weights = cfg["vocab_size"] * h + layers * block + h
    return 2 * (weights + requests * 4096 * layers * 2 * kv)


def available(free: int, total: int) -> int:
    """Necessary ceiling: respect both physical availability and Lamport's default cap."""
    return min(free, 9 * total // 10)


def source_hash() -> str:
    src = Path(__file__).read_text(encoding="utf-8")
    return hashlib.sha256(src.encode()).hexdigest()


def capture(folder: Path, index: int) -> None:
    import torch
    from capture import clock, telemetry

    props = torch.cuda.get_device_properties(0)
    free, total = torch.cuda.mem_get_info()
    observed = clock()
    require(torch.cuda.device_count() == 1 and props.name == DEVICE, "device")
    require(0 < free <= total == props.total_memory, "capacity")
    row = dict(
        index=index,
        observed=observed,
        gpu=props.name,
        driver=telemetry()["driver_version"],
        torch=str(torch.__version__),
        cuda=torch.version.cuda,
        free_bytes=free,
        total_bytes=total,
        source_sha256=source_hash(),
    )
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / f"run-{index}.json").open("x", encoding="utf-8", newline="\n") as fh:
        json.dump(row, fh, indent=2, allow_nan=False)
        fh.write("\n")
    print(observed, free, "free of", total, "bytes")


def read_samples(folder: Path, series: Series) -> list[int]:
    previous = series.finish
    values = []
    for index in range(len(SEEDS)):
        row = json.loads((folder / f"run-{index}.json").read_text(encoding="utf-8"))
        stamp = datetime.fromisoformat(row["observed"])
        require(stamp.tzinfo is not None and stamp > previous, "follow-up chronology")
        previous = stamp
        require(row["source_sha256"] == source_hash(), "free-memory probe changed")
        require(row["index"] == index and row["driver"] == series.driver, "process or driver")
        require(all(row[k] == series.host[k] for k in ("gpu", "torch", "cuda")), "runtime")
        free = row["free_bytes"]
        require(type(free) is int and 0 < free <= row["total_bytes"] == series.capacity, "capacity")
        values.append(free)
    return values


def report(folder: Path) -> None:
    series = load(HERE / "raw")
    values = read_samples(folder, series)
    total = series.capacity
    print("Free bytes (min / median / max):", min(values), median(values), max(values))
    print("CUDA total:", total, "  planner limit:", available(total, total))
    print("requests  weight+KV bytes  min / median / max remaining bytes  nonnegative")
    for n in (1, 2, 3):
        need = footprint(n)
        margins = [available(v, total) - need for v in values]
        print(n, need, min(margins), median(margins), max(margins), sum(m >= 0 for m in margins))
    print("Necessary only. Runtime workspaces, fragmentation and later activity can reduce room.")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--folder", type=Path, default=HERE / "free")
    cli.add_argument("--capture", type=int, choices=range(len(SEEDS)))
    args = cli.parse_args()
    if args.capture is None:
        report(args.folder)
    else:
        capture(args.folder, args.capture)
