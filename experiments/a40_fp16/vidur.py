"""Select TP=1 FP16 kernel medians from the two pinned Microsoft Vidur tables."""

from __future__ import annotations

import csv
import hashlib
import io
import math
from collections import Counter
from pathlib import Path
from statistics import median
from urllib.request import urlopen

HERE = Path(__file__).resolve().parent
REVISION = "abae7f63aa857300f5cdc6f5e0d27860cd24721b"
BASE = (
    f"https://raw.githubusercontent.com/microsoft/vidur/{REVISION}/"
    "data/profiling/compute/a40/meta-llama/Llama-2-7b-hf"
)
SHA256 = {
    "mlp": "f8d0f455d0b72b7975be0ed8e1951dcbf2eabc083001b27f6ef8203c0a96962c",
    "attention": "aaa280b3179060a9d0b0dc51f3874232689796f1706f8a763668a205f258d047",
}
OPERATORS = {
    "mlp": ("attn_pre_proj", "attn_post_proj", "mlp_up_proj", "mlp_down_proj"),
    "attention": ("attn_prefill",),
}
# Overlapping ranges in Vidur's profiler repeat two of the selected shapes.
COUNTS = {
    "mlp": {1: 1, 32: 1, 128: 1, 512: 1, 1024: 1, 2048: 2},
    "attention": {512: 1, 1024: 2, 2048: 1},
}
HIDDEN, FFN = 4096, 11008


def source(name: str, folder: Path | None) -> bytes:
    if folder is not None:
        data = (folder / f"{name}.csv").read_bytes()
    else:
        with urlopen(f"{BASE}/{name}.csv", timeout=60) as response:
            data = response.read(12_000_000)
    if hashlib.sha256(data).hexdigest() != SHA256[name]:
        raise ValueError(f"unexpected SHA-256 for Vidur {name}.csv")
    return data


def select(name: str, data: bytes) -> list[list[str]]:
    """Keep original line numbers and decimal strings. Do not pool TP or cache states."""
    reader = csv.DictReader(io.StringIO(data.decode("ascii")))
    rows = []
    for row in reader:
        if row["num_tensor_parallel_workers"] != "1":
            continue
        if name == "attention":
            if (row["is_prefill"], row["kv_cache_size"], row["batch_size"]) != ("True", "0", "1"):
                continue
            tokens = int(row["prefill_chunk_size"])
            heads = row["n_q_head"]
            valid = row["attention_backend"] == "AttentionBackend.FLASH_ATTENTION"
        else:
            tokens = int(row["num_tokens"])
            heads = row["n_head"]
            valid = int(row["n_expanded_embd"]) == FFN and row["use_gated_mlp"] == "True"
        if not valid or (heads, row["n_kv_head"], int(row["n_embd"])) != ("32", "32", HIDDEN):
            raise ValueError(f"unexpected {name} geometry or backend at line {reader.line_num}")
        times = [row[f"time_stats.{op}.median"] for op in OPERATORS[name]]
        rows.append([str(reader.line_num), str(tokens), *times])
    return rows


def aggregate(name: str, text: str, full: list[list[str]] | None = None) -> dict[int, float]:
    """Take the median for each operator at a shape, then sum its operators (ms)."""
    reader = csv.reader(io.StringIO(text))
    if next(reader, []) != ["source_line", "tokens", *(op + "_ms" for op in OPERATORS[name])]:
        raise ValueError(f"wrong columns for {name}")
    excerpt = list(reader)
    if full is not None and [r for r in full if int(r[1]) in COUNTS[name]] != excerpt:
        raise ValueError(f"{name} excerpt differs from the pinned data")
    # When verified, keep all eligible sizes for the additional sensitivity check.
    records = full if full is not None else excerpt
    by_size: dict[int, list[list[float]]] = {}
    lines = set()
    for line, tokens, *raw in records:
        if int(line) < 2 or int(line) in lines:
            raise ValueError(f"invalid or repeated source line in {name}")
        lines.add(int(line))
        values = [float(v) for v in raw]
        if len(values) != len(OPERATORS[name]) or not all(
            math.isfinite(t) and t > 0 for t in values
        ):
            raise ValueError(f"invalid times for {name} line {line}")
        by_size.setdefault(int(tokens), []).append(values)
    if Counter(int(r[1]) for r in excerpt) != COUNTS[name]:
        raise ValueError(f"incomplete or unexpected shape counts for {name}")
    return {
        t: sum(median(column) for column in zip(*rows, strict=True)) for t, rows in by_size.items()
    }


def load(name: str, *, verify: bool = False, folder: Path | None = None) -> dict[int, float]:
    text = (HERE / f"{name}.csv").read_text(encoding="ascii")
    full = select(name, source(name, folder)) if verify or folder is not None else None
    return aggregate(name, text, full)
