"""Reproduce the streaming-kernel bandwidth estimate used by the Rust prefill step.

Download four public Vidur operator sweeps (no InferenceX data). Fit on Llama 2 70B
and check transfer to 7B. Optional: pass the root of a local Vidur checkout.
"""

from __future__ import annotations

import csv
import hashlib
import io
import statistics
import sys
import urllib.request
from collections import defaultdict
from pathlib import Path

import numpy as np
from lamport import machine, public

ROOT = Path(__file__).resolve().parents[2]
REV = "abae7f63aa857300f5cdc6f5e0d27860cd24721b"
SHA256 = {
    ("a100", 70): "d690ce601f94ab80586e1d5a6a92ea0d64114dc3e0895bf32b3bee270f3d9b7f",
    ("h100", 70): "fb3581ade7c02caab8a0f7d1ca1ad06a7b0fbac3d9f32a9ed46ae55d95fd6bb3",
    ("a100", 7): "2cfacca979f32e83257753cf6fd815a71af8ba9a7a9d0643b18d9f54e8a37688",
    ("h100", 7): "b1a2def08857d10e5f66c3b5b2d046b6e8caed5c30b2bc920a0462598e3b2a59",
}


def sweep(gpu: str, size: int, checkout: Path | None) -> list[float]:
    """Return logical bandwidth / peak for each TP width. Linear time and space."""
    path = f"data/profiling/compute/{gpu}/meta-llama/Llama-2-{size}b-hf/mlp.csv"
    if checkout is not None:
        raw = (checkout / path).read_bytes()
    else:
        url = f"https://raw.githubusercontent.com/microsoft/vidur/{REV}/{path}"
        with urllib.request.urlopen(url, timeout=60) as response:
            raw = response.read(1 << 20)
    if hashlib.sha256(raw).hexdigest() != SHA256[gpu, size]:
        raise ValueError(f"unexpected {path}, expected Vidur {REV}")

    base = machine.load(ROOT / "machines" / f"{gpu}x8-nvlink.yaml").data
    peak = public.space(base, ()).nominal_bw
    samples: dict[int, list[tuple[int, float, float]]] = defaultdict(list)
    # Vidur times the second residual addition. Use it for both additions.
    ops = ("input_layernorm", "post_attention_layernorm", "add", "add", "attn_rope", "mlp_act")
    for row in csv.DictReader(io.StringIO(raw.decode("utf-8"))):
        tp = int(row["num_tensor_parallel_workers"])
        hidden = int(row["n_embd"])
        kv = hidden * int(row["n_kv_head"]) // int(row["n_head"])
        wide = int(row["n_expanded_embd"])
        # Separate FP16 norms (2 reads/writes), adds (3), rotary (2), and gated MLP (3).
        elements = 2 * (2 + 3) * hidden + (2 * (hidden + kv) + 3 * wide) / tp
        seconds = sum(float(row[f"time_stats.{op}.median"]) for op in ops) * 1e-3
        samples[tp].append((int(row["num_tokens"]), 2 * elements, seconds))

    fractions = []
    for tp, points in sorted(samples.items()):
        n, volume, duration = np.asarray(points).T
        # The intercept absorbs fixed costs. Only the marginal seconds per token transfer.
        slope, _ = np.linalg.lstsq(np.column_stack((n, np.ones_like(n))), duration, rcond=None)[0]
        fractions.append(float(volume[0] / slope / peak))
        print(f"{gpu} {size}B TP{tp}: {len(n)} rows, bandwidth fraction {fractions[-1]:.5f}")
    return fractions


def main(checkout: Path | None = None) -> None:
    train = {gpu: sweep(gpu, 70, checkout) for gpu in ("a100", "h100")}
    fraction = statistics.median(train["a100"] + train["h100"])
    print(f"Pooled 70B median {fraction:.5f}, rounded {fraction:.2f}")
    for gpu, other in (("a100", "h100"), ("h100", "a100")):
        errors = [abs(f / statistics.median(train[other]) - 1) for f in train[gpu]]
        print(f"Hold out {gpu}: median absolute time error {statistics.median(errors):.2%}")
    check = sweep("a100", 7, checkout) + sweep("h100", 7, checkout)
    errors = [abs(f / round(fraction, 2) - 1) for f in check]
    print(f"7B rounded rate: median {statistics.median(errors):.2%}, max {max(errors):.2%}")


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else None)
