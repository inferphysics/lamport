"""Lamport's uncalibrated RNGD predictions against FuriosaAI's published figures (issue #108).

Usage: ``python experiments/rngd/published_check.py [--hbm-split]``

Validation only. The figures are rounded, read from FuriosaAI's blog posts, and their prompt and
output lengths are not stated, so each is predicted over a range of plausible lengths, through the
same serving prediction ``calibrate public`` uses (``public.Predictor``: closed-loop decode with
the other requests' prompts mixed in). Nothing here is fitted.

The machine's device is one PE (8 per card, issue #109), so a published layout of ``k`` cards is
TP ``8k`` in PEs. How the 8 PEs of a card share its HBM bandwidth is not published: the machine
file lets any PE draw the whole card's 1.5 TB/s, capped jointly per card. ``--hbm-split`` instead
gives each PE a fixed eighth (187.5 GB/s), the conservative bound, as a sensitivity check.

Capacity: the card's 48 GB is one pool (``pool: {per: card}``), so KV heads and replicated
tensors the PEs of a card would each copy are stored once per card (assumed; not published).
``--pe-hbm`` instead gives each PE its own 6 GB with every copy stored, as Lamport models a GPU;
a row that no longer fits is reported as such rather than stopping the check.
"""

from __future__ import annotations

import argparse
import copy
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))

from lamport import importers, machine, public  # noqa: E402

QWEN_URL = (
    "https://furiosa.ai/blog/rngd-serves-up-to-7-4x-more-slo-compliant-users-than-rtx-pro-6000"
)
LLAMA_URL = (
    "https://furiosa.ai/blog/press-release-furiosaai-ends-2024-on-a-high-note-llama-3-1-"
    "performance-sdk-release-leadership-expansion"
)

# (label, model, cards, weights, concurrency, published output tok/s (low, high), source, SDK)
FIGURES = [
    ("Qwen3-32B FP8, 4 cards, batch 32", "qwen3-32b", 4, "fp8", 32, (1100.0, 1100.0),
     QWEN_URL, "March 2026 SDK"),
    ("Qwen3-32B FP8, 4 cards, batch 64", "qwen3-32b", 4, "fp8", 64, (1500.0, 1500.0),
     QWEN_URL, "March 2026 SDK"),
    ("Qwen3-32B FP8, 4 cards, batch 32", "qwen3-32b", 4, "fp8", 32, (750.0, 750.0),
     QWEN_URL, "February 2026 SDK"),
    ("Qwen3-32B FP8, 4 cards, batch 64", "qwen3-32b", 4, "fp8", 64, (1200.0, 1200.0),
     QWEN_URL, "February 2026 SDK"),
    ("Llama-3.1-8B BF16, 1 card, 1 user", "llama-3.1-8b", 1, "bf16", 1, (40.0, 60.0),
     LLAMA_URL, "December 2024 SDK"),
]  # fmt: skip
LENGTHS = [(1024, 1024), (2048, 512), (4096, 1024)]  # (isl, osl): unpublished, so a range


def hbm_split(m: dict[str, Any]) -> dict[str, Any]:
    """The machine with each PE held to a fixed share of its card's HBM bandwidth (sensitivity
    (B)): the per-PE path at node bandwidth / PEs per card, so the shared node never binds."""
    out = copy.deepcopy(m)
    per = importers.devices_per_card(out)
    node = next(n for n in out["shared_nodes"] if n["id"] == "card_hbm")
    path = next(p for p in out["device"]["paths"] if "card_hbm" in p.get("via", []))
    path["read_bytes_per_s"] = float(node["bytes_per_s"]) / per
    return out


def pe_hbm(m: dict[str, Any]) -> dict[str, Any]:
    """The machine with each PE's HBM its own 6 GB (no per-card pool): every KV head and
    replicated tensor a PE uses is stored on that PE (sensitivity (C))."""
    out = copy.deepcopy(m)
    for t in out["device"]["tiers"]:
        t.pop("pool", None)
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    ap.add_argument("--hbm-split", action="store_true",
                    help="each PE gets a fixed 1/8 of its card's HBM bandwidth")  # fmt: skip
    ap.add_argument("--pe-hbm", action="store_true",
                    help="each PE's 6 GB HBM is its own: no per-card capacity pool")  # fmt: skip
    args = ap.parse_args(argv)
    base = machine.load(ROOT / "machines" / "furiosa-rngd8.yaml").data
    if args.hbm_split:
        base = hbm_split(base)
    if args.pe_hbm:
        base = pe_hbm(base)
    per_card = importers.devices_per_card(base)
    sp = public.space(base, ("bw", "hop", "c0"))
    pr = public.Predictor(ROOT, base, sp)
    x = np.asarray(sp.start)
    print("| Published (FuriosaAI) | SDK | ms/token, published | ms/token, Lamport "
          "(uncalibrated) | Published / predicted |")  # fmt: skip
    print("|---|---|---|---|---|")
    for label, model, cards, weights, conc, (lo, hi), url, sdk in FIGURES:
        pred, unfit = [], []
        for isl, osl in LENGTHS:
            p = public.Point(
                id="check", source=public.Source(url, "primary-vendor", "", "page"),
                engine="furiosa-llm", model=model, machine="furiosa-rngd8",
                tp=cards * per_card, metric="throughput", statistic="mean", value=1.0,
                concurrency=conc, isl=isl, osl=osl, weight_format=weights, kv_format=weights,
            )  # fmt: skip
            try:
                pred.append(conc / pr.predict(p, x) * 1e3)  # ms per output token
            except ValueError:  # does not fit on the machine at these lengths
                unfit.append(f"{isl}/{osl}")
        meas = (conc / hi * 1e3, conc / lo * 1e3)
        m = f"{meas[0]:.0f}" if meas[0] == meas[1] else f"{meas[0]:.0f}-{meas[1]:.0f}"
        note = f" (does not fit at {', '.join(unfit)})" if unfit else ""
        if not pred:
            print(f"| [{label}]({url}) | {sdk} | {m} | does not fit{note} | - |")
            continue
        ratio = (meas[0] / max(pred), meas[1] / min(pred))
        print(f"| [{label}]({url}) | {sdk} | {m} | {min(pred):.1f}-{max(pred):.1f}{note} | "
              f"{ratio[0]:.1f}-{ratio[1]:.1f}x |")  # fmt: skip
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
