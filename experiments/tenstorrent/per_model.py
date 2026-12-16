"""Per-model check: Lamport's uncalibrated TPOT and TTFT against every measured tt-inference-server
result on p300x2 for a model Lamport ships.

Usage::

    curl -LO https://raw.githubusercontent.com/tenstorrent/tt-inference-server/fb0c4bef3c2a36a5c59a30797973ba02c20c4e56/reference_config/benchmarking/benchmark_targets/model_performance_reference.json
    python experiments/tenstorrent/per_model.py model_performance_reference.json

Validation only, nothing is fitted. Points come from ``lamport calibrate import --from
tt-inference-server`` (``importers.tt_inference_server``): ``targets.measured`` entries only,
TPOT = 1000 / ``tput_user``, TTFT the mean ``ttft_ms``. The weight format is not stated in the
file, so each point is predicted at BF16 and at BLOCKFP8 (Lamport's mxint8). The table gives, per
model, the median of predicted / measured; 1.00 is exact, below 1 is optimistic.
"""

from __future__ import annotations

import hashlib
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))

from lamport import importers, machine, public  # noqa: E402

COMMIT = "fb0c4bef3c2a36a5c59a30797973ba02c20c4e56"
REF_URL = (
    f"https://github.com/tenstorrent/tt-inference-server/blob/{COMMIT}/reference_config/"
    "benchmarking/benchmark_targets/model_performance_reference.json"
)
REF_SHA256 = "a4db7f409038669c5dbab16e08aa98c96164624d49a6e3d35f0e215d975cfd4e"
MACHINE = "tenstorrent-p300x2"
FORMATS = ("bf16", "mxint8")
MOE = {"gemma-4-26b-a4b", "qwen3.6-35b-a3b"}


def points(ref: Path, devices: int) -> list[public.Point]:
    rows, _ = importers.tt_inference_server(
        ref, machine=MACHINE, device="p300x2", devices=devices, models=ROOT / "models",
        source_url=REF_URL,
    )  # fmt: skip
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "corpus.yaml"
        path.write_text(yaml.safe_dump({"points": rows}), encoding="utf-8")
        return public.load_corpus(path)


def main(argv: list[str]) -> int:
    if len(argv) != 1:
        print(__doc__)
        return 2
    ref = Path(argv[0])
    digest = hashlib.sha256(ref.read_bytes()).hexdigest()
    if digest != REF_SHA256:
        print(f"note: {ref} sha256 {digest} is not the pinned file's", file=sys.stderr)
    base = machine.load(ROOT / "machines" / f"{MACHINE}.yaml").data
    sp = public.space(base, ("bw", "hop", "c0"))
    pr = public.Predictor(ROOT, base, sp)
    x = np.asarray(sp.start)
    ratios: dict[tuple[str, str, str], list[float]] = defaultdict(list)
    pts = points(ref, int(base["device_count"]))
    for p in pts:
        if p.metric not in ("tpot", "ttft"):
            continue
        for fmt in FORMATS:
            q = public.Point(**{**p.__dict__, "weight_format": fmt})
            ratios[(p.model, p.metric, fmt)].append(pr.predict(q, x) / p.value)
    models = sorted({m for m, _, _ in ratios}, key=lambda m: (m in MOE, m))
    print(f"{MACHINE}, uncalibrated, median predicted / measured. Source: {REF_URL}\n")
    print("| Model | Type | Points | TPOT, BF16 | TPOT, BLOCKFP8 | TTFT, BF16 |")
    print("|---|---|---|---|---|---|")
    for m in models:
        t = [float(np.median(ratios[(m, "tpot", f)])) for f in FORMATS]
        ttft = ratios.get((m, "ttft", "bf16"))
        cells = [
            m, "MoE" if m in MOE else "dense", str(len(ratios[(m, "tpot", "bf16")])),
            f"{t[0]:.2f}", f"{t[1]:.2f}", f"{np.median(ttft):.2f}" if ttft else "—",
        ]  # fmt: skip
        print("| " + " | ".join(cells) + " |")
    print("\nIn-sample TPOT fit of bw, hop and c0 at BF16, median |predicted / measured - 1|:\n")
    tpot = [p for p in pts if p.metric == "tpot"]
    for label, sel in (("all", tpot), ("dense only", [p for p in tpot if p.model not in MOE])):
        f = public.fit_points(ROOT, MACHINE, sel, ("bw", "hop", "c0"))
        unc = np.median(np.abs(np.array(f.uncalibrated) / [p.value for p in sel] - 1))
        print(f"- {label} ({len(sel)} points): fitted {np.median(np.abs(f.errors())):.1%}, "
              f"uncalibrated {unc:.1%}")  # fmt: skip
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
