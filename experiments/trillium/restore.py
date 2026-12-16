"""Can a cold 4096-token BF16 prefix be restored before decode on one v6e-8 VM?

Run from the root with `uv run python experiments/trillium/restore.py`.
A miss on either ceiling rules out this copy strategy. Passing both leaves the
answer open. No TPU is needed and the numbers are not measured transfer times.

Scenario: save each rank's full local KV blocks, then restore like for like.
One TP group requests a prefix, all its ranks read in parallel, and the first
decode step waits for every copy. There is no deduplication or multicast.
A host pool is divided evenly across all eight chips. A TP4 group uses four
of the eight shares. Pool slots are independent of the number of active requests.

Google's single-host example illustrates the save/restore boundary:
https://github.com/google/tpu-sync/tree/73b493fb824a93caf95cff181c99723d71099c54/examples/kv_host_offloading
We do not model its block layout, allocator, runtime or DMA scheduling.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from lamport import _core, machine

ROOT = Path(__file__).resolve().parents[2]
HOST = ROOT / "machines" / "tpu-v6e-8.yaml"
MIB = 1 << 20
GIB = 1 << 30


def restore(model: str, tp: int, window: float) -> tuple[int, float]:
    """Return bytes per rank and the serial byte ceiling for the extra time."""
    cm = _core.CostModel(str(ROOT / "models" / model / "config.json"), str(HOST))
    plan = json.dumps(
        dict(
            tp=tp,
            weight_format="bf16",
            kv_format="bf16",
            act_format="bf16",
            default_placement={"hbm": 1.0},
            placement={"kv": {"hbm": 1.0}},
        )
    )
    state = '{"contexts":[4096]}'
    full = json.loads(cm.step(plan, state))
    empty = json.loads(cm.step(plan, '{"contexts":[0]}'))
    if not full["feasible"]:
        raise ValueError("resident decode exceeds HBM")
    # Subtraction cancels resident weights and includes replicated KV heads.
    size = full["capacity_used"]["hbm"] - empty["capacity_used"]["hbm"]
    if size <= 0 or size != int(size):
        raise ValueError("expected a positive whole number of bytes")
    # The serial bound is bandwidth * (target - resident TPOT). Use just
    # the additional window for a single restore, never as a per-token charge.
    data = json.loads(cm.analyse(plan, state, tpot_target_s=full["tpot"] + window))
    (limit,) = (b["serial_bytes"] for b in data["streaming"] if b["path"] == "pcie")
    return int(size), float(limit)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--window-ms", type=float, default=3.0, help="time left for one restore")
    parser.add_argument("--pool-gib", type=float, help="available staging memory across the VM")
    parser.add_argument(
        "--shared-gb-s", type=float, help="aggregate host read ceiling, decimal GB/s"
    )
    args = parser.parse_args()
    if args.pool_gib is not None and (not math.isfinite(args.pool_gib) or args.pool_gib < 0):
        parser.error("pool size must be nonnegative and finite")
    for value in (args.window_ms, args.shared_gb_s):
        if value is not None and (not math.isfinite(value) or value <= 0):
            parser.error("time and bandwidth limits must be positive and finite")

    host = machine.load(HOST).data
    chips = host["device_count"]
    (tier,) = (t for t in host["device"]["tiers"] if t["name"] == "host")
    (port,) = (p for p in host["device"]["paths"] if p["id"] == tier["path"])
    share = tier["capacity_bytes"]
    if args.pool_gib is not None:
        share = min(share, args.pool_gib * GIB / chips)
    window = args.window_ms / 1000
    print(f"Restore window {args.window_ms:g} ms. Equal pool shares <= {share / GIB:g} GiB/rank.")
    print("Slots are ceilings. An open result still needs a measured transfer and available HBM.")
    print("model              TP  MiB/rank  slots  min ms  required GB/s  verdict")
    for model in ("llama-3.1-8b", "qwen3-30b-a3b"):
        for tp in (4, 8):
            size, serial = restore(model, tp, window)
            if not math.isclose(serial, port["read_bytes_per_s"] * window):
                raise ValueError("check serial byte bound")
            seconds = size / port["read_bytes_per_s"]
            if args.shared_gb_s is not None:
                seconds = max(seconds, tp * size / (args.shared_gb_s * 1e9))
            slots = int(share // size)
            verdict = "no slot" if slots == 0 else "too slow" if seconds > window else "open"
            print(
                f"{model:18} {tp:2} {size / MIB:9g} {slots:6} {seconds * 1000:7.4f}"
                f" {tp * size / window / 1e9:14.3f}  {verdict}"
            )


if __name__ == "__main__":
    main()
