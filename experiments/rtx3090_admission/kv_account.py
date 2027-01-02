"""Extract numeric engine observations and check the cache arithmetic for this study."""

from __future__ import annotations

import json
import math
import re
import sys
from pathlib import Path
from typing import Any

GIB = 1 << 30
BLOCK = 64
ROLES = ("baseline", "plan")
# vLLM v0.34.0. The repeated fields come from distinct log messages.
START = (
    r"Free memory on device \(([\d.]+)/([\d.]+) GiB\) on startup\. "
    r"Desired GPU memory utilization is \(([\d.]+), ([\d.]+) GiB\)\. "
    r"Actual usage is ([\d.]+) GiB for consumed memory \(weights \+ non-torch\), "
    r"([\d.]+) GiB for peak activation, and ([\d.]+) GiB for CUDAGraph memory"
)
FITTED = (
    r"Memory after warmup: ([\d.]+) GiB free, ([\d.]+) GiB committed to the KV cache, "
    r"([\d.]+) GiB kept for transient activations \(([\d.]+) GiB allocated at peak, "
    r"([\d.]+) GiB of torch reservation growth\); (\d+) KV cache blocks \(([\d.]+) GiB\) "
    r"fit within the requested ([\d.]+) GiB"
)
DIMENSIONS = ("num_hidden_layers", "num_key_value_heads", "head_dim")


def check(ok: bool, reason: str) -> None:
    if not ok:
        raise ValueError(reason)


def extract(log: Path) -> dict[str, Any]:
    data = log.read_text(encoding="utf-8", errors="replace")
    check(data.count("Initializing a V1 LLM engine (v0.34.0)") == 1, "engine version")
    (startup,) = re.findall(START, data)
    (tokens,) = re.findall(r"GPU KV cache size: ([0-9,]+) tokens", data)
    overrides = re.findall(r"with num_gpu_blocks_override=(\d+)", data)
    out = dict(
        zip(
            ("initial", "total", "fraction", "requested", "weights_non_torch", "peak", "graph"),
            map(float, startup),
            strict=True,
        )
    )
    out["tokens"] = int(tokens.replace(",", ""))
    if overrides:
        (override,) = overrides
        out["override_blocks"] = int(override)
    fit = re.findall(FITTED, data)
    extensions = re.findall(r"Extended KV cache to (\d+) blocks \(([\d.]+) GiB\)", data)
    if not fit and not extensions and overrides:
        return out
    (values,) = fit
    ((actual, gib),) = extensions
    out.update(
        zip(
            ("free", "committed", "reserve", "transient", "growth"),
            map(float, values[:5]),
            strict=True,
        )
    )
    check(float(values[7]) == out["requested"], "cap disagreement")
    check(float(values[6]) == float(gib) and int(values[5]) == int(actual), "block disagreement")
    out["blocks"] = int(actual)
    out["payload"] = float(gib)
    return out


def account(
    obs: dict[str, Any], engine: dict[str, Any], config: dict[str, Any], override: int | None
) -> dict[str, float]:
    """Check logical bytes against the observed budget, allowing for printed precision."""
    check(
        all(type(v) in (float, int) and math.isfinite(v) and v >= 0 for v in obs.values()),
        "invalid memory quantity",
    )
    check(obs["tokens"] == engine["kv_tokens"], "size differs from engine")
    check(obs["graph"] == engine["graph_gib"], "graph differs from engine")
    check(obs["fraction"] == 0.9, "memory fraction")
    check(abs(obs["requested"] - obs["total"] * obs["fraction"]) <= 0.01, "memory target")
    check(obs["initial"] <= obs["total"], "free memory above total")
    check(obs.get("override_blocks") == override, "unexpected override")
    if override is not None:
        check(obs["tokens"] == BLOCK * override, "unconfirmed override")
    blocks, partial = divmod(obs["tokens"], BLOCK)
    check(partial == 0 and blocks > 1, "incomplete block")
    # One null block is reserved by the engine. Do not count it towards admission.
    result = {"usable_blocks": blocks - 1}
    if "blocks" not in obs:
        check(override is not None, "missing post-warmup observations")
        return result
    check(obs["blocks"] == blocks, "extended size")
    # Full attention, BF16, one device. Each position stores one K and V in all layers.
    per_position = 2 * 2 * math.prod(config[k] for k in DIMENSIONS)
    payload = obs["tokens"] * per_position / GIB
    check(round(payload, 2) == obs["payload"], "byte count")
    check(obs["reserve"] == max(obs["transient"], obs["growth"]), "transient reserve")
    check(obs["free"] <= obs["initial"], "post-warmup memory")
    # The budget cap binds instead of the safety margin for this experiment.
    withheld = obs["initial"] - obs["requested"]
    check(withheld - 0.01 > max(1, (obs["transient"] + 0.005) * 0.75), "margin binds")
    headroom = obs["free"] + obs["committed"] - withheld - obs["reserve"]
    # Each of the five printed inputs is rounded to the nearest 0.01 GiB.
    check(payload <= headroom + 0.025, "logical bytes exceed the measured budget")
    result.update(payload_GiB=payload, estimated_budget_GiB=round(headroom, 3))
    return result


if __name__ == "__main__":
    (directory,) = sys.argv[1:]
    records = {k: extract(Path(directory) / f"{k}.0.log") for k in ROLES}
    print(json.dumps(records, allow_nan=False, indent=2, sort_keys=True))
