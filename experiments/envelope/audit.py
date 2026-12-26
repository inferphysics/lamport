"""Physics envelope audit of published speeds (issue #359).

A published tokens/s per user hides its precision, speculation and mapping. Before calibrating a
machine on it, ask which of the model's assumptions blocks reaching it: evaluate the plan once as
the machine file stands, then with each assumption moved to its physical best on its own, then
with all of them at once. A claim no scenario reaches points at a missing term, not a parameter.

    uv run --no-sync python experiments/envelope/audit.py [CLAIM_ID ...]

Scenarios (each applied alone, then "envelope" = every BF16 one together):
- host: no per-step or per-layer host overhead (calib-v1 c0, c1, layer = 0);
- links: no hop latency and 4x the machine file's link bandwidth on every level;
- compute: compute efficiency 1.0 for decode, prefill and attention;
- fp8: FP8 weights and KV (fewer bytes, so less spills to a slower tier);
- mtp: one speculative token per step from the model's own MTP layer, 0.8 acceptance (models
  with MTP layers only).

A claim may name a ``calibration`` (``public``); it is then also shown calibrated.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
ZERO = {"value": 0.0, "lo": 0.0, "hi": 0.0, "n": 0}


def _fit(v: float) -> dict[str, float | int]:
    return {"value": v, "lo": v, "hi": v, "n": 0}


def _calib(machine: dict[str, Any], *, host: bool = False, links: bool = False,
           compute: bool = False) -> dict[str, Any]:  # fmt: skip
    c: dict[str, Any] = {"schema": "calib-v1", "machine": machine["name"], "data_sha256": "0" * 64,
               "environment": "envelope audit (issue #359): assumptions at their physical best",
               "tier_read_bytes_per_s": {}, "efficiency": {}, "alpha_s": {},
               "beta_bytes_per_s": {}}  # fmt: skip
    if host:
        c.update(c0_s=ZERO, c1_s=ZERO, overhead_layer_s=ZERO)
    if links:
        for lvl in machine.get("topology", []):
            bw = _bytes(lvl["bytes_per_s"])
            c["alpha_s"][lvl["level"]] = ZERO
            c["beta_bytes_per_s"][lvl["level"]] = _fit(4 * bw)
    if compute:
        c["efficiency"] = {k: _fit(1.0) for k in ("decode", "prefill", "attention")}
    return c


def _bytes(s: str | float) -> float:
    if isinstance(s, (int, float)):
        return float(s)
    m = re.fullmatch(r"([\d.]+)\s*([KMGT]?)B/s", s.strip())
    assert m, s
    return float(m.group(1)) * {"": 1, "K": 1e3, "M": 1e6, "G": 1e9, "T": 1e12}[m.group(2)]


Calib = dict[str, Any] | str | None


def _plan(claim: dict[str, Any], calib: Calib, extra: list[str]) -> float | None:
    args = [
        "uv",
        "run",
        "--no-sync",
        "lamport",
        "plan",
        "--model",
        f"models/{claim['model']}",
        "--machine",
        f"machines/{claim['machine']}.yaml",
        "--concurrency",
        str(claim["concurrency"]),
        "--context",
        str(claim["context"]),
        *extra,
    ]
    with tempfile.TemporaryDirectory() as tmp:
        if isinstance(calib, str):
            args += ["--calibration", calib]
        elif calib is not None:
            path = Path(tmp) / "audit.calib.yaml"
            path.write_text(json.dumps(calib, indent=2))
            args += ["--calibration", str(path)]
        args += ["-o", str(Path(tmp) / "plan.json")]
        out = subprocess.run(args, cwd=ROOT, capture_output=True, text=True, check=False)
    m = re.search(r"predicted: ([\d.]+) ms/token", out.stdout)
    if m is None and "no MTP layers" in out.stderr:
        return None
    if m is None:
        raise RuntimeError(f"no prediction for {extra}: {out.stdout[-400:]}{out.stderr[-400:]}")
    return float(m.group(1)) / 1e3


def audit(claim: dict[str, Any]) -> dict[str, Any]:
    machine = yaml.safe_load((ROOT / "machines" / f"{claim['machine']}.yaml").read_text())
    bf16 = ["--weights", "bf16", "--kv", "bf16"]
    scenarios = {
        "as published machine file": (None, bf16),
        **({"publicly calibrated": (claim["calibration"], bf16)} if "calibration" in claim else {}),
        "host": (_calib(machine, host=True), bf16),
        "links": (_calib(machine, links=True), bf16),
        "compute": (_calib(machine, compute=True), bf16),
        "fp8": (None, ["--weights", "fp8", "--kv", "fp8"]),
        "mtp": (None, [*bf16, "--spec-k", "1", "--acceptance", "0.8"]),
        "envelope (host + links + compute, BF16)": (
            _calib(machine, host=True, links=True, compute=True),
            bf16,
        ),
    }
    target = 1.0 / claim["tok_s_per_user"]
    rows = []
    for name, (calib, extra) in scenarios.items():
        t = _plan(claim, calib, extra)
        if t is None:
            print(f"  {name:42} n/a (the model has no MTP layers)", flush=True)
            continue
        rows.append({"scenario": name, "s_per_token": t, "tok_s_per_user": 1.0 / t,
                     "reaches_claim": t <= target})  # fmt: skip
        print(
            f"  {name:42} {t * 1e3:7.3f} ms/token {1 / t:7.1f} tok/s"
            f"  {'reaches' if t <= target else 'short by ' + format(t / target - 1, '.1%')}",
            flush=True,
        )
    return {"claim": claim, "rows": rows}


if __name__ == "__main__":
    claims = yaml.safe_load((HERE / "claims.yaml").read_text())
    want = set(sys.argv[1:])
    out = []
    for c in claims:
        if want and c["id"] not in want:
            continue
        print(
            f"{c['id']}: claim {c['tok_s_per_user']} tok/s per user "
            f"({1e3 / c['tok_s_per_user']:.3f} ms/token)"
        )
        out.append(audit(c))
    (HERE / "results.json").write_text(json.dumps(out, indent=2) + "\n")
