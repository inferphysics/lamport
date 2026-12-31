"""Verify a local snapshot of llm-serving-bench-runs or list the exact input paths.

No model, network or GPU needed. See README.md for what a 40-step observation means.
"""

from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter, defaultdict
from datetime import datetime, tzinfo
from functools import lru_cache
from pathlib import Path
from statistics import median
from typing import NamedTuple

REPO = "hoangphu7122002ai/llm-serving-bench-runs"
REV = "b4d3044243627e101327b3bb75efd7fba77607e2"
URL = f"https://huggingface.co/datasets/{REPO}/tree/{REV}/runs/"
ROOT = Path(__file__).resolve().parents[2]
MACHINE = "l40sx2-pcie"
OUTPUT = ROOT / "calibrations/public/corpus/l40s-sessions.yaml"
STEPS = 40
# Directory, tensor parallelism, levels per arm. Repeats and replicas share a source.
SESSIONS = [
    ("20261127-0454_session40a_l40s-box-parity", 1, 3),
    ("20261127-0842_session40c_l40s-box-tp2", 2, 2),
    ("20261127-0908_session40b_l40s-box-length", 1, 5),
    ("20261127-1025_session40c_l40s-box-tp2", 2, 6),
    ("20261127-1319_session40i_l40s-box-tp2-pcie", 2, 2),
    ("20261128-9300_session41c_l40s-box-prefix-sglang-a", 1, 3),
    ("20261128-9400_session41d_l40s-box-prefix-sglang-b", 1, 3),
    ("20261129-9700_session44a_l40s-box-moe-tp2", 2, 5),
    ("20261129-9800_session44b_l40s-box-moe-length", 1, 6),
]


def arms(session: str) -> tuple[str, ...]:
    if "40i_" in session:
        return ("validate-default", "validate-no-custom-ar")
    if "prefix-sglang" in session:
        return ("validate-radix-off",)
    return ("validate",)


def logs(session: str) -> tuple[str, ...]:
    if session.endswith("length"):
        return ("replica0.server.log", "replica1.server.log")
    return ("server.log",)


def paths(clients: bool) -> list[str]:
    out = []
    for name, _, _ in SESSIONS:
        folder = f"runs/{name}"
        out.append(f"{folder}/nvidia-smi.txt")
        for arm in arms(name):
            files = ["metadata.json", "engine_cmd.txt", "levels/*U=*.json", *logs(name)]
            if clients:
                prefix = "rep*_U=" if any(k in name for k in ("40a_", "41c_", "41d_")) else "U="
                files.extend((f"levels/{prefix}*[0-9].parquet", "levels/*U=*.canary.jsonl"))
            out.extend(f"{folder}/{arm}/{f}" for f in files)
    return out


def check(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError(message)


def windows(folder: Path, count: int) -> tuple[tzinfo, dict[str, tuple[float, float]]]:
    meta = json.loads((folder / "metadata.json").read_text())
    check(meta["gpu"] == "L40S" and not meta["git_dirty"] and meta["status"] == "ok", str(folder))
    start = datetime.strptime(meta["started_at"], "%Y-%m-%dT%H:%M:%S%z")
    zone = start.tzinfo
    if zone is None:
        raise ValueError("metadata needs a UTC offset")
    files = sorted(folder.glob("levels/*U=*.json"))
    check(len(files) == count, f"missing levels in {folder}")
    out = {}
    for file in files:
        level = json.loads(file.read_text())
        if not level["n"] or level["n_failed"] or level["n_rejected"]:
            continue
        lo, hi = level["window_epoch"]
        check(start.timestamp() <= lo < hi, file.name)
        check(all(hi <= x or lo >= y for x, y in out.values()), "overlapping levels")
        out[file.stem] = (lo, hi)
    check(bool(out), f"no complete levels in {folder}")
    return zone, out


def verify(folder: Path, text: str, tp: int, checkpoint: str) -> None:
    smi = (folder.parent / "nvidia-smi.txt").read_text()
    check(smi.count("NVIDIA L40S") == 2 and smi.count("46068MiB") == 2, "GPU inventory")
    check("Driver Version: 580.178.04" in smi, "driver")
    cmd = (folder / "engine_cmd.txt").read_text()
    check("sglang.launch_server" in cmd and checkpoint in cmd, "launch")
    check(text.count("server_args=") == 1, "missing startup or restart")
    header = next(line for line in text.splitlines() if "server_args=" in line)
    check(f"/{checkpoint}'" in header, "checkpoint")
    off = folder.name == "validate-radix-off"
    no_ar = folder.name == "validate-no-custom-ar"
    expected = {
        "tp_size": tp,
        "dp_size": 1,
        "pp_size": 1,
        "ep_size": 1,
        "kv_cache_dtype": "fp8_e4m3",
        "page_size": 1,
        "decode_log_interval": STEPS,
        "attention_backend": "flashinfer",
        "sampling_backend": "flashinfer",
        "chunked_prefill_size": 256,
        "enable_mixed_chunk": True,
        "speculative_algorithm": None,
        "disable_radix_cache": off,
        "disable_custom_all_reduce": no_ar,
        "disable_overlap_schedule": False,
    }
    for key, value in expected.items():
        check(f"'{key}': {value!r}," in header, f"unexpected {key}")
    check("Detected fp8 checkpoint." in text, "weight format")
    check(text.count("KV Cache is allocated. dtype: torch.float8_e4m3fn,") == tp, "KV allocation")
    if tp == 2 and not no_ar:
        check("platform lacks GPU P2P capability or P2P test failed" in text, "peer access")


DECODE = re.compile(
    r"\[([0-9: -]{19})(?: TP0)?\] Decode batch, #running-req: (\d+), #token: (\d+), "
    r"token usage: [\d.]+, cuda graph: True, gen throughput \(token/s\): ([\d.]+), "
    r"#queue-req: (\d+)"
)
BREAK = re.compile("Prefill batch|retract|failed to|abort request|out of memory|warn|error", re.I)


class Tick(NamedTuple):
    time: int
    batch: int
    used: int
    rate: float
    queue: int


class Sample(NamedTuple):
    batch: int
    context: float
    ms: float
    episode: int


def collect(
    text: str,
    zone: tzinfo,
    levels: dict[str, tuple[float, float]],
    radix_off: bool,
    counts: Counter[str],
) -> list[Sample]:
    """A decode report ends a window. The reported throughput belongs to that window."""

    @lru_cache(maxsize=128)
    def seconds(raw: str) -> int:
        return int(datetime.fromisoformat(raw).replace(tzinfo=zone).timestamp())

    prev = None
    samples = []
    episode = 0
    for i, line in enumerate(text.splitlines()):
        if BREAK.search(line):
            prev = None
        if "Decode batch" not in line:
            continue
        counts["reports"] += 1
        match = DECODE.fullmatch(line)
        if not match:
            prev = None
            continue
        stamp, c, n, r, q = match.groups()
        cur = Tick(seconds(stamp), int(c), int(n), float(r), int(q))
        a, prev = prev, cur
        batch = cur.batch
        if not (
            a
            and batch == a.batch > 0
            and a.queue == cur.queue == 0
            and a.used >= batch
            and cur.used - a.used == STEPS * batch
            and math.isfinite(cur.rate)
            and cur.rate > 0
            # Logged wall times are second buckets, rates rounded to 0.01 token/s.
            and abs((cur.time - a.time) - STEPS * batch / cur.rate) < 1.01
        ):
            episode = i
            continue
        # Both timestamp buckets must be wholly inside the SAME measured level.
        if not any(lo <= a.time <= cur.time <= hi - 1 for lo, hi in levels.values()):
            episode = i
            continue
        counts["stable"] += 1
        if batch > 1 and not radix_off:
            counts["shared"] += 1
            continue
        samples.append(Sample(batch, a.used / batch, 1000 * batch / cur.rate, episode))
    return samples


def cells(samples: list[Sample]) -> dict[tuple[int, str], list[Sample]]:
    groups = defaultdict(list)
    for x in samples:
        bucket = "short" if x.context < 1024 else "long" if x.context >= 4096 else "medium"
        groups[x.batch, bucket].append(x)
    return {
        key: v
        for key, v in sorted(groups.items())
        if len(v) >= 10 and len({x.episode for x in v}) >= 5
    }


def corpus(data: Path) -> str:
    lines = [
        f"# {REPO}, CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/).",
        "# Aggregated from the pinned logs by experiments/l40s_sessions/extract.py.",
        "# ITL is server time per decode step over a 40-step window, not client latency.",
        "# ISL is resident KV per sequence at window entry, OSL is window length.",
        "# FlashInfer, driver 580.178.04, FP8 E4M3 KV, mixed chunk 256, SGLang setup pin.",
        "# Paths in notes are relative to the session URL. See experiments/l40s_sessions.",
        "points:",
    ]
    counts: Counter[str] = Counter()
    for name, tp, length in SESSIONS:
        model = "qwen3-30b-a3b" if "session44" in name else "qwen3-4b"
        checkpoint = model + "-instruct-2507-fp8"
        for arm in arms(name):
            d = data / "runs" / name / arm
            zone, levels = windows(d, length)
            off = arm == "validate-radix-off"
            for log in logs(name):
                text = (d / log).read_text()
                verify(d, text, tp, checkpoint)
                samples = collect(text, zone, levels, off, counts)
                tag = (arm.removeprefix("validate") + "-" + log.removesuffix("server.log")).strip(
                    "-."
                )
                key = "-".join(filter(None, ["l40s", name[9:13], tag]))
                for (batch, bucket), group in cells(samples).items():
                    episodes = len({x.episode for x in group})
                    counts.update(cells=1, retained=len(group), episodes=episodes)
                    start = round(median(x.context for x in group))
                    value = median(x.ms for x in group)
                    date = datetime.strptime(name[:8], "%Y%m%d").date()
                    notes = (
                        f"{arm}/{log}, {checkpoint}, radix {'off' if off else 'on'}, "
                        f"{len(group)} windows in {episodes} stretches. "
                        "ISL = resident KV/seq, OSL = decode steps."
                    )
                    lines.extend(
                        [
                            f"  - id: {key}-c{batch}-{bucket}",
                            f"    source: {{url: {URL}{name}, kind: open-benchmark, "
                            f"date: '{date}', evidence: raw-file}}",
                            "    engine: sglang",
                            "    engine_version: '0.5.20 (setup pin)'",
                            f"    model: {model}",
                            f"    machine: {MACHINE}",
                            f"    tp: {tp}",
                            "    weight_format: fp8",
                            "    kv_format: fp8",
                            "    metric: itl",
                            "    statistic: median",
                            f"    value: {value:.8f}",
                            "    unit: ms",
                            f"    concurrency: {batch}",
                            f"    isl: {start}",
                            f"    osl: {STEPS}",
                            "    single_batch: true",
                            f"    notes: {notes}",
                        ]
                    )
    print(dict(counts))
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path, nargs="?")
    parser.add_argument("--paths", action="store_true", help="print download patterns")
    parser.add_argument("--clients", action="store_true", help="include the optional client audit")
    parser.add_argument("--write", action="store_true", help="replace the checked-in fixture")
    args = parser.parse_args()
    if args.paths:
        print("\n".join(paths(args.clients)))
        return
    if args.data is None:
        parser.error("a local snapshot directory is required")
    payloads = {OUTPUT: corpus(args.data).encode()}
    if args.clients:
        from client import control

        payloads[Path(__file__).with_name("client.csv")] = control(args.data).encode()
    for dst, payload in payloads.items():
        if args.write:
            dst.write_bytes(payload)
        else:
            check(dst.read_bytes() == payload, f"fixture mismatch: {dst}")
            print(f"verified {dst.name}")


if __name__ == "__main__":
    main()
