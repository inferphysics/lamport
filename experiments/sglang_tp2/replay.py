"""Verify the pinned SGLang TP2 client records against run summaries and server logs."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import statistics
from pathlib import Path
from typing import Any
from urllib.request import urlopen

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUTPUT = ROOT / "calibrations/public/corpus/sglang_maxq_tp2.yaml"
DATASET = "https://huggingface.co/datasets/rlaope/rtx-pro-6000-maxq-sglang-serving"
REV = "49373db0286941c38410ec3376fdbca06eccbbac"
RAW = "data/raw/two_gpu"
VERSION = "0.5.24.dev2112+g4cbe4cbf4"
MACHINE = "rtx-pro-6000-maxq-x2-pcie"
# Each key denotes one entire raw benchmark file, a group in leave_one_source_out.
MODELS = {
    "glm-4.5-air-fp8__default__tp2": ("glm-4.5-air", "zai-org/GLM-4.5-Air-FP8", "fp8"),
    "gpt-oss-120b__default__tp2": ("gpt-oss-120b", "openai/gpt-oss-120b", "bf16"),
    "llama-3.3-70b-fp8__flashinfer__tp2": (
        "llama-3.1-70b",
        "RedHatAI/Llama-3.3-70B-Instruct-FP8-dynamic",
        "fp8",
    ),
    "qwen3-32b-bf16__flashinfer__tp2": ("qwen3-32b", "Qwen/Qwen3-32B", "bf16"),
    "qwen3-32b-fp8__flashinfer__tp2": ("qwen3-32b", "Qwen/Qwen3-32B-FP8", "fp8"),
    "qwen3-next-80b-a3b-fp8__default__tp2": (
        "qwen3-next-80b-a3b",
        "Qwen/Qwen3-Next-80B-A3B-Instruct-FP8",
        "fp8",
    ),
}
FIELDS = (
    "completed",
    "max_concurrency",
    "duration",
    "output_throughput",
    "total_input_tokens",
    "total_output_tokens",
    "mean_ttft_ms",
    "mean_tpot_ms",
    "median_tpot_ms",
    "mean_e2e_latency_ms",
)
BATCH = re.compile(r"Decode batch, #running-req: (\d+),.*?#queue-req: (\d+)")
PREFILL = re.compile(r"Prefill batch,.*?#queue-req: (\d+)")
Row = dict[str, Any]


def fetch_or_verify(root: Path, *, fetch: bool) -> None:
    """Download only the input files listed in the manifest. Never overwrite local data."""
    hashes = json.loads((HERE / "sha256.json").read_text(encoding="utf-8"))
    for name, digest in hashes.items():
        target = root / name
        if not target.resolve().is_relative_to(root.resolve()):
            raise ValueError(f"unexpected path: {name}")
        missing = not target.exists()
        if fetch and missing:
            with urlopen(f"{DATASET}/resolve/{REV}/{name}", timeout=60) as response:
                data = response.read(1 << 20)
        else:
            data = target.read_bytes()
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f"source digest mismatch: {name}")
        if missing:
            target.parent.mkdir(exist_ok=True, parents=True)
            with target.open("xb") as stream:
                stream.write(data)


def probe(doc: Row) -> tuple[int, int, float]:
    """Fit time_us = alpha_us + payload_B / beta_B_per_us using all ten payloads."""
    rows = doc["res"]
    if doc["ws"] != 2 or doc["ca_disabled"] or doc["ca"] != "CustomAllreduce":
        raise ValueError("expected a two-rank CustomAllreduce probe")
    if set(rows) != {str(2**i) for i in range(10)} or not all(
        row["correct"] and row["KiB"] == int(key) * 10 for key, row in rows.items()
    ):
        raise ValueError("invalid probe payload or result")
    fit = statistics.linear_regression(
        [row["KiB"] * 1024 for row in rows.values()],
        [row["sglang_us"] for row in rows.values()],
    )
    worst = max(
        abs(fit.intercept + fit.slope * row["KiB"] * 1024 - row["sglang_us"])
        for row in rows.values()
    )
    return round(fit.intercept * 1000), round(1e6 / fit.slope), worst


def windows(log: str) -> list[str]:
    """A warmup precedes the next flush. Stop at the *first* end-of-benchmark query."""
    if set(re.findall(r"KV Cache is allocated\. dtype: (\S+),", log)) != {"torch.bfloat16"}:
        raise ValueError("unexpected or missing KV type")
    result = []
    for chunk in log.split("Cache flushed successfully")[1:]:
        window, sep, _ = chunk.partition("GET /server_info ")
        if not sep:
            raise ValueError("missing end of measured window")
        result.append(window)
    return result


def check_batch(window: str, count: int) -> list[tuple[int, int]]:
    posts = re.findall(r'POST /generate HTTP/[\d.]+" (\d+)', window)
    if len(posts) != count or set(posts) != {"200"}:
        raise ValueError("generation request count/status mismatch")
    sampled = [(int(a), int(b)) for a, b in BATCH.findall(window)]
    if not sampled or len(sampled) != window.count("Decode batch,"):
        raise ValueError("missing or malformed decode observations")
    return sampled


def prefill_queue(window: str) -> int:
    """Report the largest observed prefill queue independently of decode admission."""
    waiting = PREFILL.findall(window)
    if not waiting or len(waiting) != window.count("Prefill batch,"):
        raise ValueError("missing or malformed prefill observations")
    return max(map(int, waiting))


def lengths(row: Row, bench: Row) -> tuple[int, int]:
    if any(bench[k] != row[k] for k in FIELDS) or row["status"] != "ok" or row["rc"] != 0:
        raise ValueError("client and run summary disagree")
    n = bench["completed"]
    if not n or n != row["num_prompts"] or n <= bench["max_concurrency"]:
        raise ValueError("not a complete, multi-wave run")
    isl, r = divmod(bench["total_input_tokens"], n)
    osl, s = divmod(bench["total_output_tokens"], n)
    if r or s or isl < 1 or osl < 2 or osl != row["output_len"] or bench["random_range_ratio"] != 1:
        raise ValueError("unexpected token counts")
    tpot = (bench["mean_e2e_latency_ms"] - bench["mean_ttft_ms"]) / (osl - 1)
    if not math.isclose(tpot, bench["mean_tpot_ms"], rel_tol=1e-10):
        raise ValueError("mean TPOT identity failed")
    if bench["duration"] <= 0 or not math.isclose(
        bench["total_output_tokens"] / bench["duration"], bench["output_throughput"], rel_tol=1e-10
    ):
        raise ValueError("output throughput identity failed")
    return isl, osl


def check_engine(config: str, bench: Row) -> None:
    info = bench["server_info"]
    if any(
        info[k] != size
        for k, size in {"tp_size": 2, "dp_size": 1, "ep_size": 1, "pp_size": 1}.items()
    ):
        raise ValueError("incorrect parallelism")
    if (
        info["model_path"] != MODELS[config][1]
        or info["enable_dp_attention"]
        or info["speculative_algorithm"]
        or info["version"] != VERSION
        or info["disable_custom_all_reduce"]
        or bench["dataset_name"] != "random"
        or bench["backend"] != "sglang"
    ):
        raise ValueError("unexpected serving configuration")


def convert(root: Path, *, statistic: str = "median") -> tuple[list[Row], list[Row]]:
    """Attach mean TTFT and throughput only to the published median TPOT series."""
    base = root / RAW
    runs = [
        json.loads(line) for line in (base / "runs.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    points: list[Row] = []
    audit: list[Row] = []
    for config, (model, checkpoint, fmt) in MODELS.items():
        relative = f"{RAW}/bench_raw/{config}.jsonl"
        clients = [
            json.loads(line) for line in (root / relative).read_text(encoding="utf-8").splitlines()
        ]
        summaries = [row for row in runs if row["config_id"] == config]
        log = (base / f"server_logs/{config}.log").read_text(encoding="utf-8")
        grouped = windows(log)
        if len(summaries) != 14:
            raise ValueError(f"{config} needs all 14 settings")
        for index, (row, bench, window) in enumerate(
            zip(summaries, clients, grouped, strict=True), 1
        ):
            check_engine(config, bench)
            isl, osl = lengths(row, bench)
            samples = check_batch(window, bench["completed"])
            c = bench["max_concurrency"]
            ident = f"maxq-{config.split('__')[0]}-{isl}-{osl}-c{c}"
            accepted = set(samples) == {(c, 0)}
            audit.append(
                {
                    "id": ident,
                    "completed": bench["completed"],
                    "accepted": accepted,
                    "samples": len(samples),
                    "running": sorted({n for n, _ in samples}),
                    "max_queue": max(q for _, q in samples),
                    "prefill_queue": prefill_queue(window),
                }
            )
            if not accepted:
                continue
            point: Row = {
                "id": ident,
                "source": {
                    "url": f"{DATASET}/blob/{REV}/{relative}",
                    "kind": "community",
                    "date": row["ts"][:10],
                    "evidence": "raw-file",
                },
                "engine": "sglang",
                "engine_version": VERSION,
                "model": model,
                "machine": MACHINE,
                "tp": 2,
                "weight_format": fmt,
                "kv_format": "bf16",
                "concurrency": c,
                "isl": isl,
                "osl": osl,
                "metric": "tpot",
                "statistic": statistic,
                "value": bench[f"{statistic}_tpot_ms"],
                "unit": "ms",
                "notes": f"rlaope line {index}, {checkpoint}, "
                f"{bench['server_info']['attention_backend']}, "
                f"{bench['completed']} prompts. Client token totals per completion.",
            }
            if model == "gpt-oss-120b":
                point["expert_format"] = "mxfp4"
            points.append(point)
            if statistic == "median":
                # The two additional metrics are distinct measurements of this same run.
                points.append(
                    point
                    | {
                        "id": ident + "-ttft",
                        "metric": "ttft",
                        "statistic": "mean",
                        "value": bench["mean_ttft_ms"],
                    }
                )
                points.append(
                    point
                    | {
                        "id": ident + "-throughput",
                        "metric": "throughput",
                        "statistic": "mean",
                        "value": bench["output_throughput"],
                        "unit": "tok/s",
                    }
                )
    return points, audit


def document(points: list[Row]) -> str:
    return (
        "# rlaope, SGLang on two RTX PRO 6000 Max-Q cards (CC BY 4.0).\n"
        "# TP2 log conversion, attribution and checks in experiments/sglang_tp2/.\n"
        + json.dumps({"points": points}, indent=1, allow_nan=False)
        + "\n"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="directory containing the dataset's data/ tree")
    parser.add_argument("--fetch", action="store_true", help="fetch missing pinned source files")
    parser.add_argument("--write", action="store_true", help="regenerate this corpus")
    args = parser.parse_args()
    fetch_or_verify(args.root, fetch=args.fetch)
    for ipc in (0, 1):
        src = args.root / RAW / f"allreduce_probe/ar_probe_pcie_ipc_{ipc}.json"
        hop, bandwidth, residual = probe(json.loads(src.read_bytes()))
        print(f"IPC={ipc} {hop} ns, {bandwidth} B/s, max residual {residual:.3f} us")
    points, audit = convert(args.root)
    print(
        f"{sum(a['accepted'] for a in audit)}/{len(audit)} settings, {len(points)} metrics, "
        f"{sum(a['completed'] for a in audit)} completions"
    )
    print(f"{sum(a['samples'] for a in audit if a['accepted'])} retained decode samples")
    print(f"{sum(a['accepted'] and a['prefill_queue'] > 0 for a in audit)} with a prefill queue")
    for row in audit:
        if not row["accepted"]:
            print("excluded", row)
    text = document(points)
    if args.write:
        OUTPUT.write_text(text, encoding="utf-8", newline="\n")
    elif text != OUTPUT.read_text(encoding="utf-8"):
        raise ValueError("replayed points differ from the committed corpus")


if __name__ == "__main__":
    main()
