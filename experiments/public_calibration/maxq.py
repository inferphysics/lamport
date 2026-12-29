"""Score each held-out Max-Q model from the checked-in SGLang corpus.

Pass the pinned dataset's data/ directory to also verify the benchmark and server logs.
The two_gpu TP1 repeat is a check on the published experiment, never a training row.
"""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path
from statistics import median

REPO = "https://huggingface.co/datasets/rlaope/rtx-pro-6000-maxq-sglang-serving"
REV = "49373db0286941c38410ec3376fdbca06eccbbac"
COMMIT = "8fdaa8787b264d09eee3b7e1dd64edaff1b9674b"
MACHINE = "rtx-pro-6000-maxq-1"
ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "calibrations/public/corpus/maxq.yaml"
# Only models represented in Lamport, one backend, TP1, no special runner or KV overrides.
CHECKPOINTS = {
    "llama-3.1-8b-bf16": "unsloth/Llama-3.1-8B-Instruct",
    "llama-3.1-8b-fp8": "RedHatAI/Meta-Llama-3.1-8B-Instruct-FP8",
    "qwen3-30b-a3b-bf16": "Qwen/Qwen3-30B-A3B",
    "qwen3-30b-a3b-fp8": "Qwen/Qwen3-30B-A3B-FP8",
    "qwen3-32b-fp8": "Qwen/Qwen3-32B-FP8",
}
METRICS = (
    ("tpot", "mean", "mean_tpot_ms", "ms"),
    ("ttft", "median", "median_ttft_ms", "ms"),
    ("throughput", "mean", "output_throughput", "tok/s"),
)
# Each configuration sweeps the same grid. The longest workload stops at C=64.
GRID = [(i, o, c) for i, o in [(1024, 128), (128, 1024), (4096, 512)]
        for c in [1, 4, 16, 64, 256] if i != 4096 or c != 256]  # fmt: skip


def require(ok: bool, where: str) -> None:
    if not ok:
        raise ValueError(where)


def samples(log: str, n: int) -> list[int]:
    """From the completed flush to the first server query, excluding the next warm-up."""
    interval = log.split("GET /server_info", 1)[0]
    require(interval.count('POST /generate HTTP/1.1" 200 OK') == n, "wrong request count")
    return [int(v) for v in re.findall(r"Decode batch, #running-req: (\d+)", interval)]


def read(data: Path, key: str, *, repeat: bool = False) -> tuple[list[dict], int]:
    folder = "two_gpu" if repeat else "main"
    cfg = key + "__flashinfer" + ("__tp1" if repeat else "")
    env = json.loads(
        (data / ("environment_2gpu.json" if repeat else "environment.json")).read_bytes()
    )
    gpus = env["gpus"] if repeat else [env["gpu"]]
    commit = "0de06898bdb266e8164d3cf84bf8e3c71092cc93" if repeat else COMMIT
    require(env["sglang_commit"] == commit, folder)
    require(all("RTX PRO 6000 Blackwell Max-Q" in g and "300.00 W" in g for g in gpus), folder)
    base = data / "raw" / folder
    path = base / "bench_raw" / f"{cfg}.jsonl"
    logs = (base / "server_logs" / f"{cfg}.log").read_text(encoding="utf-8")
    runs = re.split(r"POST /flush_cache[^\n]*200 OK", logs)[1:]
    raw = path.read_text(encoding="utf-8").splitlines()
    rows, checked = [], 0
    for line, log, (isl, osl, c) in zip(raw, runs, GRID, strict=True):
        rec = json.loads(line)
        tag = f"{cfg}|in{isl}-out{osl}|c{c}"
        server = rec["server_info"]
        require(server["version"] == env["packages"]["sglang"], tag)
        require(rec["tag"] == tag and rec["backend"] == "sglang", tag)
        require(server["model_path"] == CHECKPOINTS[key], tag)
        require(all(server[f"{axis}_size"] == 1 for axis in ("tp", "dp", "ep", "pp")), tag)
        require(server["attention_backend"] == "flashinfer", tag)
        require(not server["speculative_algorithm"] and not server["enable_dp_attention"], tag)
        require(rec["dataset_name"] == "random" and rec["random_range_ratio"] == 1, tag)
        require(rec["max_concurrency"] == c and rec["request_rate"] == math.inf, tag)
        require((rec["random_input_len"], rec["random_output_len"]) == (isl, osl), tag)
        n = rec["completed"]
        require(n == {1: 6, 4: 16, 16: 48, 64: 128, 256: 512}[c], tag)
        require(rec["total_output_tokens"] == n * osl, tag)
        # The Llama client reports one fewer token per prompt than its requested length.
        measured, rem = divmod(rec["total_input_tokens"], n)
        require(rem == 0 and measured == isl - int(key.startswith("llama")), tag)
        capacity = server["max_total_num_tokens"]
        require(f"KV Cache is allocated. dtype: torch.bfloat16, #tokens: {capacity}," in logs, tag)
        require(c <= server["internal_states"][0]["effective_max_running_requests_per_dp"], tag)
        running = samples(log, n)
        require(bool(running), tag)
        if c * (isl + osl) > capacity:
            require(max(running) < c, tag)
            continue
        require(set(running) == {c}, tag)
        checked += len(running)
        rows.append({"isl": measured, "osl": osl, "concurrency": c, "n": n, "record": rec})
    return rows, checked


def check_repeat(data: Path) -> None:
    """A second measurement of the same shapes. Report drift, never add to the fit."""
    key = "qwen3-32b-fp8"
    first, _ = read(data, key)
    repeat, _ = read(data, key, repeat=True)
    deltas = []
    for a, b in zip(first, repeat, strict=True):
        require(all(a[k] == b[k] for k in ("isl", "osl", "concurrency")), "TP1 shape mismatch")
        deltas.append(abs(b["record"]["mean_tpot_ms"] / a["record"]["mean_tpot_ms"] - 1))
    print(
        f"TP1 repeat: {len(deltas)} pairs, median |TPOT change| {median(deltas):.2%}, "
        f"max {max(deltas):.2%}"
    )


def render(data: Path) -> str:
    """Use YAML merges so each raw source URL and its settings occur only once."""
    out = [
        "# Adapted from rlaope, SGLang serving on RTX PRO 6000 Blackwell Max-Q (300 W).",
        f"# {REPO}/tree/{REV}",
        "# CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/). Selected and reformatted.",
        "# From experiments/public_calibration/maxq.py. See docs/design/public-calibration.md.",
        "configs:",
    ]
    points = ["points:"]
    count = total = 0
    for idx, key in enumerate(CHECKPOINTS):
        rows, checked = read(data, key)
        total += checked
        count += len(rows)
        model, weight = key.rsplit("-", 1)
        cfg = key + "__flashinfer"
        url = f"{REPO}/blob/{REV}/data/raw/main/bench_raw/{cfg}.jsonl"
        out += [
            f"  {cfg}: &config{idx}",
            f"    source: {{url: {url}, date: '2026-11-25', "
            "kind: open-benchmark, evidence: raw-file}",
            "    engine: sglang",
            f"    engine_version: {COMMIT}",
            f"    machine: {MACHINE}",
            f"    model: {model}",
            "    tp: 1",
            f"    weight_format: {weight}",
            "    kv_format: bf16",
        ]
        for row in rows:
            rec = row["record"]
            tag = rec["tag"].replace("__flashinfer", "").replace("|", "-")
            for metric, statistic, field, unit in METRICS:
                value = rec[field]
                require(math.isfinite(value) and value > 0, rec["tag"])
                points += [
                    f"  - {{<<: *config{idx}, id: maxq-{tag}-{metric}, isl: {row['isl']}, "
                    f"osl: {row['osl']}, concurrency: {row['concurrency']},",
                    f"     metric: {metric}, statistic: {statistic}, value: {value}, unit: {unit}, "
                    f"notes: '{row['n']} requests, FlashInfer'}}",
                ]
    print(f"{count} workloads, {total} decode batch observations")
    return "\n".join(out + points) + "\n"


def transfer() -> None:
    """Leave all precisions of one model out together, as in evaluate.py."""
    import numpy as np
    from lamport import machine, public

    base = machine.load(ROOT / f"machines/{MACHINE}.yaml").data
    names = public.DECODE_PARAMS
    sp = public.space(base, names, engine="sglang")
    pr = public.Predictor(ROOT, base, sp)
    pts = [p for p in public.load_corpus(OUTPUT) if p.metric == "tpot"]
    for model in sorted({p.model for p in pts}):
        train = [p for p in pts if p.model != model]
        test = [p for p in pts if p.model == model]
        fit = public.fit_points(ROOT, MACHINE, train, names, engine="sglang")
        x = np.array([e.value for e in fit.estimates])
        before = median(abs(pr.predict(p, sp.start) / p.value - 1) for p in test)
        after = median(abs(pr.predict(p, x) / p.value - 1) for p in test)
        print(f"{model}: {len(test)} workloads, median |TPOT error| {before:.1%} -> {after:.1%}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", nargs="?", type=Path)
    parser.add_argument("--write", action="store_true", help="replace the checked-in corpus")
    args = parser.parse_args()
    if args.data is None:
        if args.write:
            parser.error("--write needs the data directory")
        transfer()
        return
    content = render(args.data).encode()
    check_repeat(args.data)
    if args.write:
        OUTPUT.write_bytes(content)
    else:
        require(OUTPUT.read_bytes() == content, f"corpus mismatch: {OUTPUT}")
    transfer()


if __name__ == "__main__":
    main()
