"""Rebuild PipeWeave's fixed-batch measurements from a local copy of the pinned artifact."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import median
from typing import Any

import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = ROOT / "calibrations/public/corpus/pipeweave.yaml"
REV = "6cac920915b59947150f1d6d5732d29ef2948fe6"
BASE = f"https://github.com/zksainx/pipeweave/blob/{REV}"
PAPER = {2: ("arxiv_12", "splitwise_48"), 4: ("arxiv_16", "splitwise_64")}
HEADER = """# Zhang et al., PipeWeave (ISCA 2026, Apache-2.0). Derived by experiments/pipeweave.
# Median of five reported medians per fixed batch. ISL is rounded tokens per prompt.
# SGLang version from paper ref. 59, BF16 and intra-node NVLink assumed from configs.
# Diagnostic only. The extra Qwen 16/64 batches are reserved for matched checks.
"""


def checked_files(directory: Path) -> dict[str, bytes]:
    files = {}
    for line in (HERE / "sha256.txt").read_text().splitlines():
        sha, path = line.split()
        data = (directory / path).read_bytes()
        if hashlib.sha256(data).hexdigest() != sha:
            raise ValueError(f"source mismatch: {path}")
        files[path] = data
    return files


def prompts(w: dict[str, Any], batch: int) -> list[int]:
    """Require one prefill and a fixed population through every subsequent decode."""
    prefill, *decode = w["iterations"]
    lengths: list[int] = prefill["q_lengths"]
    if len(lengths) != batch or min(lengths) < 1 or not decode:
        raise ValueError("bad prefill")
    for i, step in enumerate(w["iterations"]):
        if (
            step["iteration"] != i + 1
            or step["phase"] != ("decode" if i else "prefill")
            or step["batch_size"] != batch
            or step["q_lengths"] != ([1] * batch if i else lengths)
            or step["num_tokens"] != (batch if i else sum(lengths))
            or step["kv_lengths"] != [n + i for n in lengths]
        ):
            raise ValueError(f"inconsistent step {i + 1}")
    return lengths


def seconds(rows: list[dict[str, Any]], lengths: list[int], osl: int) -> float:
    if sorted(r["iteration"] for r in rows) != list(range(5)):
        raise ValueError("need repeats 0 through 4 exactly once")
    c, total = len(lengths), sum(lengths)
    for r in rows:
        if (
            r["batch_size"],
            r["input_len"],
            r["output_len"],
            r["total_prefill_tokens"],
            r["total_decode_tokens"],
        ) != (c, max(lengths), osl, total, c * osl):
            raise ValueError("workload/log mismatch")
        for key, count in (("prefill", total), ("median_decode", c), ("overall", total + c * osl)):
            delay = r[("total" if key == "overall" else key) + "_latency"]
            rate = r[key + "_throughput"]
            if not (delay > 0 and rate > 0 and math.isclose(delay * rate, count)):
                raise ValueError(f"inconsistent units for {key}")
    return float(median(r["median_decode_latency"] for r in rows))


def collect(directory: Path) -> tuple[str, dict[str, list[int]]]:
    files = checked_files(directory)
    points = []
    contexts: dict[str, list[int]] = {}
    for gpu, fa, bw in (("A100", 2, 2039.04), ("H100", 3, 3352.32)):
        hw = json.loads(files[f"hardware/{gpu}.json"])
        if hw["memBandwidth"] != bw or not 79 <= hw["totalGlobalMem"] / 2**30 <= 80:
            raise ValueError(gpu)
        for tp, model in ((2, "Qwen3-32B"), (4, "Llama-3.1-70B")):
            path = f"e2e/real/e2e_tp{tp}_{gpu}.jsonl"
            groups = defaultdict(list)
            for line in files[path].splitlines():
                r = json.loads(line)
                groups[r["run_name"]].append(r)
            workloads = PAPER[tp] + (PAPER[4] if tp == 2 else ())
            if set(groups) != {f"{model}-{w}" for w in workloads}:
                raise ValueError(path)
            cfg = json.loads(files[f"config/{model}.json"])
            local = json.loads((ROOT / f"models/{model.lower()}/config.json").read_bytes())
            for name in workloads:
                workload = f"workload/{model}_{name}_fa{fa}_tp{tp}_pp1.json"
                w = json.loads(files[workload])
                if (w["tp_size"], w["pp_size"]) != (tp, 1):
                    raise ValueError(workload)
                for config in (local, cfg):
                    config.setdefault(
                        "head_dim", config["hidden_size"] // config["num_attention_heads"]
                    )
                    if (
                        config["torch_dtype"] != "bfloat16"
                        or config["architectures"][0] != w["model"]
                        or any(config[k] != v for k, v in w["model_params"].items())
                    ):
                        raise ValueError(f"model mismatch: {model}")
                c = int(name.split("_")[1])
                lengths = prompts(w, c)
                if contexts.setdefault(name, lengths) != lengths:
                    raise ValueError(f"contexts differ across models or GPUs: {name}")
                osl = len(w["iterations"])
                run = f"{model}-{name}"
                value = seconds(groups[run], lengths, osl)
                split = "Table IX" if name in PAPER[tp] else "additional batch"
                points.append(
                    dict(
                        id=f"pw-{gpu.lower()}-tp{tp}-{name}",
                        source=dict(
                            url=f"{BASE}/{path}",
                            kind="academic",
                            date="2026-09-02",
                            evidence="raw-file",
                        ),
                        engine="sglang",
                        engine_version="0.5.3 (paper ref. 59)",
                        machine=f"{gpu.lower()}x8-nvlink",
                        model=model.lower(),
                        tp=tp,
                        weight_format="bf16",
                        kv_format="bf16",
                        metric="tpot",
                        statistic="median",
                        value=value,
                        unit="s",
                        concurrency=c,
                        isl=round(sum(lengths) / c),
                        osl=osl,
                        single_batch=True,
                        notes=(
                            f"{run}, {split}, {sum(lengths)} input tokens, max {max(lengths)}. "
                            f"{workload}. BF16 and topology assumed."
                        ),
                    )
                )
    return HEADER + yaml.safe_dump({"points": points}, sort_keys=False, width=128), contexts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    corpus, contexts = collect(args.source)
    if args.write:
        OUT.write_text(corpus)
    elif OUT.read_text() != corpus:
        raise SystemExit(f"corpus drift: {OUT}")
    print(f"{len(contexts)} prompt sets, {len(yaml.safe_load(corpus)['points'])} batches verified")
