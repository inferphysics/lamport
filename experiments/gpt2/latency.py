"""Reproduce every completed single-T4 FP16 GPT-2 run in the pinned leaderboard export."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import statistics
import urllib.request
from collections import Counter
from pathlib import Path

import numpy as np
from lamport import _core
from lamport.reference import layers, machine
from lamport.reference.costmodel import CostModel, Plan, State

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CARD = ROOT / "machines/t4-fp16-1.yaml"
SOURCE = (
    "https://huggingface.co/datasets/optimum-benchmark/llm-perf-leaderboard/resolve/"
    "94a9713e1842c87029a1dcc829e0003533a6d275/data/perf-df-pytorch-cuda-unquantized-1xT4.csv"
)
SHA256 = "a3d367e73a7e070bc9288a2276d913606ac23614435589806403112b7ab4d021"
PROMPT = 256
GENERATED = 64
EXPECTED = {
    "backend.name": "pytorch",
    "backend.version": "2.4.1+cu124",
    "backend.library": "transformers",
    "backend.task": "text-generation",
    "backend.no_weights": "True",
    "backend.model_type": "gpt2",
    "environment.gpu": "['Tesla T4']",
    "environment.gpu_count": "1",
    "scenario.input_shapes.batch_size": "1",
    "scenario.input_shapes.sequence_length": str(PROMPT),
    "scenario.generate_kwargs.min_new_tokens": str(GENERATED),
    "scenario.generate_kwargs.max_new_tokens": str(GENERATED),
    "scenario.warmup_runs": "10",
}


def versions(row: dict[str, str]) -> tuple[str, str]:
    return row["config.environment.transformers_version"], row[
        "config.environment.optimum_benchmark_version"
    ]


def runs(data: bytes) -> list[tuple[int, dict[str, str]]]:
    if hashlib.sha256(data).hexdigest() != SHA256:
        raise ValueError("unexpected leaderboard export")
    ids = {entry["model"] for entry in json.loads((HERE / "pins.json").read_bytes())}
    csv.field_size_limit(len(data))
    complete = []
    for i, r in enumerate(csv.DictReader(io.StringIO(data.decode())), 1):
        if r["config.backend.model"] not in ids or r["config.backend.torch_dtype"] != "float16":
            continue
        if not r["report.prefill.latency.mean"] and not r["report.per_token.latency.mean"]:
            print(f"record {i}: no latency reported ({r['config.name']})")
            continue
        if any(r["config." + key] != value for key, value in EXPECTED.items()):
            raise ValueError(f"record {i}: incompatible run")
        complete.append((i, r))
    counts = Counter(versions(r) for _, r in complete)
    if counts != {("4.44.2", "0.4.0"): 4, ("4.45.2", "0.5.0.dev0"): 4}:
        raise ValueError("incomplete FP16 comparison")
    return complete


def observed(row: dict[str, str], phase: str) -> list[float]:
    key = f"report.{phase}.latency."
    values = json.loads(row[key + "values"])
    n = int(row["report.prefill.latency.count"]) * (GENERATED - 1 if phase == "per_token" else 1)
    if (
        row[key + "unit"] != "s"
        or len(values) != n
        or n != int(row[key + "count"])
        or not all(math.isfinite(x) and x > 0 for x in values)
        or not math.isclose(statistics.fmean(values), float(row[key + "mean"]), rel_tol=1e-12)
    ):
        raise ValueError(f"invalid {phase} timings")
    return [x * 1000 for x in values]


def predict(name: str) -> dict[str, float]:
    cfg = ROOT / "models" / name / "config.json"
    cm = _core.CostModel(str(cfg), str(CARD))
    reference = CostModel(
        layers.from_config(name, json.loads(cfg.read_bytes())), machine.load(CARD)
    )
    plan = Plan(weight_format="fp16", act_format="fp16", kv_format="fp16", compute_format="fp16")

    def ms(state: State) -> float:
        native = json.loads(cm.step(plan.to_json(), state.to_json()))
        ref = reference.step(plan, state)
        if not (native["feasible"] and ref.feasible):
            raise ValueError(f"infeasible single-device plan for {name}")
        if not math.isclose(native["cycle"], ref.cycle, rel_tol=1e-9):
            raise ValueError(f"Rust and reference disagree for {name}")
        return 1000 * native["cycle"]

    # GPT2LMHeadModel in both releases projects every prefill row.
    prefill = ms(State(contexts=np.array([]), prefill_tokens=PROMPT))
    decode = [ms(State(contexts=np.array([float(PROMPT + j)]))) for j in range(1, GENERATED)]
    return {"prefill": prefill, "per_token": statistics.fmean(decode)}


def report(data: bytes) -> None:
    complete = runs(data)
    ids = sorted({r["config.backend.model"] for _, r in complete})
    estimates = {model: predict(model.split("/")[-1]) for model in ids}
    print(
        "record model transformers optimum attention phase n mean_ms std_ms estimate_ms error_pct"
    )
    for i, row in complete:
        name = row["config.backend.model"]
        for phase, forecast in estimates[name].items():
            sample = observed(row, phase)
            mean = statistics.fmean(sample)
            print(
                i,
                name,
                *versions(row),
                row["config.backend.attn_implementation"],
                phase,
                len(sample),
                f"{mean:.6f}",
                f"{statistics.pstdev(sample):.6f}",
                f"{forecast:.6f}",
                f"{100 * (forecast / mean - 1):+.2f}",
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", nargs="?", type=Path, help="saved export for offline replay")
    args = parser.parse_args()
    if args.csv:
        report(args.csv.read_bytes())
    else:
        with urllib.request.urlopen(SOURCE, timeout=60) as response:
            report(response.read())
