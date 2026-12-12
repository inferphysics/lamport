"""Download the InferenceMAX fit set from SemiAnalysis's public API.

Usage: ``python experiments/public_calibration/fetch_inferencemax.py``

Writes ``calibrations/public/corpus/inferencemax.yaml`` (git-ignored): the corpus is not
redistributed, because InferenceMAX states no licence for its result data. Its code repository
is Apache-2.0: https://github.com/SemiAnalysisAI/InferenceX. Every point keeps the URL of the
GitHub Actions run that produced it.

Selection (``docs/design/public-calibration.md``): single-node, aggregated serving on vLLM,
SGLang or TensorRT-LLM; no speculative decoding or MTP; single-turn, no offload; a GPU and model
Lamport ships. DeepSeek-R1 in FP4 is left out (the checkpoint differs by vendor). Lengths are
drawn uniformly in [0.8L, L] (``--random-range-ratio 0.8``, ``--ignore-eos``), so the corpus
records the mean, 0.9L. Repeated runs of one configuration on one engine image keep the latest.
Metrics: mean TPOT (decode fit), median TTFT (prefill fit) and output throughput
(validation only, ``serving.py``), one point each per run.

The API returns the benchmark's current history, so a later download can differ from the one
behind the shipped calibrations; ``evaluate.py`` refits and reports on whatever was downloaded.
"""

from __future__ import annotations

import json
import sys
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "calibrations" / "public" / "corpus" / "inferencemax.yaml"
API = "https://inferencex.semianalysis.com/api/v1/benchmarks?model="
MODELS = {  # API model name -> (record model, Lamport model)
    "Llama-3.3-70B-Instruct-FP8": ("llama70b", "llama-3.1-70b"),
    "gpt-oss-120b": ("gptoss120b", "gpt-oss-120b"),
    "DeepSeek-R1-0528": ("dsr1", "deepseek-v3"),
}
MACHINES = {
    "h100": "h100x8-nvlink",
    "h200": "h200x8-nvlink",
    "b200": "b200x8-nvlink",
    "mi300x": "mi300x8-xgmi",
    "mi325x": "mi325x8-xgmi",
    "mi355x": "mi355x8-xgmi",
}
ENGINES = {"vllm": "vllm", "sglang": "sglang", "trt": "trtllm"}


def fetch(name: str) -> list[dict[str, Any]]:
    url = API + urllib.parse.quote(name)
    req = urllib.request.Request(url, headers={"User-Agent": "lamport-calibration-fetch"})
    with urllib.request.urlopen(req, timeout=60) as r:
        data = json.loads(r.read().decode("utf-8"))
    if not isinstance(data, list):
        raise ValueError(f"{url}: expected a JSON list")
    return data


def formats(model: str, precision: str, machine: str) -> dict[str, Any]:
    amd = machine.startswith("mi")
    if model == "gpt-oss-120b":  # MXFP4 routed experts, BF16 everything else (the checkpoint)
        return {"weight_format": "bf16", "expert_format": "mxfp4", "kv_format": "bf16"}
    if precision == "fp4":
        return {"weight_format": "mxfp4" if amd else "nvfp4", "kv_format": "bf16"}
    # AMD's Llama FP8 checkpoint is the -FP8-KV one: FP8 KV cache too.
    kv = "fp8" if amd and model == "llama-3.1-70b" else "bf16"
    return {"weight_format": "fp8", "kv_format": kv}


def select(name: str, records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    record_model, model = MODELS[name]
    latest: dict[tuple[Any, ...], dict[str, Any]] = {}
    for r in records:
        machine, engine = MACHINES.get(r["hardware"]), ENGINES.get(r["framework"])
        if machine is None or engine is None or r["model"] != record_model:
            continue
        if r["spec_method"] != "none" or r["disagg"] or r["is_multinode"]:
            continue
        if r.get("benchmark_type") != "single_turn" or r.get("offload_mode") != "off":
            continue
        if model == "deepseek-v3" and r["precision"] != "fp8":
            continue
        tp = int(r["decode_tp"])
        if int(r["num_decode_gpu"]) != tp or tp > 8 or r.get("decode_dp_attention"):
            continue
        metrics = r.get("metrics") or {}
        tpot = metrics.get("mean_tpot")
        if not tpot or tpot <= 0 or not (metrics.get("median_ttft") or 0) > 0:
            continue
        key = (r["hardware"], engine, r["precision"], tp, r["decode_ep"], r["isl"], r["osl"],
               r["conc"], r["image"])  # fmt: skip
        if key not in latest or r["date"] > latest[key]["date"]:
            latest[key] = r
    out = []
    for r in latest.values():
        machine, engine = MACHINES[r["hardware"]], ENGINES[r["framework"]]
        common = {
            "source": {"url": r["run_url"], "kind": "open-benchmark", "date": r["date"],
                       "evidence": "raw-file"},
            "engine": engine, "engine_version": r["image"] or "", "model": model,
            "machine": machine, "tp": int(r["decode_tp"]),
            "expert_parallel": int(r["decode_ep"]) > 1,
            **formats(model, r["precision"], machine),
            "concurrency": int(r["conc"]),
            "isl": round(0.9 * int(r["isl"])), "osl": round(0.9 * int(r["osl"])),
            "notes": f"InferenceMAX {name} {r['precision']} on {r['hardware']}; nominal "
                     f"{r['isl']}/{r['osl']} drawn in [0.8x, 1x]",
        }  # fmt: skip
        out.append({"id": f"imax-{r['id']}-ttft", **common, "metric": "ttft",
                    "statistic": "median", "value": float(r["metrics"]["median_ttft"]),
                    "unit": "s"})  # fmt: skip
        tput = (r["metrics"].get("output_tput_per_gpu") or 0) * int(r["decode_tp"])
        if tput > 0:  # validation only (serving.py): never fitted
            out.append({"id": f"imax-{r['id']}-tput", **common, "metric": "throughput",
                        "statistic": "mean", "value": float(tput), "unit": "tok/s"})  # fmt: skip
        out.append({
            "id": f"imax-{r['id']}",
            "source": {"url": r["run_url"], "kind": "open-benchmark", "date": r["date"],
                       "evidence": "raw-file"},
            "engine": engine, "engine_version": r["image"] or "", "model": model,
            "machine": machine, "tp": int(r["decode_tp"]),
            "expert_parallel": int(r["decode_ep"]) > 1,
            **formats(model, r["precision"], machine),
            "metric": "tpot", "statistic": "mean", "value": float(r["metrics"]["mean_tpot"]),
            "unit": "s", "concurrency": int(r["conc"]),
            "isl": round(0.9 * int(r["isl"])), "osl": round(0.9 * int(r["osl"])),
            "notes": f"InferenceMAX {name} {r['precision']} on {r['hardware']}; nominal "
                     f"{r['isl']}/{r['osl']} drawn in [0.8x, 1x]",
        })  # fmt: skip
    return sorted(out, key=lambda p: p["id"])


def main() -> int:
    points = [p for name in MODELS for p in select(name, fetch(name))]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    head = (
        "# SemiAnalysis InferenceMAX (InferenceX) results, downloaded by\n"
        "# experiments/public_calibration/fetch_inferencemax.py. Not redistributed.\n"
    )
    OUT.write_bytes((head + json.dumps({"points": points}, indent=1) + "\n").encode("utf-8"))
    print(f"wrote {OUT.relative_to(ROOT)}: {len(points)} points")
    return 0


if __name__ == "__main__":
    sys.exit(main())
