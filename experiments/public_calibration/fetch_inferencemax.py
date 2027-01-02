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

The scored corpus uses the same 2026-12-17 API snapshot for every model. With --history,
inferencemax-history.yaml also records earlier vLLM medians for replacement timing only.
The history never contributes points to the fit, transfer evaluation or scoring targets.
For MI325X and MI355X SGLang, Qwen3.5 SGLang on B200 and MI300X, and TensorRT-LLM, retain only
launches with verified checkpoint and KV formats; the B200, MI300X and mixed-format MI355X
points also record the launch's ``kv_cache_dtype``. The two MI355X Qwen3.5 MXFP4 sweeps encode
mixed formats physically; the AttnFP8-V2 tuple (``weight_format=fp8``, ``expert_format=mxfp4``,
``kv_format=fp8``) models non-expert weights as FP8 while the checkpoint's attention projections
are FP8 and its other linear layers are MXFP4.
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "calibrations" / "public" / "corpus" / "inferencemax.yaml"
API = "https://inferencex.semianalysis.com/api/v1/benchmarks?model="
SNAPSHOT = "2026-12-17"
# Earlier sweeps, kept separate from the scored corpus. See README.md for dates and limits.
HISTORY = {"Llama-3.3-70B-Instruct-FP8": "2025-10-25", "gpt-oss-120b": "2026-04-01"}
QWEN = "qwen3.5-397b-a17b"
MODELS = {  # API model name -> (record model, Lamport model)
    "Llama-3.3-70B-Instruct-FP8": ("llama70b", "llama-3.1-70b"),
    "gpt-oss-120b": ("gptoss120b", "gpt-oss-120b"),
    "DeepSeek-R1-0528": ("dsr1", "deepseek-v3"),
    "Qwen3.5-397B-A17B": ("qwen3.5", QWEN),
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

# Verified via /api/v1/reproduce?id=<row id> (see README.md). The API's precision field
# describes the checkpoint, not the KV cache. Do not extrapolate to new images or FP4 variants.
RUN = "https://github.com/SemiAnalysisAI/InferenceX/actions/runs/"
Launch = tuple[str, str, str, str | None, str, str | None]
# Producing run/attempt -> (record model, precision, weight format, expert format, KV format,
# kv_cache_dtype).
MI325X_SGLANG: dict[str, Launch] = {
    RUN + "22469096331/attempts/1": ("dsr1", "fp8", "fp8", None, "fp8", None),
    RUN + "22562609881/attempts/1": ("qwen3.5", "bf16", "bf16", None, "bf16", None),
    RUN + "22569388301/attempts/1": ("qwen3.5", "fp8", "fp8", None, "bf16", None),
    RUN + "25980025185/attempts/2": ("qwen3.5", "fp8", "fp8", None, "bf16", None),
    RUN + "25984518223/attempts/1": ("qwen3.5", "bf16", "bf16", None, "bf16", None),
    RUN + "26008679544/attempts/1": ("dsr1", "fp8", "fp8", None, "fp8", None),
    RUN + "39261842343/attempts/1": ("qwen3.5", "fp8", "fp8", None, "bf16", None),
    RUN + "41761449318/attempts/2": ("dsr1", "fp8", "fp8", None, "fp8", None),
}
MI355X_SGLANG: dict[str, Launch] = {
    RUN + "22086577882/attempts/3": ("qwen3.5", "bf16", "bf16", None, "bf16", None),
    RUN + "22208540106/attempts/2": ("qwen3.5", "fp8", "fp8", None, "bf16", None),
    RUN + "22725876766/attempts/2": ("dsr1", "fp8", "fp8", None, "fp8", None),
    RUN + "26046398694/attempts/1": ("qwen3.5", "bf16", "bf16", None, "bf16", None),
    RUN + "26486957776/attempts/1": ("dsr1", "fp8", "fp8", None, "fp8", None),
    RUN + "28720003759/attempts/1": ("qwen3.5", "fp8", "fp8", None, "bf16", None),
    RUN + "36086631310/attempts/1": ("qwen3.5", "fp8", "fp8", None, "bf16", None),
    RUN + "39166423424/attempts/1": ("dsr1", "fp8", "fp8", None, "fp8", None),
    RUN + "29333759620/attempts/1": ("qwen3.5", "fp4", "mxfp4", None, "bf16", "auto"),
    RUN + "36507377618/attempts/1": ("qwen3.5", "fp4", "fp8", "mxfp4", "fp8", "fp8_e4m3"),
}
VERIFIED_SGLANG = {"mi325x8-xgmi": MI325X_SGLANG, "mi355x8-xgmi": MI355X_SGLANG}
# Both B200 vLLM gpt-oss-120b launches pass --kv-cache-dtype fp8; reproduce ids 95631 and 417466.
B200_VLLM_GPT_OSS_FP8_KV = {
    RUN + "22411520603/attempts/2",  # id 95631, vllm-openai:v0.15.1
    RUN + "26696226421/attempts/1",  # id 417466, vllm-openai:v0.22.0
}
# Verified against the InferenceX launcher at each run's head commit (see README.md). The API's
# precision field describes the checkpoint, not the KV cache. Do not extrapolate to new runs.
TRTLLM = {  # (producing run/attempt, precision) -> (record model, weights, experts, KV)
    (RUN + "18924448230/attempts/2", "fp8"): ("llama70b", "fp8", "", "fp8"),
    (RUN + "18924448230/attempts/2", "fp4"): ("llama70b", "nvfp4", "", "fp8"),
    (RUN + "18924487526/attempts/3", "fp8"): ("llama70b", "fp8", "", "fp8"),
    (RUN + "18924487526/attempts/3", "fp4"): ("llama70b", "nvfp4", "", "fp8"),
    (RUN + "18924543242/attempts/2", "fp8"): ("llama70b", "fp8", "", "fp8"),
    (RUN + "18924543242/attempts/2", "fp4"): ("llama70b", "nvfp4", "", "fp8"),
    (RUN + "21484110885/attempts/1", "fp8"): ("dsr1", "fp8", "", "fp8"),
    (RUN + "26016874169/attempts/1", "fp8"): ("dsr1", "fp8", "", "fp8"),
    (RUN + "21732268348/attempts/1", "fp4"): ("gptoss120b", "bf16", "mxfp4", "fp8"),
    (RUN + "26016885799/attempts/1", "fp4"): ("gptoss120b", "bf16", "mxfp4", "fp8"),
    (RUN + "20216754736/attempts/2", "fp4"): ("gptoss120b", "bf16", "mxfp4", "bf16"),
    (RUN + "26016892349/attempts/3", "fp4"): ("gptoss120b", "bf16", "mxfp4", "bf16"),
}
B200_SGLANG: dict[str, Launch] = {
    RUN + "22212686855/attempts/1": ("qwen3.5", "bf16", "bf16", None, "bf16", "auto"),
    RUN + "28719974515/attempts/1": ("qwen3.5", "bf16", "bf16", None, "bf16", "auto"),
    RUN + "28719983892/attempts/1": ("qwen3.5", "fp8", "fp8", None, "fp8", "fp8_e4m3"),
    RUN + "35317697106/attempts/1": ("qwen3.5", "fp8", "fp8", None, "fp8", "fp8_e4m3"),
}
MI300X_SGLANG: dict[str, Launch] = {
    RUN + "22563547257/attempts/1": ("qwen3.5", "bf16", "bf16", None, "bf16", "auto"),
    RUN + "22589203044/attempts/1": ("qwen3.5", "fp8", "fp8", None, "bf16", "auto"),
    RUN + "25984517560/attempts/4": ("qwen3.5", "fp8", "fp8", None, "bf16", "auto"),
    RUN + "26008642156/attempts/1": ("qwen3.5", "bf16", "bf16", None, "bf16", "auto"),
}
VERIFIED_QWEN_SGLANG = {
    "b200x8-nvlink": B200_SGLANG,
    "mi300x8-xgmi": MI300X_SGLANG,
    "mi325x8-xgmi": MI325X_SGLANG,
    "mi355x8-xgmi": MI355X_SGLANG,
}


def fetch(name: str, *, date: str = SNAPSHOT) -> list[dict[str, Any]]:
    url = API + urllib.parse.quote(name) + "&date=" + date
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


def select(
    name: str, records: list[dict[str, Any]], *, history: bool = False
) -> list[dict[str, Any]]:
    record_model, model = MODELS[name]
    latest: dict[tuple[Any, ...], dict[str, Any]] = {}
    for r in records:
        machine, engine = MACHINES.get(r["hardware"]), ENGINES.get(r["framework"])
        if machine is None or engine is None or r["model"] != record_model:
            continue
        launches = VERIFIED_SGLANG.get(machine) if engine == "sglang" else None
        if model == QWEN:
            launches = VERIFIED_QWEN_SGLANG.get(machine) if engine == "sglang" else None
            if launches is None:
                continue
        if launches is not None:
            launch = launches.get(r["run_url"])
            if launch is None or launch[:2] != (record_model, r["precision"]):
                continue
            if int(r["decode_ep"]) != 1 or r.get("decode_dp_attention") is not False:
                continue
        if engine == "trtllm":
            launch = TRTLLM.get((r["run_url"], r["precision"]))
            if launch is None or launch[0] != record_model:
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
        if history:
            if (
                engine != "vllm"
                or r["decode_ep"] != 1
                or r.get("pp") not in (None, 1)
                or r.get("dp") not in (None, 1)
                or int(r["conc"]) < 16
                or not (metrics.get("median_itl") or 0) > 0
            ):
                continue
        else:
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
        notes = (
            f"InferenceMAX {name} {r['precision']} on {r['hardware']}; nominal "
            f"{r['isl']}/{r['osl']} drawn in [0.8x, 1x]"
        )
        launches = VERIFIED_SGLANG.get(machine) if engine == "sglang" else None
        if model == QWEN and engine == "sglang":
            launches = VERIFIED_QWEN_SGLANG.get(machine)
        trtllm = TRTLLM.get((r["run_url"], r["precision"])) if engine == "trtllm" else None
        if launches is not None:
            _, _, weights, experts, kv, kv_cache_dtype = launches[r["run_url"]]
            fmt = {"weight_format": weights}
            if experts is not None:
                fmt["expert_format"] = experts
            fmt["kv_format"] = kv
            # Keep source.url at run granularity for leave-one-source-out.
            notes += f"; https://inferencex.semianalysis.com/api/v1/reproduce?id={r['id']}"
            if kv_cache_dtype is not None:
                notes += f"; kv_cache_dtype={kv_cache_dtype}"
        elif trtllm is not None:
            _, weights, expert, kv = trtllm
            fmt = {"weight_format": weights, "kv_format": kv}
            if expert:
                fmt["expert_format"] = expert
            # Keep source.url at run granularity for leave-one-source-out.
            notes += f"; https://inferencex.semianalysis.com/api/v1/reproduce?id={r['id']}"
        else:
            fmt = formats(model, r["precision"], machine)
            if (
                model == "gpt-oss-120b"
                and machine == "b200x8-nvlink"
                and engine == "vllm"
                and r["run_url"] in B200_VLLM_GPT_OSS_FP8_KV
            ):
                fmt["kv_format"] = "fp8"
        common = {
            "source": {"url": r["run_url"], "kind": "open-benchmark", "date": r["date"],
                       "evidence": "raw-file"},
            "engine": engine, "engine_version": r["image"] or "", "model": model,
            "machine": machine, "tp": int(r["decode_tp"]),
            "expert_parallel": int(r["decode_ep"]) > 1,
            **fmt,
            "concurrency": int(r["conc"]),
            "isl": round(0.9 * int(r["isl"])), "osl": round(0.9 * int(r["osl"])),
            "notes": notes,
        }  # fmt: skip
        if history:
            # The old untagged short-prompt MXFP4 launcher changes path above 16.
            if (
                model == "llama-3.1-70b"
                and fmt["weight_format"] == "mxfp4"
                and r["isl"] == 1024
                and not r["image"]
            ):
                continue
            out.append({"id": f"imax-{r['id']}-itl", **common, "metric": "itl",
                        "statistic": "median", "value": float(r["metrics"]["median_itl"]),
                        "unit": "s"})  # fmt: skip
            if int(r["conc"]) != 16 or not (r["metrics"].get("median_ttft") or 0) > 0:
                continue
        out.append({"id": f"imax-{r['id']}-ttft", **common, "metric": "ttft",
                    "statistic": "median", "value": float(r["metrics"]["median_ttft"]),
                    "unit": "s"})  # fmt: skip
        if history:
            continue
        tput = (r["metrics"].get("output_tput_per_gpu") or 0) * int(r["decode_tp"])
        if tput > 0:  # validation only (serving.py): never fitted
            out.append({"id": f"imax-{r['id']}-tput", **common, "metric": "throughput",
                        "statistic": "mean", "value": float(tput), "unit": "tok/s"})  # fmt: skip
        out.append({"id": f"imax-{r['id']}", **common, "metric": "tpot",
                    "statistic": "mean", "value": float(r["metrics"]["mean_tpot"]),
                    "unit": "s"})  # fmt: skip
    return sorted(out, key=lambda p: p["id"])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--history", action="store_true", help="also fetch earlier replacement timings")
    args = ap.parse_args()
    files = {OUT: [p for name in MODELS for p in select(name, fetch(name))]}
    if args.history:
        history = []
        for name, day in HISTORY.items():
            rows = fetch(name, date=day)
            if any(not r.get("date") or r["date"] > day for r in rows):
                raise ValueError(f"{name}: unexpected dates in {day} snapshot")
            history.extend(select(name, rows, history=True))
        files[OUT.with_name("inferencemax-history.yaml")] = history
    OUT.parent.mkdir(parents=True, exist_ok=True)
    head = (
        "# SemiAnalysis InferenceMAX (InferenceX) results, downloaded by\n"
        "# experiments/public_calibration/fetch_inferencemax.py. Not redistributed.\n"
    )
    for path, data in files.items():
        path.write_bytes((head + json.dumps({"points": data}, indent=1) + "\n").encode("utf-8"))
        print(f"wrote {path.relative_to(ROOT)}: {len(data)} points")
    return 0


if __name__ == "__main__":
    sys.exit(main())
