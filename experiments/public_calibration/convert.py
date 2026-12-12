"""Convert collected CSV notes into ``lamport calibrate public`` corpus files.

Usage: ``python experiments/public_calibration/convert.py NOTES_DIR``, where NOTES_DIR holds
``nvidia.csv`` and ``amd.csv`` (one row per published measurement, with the source URL of each).
Writes ``calibrations/public/corpus/{nim,amd}.yaml``. The InferenceMAX fit set is downloaded
instead, by ``fetch_inferencemax.py``.

Selection (documented in ``docs/design/public-calibration.md``):
- NIM (validation only): every row with a model and GPU Lamport ships; ITL and TTFT
  (unlabelled statistics, taken as means; at concurrency 1 mean and median ITL agree).
- AMD ROCm blog (validation only): static-batch end-to-end latency rows.
"""

from __future__ import annotations

import csv
import json
import re
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "calibrations" / "public" / "corpus"

MACHINES = {
    "H100": "h100x8-nvlink",
    "H200": "h200x8-nvlink",
    "B200": "b200x8-nvlink",
    "A100": "a100x8-nvlink",
    "MI300X": "mi300x8-xgmi",
    "MI325X": "mi325x8-xgmi",
    "MI355X": "mi355x8-xgmi",
}
ENGINES = {"vllm": "vllm", "sglang": "sglang", "trt": "trtllm"}


def _gpu(sku: str) -> str | None:
    for k, v in MACHINES.items():
        if sku.upper().startswith(k):
            return v
    return None


def _model(hf_id: str) -> str | None:
    s = hf_id.lower()
    if "llama-3.3-70b" in s or "llama-3.1-70b" in s:
        return "llama-3.1-70b"
    if "llama-3.1-8b" in s:
        return "llama-3.1-8b"
    if "llama-3.1-405b" in s:
        return "llama-3.1-405b"
    if "gpt-oss-120b" in s:
        return "gpt-oss-120b"
    if "deepseek-r1" in s or "deepseek-v3" in s:
        return "deepseek-v3"
    return None


def _formats(model: str, hf_id: str, dtype: str, kv: str, gpu: str) -> dict[str, Any]:
    d = dtype.lower()
    if model == "gpt-oss-120b":  # MXFP4 routed experts, BF16 everything else (the checkpoint)
        return {"weight_format": "bf16", "expert_format": "mxfp4", "kv_format": "bf16"}
    if d in ("fp4", "nvfp4", "mxfp4"):
        w = "mxfp4" if gpu.startswith("mi") or "mxfp4" in hf_id.lower() else "nvfp4"
    elif d == "fp8":
        w = "fp8"
    elif d in ("fp16", "float16"):
        w = "fp16"
    else:
        w = "bf16"
    k = "fp8" if kv.lower() == "fp8" or hf_id.endswith("-KV") else "bf16"
    return {"weight_format": w, "kv_format": k}


def _f(x: str) -> float | None:
    try:
        v = float(x)
    except ValueError:
        return None
    return v if v > 0 else None


def _source(r: dict[str, str]) -> dict[str, str]:
    return {"url": r["source_url"], "kind": r["source_kind"], "date": r["published_date"],
            "evidence": r["evidence"]}  # fmt: skip


def nim(path: Path) -> list[dict[str, Any]]:
    out = []
    for r in csv.DictReader(path.open(encoding="utf-8")):
        if "docs.nvidia.com/nim" not in r["source_url"]:
            continue
        machine, model = _gpu(r["gpu_sku"]), _model(r["model_hf_id"])
        v = _f(r["itl_ms_median"]) or _f(r["tpot_ms_mean"])
        if machine is None or model is None or v is None or not r["tp"] or r["evidence"] != "page":
            continue
        ttft = _f(r["ttft_ms_median"])
        if ttft is not None:
            out.append({
                "id": f"{r['id']}-ttft", "source": _source(r), "engine": "nim",
                "engine_version": r["engine_version"], "model": model, "machine": machine,
                "tp": int(r["tp"]),
                **_formats(model, r["model_hf_id"], r["weight_dtype"], r["kv_dtype"], machine),
                "metric": "ttft", "statistic": "mean", "value": ttft, "unit": "ms",
                "concurrency": int(r["concurrency"]), "isl": int(r["isl"]), "osl": int(r["osl"]),
                "notes": "NIM benchmarking page; engine not stated; TTFT statistic unlabelled",
            })  # fmt: skip
        out.append({
            "id": r["id"], "source": _source(r), "engine": "nim",
            "engine_version": r["engine_version"], "model": model, "machine": machine,
            "tp": int(r["tp"]),
            **_formats(model, r["model_hf_id"], r["weight_dtype"], r["kv_dtype"], machine),
            "metric": "itl", "statistic": "mean", "value": v, "unit": "ms",
            "concurrency": int(r["concurrency"]), "isl": int(r["isl"]), "osl": int(r["osl"]),
            "notes": "NIM benchmarking page; engine not stated; ITL statistic unlabelled",
        })  # fmt: skip
    return out


def amd(path: Path) -> list[dict[str, Any]]:
    out = []
    for r in csv.DictReader(path.open(encoding="utf-8")):
        m = re.search(r"e2e_s=([0-9.]+)", r["notes"])
        machine, model = _gpu(r["gpu_sku"]), _model(r["model_hf_id"])
        if m is None or machine is None or model is None or not r["concurrency"]:
            continue
        if r["evidence"] != "page":
            continue
        out.append({
            "id": r["id"], "source": _source(r), "engine": "vllm",
            "engine_version": r["engine_version"].split(" ")[0], "model": model,
            "machine": machine, "tp": int(r["tp"]),
            **_formats(model, r["model_hf_id"], r["weight_dtype"], r["kv_dtype"], machine),
            "metric": "e2e", "statistic": "mean", "value": float(m.group(1)), "unit": "s",
            "concurrency": int(r["concurrency"]), "isl": int(r["isl"]), "osl": int(r["osl"]),
            "notes": "ROCm blog static-batch latency; KV format not stated (BF16 assumed)",
        })  # fmt: skip
    return out


def _write(name: str, points: list[dict[str, Any]], about: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    head = f"# {about}\n# Generated by experiments/public_calibration/convert.py.\n"
    body = json.dumps({"points": points}, indent=1)
    (OUT / f"{name}.yaml").write_bytes((head + body + "\n").encode("utf-8"))
    print(f"{name}: {len(points)} points")


def main() -> int:
    notes = Path(sys.argv[1])
    _write(
        "nim",
        nim(notes / "nvidia.csv"),
        "NVIDIA NIM benchmarking page (docs.nvidia.com/nim/benchmarking); validation only.",
    )
    _write(
        "amd",
        amd(notes / "amd.csv"),
        "AMD ROCm blog 'LLM Inference' static-batch latency; validation only.",
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
