"""Compare uncalibrated Lamport decode steps on GB200 NVL72 to published InferenceMAX runs.

Run from the repository root with ``python experiments/gb200/check.py``.
Fetches the listed SemiAnalysis InferenceMAX records by ID at run time (same public API as
``experiments/public_calibration/fetch_inferencemax.py``); no InferenceMAX result data is
embedded or redistributed in this repository.

Selected record IDs (all GB200 NVL72 disaggregated pure-decode, non-speculative runs
``spec_method=none``):
- DeepSeek-R1-0528 FP8 (dynamo-sglang): 94286, 94285 (TP8); 94168, 94167, 94169 (DP32+EP32);
  94126, 94127 (DP48+EP48). (Record 94102, TP4 FP8, needs 168.9 GB/GPU and fits in real
  189,471 MiB CUDA-visible HBM3e but exceeds Lamport's 10% reserve on the conservative decimal
  186 GB spec ceiling of 167.4 GB.)
- gpt-oss-120b BF16+MXFP4 (dynamo-trt): 92909, 92908 (TP4); 92793 (TP8).

Notes:
- InferenceMAX draws input and output lengths uniformly in [0.8L, L] with ``--ignore-eos``, so
  the mean decode context is ``0.9 * isl + 0.9 * osl / 2`` (matching
  ``experiments/public_calibration/fetch_inferencemax.py`` and ``python/lamport/public.py``).
- Because these rows are disaggregated decode (``disagg=True``), decode workers execute pure
  decode steps without mixed prefill chunks.
- DeepSeek-R1-0528 uses the shipped ``deepseek-v3`` architecture config (FP8 weights, BF16 MLA KV
  cache); ``decode_dp_attention=True`` with ``num_decode_gpu=N`` and ``decode_ep=N`` maps to
  ``tp=1, dp=N, expert_parallel=True``.
- gpt-oss-120b uses BF16 dense weights, MXFP4 routed experts, and BF16 KV cache.
- Predictions are strictly uncalibrated (nominal 8 TB/s HBM3e, default compute efficiencies,
  measured 792 ns NVLink 5 remote-store hop latency, default 0.5 ms c0 and 5 us/layer); nothing
  was tuned to these published numbers.
"""

from __future__ import annotations

import json
import sys
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

from lamport import _core

ROOT = Path(__file__).resolve().parents[2]
MACHINE = ROOT / "machines" / "gb200-nvl72.yaml"
API = "https://inferencex.semianalysis.com/api/v1/benchmarks?model="

# API model name -> (Lamport model dir, ordered InferenceMAX record IDs to fetch at run time)
TARGET_RECORDS: dict[str, tuple[str, tuple[str, ...]]] = {
    "DeepSeek-R1-0528": (
        "deepseek-v3",
        ("94286", "94285", "94168", "94167", "94169", "94126", "94127"),
    ),
    "gpt-oss-120b": (
        "gpt-oss-120b",
        ("92909", "92908", "92793"),
    ),
}


def fetch_model_records(api_model: str) -> list[dict[str, Any]]:
    """Download benchmark records for one model from the SemiAnalysis InferenceMAX public API."""
    url = API + urllib.parse.quote(api_model)
    req = urllib.request.Request(url, headers={"User-Agent": "lamport-gb200-check"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    if not isinstance(data, list):
        raise ValueError(f"{url}: expected a JSON list")
    return data


def formats_for(model: str, precision: str) -> dict[str, str]:
    """Map an InferenceMAX model and precision label to Lamport plan formats."""
    if model == "gpt-oss-120b":
        return {"weight_format": "bf16", "expert_format": "mxfp4", "kv_format": "bf16"}
    if precision == "fp4":
        return {"weight_format": "nvfp4", "kv_format": "bf16"}
    return {"weight_format": "fp8", "kv_format": "bf16"}


def evaluate_record(model: str, record: dict[str, Any]) -> tuple[str, float, float, str]:
    """Predict uncalibrated pure-decode TPOT (ms) for one fetched GB200 InferenceMAX record.

    Returns ``(label, predicted_ms, observed_ms, run_url)``.
    """
    rid = str(record["id"])
    dpa = bool(record.get("decode_dp_attention"))
    ep = int(record["decode_ep"])
    num_gpu = int(record["num_decode_gpu"])
    tp = 1 if dpa else int(record["decode_tp"])
    dp = num_gpu if dpa else 1
    expert_parallel = ep > 1
    isl = int(record["isl"])
    osl = int(record["osl"])
    conc = int(record["conc"])
    precision = str(record["precision"])
    obs_ms = 1000.0 * float(record["metrics"]["mean_tpot"])
    run_url = str(record.get("run_url", ""))

    config = ROOT / "models" / model / "config.json"
    cm = _core.CostModel(str(config), str(MACHINE))
    plan: dict[str, Any] = {
        "tp": tp,
        "dp": dp,
        "pp": 1,
        "expert_parallel": expert_parallel,
        **formats_for(model, precision),
        "act_format": "bf16",
        "default_placement": {"hbm": 1.0},
        "placement": {"kv": {"hbm": 1.0}},
    }
    mean_ctx = round(0.9 * isl) + round(0.9 * osl) / 2.0
    state = json.dumps({"contexts": [mean_ctx] * conc})
    step = json.loads(cm.step(json.dumps(plan), state))
    if not step["feasible"]:
        raise ValueError(f"record {rid} ({model}, tp={tp}, dp={dp}) is infeasible on gb200-nvl72")
    pred_ms = 1000.0 * float(step["tpot"])

    split = f"DP{dp}+EP{ep}" if dpa else f"TP{tp}"
    short_model = "DeepSeek-R1" if model == "deepseek-v3" else model
    fmt_tag = "MXFP4" if model == "gpt-oss-120b" else precision.upper()
    label = f"{short_model} {fmt_tag} {split} C={conc} ({isl // 1024}k/{osl // 1024}k)"
    return label, pred_ms, obs_ms, run_url


def main() -> int:
    print(
        "GB200 NVL72 (uncalibrated) vs live-fetched SemiAnalysis InferenceMAX disaggregated decode"
    )
    seen_urls: list[str] = []
    for api_model, (lamport_model, record_ids) in TARGET_RECORDS.items():
        records = fetch_model_records(api_model)
        by_id = {str(r["id"]): r for r in records if r.get("hardware") == "gb200"}
        for rid in record_ids:
            if rid not in by_id:
                raise KeyError(f"{api_model}: GB200 record id {rid!r} not found in API response")
            label, pred_ms, obs_ms, run_url = evaluate_record(lamport_model, by_id[rid])
            err = pred_ms / obs_ms - 1.0
            print(
                f"{label:<42} pred {pred_ms:7.3f} ms  "
                f"obs {obs_ms:7.3f} ms  err {err:+6.1%}  (id={rid})"
            )
            if run_url and run_url not in seen_urls:
                seen_urls.append(run_url)
    if seen_urls:
        print("\nFetched run URLs:")
        for u in seen_urls:
            print(f"  - {u}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
