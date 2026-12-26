"""Offline reconstruction of both official results and the paired restart analysis."""

from __future__ import annotations

import json
import math
import random
import sys
from datetime import datetime
from pathlib import Path
from statistics import fmean, geometric_mean, median
from typing import Any

import yaml
from checkpoint import sha256
from design import ARMS, CONDITIONS, MACHINE, MODEL, ORDER, PRIMARY, Trial, pair
from evidence import corpus, read, summary
from lamport import bench, public, serve
from server import COMPLETE, MARKERS, flags, starts

RAW = "31fab03a41aaa271886905e960880ba3f4353625"
DATA = Path(__file__).resolve().parent
METRICS = ("output_tok_s", "ttft_p50_s", "tpot_mean_s")
Doc = dict[str, Any]


def same_statistics(actual: Any, expected: Any, *, ulps: int = 0) -> bool:
    """Allow only last-bit drift in recomputed floats on pre-3.12 Python."""
    if type(actual) is not type(expected):
        return False
    if isinstance(expected, dict):
        return actual.keys() == expected.keys() and all(
            same_statistics(actual[k], v, ulps=ulps) for k, v in expected.items()
        )
    if isinstance(expected, list):
        return len(actual) == len(expected) and all(
            same_statistics(a, b, ulps=ulps) for a, b in zip(actual, expected, strict=True)
        )
    if isinstance(expected, float):
        return math.isfinite(expected) and abs(actual - expected) <= ulps * math.ulp(expected)
    return bool(actual == expected)


# The benchmark uses built-in sum(), which changed in CPython 3.12.
# The original 3.12 data and hash remain fixed. The maximum observed difference
# on the 3.10 replay is five units in the last place for a bootstrap endpoint.
REPLAY_ULPS = 8 if sys.version_info < (3, 12) else 0


def setup(root: Path) -> dict[str, Doc]:
    launches = {a: serve.load(root / f"{a}.vllm.json") for a in ARMS}
    plan, base = launches["plan"], launches["baseline"]
    assert bench.baseline_launch(plan) == base
    assert base["args"] == [
        "--tensor-parallel-size",
        "1",
        "--max-model-len",
        "2048",
        "--dtype",
        "bfloat16",
        "--kv-cache-dtype",
        "bfloat16",
    ]
    args = base["args"].copy()
    args[2:2] = ["--max-num-seqs", "6"]
    assert plan["args"] == args and not plan["env"]
    prediction = read(root / "plan.json")
    split = prediction["split"]
    assert split["tp"] == split["dp"] == split["pp"] == 1
    assert split["stages"][0]["layers"] == {"start": 0, "end": 28}
    assert prediction["prediction"]["feasible"]
    p = plan["provenance"]
    assert p == prediction["provenance"]
    assert p["workload"] == {"concurrency": 6, "mean_context": 160}
    assert p["machine_sha256"] == sha256(root / f"{MACHINE}.yaml")
    assert p["config_sha256"] == read(root / "checkpoint.json")["files"]["config.json"]["sha256"]
    profile = root / f"calibrations/public/{MACHINE}.vllm.calib.yaml"
    assert p["calibration"] == sha256(profile)
    settings = read(root / "scheduler.json")
    for a, cap in zip(ARMS, (256, 6), strict=True):
        assert settings[a].pop("max_num_seqs") == cap
    assert settings["baseline"] == settings["plan"]
    for k, v in {
        "model": MODEL,
        "platform": "MetalPlatform",
        "tp": 1,
        "dtype": "torch.bfloat16",
        "max_model_len": 2048,
        "max_num_batched_tokens": 2048,
        "chunked_prefill": True,
        "async": True,
        "prefix_caching": True,
        "kv_cache_memory_bytes": 2**31,
        "kv_dtype": "bfloat16",
    }.items():
        assert settings["plan"][k] == v
    assert same_statistics(corpus(root, RAW), read(root / "corpus.json"), ulps=REPLAY_ULPS)
    fit = read(root / "fit.json")
    assert fit["points"] == 18 and fit["sources"] == 3 and fit["dropped_infeasible"] == 0
    assert list(fit["estimates"]) == ["bw"]
    data_hash = public.corpus_sha256(public.load_corpus(root / "corpus.json"))
    calib = yaml.safe_load(profile.read_text(encoding="utf-8"))
    assert data_hash == fit["data_sha256"] == calib["data_sha256"]
    assert fit["machine"] == calib["machine"] == MACHINE
    bw = calib["tier_read_bytes_per_s"]["unified"]
    assert bw["n"] == 18
    for k in ("lo", "value", "hi"):
        assert math.isclose(bw[k], 273e9 * fit["estimates"]["bw"][k], rel_tol=1e-10)
    gemm = read(root / "gemm.json")
    proxy = max(2 * int(n) ** 3 * 1e9 / median(v) for n, v in gemm["bf16_ns"].items())
    assert float(f"{proxy:.3g}") == gemm["proxy_flops_per_s"]
    return launches


def official(root: Path, launches: dict[str, Doc], *, reverse: bool) -> Doc:
    result = read(root / ("reverse.json" if reverse else "ab.json"))
    t = PRIMARY
    assert result["requests_from"] == {"prompt_tokens": t.prompt, "output_tokens": t.output}
    order = ARMS[::-1] if reverse else ARMS
    for slot, actual in zip(ARMS, order, strict=True):
        r = result[slot]
        assert r["launch"] == {k: launches[actual][k] for k in ("args", "env", "replicas")}
        assert r["schema"] == "bench-result-v1" and len(r["urls"]) == 1
        assert r["urls"][0].startswith("http://127.0.0.1:")
        assert r["model"] == MODEL and r["concurrency"] == r["warmup"] == t.clients
        assert r["seed"] == t.seed and len(r["records"]) == t.count
        records = [bench.Record(**v) for v in r["records"]]
        for rec in records:
            assert rec.ok and rec.generated == rec.output_tokens == t.output
            assert rec.prompt_tokens == t.prompt and 0 <= rec.start_s <= rec.first_s < rec.end_s
        assert same_statistics(bench.summarise(records), r["summary"], ulps=REPLAY_ULPS)
    cmp = bench.compare(result["baseline"], result["plan"])
    assert not cmp["warnings"] and same_statistics(cmp, result["comparison"], ulps=REPLAY_ULPS)
    if reverse:
        cmp = bench.compare(result["plan"], result["baseline"])
    return cmp["metrics"]


def cell(row: Doc, t: Trial) -> dict[str, float]:
    s = summary(row, t)
    m = row["server"]
    out = {
        "output_tok_s": s["output_tok_s"],
        "ttft_p50_s": s["ttft_s"]["p50"],
        "tpot_mean_s": s["tpot_s"]["mean"],
    }
    for k in ("queue", "prefill", "decode"):
        out[k + "_s"] = m[f"request_{k}_time_seconds_sum"] / (t.clients + t.count)
    for k in ("num_preemptions", "prefix_cache_hits"):
        out[k] = m[k + "_total"]
    return out


def replicates(root: Path, launches: dict[str, Doc]) -> list[Doc]:
    proof = read(root / "server.json")
    assert proof["all_logs_contain"] == list(MARKERS)
    assert proof["options_excluding_port"] == {a: flags(a) for a in ARMS}
    assert proof["logs"] == {k: {"arm": a, "http_200": n} for k, (a, n) in starts(COMPLETE).items()}
    times = []
    for i in range(3):
        d = read(root / f"train-{i}.json")
        assert d["observed"] == list(MARKERS[:5])
        assert d["args"] == launches["baseline"]["args"]
        times.append(datetime.fromisoformat(d["start_utc"]))
    blocks = []
    for i in range(COMPLETE):
        order, trials = pair(i)
        block = {}
        for arm in order:
            d = read(root / f"block-{i}-{arm}.json")
            assert d["observed"] == list(MARKERS[:5])
            assert d["args"] == launches[arm]["args"]
            times.append(datetime.fromisoformat(d["start_utc"]))
            block[arm] = {t.label: cell(row, t) for row, t in zip(d["data"], trials, strict=True)}
        blocks.append(block)
    assert times == sorted(set(times))
    return blocks


def describe(values: list[float], draws: list[list[int]]) -> Doc:
    # The same draw indexes all three metrics and all four workloads together.
    logs = [math.log(r) for r in values]
    distribution = [math.exp(fmean(logs[i] for i in ids)) for ids in draws]
    orders = {
        a: geometric_mean(v for i, v in enumerate(values) if pair(i)[0][0] == a) for a in ARMS
    }
    return {
        "pairs": values,
        "geomean": geometric_mean(values),
        "range": [min(values), max(values)],
        "first": orders,
        "ci95": [bench.percentile(distribution, p) for p in (2.5, 97.5)],
    }


def analyse(blocks: list[Doc]) -> Doc:
    rng = random.Random(32)
    n = len(blocks)
    assert n in (COMPLETE, len(ORDER))
    draws = [[rng.randrange(n) for _ in range(n)] for _ in range(20000)]
    result = {}
    for k in CONDITIONS:
        arms = {}
        for a in ARMS:
            cells = [b[a][k] for b in blocks]
            arms[a] = {
                m: (sum if m in ("num_preemptions", "prefix_cache_hits") else fmean)(
                    c[m] for c in cells
                )
                for m in cells[0]
            }
        ratios = {
            m: describe([b["plan"][k][m] / b["baseline"][k][m] for b in blocks], draws)
            for m in METRICS
        }
        result[k] = {**arms, "ratios": ratios}
    streams = [result[k]["ratios"]["output_tok_s"]["pairs"] for k in "ABCD"]
    interaction = [(d / b) / (c / a) for a, b, c, d in zip(*streams, strict=True)]
    result["interaction"] = describe(interaction, draws)
    return result


def audit(root: Path) -> Doc:
    launches = setup(root)
    return {
        "primary": official(root, launches, reverse=False),
        "reversal": official(root, launches, reverse=True),
        "replication": analyse(replicates(root, launches)),
    }


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("execute without -O so evidence checks are enabled")
    print(json.dumps(audit(DATA), indent=2, allow_nan=False))
