"""Replay the external H100 TP2/TP4 benchmark. See h100_tp.md for the raw-data check."""

from __future__ import annotations

import argparse
import hashlib
import math
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean, median
from typing import Any

import numpy as np
import numpy.typing as npt
import yaml
from lamport import machine, public

ROOT = Path(__file__).resolve().parents[2]
PUBLIC = ROOT / "calibrations/public"
CORPUS = PUBLIC / "corpus/serveroofline-h100-tp-test.yaml"
MACHINE = "h100x8-nvlink"
CALIB = PUBLIC / f"{MACHINE}.vllm.calib.yaml"
DATASET = "https://huggingface.co/datasets/ymoslem/ServeRoofline-Bench"
REV = "871a1817bfd58ad8d9c1c14522ca8163c10472af"
SOURCE = {
    "url": f"{DATASET}/blob/{REV}/requests/test.parquet",
    "kind": "academic",
    "date": "2026-12-18",
    "evidence": "raw-file",
}
MODELS = {
    "google/gemma-4-26B-A4B-it": "gemma-4-26b-a4b",
    "Qwen/Qwen3-32B": "qwen3-32b",
}
SERVERS = (85, 86, 95, 96)
HASHES = {
    "runs": "a7f64a572dc2a6afc6e90a36656a6deb029a0ad23a096c3aea861cdea48473fc",
    "requests": "6a5504e3a88c751c3d2810df211be76eae21251547fc62fb856f6f4ca8d0bf99",
}
Row = dict[str, Any]
Lengths = list[tuple[int, int]]
Prediction = npt.NDArray[np.float64]


def overlap(intervals: list[tuple[float, float]], clients: int) -> tuple[int, float]:
    """Peak active streams and fraction of the interval union with all clients active."""
    events = [(start, 1) for start, _ in intervals] + [(end, -1) for _, end in intervals]
    duration: dict[int, float] = defaultdict(float)
    previous, active = 0.0, 0
    for now, delta in sorted(events):
        if active and now > previous:
            duration[active] += now - previous
        previous = now
        active += delta
    if not duration or min(duration) < 1 or max(duration) > clients:
        raise ValueError("invalid stream count")
    return max(duration), duration.get(clients, 0.0) / sum(duration.values())


def audit(run: Row, requests: list[Row]) -> tuple[Lengths, Row]:
    """Check all request timings before looking at either prediction."""
    requests = sorted(requests, key=lambda r: r["request"])
    if (
        not requests
        or run["failed"]
        or [r["request"] for r in requests] != list(range(run["requests"]))
    ):
        raise ValueError("failed, missing or duplicate requests")
    clients = run["concurrency"]
    lengths, sent, decoded, times = [], [], [], []
    for r in requests:
        # vLLM's start_time_s is after the client semaphore. Never add queue_time_s.
        start, first, end = r["start_time_s"], r["ttft_s"], r["e2el_s"]
        i, o = r["input_tokens"], r["output_tokens"]
        if not (math.isfinite(start + end) and 0 < first < end and i > 0 and o > 1):
            raise ValueError("invalid timing or length")
        # One received chunk can cover several tokens. Check the duration, not the count.
        if not math.isclose(float(np.sum(r["itl_s"])), end - first, rel_tol=1e-12):
            raise ValueError("inter-token durations disagree with request timing")
        ms = (end - first) / (o - 1) * 1000
        if not math.isclose(ms, r["tpot_ms"], rel_tol=1e-12):
            raise ValueError("request TPOT mismatch")
        lengths.append((i, o))
        times.append(ms)
        sent.append((start, start + end))
        decoded.append((start + first, start + end))
    if not math.isclose(median(times), run["median_tpot_ms"], rel_tol=1e-12):
        raise ValueError("run TPOT mismatch")
    in_flight, _ = overlap(sent, clients)
    peak, full = overlap(decoded, clients)
    longest = max(i + o for i, o in lengths)
    if longest > 12288 or clients > 1024:
        raise ValueError("outside launch limits")
    required = clients * longest
    reasons = []
    if required > run["kv_cache_tokens"]:
        reasons.append("KV screen")
    if full <= 0.5:
        reasons.append("full overlap <= 50%")
    return lengths, {
        "in_flight_peak": in_flight,
        "decode_peak": peak,
        "full_pct": round(100 * full, 3),
        "kv_screen": required,
        "kv_cache_tokens": run["kv_cache_tokens"],
        "reasons": reasons,
    }


def verify_files(directory: Path) -> None:
    """Pin the Parquets and the exact 16 launch, hardware and topology records audited."""
    for name, expected in HASHES.items():
        digest = hashlib.sha256()
        with (directory / name / "test.parquet").open("rb") as stream:
            while block := stream.read(1 << 20):
                digest.update(block)
        if digest.hexdigest() != expected:
            raise ValueError(f"{name}/test.parquet hash mismatch")
    launch = hashlib.sha256()
    for server in SERVERS:
        for name in ("settings", "resolved_settings", "gpu", "topology"):
            path = directory / "metadata" / f"server_{server:03}" / f"{name}.txt"
            launch.update(path.read_bytes())
    if launch.hexdigest() != "b077afb499f3b4dc4b47d7f9622eebef4dceda525ad854dbb0899c719b19e69d":
        raise ValueError("launch metadata hash mismatch")


def rebuild(directory: Path) -> dict[str, Any]:
    """Regenerate the validation corpus from local files. PyArrow is only needed here."""
    import pyarrow.parquet as pq

    verify_files(directory)
    filters = [
        ("batch", "=", "4"),
        ("gpu", "=", "H100 SXM"),
        ("gpus", "in", [2, 4]),
        ("run_type", "=", "measured"),
    ]
    runs = pq.read_table(
        directory / "runs/test.parquet", filters=filters, use_threads=False
    ).to_pylist()
    columns = [
        "server_id",
        "run",
        "request",
        "input_tokens",
        "output_tokens",
        "start_time_s",
        "ttft_s",
        "e2el_s",
        "tpot_ms",
        "itl_s",
    ]
    table = pq.read_table(
        directory / "requests/test.parquet", filters=filters, columns=columns, use_threads=False
    )
    groups = defaultdict(list)
    recorded = mismatches = shortfall = 0
    # Keep the millions of intervals in Arrow buffers instead of boxing each float.
    rows = table.drop(["itl_s"]).to_pylist()
    for r, events in zip(rows, table["itl_s"], strict=True):
        r["itl_s"] = events.values.to_numpy()
        recorded += len(events)
        delta = r["output_tokens"] - 1 - len(events)
        mismatches += int(delta != 0)
        shortfall += delta
        groups[r["server_id"], r["run"]].append(r)
    if {run["server_id"] for run in runs} != set(SERVERS):
        raise ValueError("unexpected server set")
    points, excluded = [], []
    pairs: dict[tuple[str, str, str], dict[int, Lengths]] = defaultdict(dict)
    for run in runs:
        server, name, tp = run["server_id"], run["run"], run["gpus"]
        lengths, check = audit(run, groups.pop((server, name)))
        model = MODELS[run["model_repo"]]
        pairs[model, run["model_revision"], name][tp] = lengths
        if check["reasons"]:
            excluded.append(
                {
                    "server_id": server,
                    "run": name,
                    "requests": len(lengths),
                    "median_tpot_ms": run["median_tpot_ms"],
                    **check,
                }
            )
            continue
        notes = (
            f"{run['model_repo']}@{run['model_revision']}, server {server} ({run['node']}), "
            f"{name}, requests 0..{len(lengths) - 1}. Full decode overlap {check['full_pct']}%. "
            f"KV screen {check['kv_screen']}/{check['kv_cache_tokens']} tokens. "
            "Client proxy, scheduler batch unknown."
        )
        points.append(
            {
                "id": f"srb4-{server}-{name}",
                "source": SOURCE,
                "engine": run["engine"],
                "engine_version": run["engine_version"],
                "model": model,
                "machine": MACHINE,
                "tp": tp,
                "pp": 1,
                "dp": 1,
                "weight_format": "bf16",
                "kv_format": "bf16",
                "metric": "tpot",
                "statistic": "median",
                "unit": "ms",
                "value": run["median_tpot_ms"],
                "concurrency": run["concurrency"],
                "isl": round(mean(i for i, _ in lengths)),
                "osl": round(mean(o for _, o in lengths)),
                "notes": notes,
            }
        )
    if groups or any(set(pair) != {2, 4} or pair[2] != pair[4] for pair in pairs.values()):
        raise ValueError("unmatched runs or request lengths")
    return {
        "request_audit": {
            "measured_requests": len(rows),
            "recorded_intervals": recorded,
            "requests_with_count_mismatch": mismatches,
            "token_gaps_minus_intervals": shortfall,
        },
        "points": points,
        "excluded": excluded,
    }


def check_fit(points: list[public.Point]) -> None:
    """Identify the exact fitted points by digest, without running an optimizer."""
    from experiments.public_calibration import evaluate

    _, space, predictor = evaluate._predictor(MACHINE, "vllm")
    snapshot = public.load_corpus(PUBLIC / "corpus/inferencemax.yaml")
    candidates = [
        p for p in snapshot if p.machine == MACHINE and p.engine == "vllm" and evaluate._decode(p)
    ]
    fitted, _ = evaluate._usable(candidates, predictor, space)
    if public.corpus_sha256(fitted) != yaml.safe_load(CALIB.read_text())["data_sha256"]:
        raise ValueError("could not identify the installed fit")
    if {p.model for p in fitted} & {p.model for p in points}:
        raise ValueError("model overlap with the installed fit")
    print("Fit verified", len(fitted), "points on", sorted({p.model for p in fitted}))


def summarize(label: str, rows: list[Prediction]) -> None:
    data = np.array(rows)
    errors = np.abs(data[:, 1:] / data[:, :1] - 1) * 100
    base, shipped = np.median(errors, axis=0)
    worse = np.count_nonzero(errors[:, 1] > errors[:, 0])
    print(
        f"{label:27} n={len(rows):2}  median |error| {base:6.2f}% base  "
        f"{shipped:6.2f}% shipped  worse on {worse}"
    )


def replay(points: list[public.Point]) -> None:
    """Use the scorer's file loader and all eligible points. Infeasibility fails loudly."""
    from experiments.hackathon.score import _FilePredictor

    base = machine.load(ROOT / f"machines/{MACHINE}.yaml").data
    predictors = [_FilePredictor(base, path, MACHINE) for path in (None, CALIB)]
    pairs: dict[tuple[str, int, int, int], dict[int, Prediction]] = defaultdict(dict)
    for p in points:
        pair = pairs[p.model, p.isl, p.osl, p.concurrency]
        if p.tp not in (2, 4) or p.tp in pair:
            raise ValueError(f"unexpected or duplicate TP for {p.id}")
        pair[p.tp] = np.array([p.value, *(pr.predict(p, np.zeros(0)) for pr in predictors)])
    print("model  ISL  OSL  C    TP2 ms    TP4 ms    speedup   (measured / base / shipped)")
    groups = defaultdict(list)
    for (model, isl, osl, clients), pair in sorted(pairs.items()):
        if set(pair) != {2, 4}:
            raise ValueError(f"unpaired workload for {model} {isl}/{osl} C{clients}")
        two, four = pair[2], pair[4]
        ratio = two / four
        cells = (" / ".join(f"{x:.4f}" for x in row) for row in (two * 1000, four * 1000, ratio))
        print(model, isl, osl, clients, *cells, sep="\t")
        for tp, row in pair.items():
            groups["TPOT"].append(row)
            groups[f"TPOT {model}"].append(row)
            groups[f"TPOT {model} TP{tp}"].append(row)
        groups["TP2/TP4"].append(ratio)
        groups[f"TP2/TP4 {model}"].append(ratio)
    for label, rows in groups.items():
        summarize(label, rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--rebuild", type=Path, help="emit YAML from a local ServeRoofline snapshot")
    mode.add_argument("--check-fit", action="store_true", help="also check InferenceMAX lineage")
    args = parser.parse_args()
    if args.rebuild:
        data = rebuild(args.rebuild)
        print("# Validation only. Derived from ServeRoofline-Bench, batch 4, test split.")
        print("# Yasmin Moslem and John D. Kelleher, https://arxiv.org/abs/2612.25078v1")
        print(
            "# Measurements licensed under CC BY 4.0, https://creativecommons.org/licenses/by/4.0/"
        )
        print("# Filtered runs, rounded mean lengths and added overlap and KV screens.")
        print("# See experiments/public_calibration/h100_tp.md for launch records and replay.")
        print(yaml.safe_dump(data, sort_keys=False, width=100), end="")
        return
    points = public.load_corpus(CORPUS)
    if args.check_fit:
        check_fit(points)
    replay(points)


if __name__ == "__main__":
    if not __package__:  # Also support running this file directly, like score.py.
        sys.path.insert(0, str(ROOT))
    main()
