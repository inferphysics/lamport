"""Recompute the request metrics, timing checks and mechanism observations on a CPU."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import statistics
from itertools import pairwise
from pathlib import Path
from typing import Any

from client import CONCURRENCY, MATRIX, OUTPUT, REQUESTS, validate
from kv_account import BLOCK, account
from lamport import serve

HERE = Path(__file__).resolve().parent
MACHINE_INPUT = HERE / "recorded-machine.txt"
PRIMARY = (320301, 320302, 320303, 320304)
CONFIRM = (320401, 320402)
ROLES = ("baseline", "plan")
NS = 1_000_000_000


def require(value: bool, reason: str) -> None:
    if not value:
        raise ValueError(reason)


def read(name: str) -> Any:
    return json.loads((HERE / name).read_text(encoding="utf-8"))


def rows(name: str) -> list[dict[str, str]]:
    with (HERE / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream, delimiter="\t"))


def verify_inputs(length: int) -> dict[str, Any]:
    """Check both plans against the inputs used to generate them."""
    root = HERE.parents[1]

    machine_digest = hashlib.sha256(MACHINE_INPUT.read_bytes()).hexdigest()
    config_digest = hashlib.sha256((root / "models/qwen3-4b/config.json").read_bytes()).hexdigest()

    launches = []
    for stem, ctx in (("pilot", 1024), ("plan", length)):
        launch = serve.load(HERE / f"{stem}.vllm.json")
        plan = read(f"{stem}.json")
        prov = launch["provenance"]
        require(prov == plan["provenance"], "launch provenance")
        require(
            prov["workload"] == {"concurrency": CONCURRENCY, "mean_context": ctx}, "plan mismatch"
        )
        require(prov["calibration"] == "uncalibrated", "unsupported calibration claim")
        require(
            prov["model"] == "qwen3-4b" and prov["config_sha256"] == config_digest,
            "model differs",
        )
        require(
            prov["machine"] == "rtx3090-bf16-1" and prov["machine_sha256"] == machine_digest,
            "machine differs",
        )
        launches.append(launch)
    require(
        all(
            {k: v for k, v in x.items() if k != "provenance"}
            == {k: v for k, v in launches[0].items() if k != "provenance"}
            for x in launches
        ),
        "pilot launch differs",
    )
    return launches[-1]


def pilot() -> tuple[int, int]:
    samples = rows("pilot.tsv")
    require(
        [(r["order"], r["launch"]) for r in samples]
        == [(order, arm) for order in ("DP", "PD") for arm in order],
        "pilot order",
    )
    blocks = {k: [int(r["blocks"]) for r in samples if r["launch"] == k] for k in "DP"}
    for point in samples:
        require(int(point["tokens"]) == int(point["blocks"]) * 64, "block size")
        graph_size = float(point["capture_GiB"])
        require(math.isfinite(graph_size) and graph_size >= 0, "pilot memory")
    small = max(blocks["D"])
    large = min(blocks["P"])
    n = min(96, (large - CONCURRENCY) // CONCURRENCY)
    require(
        CONCURRENCY * (n - 1) > small and CONCURRENCY * n <= large - CONCURRENCY,
        "pilot did not bracket prompt admission",
    )
    length = n * 64
    require(OUTPUT == 64 and length == 5824, "pilot workload")
    common = min(blocks["D"] + blocks["P"]) - CONCURRENCY
    require(common == 1384, "pilot common-budget control")
    return length, common


def overlap(records: list[dict[str, Any]], field: str) -> tuple[int, float]:
    """Maximum concurrent intervals and seconds with all clients inside an interval."""
    events = [(r[field], 1) for r in records] + [(r["end_s"], -1) for r in records]
    active = peak = 0
    previous = full = 0.0
    for timestamp, delta in sorted(events):
        if active == CONCURRENCY:
            full += timestamp - previous
        active += delta
        peak = max(active, peak)
        previous = timestamp
    require(active == 0 and peak <= CONCURRENCY, "invalid overlap")
    return peak, full


def group(source: str, seed: int) -> dict[str, list[dict[str, str]]]:
    data = rows(f"observations/{seed}-{source}.tsv")
    require({r["role"] for r in data} == set(ROLES), "device or server roles")
    return {role: [r for r in data if r["role"] == role] for role in ROLES}


def device(data: list[dict[str, str]], meta: dict[str, Any]) -> tuple[list[float], bool, bool]:
    """The first and last monitor intervals include the client call boundaries."""
    require(len(data) == meta["active_intervals"] and len(data) >= 12, "device sample count")
    edges = [(int(v["from_ns"]), int(v["to_ns"])) for v in data]
    start = int(data[0]["index"])
    require(
        [int(v["index"]) for v in data] == list(range(start, start + len(data))),
        "missing monitor row",
    )
    require(
        edges[0][0] <= 0 < edges[0][1] and edges[-1][0] < meta["elapsed_ns"] <= edges[-1][1],
        "client interval",
    )
    require(all(x[1] == y[0] for x, y in pairwise(edges)), "missing device interval")
    width = [end - begin for begin, end in edges]
    require(all(0 < t <= NS for t in width), "device sampling gap")
    require(all(0 <= float(r["busy_cores"]) < 19.85 for r in data), "CPU reserve")
    # Memory is an instantaneous gauge read near the right edge of a CPU
    # interval. Keep the post-call observation for the original verdict.
    polls = [r for r in data if 0 < int(r["to_ns"]) <= meta["elapsed_ns"]]
    require(sum(int(r["from_ns"]) >= 0 for r in polls) >= 12, "too few full intervals")
    require(
        all(float(r["used_MiB"]) > 40 for r in polls)
        and max(float(r["gpu_pct"]) for r in polls) > 0,
        "no device evidence within client call",
    )
    original = all(float(r["used_MiB"]) > 40 for r in data)
    require(
        all(
            all(
                math.isfinite(float(r[k])) and float(r[k]) >= 0
                for k in ("used_MiB", "gpu_pct", "temp_C", "graphics_MHz", "watts")
            )
            and float(r["gpu_pct"]) <= 100
            for r in data
        ),
        "invalid device sample",
    )
    means = []
    quiet = True
    for name in ("cpu_a", "cpu_b"):
        pressure = [float(v[name]) for v in data]
        require(all(0 <= v <= 0.75 for v in pressure), "core taken")
        require(
            all(sum(pressure[i : i + 5]) <= 1.25 for i in range(len(data) - 4)), "sustained load"
        )
        avg = sum(x * w for x, w in zip(pressure, width, strict=True)) / sum(width)
        worst = max(sum(pressure[i : i + 12]) / 12 for i in range(len(data) - 11))
        means.append(avg)
        quiet = quiet and avg <= 0.09 and worst <= 0.14
    return means, quiet, original


def server(data: list[dict[str, str]], meta: dict[str, Any]) -> dict[str, Any]:
    """End-of-poll counters can lag the last responses. Never infer a missing counter is zero."""
    require(
        len(data) == meta["metrics"] and [int(v["index"]) for v in data] == list(range(len(data))),
        "missing metrics",
    )
    stamps = [int(v["at_ns"]) for v in data]
    require(
        stamps == sorted(set(stamps)) and all(0 <= x <= meta["elapsed_ns"] for x in stamps),
        "server clock",
    )
    edge = [0, *stamps, meta["elapsed_ns"]]
    coverage = len(data) >= 4 and max(b - a for a, b in pairwise(edge)) <= 2 * NS
    output = {"coverage": coverage}
    for label, name in {
        "running": "num_requests_running",
        "waiting": "num_requests_waiting",
        "kv": "kv_cache_usage_perc",
        "preemptions": "num_preemptions_total",
        "hits": "prefix_cache_hits_total",
        "prompt": "prompt_tokens_total",
        "generated": "generation_tokens_total",
        "success": "request_success_total",
    }.items():
        samples = [float(r[name]) for r in data if r.get(name)]
        if len(samples) != len(data) or not samples:
            output[label] = None
            if label != "success":
                output["coverage"] = False
            continue
        require(all(math.isfinite(v) and v >= 0 for v in samples), "invalid server sample")
        if name.endswith("_total"):
            require(samples == sorted(samples), "server counter reset")
        output[label] = max(samples)
    for k in ("running", "waiting", "preemptions", "prompt", "generated", "hits", "success"):
        if output[k] is not None:
            require(output[k].is_integer(), "invalid counter")
    for k in ("running", "waiting"):
        require(output[k] is None or output[k] <= CONCURRENCY, "gauge exceeds offered requests")
    require(output["kv"] is None or output["kv"] <= 1, "invalid KV fraction")
    require(
        output["success"] is None or output["success"] <= REQUESTS, "more completions than requests"
    )
    return output


def check(seed: int, launch: dict[str, Any], length: int, common: int) -> dict[str, Any]:
    subject = read("ab.json" if seed == 320301 else f"pairs/{seed}.json")
    audit = read(f"observations/{seed}.json")
    memory = read(f"observations/{seed}-memory.json")
    require(set(memory) == set(ROLES), "missing memory record")
    config = json.loads((HERE.parents[1] / "models/qwen3-4b/config.json").read_bytes())
    validate(subject, launch, seed)
    require(audit["seed"] == seed and subject["order"] == audit["order"], "seed or order")
    require(0 <= audit["peak_host_core_load"] < 19.85, "lost CPU reserve")
    short = seed in (320311, 320312)
    require(MATRIX[seed][1] == (512 if short else length - OUTPUT), "changed prompt length")
    devices = group("device", seed)
    servers = group("server", seed)
    lead, follow = reversed(ROLES) if audit["order"] == "PD" else ROLES
    require(
        int(devices[lead][-1]["index"]) < int(devices[follow][0]["index"]),
        "wrong order in device trace",
    )
    require(
        int(devices[lead][0]["index"]) >= 0
        and int(devices[follow][-1]["index"]) < audit["sample_count"],
        "truncated monitor",
    )
    require(
        max(float(r["busy_cores"]) for samples in devices.values() for r in samples)
        <= audit["peak_host_core_load"],
        "inconsistent peak load",
    )
    q = []
    out = {
        "order": audit["order"],
        "seed": seed,
        "metric": subject["comparison"]["metrics"]["output_tok_s"],
    }
    for name in ROLES:
        arm = subject[name]
        engine = subject[name + "_engine"]
        details = audit[name]
        require(
            details["launch_tail"] == arm["launch"]["args"] + ["--port", "8231"] + subject["extra"],
            "actual command",
        )
        require(details["http_200"] == REQUESTS, "HTTP completions")
        require(
            engine["backend"] == "FLASH_ATTN"
            and math.isfinite(engine["graph_gib"])
            and engine["graph_gib"] >= 0
            and engine["kv_tokens"] > 0
            and engine["kv_tokens"] % 64 == 0,
            "engine",
        )
        if seed in (320321, 320322):
            require(engine["kv_tokens"] == common * 64, "common budget not applied")
        budget = common if seed in (320321, 320322) else None
        size = account(memory[name], engine, config, budget)
        raw = arm["records"]
        require(
            details["elapsed_ns"] / NS >= max(r["end_s"] for r in raw), "incomplete clock envelope"
        )
        q.append(device(devices[name], details))
        metrics = server(servers[name], details)
        peak, full = overlap(raw, "first_s")
        require(overlap(raw, "start_s")[0] == CONCURRENCY, "request overlap")
        t = arm["summary"]
        duration = max(r["end_s"] for r in raw) - min(r["start_s"] for r in raw)
        rate = sum(r["generated"] for r in raw) / duration
        require(rate == t["output_tok_s"], "throughput disagreement")
        out[name] = {
            "rate": rate,
            "ttft": t["ttft_s"]["p50"],
            "tpot": t["tpot_s"]["mean"],
            "streaming": peak,
            "full_s": full,
            "tokens": engine["kv_tokens"],
            "graphs": engine["graph_gib"],
            "original_memory_check": q[-1][2],
            "last_poll_offset_ns": int(devices[name][-1]["to_ns"]) - details["elapsed_ns"],
            "last_poll_MiB": float(devices[name][-1]["used_MiB"]),
            **metrics,
            **size,
        }
    diff = max(abs(u - v) for u, v in zip(q[0][0], q[1][0], strict=True))
    quiet = all(v[1] for v in q) and diff <= 0.05
    out["quiet"] = quiet
    out["original_memory_check"] = all(x[2] for x in q)
    out["coverage"] = all(out[name]["coverage"] for name in ROLES)
    require(quiet == audit["quiet"] and out["coverage"] == audit["coverage"], "changed grade")
    require(
        abs(out["metric"]["ratio"] - out["plan"]["rate"] / out["baseline"]["rate"]) < 1e-6,
        "rate ratio",
    )
    return out


def ratio(row: dict[str, Any]) -> float:
    return float(row["metric"]["ratio"])


def direction(row: dict[str, Any]) -> int:
    lo, hi = row["metric"]["ci95"]
    return 1 if lo > 1 else -1 if hi < 1 else 0


def observed_extra_service(row: dict[str, Any]) -> bool:
    """Require engine and client evidence beyond the static token arithmetic."""
    d, p = row["baseline"], row["plan"]
    prompt = MATRIX[row["seed"]][1]
    return bool(
        row["coverage"]
        and row["quiet"]
        and d["tokens"] < CONCURRENCY * prompt
        and p["tokens"] >= CONCURRENCY * (prompt + OUTPUT)
        and d["usable_blocks"] < CONCURRENCY * math.ceil(prompt / BLOCK)
        and p["usable_blocks"] >= CONCURRENCY * math.ceil((prompt + OUTPUT) / BLOCK)
        and d["hits"] == p["hits"] == 0
        and p["running"] == p["streaming"] == CONCURRENCY
        and d["streaming"] < CONCURRENCY
        and d["running"] < CONCURRENCY
        and (d["waiting"] > 0 or d["preemptions"] > 0)
    )


def summarize(all_runs: dict[int, dict[str, Any]]) -> dict[str, Any]:
    early = [all_runs[k] for k in PRIMARY]
    late = [all_runs[k] for k in CONFIRM]
    sham = all_runs[320305]
    first = direction(early[0])
    by_order = {
        s: statistics.geometric_mean(ratio(r) for r in early if r["order"] == s)
        for s in ("DP", "PD")
    }
    claim = (
        first != 0
        and direction(sham) == 0
        and sham["quiet"]
        and all(r["original_memory_check"] for r in early + late + [sham])
        and all(r["quiet"] and first * (ratio(r) - 1) > 0 for r in early + late)
        and all(abs(math.log(v)) > abs(math.log(ratio(sham))) for v in by_order.values())
    )
    common = [all_runs[k] for k in (320321, 320322) if k in all_runs]
    equal = len(common) == 2 and all(
        r["coverage"]
        and r["quiet"]
        and r["baseline"]["hits"] == r["plan"]["hits"] == 0
        and r["baseline"]["streaming"] == r["plan"]["streaming"]
        and r["baseline"]["running"] == r["plan"]["running"]
        for r in common
    )
    return {
        "first_four_geometric_mean": statistics.geometric_mean(map(ratio, early)),
        "first_four_by_order": by_order,
        "sham": ratio(sham),
        "reserved": [ratio(r) for r in late],
        "stable_throughput_direction": first if claim else 0,
        "extra_service_and_control": equal and all(observed_extra_service(r) for r in early + late),
        "original_memory_check_all_long_runs": all(
            r["original_memory_check"] for r in early + late + common
        ),
        "extra_service_and_control_original": equal
        and all(r["original_memory_check"] for r in early + late + common)
        and all(observed_extra_service(r) for r in early + late),
    }


def main() -> None:
    length, common = pilot()
    launch = verify_inputs(length)
    all_runs = {}
    for seed in sorted(MATRIX):
        if seed in (320321, 320322) and not (HERE / f"pairs/{seed}.json").exists():
            reason = read(f"observations/{seed}-unsupported.json")
            require(
                reason["seed"] == seed
                and reason["requested_blocks"] == common
                and reason["order"] == MATRIX[seed][0]
                and reason["observed_tokens"] > 0
                and reason["observed_tokens"] % 64 == 0
                and reason["observed_tokens"] != common * 64,
                "missing common-budget evidence",
            )
            print(seed, "common budget unsupported", reason)
            continue
        v = check(seed, launch, length, common)
        all_runs[seed] = v
        print(json.dumps(v, sort_keys=True, allow_nan=False))
    print(json.dumps(summarize(all_runs), sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
