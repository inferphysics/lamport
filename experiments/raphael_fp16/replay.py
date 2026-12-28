"""Replay the timing records without opening a GPU. Use --planner for Lamport step checks."""

import argparse
import hashlib
import json
import math
import re
from datetime import datetime
from statistics import median

import yaml
from plan import (
    BATCH,
    BLOCK,
    BUDGET,
    CONFIG,
    CONTEXTS,
    COUNT,
    FILES,
    HERE,
    KV,
    KV_GROWTH,
    LAYERS,
    MACHINE,
    PROJECTIONS,
    QUERY,
    SAMPLES,
    SEEDS,
    SHAPES,
    WARM,
    WIDTH,
    case_order,
    flops,
    outputs,
    pattern,
    salt,
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def buffer_digest(key):
    """Optional full CPU regeneration in 4 MiB chunks."""
    digest = hashlib.sha256()
    chunk = 1 << 20
    for start in range(0, BLOCK // 4, chunk):
        digest.update(pattern(start, chunk, key).astype("<u4", copy=False))
    return digest.hexdigest()


def validate_device(data, session, deep):
    d, h = data["device"], data["host"]
    require(data["schema"] == 1 and data["session"] == session, "session")
    require(data["devices"] == 1 and d["name"] == "gfx1036" and d["vendor_id"] == 0x1002, "device")
    require(d["host_unified_memory"] and d["half_fp_config"], "integrated FP16")
    require(d["max_clock_frequency"] == 2200 and "7800X3D" in h["cpu"], "published clock or CPU")
    require(d["global_mem_size"] >= BUDGET and d["max_mem_alloc_size"] >= BLOCK, "limits")
    require(d["profiling_timer_resolution"] > 0 and d["max_work_group_size"] >= 256, "limits")
    require(h["dimms"] and all(x["SMBIOSMemoryType"] == 34 for x in h["dimms"]), "DDR5")
    require(h["free_kib"] >= 4 * 1024**2 and data["pool"]["free_kib"] > 1536 * 1024, "host memory")
    require(data["seed"] == SEEDS[session] and data["warmup"] == WARM, "protocol")
    require(data["options"] == ["-cl-std=CL1.2"], "build")
    sources = {f: hashlib.sha256((HERE / f).read_bytes()).hexdigest() for f in FILES}
    require(data["source"] == sources, "capture sources differ")
    pool = data["pool"]["verified"]
    require(len(pool) == COUNT and len({b["sha256"] for b in pool}) == COUNT, "pool size or alias")
    for i, b in enumerate(pool):
        key = salt(SEEDS[session], i)
        require(b["key"] == key and b["words"] == BLOCK // 4, "buffer coverage")
        require(re.fullmatch("[a-f0-9]{64}", b["sha256"]), "digest format")
        if deep:
            require(buffer_digest(key) == b["sha256"], "buffer checksum")


def layout(label):
    dims = SHAPES[label]
    if len(dims) == 1:
        return "stream", [outputs(label)], [128]
    if len(dims) == 5:
        return "gqa", [BATCH * QUERY * WIDTH], [WIDTH]
    m, _, n = dims
    if m == BATCH:
        return "decode", [n // 4, 8], [32, 8]
    return "project", [n // 4, m], [16, 16]


def duration(row):
    name = row["name"]
    require(row["shape"] == list(SHAPES[name]), f"{name} shape")
    require((row["kernel"], row["grid"], row["group"]) == layout(name), f"{name} dispatch")
    require(
        row["elements"] == outputs(name) and row["checked"] == outputs(name) * (WARM + SAMPLES),
        f"{name} coverage",
    )
    tol = 2e-5 if row["kernel"] == "gqa" else 0
    require(0 <= row["max_abs"] <= tol, f"{name} output error")
    require(re.fullmatch("[a-f0-9]{64}", row["result_sha256"]), f"{name} digest")
    intervals = row["ns"]
    require(len(intervals) == WARM + SAMPLES and intervals[0][0] == 0, f"{name} sample count")
    last = 0
    for a, b in intervals:
        require(type(a) is int and type(b) is int and last <= a < b, f"{name} timestamps")
        last = b
    return median(b - a for a, b in intervals[WARM:])


def measurements(deep=False):
    records = [json.loads((HERE / f"run-{i}.json").read_text(encoding="utf-8")) for i in range(3)]
    times = {s: [] for s in SHAPES}
    first = records[0]
    last = None
    for session, data in enumerate(records):
        validate_device(data, session, deep)
        require(
            data["device"] == first["device"] and data["versions"] == first["versions"],
            "environment",
        )
        require(data["host"]["dimms"] == first["host"]["dimms"], "memory configuration")
        end = datetime.fromisoformat(data["utc"])
        require(end.tzinfo is not None and (last is None or end > last), "session time")
        last = end
        require([c["name"] for c in data["cases"]] == case_order(session), "order")
        for case in data["cases"]:
            times[case["name"]].append(duration(case))
    return times


def project(ns, m):
    names = [f"m{m}_{tag}" for tag in PROJECTIONS]
    return sum(flops(i) for i in names), sum(ns[i] for i in names)


def fit(ns):
    training = ["probe", *(f"m{m}_{tag}" for tag in PROJECTIONS for m in (BATCH, 96))]
    peak = max(1e9 * flops(i) / ns[i] for i in training)
    rates = {}
    for name, m in (("decode", BATCH), ("prefill", 96)):
        ops, t = project(ns, m)
        rates[name] = 1e9 * ops / t
    rates["attention"] = 1e9 * flops("attn_256") / ns["attn_256"]
    require(all(0 < r <= peak for r in rates.values()), "invalid efficiency")
    return {
        "peak": round(peak),
        "read": round(1e9 * BLOCK / ns["stream"]),
        "capacity": BUDGET,
        "efficiency": {name: round(rate / peak, 8) for name, rate in rates.items()},
    }


def check_machine(measured):
    m = yaml.safe_load(MACHINE.read_text(encoding="utf-8"))
    dev = m["device"]
    (link,) = dev["paths"]
    (tier,) = dev["tiers"]
    (topology,) = m["topology"]
    require(m["name"] == MACHINE.stem and m["cost_kind"] == "layerwise", "machine")
    require(m["device_count"] == topology["devices"] == 1, "topology")
    require(topology["bytes_per_s"] == topology["hop_ns"] == 0, "inter-device traffic")
    require(
        tier["path"] == link["id"] and tier["kind"] == "ddr" and tier["name"] == "ram", "memory"
    )
    require(
        tier["kv_formats"] == ["fp16"] and set(tier["uses"]) == {"weights", "kv", "scratch"},
        "residency",
    )
    compute = dev["compute"]
    require(
        all(x["source"]["confidence"] == "measured" for x in (m, link, tier, compute, topology)),
        "confidence",
    )
    require(link["read_bytes_per_s"] == measured["read"], "bandwidth")
    require(tier["capacity_bytes"] == measured["capacity"], "capacity")
    require(compute["peak_flops_per_s"] == {"fp16": measured["peak"]}, "peak")
    require(compute["efficiency"] == measured["efficiency"], "efficiency")


def estimates(ns, values):
    peak = values["peak"]
    eff = values["efficiency"]
    ops, observed = project(ns, 48)
    predicted = 1e9 * ops / (peak * eff["prefill"])
    yield "48 rows", predicted, observed
    yield "64 MiB", 1e9 * (BLOCK // 2) / values["read"], ns["half_stream"]
    for n in CONTEXTS[1:]:
        name = f"attn_{n}"
        yield name, 1e9 * flops(name) / (peak * eff["attention"]), ns[name]


def compare(ns, values):
    from lamport import _core

    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    expected = {
        "hidden_size": 1024,
        "intermediate_size": 3072,
        "num_hidden_layers": LAYERS,
        "num_attention_heads": QUERY,
        "num_key_value_heads": KV,
        "head_dim": WIDTH,
    }
    require(all(config[k] == v for k, v in expected.items()), "model dimensions")
    planner = _core.CostModel(str(CONFIG), str(MACHINE))
    plan = json.dumps(
        {
            "tp": 1,
            "pp": 1,
            "dp": 1,
            "weight_format": "fp16",
            "kv_format": "fp16",
            "act_format": "fp16",
            "compute_format": "fp16",
        }
    )

    def step(n):
        data = json.loads(planner.step(plan, json.dumps({"contexts": [n] * BATCH})))
        require(data["capacity_limit"] == {"ram": BUDGET}, "budget")
        return data

    ops, proj = project(ns, BATCH)
    base = CONTEXTS[0]
    first = step(base)
    start = first["capacity_used"]["ram"]
    last = base + int((BUDGET - start) // KV_GROWTH)
    inside, outside = step(last), step(last + 1)
    require(inside["feasible"] and not outside["feasible"], "capacity boundary")
    require(inside["capacity_used"]["ram"] <= BUDGET < outside["capacity_used"]["ram"], "capacity")
    require(
        outside["capacity_used"]["ram"] - inside["capacity_used"]["ram"] == KV_GROWTH,
        "one-token memory increment",
    )
    print(f"batch {BATCH}, last feasible context {last}, +{KV_GROWTH:,} bytes per context step")
    print("tokens, layer compute us, measured us, signed error, predicted/measured increase")
    for n in CONTEXTS:
        data = step(n)
        require(data["feasible"] and len(data["layers"]) == LAYERS, "target does not fit")
        require(data["capacity_used"]["ram"] - start == (n - base) * KV_GROWTH, "KV growth")
        cost = data["layers"][0]["t_comp"]
        name = f"attn_{n}"
        eff = values["efficiency"]
        formula = (ops / eff["decode"] + flops(name) / eff["attention"]) / values["peak"]
        require(math.isclose(cost, formula, rel_tol=1e-10), "unexpected compute accounting")
        observed = proj + ns[name]
        growth = "base"
        if n != base:
            delta = cost - first["layers"][0]["t_comp"]
            growth = f"{1e9 * delta / (ns[name] - ns[f'attn_{base}']):.2%}"
        print(
            f"{n}, {cost * 1e6:.3f}, {observed / 1000:.3f}, "
            f"{1e9 * cost / observed - 1:+.2%}, {growth}"
        )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--values", action="store_true", help="Only print rates, without a machine file"
    )
    ap.add_argument("--planner", action="store_true", help="Check the first layer and memory limit")
    ap.add_argument("--pool", action="store_true", help="Regenerate 6 GiB of buffer digests on CPU")
    args = ap.parse_args()
    sessions = measurements(args.pool)
    ns = {name: median(samples) for name, samples in sessions.items()}
    values = fit(ns)
    print(json.dumps(values, sort_keys=True))
    if args.values:
        return
    check_machine(values)
    print("shape, session medians in ns, aggregate ns")
    for name, times in sessions.items():
        print(name, *times, ns[name], sep=", ")
    print("held out, predicted us, measured us, signed error")
    for name, pred, actual in estimates(ns, values):
        print(f"{name}, {pred / 1000:.3f}, {actual / 1000:.3f}, {pred / actual - 1:+.2%}")
    if args.planner:
        compare(ns, values)


if __name__ == "__main__":
    main()
