"""Use the project's MLX suite on this GPU. Save only allowlisted host fields."""

import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from statistics import median

import yaml

SUITE = Path(__file__).resolve().parent.parent / "m4_pro_bf16"
sys.path.insert(0, str(SUITE))


def verify_host(host):
    assert host["gpu"] == "Apple M4 Pro" and host["gpu_count"] == 1
    assert host["gpu_cores"] == 16 and host["memory_type"].startswith("LPDDR")
    assert host["memory_size"] == host["hw_memsize"] == 24 * 2**30
    assert 0 < host["recommended"] <= host["memory_size"]


def capture(index):
    import mlx.core as mx
    from capture import machine, measure
    from suite import RESTARTS, SEED, order

    assert 0 <= index < RESTARTS
    host = machine()
    verify_host(host)
    seed = SEED + index
    mx.random.seed(seed)
    start = datetime.now(timezone.utc).isoformat()
    samples = [measure(case) for case in order(index)]
    return {
        "host": host,
        "seed": seed,
        "timings": samples,
        "start": start,
        "stop": datetime.now(timezone.utc).isoformat(),
    }


def profile(folder):
    from replay import profile as reduce_rates
    from suite import REPEATS, RESTARTS, SEED, WARMUP, cases, order

    times = {case.name: [] for case in cases()}
    previous, host = None, None
    for i in range(RESTARTS):
        data = json.loads((folder / f"device-{i}.json").read_text())
        verify_host(data["host"])
        assert host is None or data["host"] == host
        host = data["host"]
        assert data["seed"] == SEED + i
        start, stop = (datetime.fromisoformat(data[k]) for k in ("start", "stop"))
        assert start.tzinfo and stop.tzinfo and start < stop
        assert previous is None or start >= previous
        previous = stop
        for case, row in zip(order(i), data["timings"], strict=True):
            assert (row["name"], row["shape"]) == (case.name, list(case.shape))
            warm, sample = row["warmup_ns"], row["samples_ns"]
            assert len(warm) == WARMUP and len(sample) == REPEATS
            assert all(type(v) is int and v > 0 for v in warm + sample)
            times[case.name].append(median(sample))
    p = reduce_rates(times)
    assert host and not p["peak_case"].startswith("control")
    return host, p


def machine_file(folder):
    host, p = profile(folder)
    # Preserve the single shared path/tier schema from the upstream example.
    # Replace every host-dependent field, numerical rate and citation.
    obj = yaml.safe_load((SUITE.parent.parent / "machines/m4-pro-20-bf16.yaml").read_text())
    obj["name"] = "m4-pro-16"
    obj["description"] = "One Apple M4 Pro 16-core GPU, 24 GiB unified, resident BF16."
    dev = obj["device"]
    path, tier, comp = dev["paths"][0], dev["tiers"][0], dev["compute"]
    path["read_bytes_per_s"] = p["read_bytes_per_s"]
    tier["capacity_bytes"] = host["recommended"]
    comp["peak_flops_per_s"] = {"bf16": p["peak_flops_per_s"]}
    comp["efficiency"] = p["efficiency"]
    src = "experiments/metal_arrivals/device.py and device-{0,1,2}.json. "
    path["source"]["ref"] = src + "MLX read-512 input bytes per wall second."
    tier["source"]["ref"] = src + "Metal recommended working set, shared by all uses."
    comp["source"]["ref"] = src + (
        f"MLX achieved BF16 {p['peak_case']}. Group useful FLOP/s divided by achieved peak."
    )
    (level,) = obj["topology"]
    level["source"]["ref"] = src + "One GPU via MLX, no inter-device transfers."
    obj["source"]["ref"] = src + (f"MLX {host['mlx']}, macOS {host['os']} ({host['build']}).")
    return yaml.safe_dump(obj, sort_keys=False, width=95)


if __name__ == "__main__":
    if len(sys.argv) == 2:
        print(json.dumps(capture(int(sys.argv[1])), separators=(",", ":"), allow_nan=False))
    else:
        print(machine_file(Path.cwd()), end="")
