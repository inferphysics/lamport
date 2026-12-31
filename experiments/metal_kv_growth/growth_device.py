"""Replayable single-tier profile. Reuse the project's BF16 timer and reducer."""

import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from statistics import median

from growth_design import HERE, MACHINE, MACHINE_FILE, SUITE, read, save, utc


def capture(index):
    import mlx.core as mx
    from capture import measure
    from suite import SEED, order

    def output(*args):
        return subprocess.check_output(args, text=True, timeout=60).strip()

    assert mx.metal.is_available() and mx.default_device() == mx.gpu
    d = json.loads(
        output("/usr/sbin/system_profiler", "SPDisplaysDataType", "SPMemoryDataType", "-json")
    )
    device = mx.device_info(mx.gpu)
    (gpu,) = (g for g in d["SPDisplaysDataType"] if g["sppci_model"] == device["device_name"])
    (memory,) = d["SPMemoryDataType"]
    # Save only the fields used to identify this hardware and software configuration.
    host = {
        "gpu": device["device_name"],
        "cores": int(gpu["sppci_cores"]),
        "count": mx.device_count(mx.gpu),
        "memory": memory["dimm_type"],
        "ram": device["memory_size"],
        "working_set": device["max_recommended_working_set_size"],
        "metal": gpu["spdisplays_mtlgpufamilysupport"],
        "mlx": mx.__version__,
        "os": output("/usr/bin/sw_vers", "-productVersion"),
        "build": output("/usr/bin/sw_vers", "-buildVersion"),
    }
    assert host["ram"] == int(output("/usr/sbin/sysctl", "-n", "hw.memsize"))
    mx.random.seed(SEED + index)
    start = utc()
    data = [measure(case) for case in order(index)]
    save(
        f"device/device-{index}.json",
        {"host": host, "seed": SEED + index, "start": start, "end": utc(), "timings": data},
    )


def reduce_device(root):
    from replay import profile
    from suite import REPEATS, RESTARTS, SEED, WARMUP, cases, order

    times = {case.name: [] for case in cases()}
    host, last = None, None
    for index in range(RESTARTS):
        obj = read(root / f"device-{index}.json")
        start, end = (datetime.fromisoformat(obj[k]) for k in ("start", "end"))
        assert start.tzinfo and start < end and (last is None or last <= start)
        last = end
        host = host or obj["host"]
        assert obj["host"] == host and obj["seed"] == SEED + index
        for case, row in zip(order(index), obj["timings"], strict=True):
            assert row["name"] == case.name and row["shape"] == list(case.shape)
            assert len(row["warmup_ns"]) == WARMUP and len(row["samples_ns"]) == REPEATS
            assert all(type(t) is int and t > 0 for t in row["warmup_ns"] + row["samples_ns"])
            times[case.name].append(median(row["samples_ns"]))
    assert host["gpu"] == "Apple M5 Ultra" and host["cores"] == 80 and host["count"] == 1
    assert host["memory"].startswith("LPDDR")
    assert 0 < host["working_set"] <= host["ram"] == 96 * 2**30
    return host, profile(times)


def build(root):
    import yaml

    # Template describes only one shared path, tier and package. Rebuild all measured fields.
    host, rates = reduce_device(root)
    data = yaml.safe_load((HERE.parents[1] / "machines/m4-pro-20-bf16.yaml").read_text())
    data["name"] = MACHINE
    data["description"] = "One Apple M5 Ultra 80-core GPU, 96 GiB unified, resident BF16."
    dev = data["device"]
    (path,) = dev["paths"]
    (tier,) = dev["tiers"]
    comp = dev["compute"]
    (topo,) = data["topology"]
    src = "experiments/metal_kv_growth/growth_device.py and device/device-{0,1,2}.json. "
    path["read_bytes_per_s"] = rates["read_bytes_per_s"]
    path["source"]["ref"] = src + "MLX read-512 input bytes per second."
    tier["capacity_bytes"] = host["working_set"]
    tier["source"]["ref"] = src + "Metal recommended working set, shared by all uses."
    comp["peak_flops_per_s"] = {"bf16": rates["peak_flops_per_s"]}
    comp["efficiency"] = rates["efficiency"]
    comp["source"]["ref"] = src + (
        f"Best measured dense case {rates['peak_case']}. Group rates divided by this rate."
    )
    topo["source"]["ref"] = src + "One GPU visible to MLX, no inter-device traffic."
    data["source"]["ref"] = src + (f"MLX {host['mlx']}, macOS {host['os']} ({host['build']}).")
    return data


if __name__ == "__main__":
    sys.path.insert(0, str(SUITE))
    if sys.argv[1] == "build":
        import yaml

        MACHINE_FILE.parent.mkdir(exist_ok=True)
        with MACHINE_FILE.open("x") as file:
            yaml.safe_dump(build(Path("device")), file, sort_keys=False)
    else:
        capture(int(sys.argv[1]))
