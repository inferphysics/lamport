"""Reproduce the external bandwidth check for Challenge 5, including input sums."""

import sys
from statistics import median

import numpy as np
import yaml
from growth_design import HERE, MACHINE_FILE, SUITE, read
from growth_device import build

# Apple Mac Studio technical specifications, not an input to the machine.
# https://support.apple.com/en-us/128107 (80-core M5 Ultra)
SPEC_GB_S = 1200
ORDERS = (
    (128, 256, 512, 1024),
    (1024, 512, 256, 128),
    (512, 1024, 128, 256),
    (256, 128, 1024, 512),
)
sys.path.insert(0, str(SUITE))


def verify(row, mib, width, rng):
    # C++ mt19937(seed) & 31, plus one. Replay in 4 MiB chunks with the
    # legacy NumPy generator using the same single-integer initialization.
    assert row["mib"] == mib and width == 32
    size = mib << 20
    assert row["output_bytes"] == size // (16 * width)
    checksum = 0
    for _ in range(mib // 4):
        v = rng.randint(0, 32, size=1 << 20, dtype=np.uint32)
        checksum += int(v.sum(dtype=np.uint64)) + (1 << 20)
    assert checksum == row["sum"]
    assert len(row["ns"]) == 25
    for gpu, host in row["ns"]:
        assert type(gpu) is type(host) is int and 0 < gpu <= host
    return [size / median(x) for x in zip(*row["ns"][4:], strict=True)]


def main():
    if not __debug__:
        raise RuntimeError("Enable assertions.")
    device = build(HERE / "device")
    assert device == yaml.safe_load((HERE.parents[1] / MACHINE_FILE).read_text())
    (path,) = device["device"]["paths"]
    mlx = path["read_bytes_per_s"] / 1e9
    print(f"Apple {SPEC_GB_S} GB/s. MLX profile {mlx:.1f} GB/s ({mlx / SPEC_GB_S:.2%}).")
    rates = {n: [] for n in ORDERS[0]}
    for i, order in enumerate(ORDERS):
        data = read(HERE / "native" / f"native-{i}.json")
        assert data["seed"] == 9400 + i and data["gpu"] == "Apple M5 Ultra"
        rng = np.random.RandomState(data["seed"])
        for row, mib in zip(data["runs"], order, strict=True):
            rates[mib].append(verify(row, mib, data["width"], rng))
    print("MiB   GPU GB/s   GPU min-max    GPU/spec   Wait GB/s   Wait/spec")
    for mib, values in rates.items():
        gpu, host = zip(*values, strict=True)
        g, h = median(gpu), median(host)
        print(
            f"{mib:4}  {g:8.1f}   {min(gpu):6.1f}-{max(gpu):6.1f}   "
            f"{g / SPEC_GB_S:8.2%}  {h:8.1f}    {h / SPEC_GB_S:8.2%}"
        )


if __name__ == "__main__":
    main()
