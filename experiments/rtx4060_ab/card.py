"""Materialize this experiment's machine from the measured hardware row and cited estimates."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from lamport import detect
from lamport.gpu_specs import GpuSpec

NAME = "NVIDIA GeForce RTX 4060"
MACHINE = "desktop-rtx4060-1"
REPORTED = "0, NVIDIA GeForce RTX 4060, 8188, 4, 8"
HOST_BYTES = 16_908_730_368
MODEL = "Qwen3-0.6B-Base"


def build() -> dict[str, Any]:
    """Call the same machine builder as lamport detect with an experiment-local datasheet."""
    dense = 24 * 512 * 2_460_000_000
    source = (
        "NVIDIA RTX 4060 specs, NVIDIA Ada GPU Architecture v2.1 Table 2 "
        "and MSI RTX 4060 Ventus 2X Black 8G datasheet"
    )
    spec = GpuSpec(
        272e9, "gddr", {"bf16": dense, "fp16": dense, "fp8": 2 * dense}, ["bf16"], None, source
    )
    # Run as a stand-alone generator. Restore even on error and never shadow a native profile.
    if NAME in detect.SPECS:
        raise ValueError("A native profile exists. Check it before regenerating this experiment.")
    detect.SPECS[NAME] = spec
    try:
        doc = detect.machine(
            detect.parse_gpus(REPORTED),
            "",
            name=MACHINE,
            host_memory_bytes=HOST_BYTES,
            measured_on_host=True,
        )
    finally:
        del detect.SPECS[NAME]
    doc["description"] = (
        "One desktop RTX 4060. Generated from the measured smi row with a local GpuSpec."
    )
    doc["source"] = {
        "ref": source + ". Tensor peak extrapolated per SM. BF16 KV used here.",
        "confidence": "assumed",
    }
    doc["device"]["compute"]["source"] = {
        "ref": (
            "Derived from 24 SM x 512 dense BF16 or FP16 FLOP per SM-clock with FP32 "
            "accumulation x 2.46 GHz. FP8 scales by two. Ada whitepaper v2.1 Table 2 "
            "and NVIDIA RTX 4060 specs. Default efficiencies."
        ),
        "confidence": "assumed",
    }
    doc["device"]["paths"][0]["source"] = {
        "ref": (
            "MSI GeForce RTX 4060 VENTUS 2X BLACK 8G datasheet, 17 Gbit/s per pin x "
            "128 bits / 8. Default 600 ns latency."
        ),
        "confidence": "assumed",
    }
    doc["device"]["tiers"][1]["source"] = {
        "ref": (
            "Half of 16908730368 bytes of physical memory (Lamport host detection). "
            "Host fraction is an assumption."
        ),
        "confidence": "assumed",
    }
    return doc


if __name__ == "__main__":
    out = Path("machines") / f"{MACHINE}.yaml"
    out.parent.mkdir(exist_ok=True)
    out.write_bytes((json.dumps(build(), indent=2) + "\n").encode())
