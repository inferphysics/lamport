"""The two cards. Everything else in this folder is the same for both."""

from __future__ import annotations

from typing import NamedTuple


class Card(NamedTuple):
    key: str  # folder name and Modal's name for it, in lower case
    gpu: str  # the exact name nvidia-smi and the driver must report
    machine: str  # machines/<machine>.yaml
    sms: int  # checked against the driver
    nominal_gb_s: int
    # Each a multiple of the probe's stride, 32 KiB x SMs, and well above the L2 cache.
    read_mib: tuple[int, int, int]


CARDS = {
    "l4": Card("l4", "NVIDIA L4", "l4-1", 58, 300, (232, 464, 696)),
    "a10": Card("a10", "NVIDIA A10", "a10-1", 72, 600, (144, 288, 432)),
}
