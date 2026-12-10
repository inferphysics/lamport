"""The planning commands never touch the network (SECURITY.md: no telemetry, private data stays
local). Python's socket entry points are blocked while the CLI plans, sizes, sizes pools with a
simulation, calibrates, checks and exports; the Rust core is covered by checking that its
dependency tree contains no networking crate."""

from __future__ import annotations

import re
import socket
from pathlib import Path
from typing import Any, NoReturn

import pytest
import yaml
from lamport.cli import main

ROOT = Path(__file__).resolve().parents[2]
MODEL = ROOT / "models" / "llama-3.1-8b"
H100 = ROOT / "machines" / "h100x8-nvlink.yaml"
HOST = ROOT / "machines" / "h100-host.yaml"
CORSAIR = ROOT / "machines" / "corsair-2card-bridged.yaml"
WORKLOAD = ROOT / "workloads" / "azure-conv-2023.yaml"
PRICES = ROOT / "prices" / "illustrative-relative.yaml"

# Crates that open network connections, or exist to.
NETWORK_CRATES = {
    "reqwest", "hyper", "ureq", "tokio", "curl", "curl-sys", "rustls", "native-tls", "openssl",
    "h2", "socket2", "mio", "isahc", "attohttpc", "surf", "tonic",
}  # fmt: skip


@pytest.fixture
def no_network(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    attempts: list[str] = []

    def refuse(*args: Any, **kwargs: Any) -> NoReturn:
        attempts.append(repr(args[:2]))
        raise OSError("network access attempted during an offline test")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket.socket, "connect_ex", refuse)
    monkeypatch.setattr(socket.socket, "bind", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)
    monkeypatch.setattr(socket, "getaddrinfo", refuse)
    return attempts


def test_planning_commands_stay_offline(tmp_path: Path, no_network: list[str]) -> None:
    out = tmp_path
    runs = [
        ["check", str(H100), str(CORSAIR)],
        ["plan", "--model", str(MODEL), "--machine", str(H100), "--workload", str(WORKLOAD),
         "--engine", "vllm", "--engine", "sglang", "--export-shardy", str(out / "s.json"),
         "-o", str(out / "plan.json")],
        ["size", "--model", str(MODEL), "--machine", str(CORSAIR), "--concurrency", "4",
         "--context", "2048", "--weights", "mxint4", "--kv", "fp8",
         "--vary", "tier.sram.capacity_bytes=250MB,1GB"],
        ["size", "--model", str(MODEL), "--machine", str(CORSAIR), "--prices", str(PRICES),
         "--tpot-target-ms", "20", "--ttft-target-ms", "2000", "--concurrency", "4",
         "--context", "2048", "--weights", "mxint4", "--kv", "fp8",
         "--vary", "level.bridge.devices=1,2", "-o", str(out / "inv.json")],
        ["pd", "--model", str(MODEL), "--machine", str(H100), "--workload", str(WORKLOAD),
         "--ttft-target-ms", "2000", "--simulate", "200"],
        ["calibrate", "kit", str(HOST), "-o", str(out / "kit.yaml")],
        ["schema"],
    ]  # fmt: skip
    for argv in runs:
        assert main(argv) == 0, argv
    # Fit a calibration from the kit (the measurements a vendor would fill in privately).
    m = yaml.safe_load((out / "kit.yaml").read_text(encoding="utf-8"))
    m["bandwidth"] = [{"tier": "hbm", "bytes": b, "seconds": b / 2.5e12} for b in (1e9, 4e9)]
    m["layers"] = [{"kind": "decode", "flops": f, "peak_flops_per_s": 989.5e12,
                    "seconds": 6e-6 + f / (989.5e12 * 0.6)} for f in (1e11, 1e12)]  # fmt: skip
    m["steps"] = [{"batch": b, "seconds": 0.005 + 4e-6 * b, "predicted_device_seconds": 0.005}
                  for b in (1, 4, 16)]  # fmt: skip
    m["collectives"] = []
    (out / "measured.yaml").write_text(yaml.safe_dump(m), encoding="utf-8")
    assert main(["calibrate", "fit", str(out / "measured.yaml"), "-o", str(out / "c.yaml")]) == 0
    assert no_network == []


def test_the_blocker_works(no_network: list[str]) -> None:
    with pytest.raises(OSError, match="offline"):
        socket.create_connection(("example.com", 80))
    assert no_network


def test_rust_core_has_no_networking_crates() -> None:
    lock = (ROOT / "Cargo.lock").read_text(encoding="utf-8")
    names = set(re.findall(r'^name = "([^"]+)"', lock, flags=re.MULTILINE))
    assert names, "Cargo.lock has no packages?"
    assert not names & NETWORK_CRATES, sorted(names & NETWORK_CRATES)
