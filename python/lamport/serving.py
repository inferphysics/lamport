"""Serving profiles (``serving-v1``): how a machine is served (#565).

A machine file describes hardware; a serving profile describes the stack that runs a plan on it
(engine, platform plugin, checked versions, Kubernetes device resource, KV connector). The
format and its checks live in the Rust core (``crates/lamport-core/src/serving.rs``,
``schemas/serving-v1.json``); this module loads profiles and finds the shipped one for a
machine. Shipped profiles are in ``serving/``.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from lamport import _core

SERVING_DIR = Path("serving")


@dataclass(frozen=True)
class KvConnector:
    name: str
    buffer_device: str | None
    backends: tuple[str, ...]


@dataclass(frozen=True)
class Profile:
    """A loaded ``serving-v1`` profile."""

    name: str
    machines: tuple[str, ...]
    family: str  # upstream | vllm-plugin | own-engine | managed
    engine: str
    plugin: str | None
    checked: dict[str, str]
    image: str | None
    device_resource: str | None
    kv_connector: KvConnector | None
    source: str
    path: Path
    sha256: str


def serving_dir() -> Path:
    """``serving/`` under the working directory, else beside the package (a checkout)."""
    here = Path.cwd() / SERVING_DIR
    if here.is_dir():
        return here
    return Path(__file__).resolve().parents[2] / SERVING_DIR


def load(path: str | Path) -> Profile:
    """Load and validate a profile (the Rust core checks its structure and values)."""
    text, sha = _core.load_serving(str(path))
    d: dict[str, Any] = json.loads(text)
    kv = d.get("kv_connector")
    return Profile(
        name=d["name"], machines=tuple(d["machines"]), family=d["family"], engine=d["engine"],
        plugin=d.get("plugin"), checked=dict(d.get("checked", {})), image=d.get("image"),
        device_resource=d.get("device_resource"),
        kv_connector=None if kv is None else KvConnector(
            kv["name"], kv.get("buffer_device"), tuple(kv.get("backends", ()))),
        source=d["source"]["ref"], path=Path(path), sha256=sha,
    )  # fmt: skip


def shipped(directory: str | Path | None = None) -> list[Profile]:
    """Every shipped profile, by name."""
    root = serving_dir() if directory is None else Path(directory)
    if not root.is_dir():
        return []
    return [load(p) for p in sorted(root.glob("*.yaml"))]


def for_machine(machine: str, engine: str = "vllm",
                directory: str | Path | None = None) -> Profile | None:  # fmt: skip
    """The shipped profile serving ``machine`` with ``engine``, or None. Two such profiles are
    an error: the export would not know which stack runs the plan."""
    found = [p for p in shipped(directory) if machine in p.machines and p.engine == engine]
    if len(found) > 1:
        names = ", ".join(p.name for p in found)
        raise ValueError(f"{machine}: several {engine} serving profiles ({names})")
    return found[0] if found else None
