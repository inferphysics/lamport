"""Reference machine loader: YAML -> dict with every quantity in base units.

Independent of the Rust loader. The parity test compares the two after dropping defaults.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from lamport.reference import units


def _normalize(node: Any, key: str = "") -> Any:
    if isinstance(node, dict):
        dim = units.dim_of_key(key)
        if dim is not None:  # a map of quantities, e.g. peak_flops_per_s: {bf16: ...}
            return {str(k): units.parse(dim, v) for k, v in node.items()}
        return {str(k): _normalize(v, str(k)) for k, v in node.items()}
    if isinstance(node, list):
        return [_normalize(v, key) for v in node]
    dim = units.dim_of_key(key)
    if dim is not None and node is not None:
        return units.parse(dim, node)
    return node


def load(path: str | Path) -> dict[str, Any]:
    """Load a machine file with base-unit quantities."""
    with open(path, encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    if not isinstance(raw, dict):
        raise ValueError(f"{path}: not a mapping")
    out: dict[str, Any] = _normalize(raw)
    return out


_DEFAULTS: dict[str, object] = {"duplex": "half", "latency_ns": 0.0, "hal_level": 0}


def canonical(node: Any, key: str = "") -> Any:
    """Drop empty values and documented defaults so two loaders' outputs compare equal."""
    if isinstance(node, dict):
        out = {}
        for k, v in node.items():
            c = canonical(v, k)
            if c in (None, [], {}, False) or (k in _DEFAULTS and c == _DEFAULTS[k]):
                continue
            out[k] = c
        return out
    if isinstance(node, list):
        return [canonical(v) for v in node]
    if isinstance(node, int) and not isinstance(node, bool) and units.dim_of_key(key):
        return float(node)
    return node
