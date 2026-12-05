"""Reference parser for quantities with exact unit suffixes (``machine-file.md`` §1)."""

from __future__ import annotations

import math
import re

_KI = 1024.0
SUFFIXES: dict[str, dict[str, float]] = {
    "bytes": {
        "B": 1.0,
        "KiB": _KI,
        "MiB": _KI**2,
        "GiB": _KI**3,
        "TiB": _KI**4,
        "kB": 1e3,
        "MB": 1e6,
        "GB": 1e9,
        "TB": 1e12,
    },
    "bytes_per_s": {
        "B/s": 1.0,
        "kB/s": 1e3,
        "MB/s": 1e6,
        "GB/s": 1e9,
        "TB/s": 1e12,
        "KiB/s": _KI,
        "MiB/s": _KI**2,
        "GiB/s": _KI**3,
    },
    "ns": {"ns": 1.0, "us": 1e3, "ms": 1e6, "s": 1e9},
    "flops_per_s": {},
}

_NUMBER = re.compile(r"^\s*([0-9.+\-eE]+?)\s*([A-DF-Za-df-z][A-Za-z/]*)?\s*$")


def dim_of_key(key: str) -> str | None:
    """The dimension a key's name implies, or ``None`` if it isn't a quantity key."""
    for suffix, dim in (
        ("_bytes_per_s", "bytes_per_s"),
        ("_flops_per_s", "flops_per_s"),
        ("_bytes", "bytes"),
        ("_ns", "ns"),
    ):
        if key.endswith(suffix) or key == suffix[1:]:
            return dim
    return None


def parse(dim: str, value: object) -> float:
    """Parse a number or a suffixed string to the base unit. Raises ``ValueError``."""
    if isinstance(value, bool):
        raise ValueError(f"expected a quantity, got {value!r}")
    if isinstance(value, int | float):
        v = float(value)
    elif isinstance(value, str):
        m = _NUMBER.match(value)
        if not m:
            raise ValueError(f"cannot read a quantity from {value!r}")
        num, suffix = m.group(1), m.group(2) or ""
        try:
            v = float(num)
        except ValueError:
            raise ValueError(f"cannot read a number from {value!r}") from None
        if suffix:
            if suffix not in SUFFIXES[dim]:
                raise ValueError(f"unknown unit suffix {suffix!r} for a {dim} value")
            v *= SUFFIXES[dim][suffix]
    else:
        raise ValueError(f"expected a quantity, got {value!r}")
    if not math.isfinite(v) or v < 0:
        raise ValueError(f"value must be finite and >= 0, got {v}")
    return v
