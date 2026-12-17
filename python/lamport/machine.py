"""Machine files: load and validate (``docs/design/machine-file.md``).

Parsing and validation run in the Rust core; this module wraps them with typed results.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from lamport import _core

Severity = Literal["error", "warning"]


@dataclass(frozen=True)
class Issue:
    """One validation finding."""

    severity: Severity
    at: str
    message: str

    def __str__(self) -> str:
        return f"{self.severity}: {self.at}: {self.message}"


@dataclass(frozen=True)
class Machine:
    """A loaded machine. ``data`` is the normalized machine (quantities in base units)."""

    path: Path
    sha256: str
    data: dict[str, Any]

    @property
    def name(self) -> str:
        return str(self.data["name"])


@dataclass(frozen=True)
class CheckResult:
    """A machine plus its validation report."""

    machine: Machine
    issues: tuple[Issue, ...]
    weakest_confidence: str | None
    unsourced: int

    @property
    def ok(self) -> bool:
        return not any(i.severity == "error" for i in self.issues)


def load(path: str | Path) -> Machine:
    """Load a machine file. Raises ``ValueError`` on a malformed file, ``OSError`` on I/O."""
    p = Path(path)
    text, sha = _core.load_machine(str(p))
    return Machine(path=p, sha256=sha, data=json.loads(text))


def check(path: str | Path) -> CheckResult:
    """Load and validate a machine file."""
    p = Path(path)
    text, sha, report_text = _core.check_machine(str(p))
    report = json.loads(report_text)
    return CheckResult(
        machine=Machine(path=p, sha256=sha, data=json.loads(text)),
        issues=tuple(Issue(**i) for i in report["issues"]),
        weakest_confidence=report["weakest_confidence"],
        unsourced=int(report["unsourced"]),
    )


def schema() -> dict[str, Any]:
    """The machine file JSON Schema."""
    result: dict[str, Any] = json.loads(_core.machine_schema())
    return result


def exclusive_nodes(m: dict[str, Any], path: str) -> list[str]:
    """Per-unit shared nodes (``devices: {per: ...}``) on ``path``'s ``via`` that no other path
    or shared store reaches through: memory of one unit shared by its devices, such as the HBM
    of a card whose PEs are the devices. A calibrated read bandwidth for a tier on ``path``
    scales them too (``lamport_core::calibrate::apply`` does the same). Other nodes, such as a
    host DRAM behind PCIe, are separate resources and are not returned."""
    paths = m["device"]["paths"]
    own = next((p for p in paths if p["id"] == path), None)
    if own is None:
        return []
    per_unit = {n["id"] for n in m.get("shared_nodes", []) if isinstance(n.get("devices"), dict)}
    others = [v for p in paths if p["id"] != path for v in p.get("via", [])]
    others += [v for s in m.get("shared_stores", []) for v in s.get("via", [])]
    return [n for n in own.get("via", []) if n in per_unit and n not in others]


def scale_exclusive_nodes(m: dict[str, Any], path: str, ratio: float) -> None:
    """Multiply the bandwidth of ``path``'s exclusive shared nodes by ``ratio``, in place."""
    ids = set(exclusive_nodes(m, path))
    for node in m.get("shared_nodes", []):
        if node["id"] in ids:
            node["bytes_per_s"] = float(node["bytes_per_s"]) * ratio
