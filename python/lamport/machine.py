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
