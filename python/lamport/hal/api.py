"""The HAL's normative Python interface (``docs/hal.md`` §2-§4), levels L0 and L1.

Until the C ABI is frozen after the first vendor pilot, this module and the conformance suite
(:mod:`lamport.hal.conformance`) are the specification: a backend conforms when it implements
:class:`Backend` for its level and passes the suite.

L2 (``move``, ``collective``, ``migrate``) was dropped by decision 0009; its names are reserved.
"""

from __future__ import annotations

import enum
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol, runtime_checkable

Use = Literal["weights", "kv", "scratch"]
USES: tuple[Use, ...] = ("weights", "kv", "scratch")

Piece = Mapping[str, Any]
"""What to compile (vendor-defined contents; the reference backend's are in ``sim.py``)."""
Plan = Mapping[str, Any]
"""A plan in the cost model's field names (``schemas/plan-v1.json``)."""
StepInput = Mapping[str, Any]
"""One step's input to ``run`` (vendor-defined)."""


class Code(str, enum.Enum):
    """Error codes (§4)."""

    INVALID_ARGUMENT = "invalid_argument"
    RESOURCE_EXHAUSTED = "resource_exhausted"
    INFEASIBLE = "infeasible"
    UNAVAILABLE = "unavailable"
    INTERNAL = "internal"
    DEADLINE_EXCEEDED = "deadline_exceeded"
    CANCELLED = "cancelled"


class HalError(Exception):
    """Every HAL failure: a code and a message."""

    def __init__(self, code: Code, message: str) -> None:
        super().__init__(f"{code.value}: {message}")
        self.code = code
        self.message = message


@dataclass(frozen=True, order=True)
class DeviceId:
    """A device: node and index within the node."""

    node: int
    index: int


@dataclass(frozen=True)
class Region:
    """Memory reserved on one device and tier for one use."""

    id: int
    device: DeviceId
    tier: str
    nbytes: int
    use: Use


@dataclass(frozen=True)
class Executable:
    """A compiled piece and the bytes it needs per (device, tier)."""

    id: int
    bytes_used: Mapping[tuple[DeviceId, str], int]


@dataclass(frozen=True)
class Loaded:
    """An executable resident on devices with bound regions."""

    id: int
    executable: Executable
    regions: tuple[Region, ...]


@dataclass(frozen=True)
class Estimate:
    """A side-effect-free prediction for a piece under a plan."""

    seconds: float
    detail: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class CompileResult:
    """``compile``'s outcome. The budget is a hint: the result says whether it fits and what
    it actually uses; when ``ok``, ``bytes_used`` must be within the budget given."""

    ok: bool
    executable: Executable | None
    bytes_used: Mapping[tuple[DeviceId, str], int]
    reason: str | None = None
    estimate_s: float | None = None


Budget = Mapping[tuple[DeviceId, str], int]
"""Bytes allowed per (device, tier)."""


@runtime_checkable
class Event(Protocol):
    """Completion of an async operation."""

    def wait(self, timeout: float | None = None) -> None:
        """Block until complete. Raises the event's error if it failed, ``DEADLINE_EXCEEDED``
        if ``timeout`` seconds pass first, ``INVALID_ARGUMENT`` if destroyed."""

    def poll(self) -> bool:
        """Whether it has completed (successfully or not)."""

    def cancel(self) -> bool:
        """Best-effort cancellation: ``True`` if it will complete with ``CANCELLED``."""

    def error(self) -> HalError | None:
        """The failure, once complete; ``None`` on success or while pending."""

    def times(self) -> tuple[float, float] | None:
        """``(start, end)`` on the backend's monotonic clock (seconds) once complete and
        started; ``None`` before, or if it never started (cancelled, failed dependency)."""

    def destroy(self) -> None:
        """Free it. ``INVALID_ARGUMENT`` while pending or if already destroyed."""


@runtime_checkable
class PendingOutput(Protocol):
    """The result of ``run``: an event, and the output once it completes."""

    @property
    def event(self) -> Event:
        """Completes when the step does."""

    def result(self) -> Mapping[str, Any]:
        """The step's output. ``INVALID_ARGUMENT`` before the event completes; the event's
        error if it failed."""


@runtime_checkable
class Backend(Protocol):
    """One open backend session. L0: ``describe``, ``metrics``, ``estimate`` (may raise
    ``UNAVAILABLE``). L1 adds ``reserve``, ``release``, ``compile``, ``load``/``unload`` and
    ``run``; an L0 backend raises ``UNAVAILABLE`` for them. All calls are thread-safe on
    distinct objects; calls on one ``Loaded`` are serialised by the caller."""

    # L0
    def describe(self) -> Mapping[str, Any]:
        """``{"hal_level", "machine" (a machine-v1 document), "devices" (list of DeviceId),
        "versions" (name -> version string)}``."""

    def metrics(self, since: float) -> Mapping[str, Any]:
        """``{"timestamp", "counters"}``: counters are monotonic totals since ``open``;
        ``timestamp`` is on the backend's monotonic clock and ``>= since``."""

    def estimate(self, piece: Piece, plan: Plan) -> Estimate:
        """Predicted time for ``piece`` under ``plan``, with no side effects."""

    # L1
    def reserve(self, device: DeviceId, tier: str, nbytes: int, use: Use) -> Region: ...

    def release(self, region: Region) -> None:
        """``INVALID_ARGUMENT`` while the region is bound to a loaded executable."""

    def compile(self, piece: Piece, plan: Plan, budget: Budget | None = None) -> CompileResult:
        """Compile ``piece``. An infeasible piece is a result (``ok=False``), not an error."""

    def load(self, exe: Executable, regions: Sequence[Region]) -> Loaded:
        """Bind ``exe`` to regions that cover its ``bytes_used``."""

    def unload(self, loaded: Loaded) -> None: ...

    def destroy(self, exe: Executable) -> None:
        """``INVALID_ARGUMENT`` while loaded."""

    def run(
        self,
        loaded: Loaded,
        step: StepInput,
        blocks: Mapping[str, Any] | None = None,
        wait_for: Sequence[Event] = (),
    ) -> PendingOutput:
        """Start one step after every event in ``wait_for`` completes successfully. If one
        fails, the step does not run and its event fails (§4)."""

    def close(self) -> None: ...
