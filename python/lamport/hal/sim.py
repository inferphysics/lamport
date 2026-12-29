"""The reference HAL backend: a simulator of the L0/L1 contract over a machine file.

It keeps real accounting (capacity per device and tier from the machine file, regions bound to
loaded executables) and real event semantics (dependencies, cancellation, failure propagation,
timeouts) with steps that sleep for a given time. ``estimate`` is Lamport's own cost model.
Vendors can read it as the executable form of ``docs/hal.md``; the conformance suite runs on it.

Reference piece: ``{"model": HF config path (for estimate), "state": cost-model state,
"bytes": {tier: bytes per device}, "devices": [[node, index], ...] (default: all)}``.
Reference step input: ``{"seconds": simulated step time}``; ``{"hold": true}`` stays pending
until a ``{"release": true}`` step is run (the conformance suite's ``held_step`` and
``release_step``), or for 60 s at most.
"""

from __future__ import annotations

import itertools
import json
import threading
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from lamport import _core
from lamport.hal.api import (
    USES,
    Budget,
    Code,
    CompileResult,
    DeviceId,
    Estimate,
    Event,
    Executable,
    HalError,
    Loaded,
    Piece,
    Plan,
    Region,
    StepInput,
    Use,
)

ROOT = Path(__file__).resolve().parents[3]


def _bad(message: str) -> HalError:
    return HalError(Code.INVALID_ARGUMENT, message)


class SimEvent:
    """An event completed by a worker thread (or by cancellation before it starts)."""

    def __init__(self) -> None:
        self._done = threading.Event()
        self._lock = threading.Lock()
        self._error: HalError | None = None
        self._times: tuple[float, float] | None = None
        self._started = False
        self._cancelled = False
        self._destroyed = False

    # Called by the backend.
    def _start(self) -> bool:
        with self._lock:
            if self._cancelled:
                return False
            self._started = True
            return True

    def _finish(self, error: HalError | None, times: tuple[float, float] | None) -> None:
        with self._lock:
            self._error, self._times = error, times
        self._done.set()

    # The Event protocol.
    def _check(self) -> None:
        if self._destroyed:
            raise _bad("event destroyed")

    def wait(self, timeout: float | None = None) -> None:
        self._check()
        if not self._done.wait(timeout):
            raise HalError(Code.DEADLINE_EXCEEDED, f"not complete after {timeout} s")
        if self._error is not None:
            raise self._error

    def poll(self) -> bool:
        self._check()
        return self._done.is_set()

    def cancel(self) -> bool:
        self._check()
        with self._lock:
            if self._started or self._done.is_set():
                return False
            self._cancelled = True
        self._finish(HalError(Code.CANCELLED, "cancelled before it started"), None)
        return True

    def error(self) -> HalError | None:
        self._check()
        return self._error if self._done.is_set() else None

    def times(self) -> tuple[float, float] | None:
        self._check()
        return self._times if self._done.is_set() else None

    def destroy(self) -> None:
        self._check()
        if not self._done.is_set():
            raise _bad("event is pending")
        self._destroyed = True


class SimOutput:
    """``PendingOutput`` for the simulator."""

    def __init__(self, event: SimEvent) -> None:
        self._event = event
        self._result: Mapping[str, Any] | None = None

    @property
    def event(self) -> SimEvent:
        return self._event

    def result(self) -> Mapping[str, Any]:
        if not self._event.poll():
            raise _bad("output read before its event completed")
        err = self._event.error()
        if err is not None:
            raise err
        assert self._result is not None
        return self._result


# A held step that is never released finishes after this long, so a suite can't hang on it.
HOLD_LIMIT_S = 60.0


class SimBackend:
    """Reference backend at ``level`` 0 or 1 for the machine in ``machine_path``."""

    def __init__(self, machine_path: str | Path, level: int = 1) -> None:
        if level not in (0, 1):
            raise ValueError("level must be 0 or 1 (L2 was dropped)")
        self._machine_path = str(machine_path)
        text, _ = _core.load_machine(self._machine_path)
        self._machine: dict[str, Any] = json.loads(text)
        self.level = level
        n = int(self._machine["device_count"])
        self._devices = [DeviceId(0, i) for i in range(n)]
        self._capacity = {
            (d, t["name"]): int(t["capacity_bytes"])
            for d in self._devices
            for t in self._machine["device"]["tiers"]
        }
        self._lock = threading.Lock()
        self._ids = itertools.count(1)
        self._reserved: dict[tuple[DeviceId, str], int] = dict.fromkeys(self._capacity, 0)
        self._regions: dict[int, Region] = {}
        self._bound: dict[int, int] = {}  # region id -> loaded id
        self._executables: dict[int, Executable] = {}
        self._loaded: dict[int, Loaded] = {}
        self._counters = {"reserves": 0, "releases": 0, "compiles": 0, "runs": 0, "run_errors": 0}
        self._closed = False
        # Held steps wait for a release issued after they were run (#470).
        self._released = threading.Condition()
        self._release_gen = 0

    # ------------------------------------------------------------------------------------ L0

    def describe(self) -> Mapping[str, Any]:
        self._open()
        machine = {**self._machine, "capabilities": {
            **self._machine.get("capabilities", {}), "hal_level": self.level}}  # fmt: skip
        return {"hal_level": self.level, "machine": machine, "devices": list(self._devices),
                "versions": {"hal": "0.2", "backend": "lamport-sim"}}  # fmt: skip

    def metrics(self, since: float) -> Mapping[str, Any]:
        self._open()
        with self._lock:
            counters = dict(self._counters)
        return {"timestamp": max(time.monotonic(), since), "counters": counters}

    def estimate(self, piece: Piece, plan: Plan) -> Estimate:
        self._open()
        model = piece.get("model")
        if not isinstance(model, str):
            raise HalError(Code.UNAVAILABLE, "the piece names no model to estimate")
        try:
            state = json.dumps(piece.get("state", {"contexts": [1024.0]}))
            r = json.loads(_core.step(model, self._machine_path, json.dumps(dict(plan)), state))
        except (OSError, ValueError) as e:
            raise _bad(str(e)) from e
        return Estimate(float(r["cycle"]), {"tpot_s": r["tpot"], "feasible": r["feasible"]})

    # ------------------------------------------------------------------------------------ L1

    def _l1(self, op: str) -> None:
        self._open()
        if self.level < 1:
            raise HalError(Code.UNAVAILABLE, f"{op} needs HAL level 1 (backend is L0)")

    def reserve(self, device: DeviceId, tier: str, nbytes: int, use: Use) -> Region:
        self._l1("reserve")
        key = (device, tier)
        if key not in self._capacity:
            raise _bad(f"no tier {tier!r} on device {device}")
        if use not in USES:
            raise _bad(f"use must be one of {USES}")
        if not isinstance(nbytes, int) or isinstance(nbytes, bool) or nbytes <= 0:
            raise _bad("nbytes must be a positive integer")
        with self._lock:
            if self._reserved[key] + nbytes > self._capacity[key]:
                free = self._capacity[key] - self._reserved[key]
                raise HalError(Code.RESOURCE_EXHAUSTED, f"{nbytes} B requested, {free} B free")
            self._reserved[key] += nbytes
            region = Region(next(self._ids), device, tier, nbytes, use)
            self._regions[region.id] = region
            self._counters["reserves"] += 1
        return region

    def release(self, region: Region) -> None:
        self._l1("release")
        with self._lock:
            if self._regions.get(region.id) != region:
                raise _bad("unknown or already released region")
            if region.id in self._bound:
                raise _bad("region is bound to a loaded executable (unload first)")
            del self._regions[region.id]
            self._reserved[(region.device, region.tier)] -= region.nbytes
            self._counters["releases"] += 1

    def compile(self, piece: Piece, plan: Plan, budget: Budget | None = None) -> CompileResult:
        self._l1("compile")
        need = piece.get("bytes", {})
        if not isinstance(need, Mapping) or not all(
            isinstance(v, int) and v >= 0 for v in need.values()
        ):
            raise _bad("piece bytes must map tier -> non-negative int")
        devices = [DeviceId(*d) for d in piece.get("devices", [])] or self._devices
        used: dict[tuple[DeviceId, str], int] = {}
        for d in devices:
            for tier, nbytes in need.items():
                if (d, tier) not in self._capacity:
                    raise _bad(f"no tier {tier!r} on device {d}")
                used[(d, tier)] = nbytes
        with self._lock:
            self._counters["compiles"] += 1
        over = [
            k
            for k, v in used.items()
            if v > self._capacity[k] or (budget is not None and v > budget.get(k, 0))
        ]
        if over:
            d, t = over[0]
            return CompileResult(False, None, used, f"{used[over[0]]} B on {d}/{t} exceed the "
                                 "budget or capacity")  # fmt: skip
        exe = Executable(next(self._ids), used)
        with self._lock:
            self._executables[exe.id] = exe
        est = None
        if isinstance(piece.get("model"), str):
            est = self.estimate(piece, plan).seconds
        return CompileResult(True, exe, used, None, est)

    def load(self, exe: Executable, regions: Sequence[Region]) -> Loaded:
        self._l1("load")
        with self._lock:
            if self._executables.get(exe.id) != exe:
                raise _bad("unknown executable")
            have: dict[tuple[DeviceId, str], int] = {}
            for r in regions:
                if self._regions.get(r.id) != r:
                    raise _bad(f"region {r.id} is not reserved")
                if r.id in self._bound:
                    raise _bad(f"region {r.id} is already bound")
                have[(r.device, r.tier)] = have.get((r.device, r.tier), 0) + r.nbytes
            short = [k for k, v in exe.bytes_used.items() if have.get(k, 0) < v]
            if short:
                raise _bad(f"regions don't cover {short[0][1]} on {short[0][0]}")
            loaded = Loaded(next(self._ids), exe, tuple(regions))
            self._loaded[loaded.id] = loaded
            for r in regions:
                self._bound[r.id] = loaded.id
        return loaded

    def unload(self, loaded: Loaded) -> None:
        self._l1("unload")
        with self._lock:
            if self._loaded.pop(loaded.id, None) is None:
                raise _bad("not loaded")
            for r in loaded.regions:
                self._bound.pop(r.id, None)

    def destroy(self, exe: Executable) -> None:
        self._l1("destroy")
        with self._lock:
            if any(lo.executable.id == exe.id for lo in self._loaded.values()):
                raise _bad("executable is loaded (unload first)")
            if self._executables.pop(exe.id, None) is None:
                raise _bad("unknown executable")

    def run(
        self,
        loaded: Loaded,
        step: StepInput,
        blocks: Mapping[str, Any] | None = None,
        wait_for: Sequence[Event] = (),
    ) -> SimOutput:
        self._l1("run")
        del blocks  # the simulator keeps no KV
        if self._loaded.get(loaded.id) != loaded:
            raise _bad("not loaded")
        seconds = step.get("seconds", 0.001)
        if not isinstance(seconds, int | float) or not 0 <= seconds <= 60:
            raise _bad("step seconds must be in [0, 60]")
        hold, release = step.get("hold") is True, step.get("release") is True
        if hold and release:
            raise _bad("a step cannot both hold and release")
        with self._released:
            if release:
                # Released at run, not at start: held steps don't wait behind it.
                self._release_gen += 1
                self._released.notify_all()
            held_until = self._release_gen + 1 if hold else None
        deps = list(wait_for)
        event = SimEvent()
        out = SimOutput(event)

        def work() -> None:
            for dep in deps:
                try:
                    dep.wait()
                except HalError as e:
                    with self._lock:
                        self._counters["run_errors"] += 1
                    event._finish(HalError(e.code, f"a dependency failed: {e.message}"), None)
                    return
            if not event._start():
                return
            t0 = time.monotonic()
            if held_until is None:
                time.sleep(seconds)
            else:
                with self._released:
                    self._released.wait_for(lambda: self._release_gen >= held_until, HOLD_LIMIT_S)
            t1 = time.monotonic()
            out._result = {"step_s": t1 - t0}
            with self._lock:
                self._counters["runs"] += 1
            event._finish(None, (t0, t1))

        threading.Thread(target=work, daemon=True).start()
        return out

    def close(self) -> None:
        self._closed = True

    def _open(self) -> None:
        if self._closed:
            raise _bad("backend is closed")


def fixture(level: int = 1, machine: str | Path | None = None) -> dict[str, Any]:
    """The conformance fixture for the reference backend (``lamport hal-conformance
    lamport.hal.sim:fixture``)."""
    path = machine or ROOT / "machines" / "h100x8-nvlink.yaml"
    return {
        "backend": SimBackend(path, level),
        "piece": {"model": str(ROOT / "models" / "llama-3.1-8b" / "config.json"),
                  "state": {"contexts": [1024.0]}, "bytes": {"hbm": 2 * 1024**3}},
        "plan": {},
        "step": {"seconds": 0.002},
        "held_step": {"hold": True},
        "release_step": {"release": True},
        "slow_step": {"seconds": 1.0},
    }  # fmt: skip


def fixture_l0() -> dict[str, Any]:
    """The reference backend at level 0."""
    return fixture(level=0)
