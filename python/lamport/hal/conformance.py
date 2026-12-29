"""HAL conformance suite (``docs/hal.md`` §6). A vendor passes it to claim a HAL level.

A **fixture** is a mapping a vendor provides (``module:function`` returning it):

* ``backend``: an open :class:`~lamport.hal.api.Backend`;
* ``piece``, ``plan``: something that compiles and runs on it (L1) or that ``estimate`` accepts;
* ``step``: a valid ``run`` input;
* ``held_step`` and ``release_step`` (optional, together): ``run`` inputs. An event run with
  ``held_step`` stays pending until a ``release_step`` run is issued after it. The suite uses
  them to hold an event pending for as long as a check needs, whatever the host's load (#470);
* ``slow_step`` (optional): a ``run`` input that takes at least about 1 s, used when the fixture
  has no ``held_step``. Without either, the checks of cancellation, timeouts, ordering and
  failure propagation are reported as skipped, not passed.

Every check returns ``pass``, ``fail`` (with the violated rule) or ``skip`` (with the reason).
The backend should be fresh: the suite reserves and releases memory and expects to be able to
reserve a tier's whole capacity when nothing else holds it.
"""

from __future__ import annotations

import contextlib
import importlib
import json
import math
import tempfile
import threading
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from lamport import machine as machine_file
from lamport.hal.api import (
    Backend,
    Code,
    CompileResult,
    DeviceId,
    Event,
    Executable,
    HalError,
    Loaded,
    PendingOutput,
    Region,
)

Fixture = Mapping[str, Any]


class RuleViolatedError(Exception):
    """A violated rule."""


class CheckSkippedError(Exception):
    """The check can't run on this backend (with the reason)."""


@dataclass(frozen=True)
class Result:
    """One check's outcome."""

    name: str
    section: str
    status: str  # pass | fail | skip
    detail: str = ""


def _expect(cond: bool, rule: str) -> None:
    if not cond:
        raise RuleViolatedError(rule)


def _raises(code: Code, fn: Callable[[], object], rule: str) -> HalError:
    try:
        fn()
    except HalError as e:
        _expect(e.code == code, f"{rule}: expected {code.value}, got {e.code.value} ({e.message})")
        return e
    except Exception as e:
        raise RuleViolatedError(f"{rule}: raised {type(e).__name__} ({e}), not a HalError") from e
    raise RuleViolatedError(f"{rule}: expected {code.value}, but the call succeeded")


def _level(fx: Fixture) -> int:
    level = fx["backend"].describe()["hal_level"]
    return int(level)


def _needs_l1(fx: Fixture) -> Backend:
    if _level(fx) < 1:
        raise CheckSkippedError("L1 check on an L0 backend")
    backend: Backend = fx["backend"]
    return backend


def _tiers(fx: Fixture) -> dict[str, int]:
    tiers = fx["backend"].describe()["machine"]["device"]["tiers"]
    return {t["name"]: int(t["capacity_bytes"]) for t in tiers}


def _compile_ok(fx: Fixture) -> CompileResult:
    r: CompileResult = fx["backend"].compile(fx["piece"], fx["plan"])
    if not r.ok or r.executable is None:
        raise RuleViolatedError(
            f"compile: the fixture's piece must compile without a budget ({r.reason})"
        )
    return r


def _load(fx: Fixture, exe: Executable) -> tuple[Loaded, list[Region]]:
    b = fx["backend"]
    regions = [b.reserve(d, tier, n, "weights") for (d, tier), n in exe.bytes_used.items() if n]
    return b.load(exe, regions), regions


def _teardown(
    fx: Fixture, loaded: Loaded | None, regions: list[Region], exe: Executable | None
) -> None:
    b = fx["backend"]
    if loaded is not None:
        b.unload(loaded)
    for r in regions:
        b.release(r)
    if exe is not None:
        b.destroy(exe)


def _hold(fx: Fixture) -> tuple[Mapping[str, Any], Callable[[_Session], None]]:
    """A step that stays pending, and how to let it finish. ``held_step`` waits for
    ``release_step``; a timed ``slow_step`` finishes by itself, so its release does nothing."""
    if "held_step" in fx and "release_step" in fx:
        release_step: Mapping[str, Any] = fx["release_step"]

        def release(s: _Session) -> None:
            s.run(release_step).event.wait(30)

        held: Mapping[str, Any] = fx["held_step"]
        return held, release
    if "slow_step" not in fx:
        raise CheckSkippedError(
            "the fixture has no held_step or slow_step to hold an event pending"
        )
    slow: Mapping[str, Any] = fx["slow_step"]
    return slow, lambda _: None


def _release_quietly(release: Callable[[_Session], None], s: _Session) -> None:
    with contextlib.suppress(HalError):
        release(s)


class _Session:
    """A loaded executable for the duration of a check."""

    def __init__(self, fx: Fixture) -> None:
        self.fx = fx
        self.regions: list[Region] = []
        self.exe = _compile_ok(fx).executable
        assert self.exe is not None
        self.loaded: Loaded | None = None
        try:
            self.loaded, self.regions = _load(fx, self.exe)
        except Exception:
            fx["backend"].destroy(self.exe)
            raise

    def run(self, step: Mapping[str, Any], wait_for: list[Event] | None = None) -> PendingOutput:
        assert self.loaded is not None
        out: PendingOutput = self.fx["backend"].run(self.loaded, step, None, wait_for or [])
        return out

    def close(self, *pending: PendingOutput) -> None:
        for p in pending:
            with contextlib.suppress(HalError):
                p.event.wait(30)
        _teardown(self.fx, self.loaded, self.regions, self.exe)


# ------------------------------------------------------------------------------------- L0


def check_describe(fx: Fixture) -> None:
    d = fx["backend"].describe()
    _expect(d.get("hal_level") in (0, 1), "describe: hal_level must be 0 or 1 (L2 is reserved)")
    devices = d.get("devices")
    _expect(isinstance(devices, list) and bool(devices)
            and all(isinstance(x, DeviceId) for x in devices),
            "describe: devices must be a non-empty list of DeviceId")  # fmt: skip
    _expect(len(set(devices)) == len(devices), "describe: device ids must be unique")
    _expect(isinstance(d.get("versions"), Mapping), "describe: versions must be a mapping")
    m = d.get("machine")
    _expect(isinstance(m, Mapping), "describe: machine must be a machine-v1 document")
    _expect(m.get("device_count") == len(devices), "describe: device_count must match devices")
    _expect((m.get("capabilities") or {}).get("hal_level", 0) == d["hal_level"],
            "describe: machine capabilities.hal_level must match hal_level")  # fmt: skip
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / "described.yaml"
        p.write_text(json.dumps(m), encoding="utf-8")
        try:
            r = machine_file.check(p)
        except ValueError as e:
            raise RuleViolatedError(f"describe: machine document doesn't load: {e}") from e
        _expect(r.ok, f"describe: machine document fails validation: {r.issues}")


def check_metrics(fx: Fixture) -> None:
    b = fx["backend"]
    m1 = b.metrics(0.0)
    _expect(isinstance(m1.get("timestamp"), int | float), "metrics: timestamp must be a number")
    c1 = m1.get("counters")
    _expect(isinstance(c1, Mapping) and all(isinstance(v, int | float) for v in c1.values()),
            "metrics: counters must map names to numbers")  # fmt: skip
    m2 = b.metrics(m1["timestamp"])
    _expect(m2["timestamp"] >= m1["timestamp"], "metrics: timestamp must be >= since")
    _expect(all(m2["counters"].get(k, -1) >= v for k, v in c1.items()),
            "metrics: counters must be monotonic totals")  # fmt: skip


def check_estimate(fx: Fixture) -> None:
    b = fx["backend"]
    before = json.dumps(b.describe(), default=str, sort_keys=True)
    try:
        e = b.estimate(fx["piece"], fx["plan"])
    except HalError as err:
        _expect(err.code == Code.UNAVAILABLE, f"estimate: may only fail with unavailable here, "
                f"got {err.code.value}")  # fmt: skip
        raise CheckSkippedError("estimate is unavailable (allowed at L0)") from err
    _expect(math.isfinite(e.seconds) and e.seconds > 0, "estimate: seconds must be finite, > 0")
    after = json.dumps(b.describe(), default=str, sort_keys=True)
    _expect(before == after, "estimate: must have no side effects on the described state")


def check_typed_errors(fx: Fixture) -> None:
    b = fx["backend"]
    try:
        b.estimate({"not": "a piece"}, {"not": "a plan"})
    except HalError:
        return
    except Exception as e:
        raise RuleViolatedError(
            f"estimate with a bad piece raised {type(e).__name__}, not a HalError"
        ) from e


def check_level_gates(fx: Fixture) -> None:
    b = fx["backend"]
    if _level(fx) >= 1:
        raise CheckSkippedError("L1 backend")
    dev = b.describe()["devices"][0]
    tier = next(iter(_tiers(fx)))
    calls: dict[str, Callable[[], object]] = {
        "reserve": lambda: b.reserve(dev, tier, 1, "kv"),
        "release": lambda: b.release(Region(0, dev, tier, 1, "kv")),
        "compile": lambda: b.compile(fx["piece"], fx["plan"]),
        "load": lambda: b.load(Executable(0, {}), []),
        "run": lambda: b.run(Loaded(0, Executable(0, {}), ()), fx["step"]),
    }
    for name, call in calls.items():
        _raises(Code.UNAVAILABLE, call, f"L0 backend {name}")


# ------------------------------------------------------------------------------------- L1


def check_reserve_release(fx: Fixture) -> None:
    b = _needs_l1(fx)
    dev = b.describe()["devices"][0]
    tiers = _tiers(fx)
    tier, cap = next(iter(tiers.items()))
    r = b.reserve(dev, tier, 4096, "kv")
    _expect((r.device, r.tier, r.nbytes, r.use) == (dev, tier, 4096, "kv"),
            "reserve: the region must describe what was reserved")  # fmt: skip
    b.release(r)
    _raises(Code.INVALID_ARGUMENT, lambda: b.release(r), "release twice")
    _raises(Code.INVALID_ARGUMENT, lambda: b.reserve(dev, tier, 0, "kv"), "reserve 0 bytes")
    _raises(Code.INVALID_ARGUMENT, lambda: b.reserve(dev, "no-such-tier", 1, "kv"),
            "reserve on an unknown tier")  # fmt: skip
    _raises(Code.INVALID_ARGUMENT, lambda: b.reserve(dev, tier, 1, "bogus"),  # type: ignore[arg-type]
            "reserve with an unknown use")  # fmt: skip
    _raises(Code.RESOURCE_EXHAUSTED, lambda: b.reserve(dev, tier, cap + 1, "kv"),
            "reserve beyond the tier's capacity")  # fmt: skip
    whole = b.reserve(dev, tier, cap, "kv")  # nothing leaked: the whole tier is free
    _raises(Code.RESOURCE_EXHAUSTED, lambda: b.reserve(dev, tier, 1, "kv"), "reserve when full")
    b.release(whole)


def check_budget(fx: Fixture) -> None:
    b = _needs_l1(fx)
    devices, tiers = set(b.describe()["devices"]), _tiers(fx)
    r = _compile_ok(fx)
    _expect(all(d in devices and t in tiers and n >= 0 for (d, t), n in r.bytes_used.items()),
            "compile: bytes_used keys must be described devices and tiers")  # fmt: skip
    exact = b.compile(fx["piece"], fx["plan"], dict(r.bytes_used))
    _expect(exact.ok, f"compile: a budget equal to the unconstrained use must fit ({exact.reason})")
    half = {k: v // 2 for k, v in r.bytes_used.items()}
    tight = b.compile(fx["piece"], fx["plan"], half)
    if tight.ok:
        _expect(all(tight.bytes_used.get(k, 0) <= v for k, v in half.items()),
                "compile: an ok result must use no more than the budget")  # fmt: skip
    else:
        _expect(bool(tight.reason), "compile: an infeasible result must give a reason")
    for res in (r, exact, tight):
        if res.executable is not None:
            b.destroy(res.executable)


def check_lifetimes(fx: Fixture) -> None:
    b = _needs_l1(fx)
    s = _Session(fx)
    assert s.loaded is not None and s.exe is not None
    try:
        if s.regions:
            _raises(Code.INVALID_ARGUMENT, lambda: b.release(s.regions[0]),
                    "release of a region bound to a loaded executable")  # fmt: skip
        _raises(Code.INVALID_ARGUMENT, lambda: b.destroy(s.exe),  # type: ignore[arg-type]
                "destroy of a loaded executable")  # fmt: skip
        out = s.run(fx["step"])
        out.event.wait(30)
        _expect(isinstance(out.result(), Mapping), "run: result must be a mapping")
        out.event.destroy()
        _raises(Code.INVALID_ARGUMENT, out.event.destroy, "destroy an event twice")
    finally:
        s.close()


def check_pending_output(fx: Fixture) -> None:
    _needs_l1(fx)
    step, release = _hold(fx)
    s = _Session(fx)
    out = s.run(step)
    try:
        _expect(not out.event.poll(), "the held or slow step must still be running right after run")
        _raises(Code.INVALID_ARGUMENT, out.result, "result before the event completes")
        _raises(Code.INVALID_ARGUMENT, out.event.destroy, "destroy a pending event")
        _raises(Code.DEADLINE_EXCEEDED, lambda: out.event.wait(0.001), "wait with a timeout")
        release(s)
        out.event.wait(30)
        _expect(out.event.error() is None and out.event.times() is not None,
                "a completed step must report no error and its times")  # fmt: skip
    finally:
        _release_quietly(release, s)
        s.close(out)


# How long the ordering check gives a run behind a held step to finish when it shouldn't. A
# conforming backend never finishes it, so this is time every conforming suite run waits once.
ORDERING_GRACE_S = 1.0


def check_ordering(fx: Fixture) -> None:
    _needs_l1(fx)
    held = "held_step" in fx and "release_step" in fx
    try:
        first, release = _hold(fx)
    except CheckSkippedError:
        first, release = fx["step"], lambda _: None
    s = _Session(fx)
    a = s.run(first)
    c = s.run(fx["step"], [a.event])
    try:
        if held:
            # While its dependency is held, the run must not finish. Catch that directly: the
            # times below can't, if its start is scheduled only after the release (#470).
            finished = True
            try:
                c.event.wait(ORDERING_GRACE_S)
            except HalError as e:
                if e.code != Code.DEADLINE_EXCEEDED:
                    raise
                finished = False
            _expect(not finished, "a run finished while its dependency was still pending")
        release(s)
        c.event.wait(30)
        ta, tc = a.event.times(), c.event.times()
        _expect(ta is not None and tc is not None, "completed events must report their times")
        assert ta is not None and tc is not None
        _expect(tc[0] >= ta[1], f"run started at {tc[0]} before its dependency ended at {ta[1]}")
    finally:
        _release_quietly(release, s)
        s.close(a, c)


def check_failure_propagation(fx: Fixture) -> None:
    _needs_l1(fx)
    step, release = _hold(fx)
    s = _Session(fx)
    a = s.run(step)
    bb = s.run(fx["step"], [a.event])
    # Cancel before anything else is issued: with a timed slow_step, every further call is
    # time in which its dependency could finish and the cancel come too late (#470).
    cancelled = bb.event.cancel()
    c = s.run(fx["step"], [bb.event])
    try:
        if not cancelled:
            release(s)
            bb.event.wait(30)
            raise CheckSkippedError("cancel of a pending step was refused (allowed: best-effort)")
        _raises(Code.CANCELLED, lambda: bb.event.wait(30), "a cancelled event's wait")
        err = None
        try:
            c.event.wait(30)
        except HalError as e:
            err = e
        _expect(err is not None, "an event waiting on a failed event must fail")
        _expect(c.event.times() is None, "a step whose dependency failed must not run")
        _raises(err.code if err else Code.CANCELLED, c.result, "result of a failed step")
        release(s)
        a.event.wait(30)
        _expect(a.event.error() is None, "cancelling a dependent must not fail its dependency")
    finally:
        _release_quietly(release, s)
        s.close(a, bb, c)


def check_concurrency(fx: Fixture) -> None:
    b = _needs_l1(fx)
    sessions = [_Session(fx), _Session(fx)]
    errors: list[BaseException] = []

    def drive(sess: _Session) -> None:
        try:
            for _ in range(5):
                sess.run(fx["step"]).event.wait(30)
        except BaseException as e:
            errors.append(e)

    dev = b.describe()["devices"][0]
    tier = next(iter(_tiers(fx)))

    def churn() -> None:
        try:
            for _ in range(20):
                b.release(b.reserve(dev, tier, 4096, "scratch"))
        except BaseException as e:
            errors.append(e)

    threads = [threading.Thread(target=drive, args=(x,)) for x in sessions]
    threads += [threading.Thread(target=churn) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(120)
    for x in sessions:
        x.close()
    _expect(not errors, f"concurrent runs and reservations failed: {errors[:1]}")
    cap = _tiers(fx)[tier]
    b.release(b.reserve(dev, tier, cap, "kv"))  # accounting intact after the churn


CHECKS: list[tuple[str, str, Callable[[Fixture], None]]] = [
    ("describe", "s3 L0", check_describe),
    ("metrics", "s3 L0", check_metrics),
    ("estimate", "s3 L0", check_estimate),
    ("typed errors", "s4 errors", check_typed_errors),
    ("level gates", "s6 level checks", check_level_gates),
    ("reserve/release", "s3 L1, s6 contracts", check_reserve_release),
    ("budget reporting", "s4 budgets, s6", check_budget),
    ("lifetimes", "s2, s6 lifetimes", check_lifetimes),
    ("pending output and timeouts", "s4 cancellation and timeouts", check_pending_output),
    ("ordering", "s4 ordering", check_ordering),
    ("failure propagation", "s4 errors, s6", check_failure_propagation),
    ("concurrency", "s4 thread safety, s6", check_concurrency),
]


def run(fx: Fixture) -> list[Result]:
    """Every check against ``fx``, in order."""
    out = []
    for name, section, check in CHECKS:
        try:
            check(fx)
            out.append(Result(name, section, "pass"))
        except CheckSkippedError as e:
            out.append(Result(name, section, "skip", str(e)))
        except RuleViolatedError as e:
            out.append(Result(name, section, "fail", str(e)))
        except HalError as e:
            out.append(Result(name, section, "fail", f"unexpected error: {e}"))
        except Exception as e:
            out.append(Result(name, section, "fail", f"{type(e).__name__}: {e}"))
    return out


def load_fixture(spec: str) -> Fixture:
    """Call ``module:function`` and return its fixture."""
    module, _, func = spec.partition(":")
    if not module or not func:
        raise ValueError("give the fixture as module:function")
    fx: Fixture = getattr(importlib.import_module(module), func)()
    if "backend" not in fx or not isinstance(fx["backend"], Backend):
        raise ValueError(f"{spec} returned no backend implementing lamport.hal.api.Backend")
    return fx


def report(results: list[Result], level: int) -> str:
    """A plain-text report and the verdict for ``level``."""
    lines = [f"{r.status.upper():<5} {r.name:<28} {r.section:<28} {r.detail}".rstrip()
             for r in results]  # fmt: skip
    failed = [r for r in results if r.status == "fail"]
    verdict = (
        f"conforms to HAL L{level}" if not failed else f"does not conform ({len(failed)} failed)"
    )
    skipped = sum(r.status == "skip" for r in results)
    return "\n".join([*lines, f"{verdict}; {skipped} skipped"])
