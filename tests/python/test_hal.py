"""HAL conformance (docs/hal.md s6): the reference backend passes at L0 and L1, and each kind of
contract violation in a deliberately broken backend is caught by the check that owns it."""

from __future__ import annotations

import json
import math
import socket
import struct
import subprocess
import sys
import threading
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pytest
from lamport.cli import main
from lamport.hal import api, conformance, remote, sim


def _status(fx: Mapping[str, Any]) -> dict[str, str]:
    try:
        return {r.name: r.status for r in conformance.run(fx)}
    finally:
        fx["backend"].close()


def _assert_conforms_at_l1(fx: Mapping[str, Any]) -> None:
    """Every L1 check passes; a failure names each check that didn't, with its reason."""
    try:
        results = conformance.run(fx)
    finally:
        fx["backend"].close()
    gates = [r.status for r in results if r.name == "level gates"]
    assert gates == ["skip"]
    others = {r.name: f"{r.status}: {r.detail}" for r in results
              if r.name != "level gates" and r.status != "pass"}  # fmt: skip
    assert not others, others


def test_reference_backend_conforms_at_l1() -> None:
    _assert_conforms_at_l1(sim.fixture())


def test_held_steps_do_not_depend_on_time() -> None:
    # Held steps can't finish before the suite releases them, however long the calls take.
    fx = sim.fixture()
    fx["held_step"] = {"hold": True, "seconds": 0.0}
    del fx["slow_step"]
    backend = fx["backend"]
    real_run = backend.run

    def slow_calls(*args: Any, **kwargs: Any) -> Any:
        time.sleep(0.3)  # longer than the old 0.2 s slow step, on every run
        return real_run(*args, **kwargs)

    backend.run = slow_calls
    _assert_conforms_at_l1(fx)


def test_a_timed_slow_step_still_conforms() -> None:
    fx = sim.fixture()
    del fx["held_step"], fx["release_step"]
    _assert_conforms_at_l1(fx)


def test_a_held_step_waits_for_a_release_issued_after_it() -> None:
    fx = sim.fixture()
    b = fx["backend"]
    try:
        exe = b.compile(fx["piece"], fx["plan"]).executable
        assert exe is not None
        regions = [b.reserve(d, t, n, "weights") for (d, t), n in exe.bytes_used.items() if n]
        loaded = b.load(exe, regions)
        early = b.run(loaded, {"release": True})
        early.event.wait(5)
        held = b.run(loaded, {"hold": True})
        time.sleep(0.05)
        assert not held.event.poll()  # an earlier release doesn't count
        b.run(loaded, {"release": True}).event.wait(5)
        held.event.wait(5)
        assert held.event.error() is None
        with pytest.raises(api.HalError):
            b.run(loaded, {"hold": True, "release": True})
    finally:
        b.close()


def test_reference_backend_conforms_at_l0() -> None:
    st = _status(sim.fixture_l0())
    l0 = {"describe", "metrics", "estimate", "typed errors", "level gates"}
    assert {k for k, v in st.items() if v == "pass"} == l0
    assert {v for k, v in st.items() if k not in l0} == {"skip"}


def test_without_a_slow_step_pending_checks_skip_not_pass() -> None:
    fx = sim.fixture()
    del fx["slow_step"], fx["held_step"], fx["release_step"]
    st = _status(fx)
    assert st["pending output and timeouts"] == st["failure propagation"] == "skip"
    assert st["ordering"] == "pass"


class ReleasesBound(sim.SimBackend):
    def release(self, region: api.Region) -> None:
        self._bound.pop(region.id, None)  # forgets the binding: release while in use succeeds
        super().release(region)


class IgnoresWaitFor(sim.SimBackend):
    def run(self, loaded: api.Loaded, step: api.StepInput, blocks: Any = None,
            wait_for: Sequence[api.Event] = ()) -> sim.SimOutput:  # fmt: skip
        return super().run(loaded, step, blocks, ())


class IgnoresWaitForLate(sim.SimBackend):
    """Ignores its dependencies and starts late, as a loaded host can schedule it: by start
    and end times alone it would look ordered once the dependency is released quickly."""

    def run(self, loaded: api.Loaded, step: api.StepInput, blocks: Any = None,
            wait_for: Sequence[api.Event] = ()) -> sim.SimOutput:  # fmt: skip
        if not wait_for:
            return super().run(loaded, step, blocks, ())
        timer = super().run(loaded, {"seconds": 0.3}, None, ())
        return super().run(loaded, step, blocks, [timer.event])


class OverBudget(sim.SimBackend):
    def compile(self, piece: api.Piece, plan: api.Plan,
                budget: api.Budget | None = None) -> api.CompileResult:  # fmt: skip
        return super().compile(piece, plan, None)  # ignores the budget and says ok


class LeaksOnRelease(sim.SimBackend):
    def release(self, region: api.Region) -> None:
        super().release(region)
        self._reserved[(region.device, region.tier)] += 1  # one byte never comes back


class UntypedErrors(sim.SimBackend):
    def estimate(self, piece: api.Piece, plan: api.Plan) -> api.Estimate:
        if "model" not in piece:
            raise ValueError("bad piece")
        return super().estimate(piece, plan)


class L0WithReserve(sim.SimBackend):
    def _l1(self, op: str) -> None:  # an L0 backend that serves L1 calls anyway
        self._open()


@pytest.mark.parametrize(
    ("cls", "level", "caught_by"),
    [
        (ReleasesBound, 1, "lifetimes"),
        (IgnoresWaitFor, 1, "ordering"),
        (IgnoresWaitForLate, 1, "ordering"),
        (OverBudget, 1, "budget reporting"),
        (LeaksOnRelease, 1, "reserve/release"),
        (UntypedErrors, 1, "typed errors"),
        (L0WithReserve, 0, "level gates"),
    ],
)  # fmt: skip
def test_violations_are_caught(cls: type[sim.SimBackend], level: int, caught_by: str) -> None:
    fx = sim.fixture(level)
    fx["backend"].close()
    fx["backend"] = cls(sim.ROOT / "machines" / "h100x8-nvlink.yaml", level)
    st = _status(fx)
    assert st[caught_by] == "fail", st


def test_cli(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out = tmp_path / "r.json"
    assert main(["hal-conformance", "lamport.hal.sim:fixture_l0", "-o", str(out)]) == 0
    assert "conforms to HAL L0" in capsys.readouterr().out
    doc = json.loads(out.read_text(encoding="utf-8"))
    assert doc["hal_level"] == 0 and len(doc["results"]) == len(conformance.CHECKS)
    assert main(["hal-conformance", "lamport.hal.sim:nope"]) == 2
    assert main(["hal-conformance", "no_colon"]) == 2


# ------------------------------------------------------------------ out-of-process (socket)


def _over_socket(fx: Mapping[str, Any]) -> dict[str, Any]:
    """``fx`` with its backend served by a :class:`remote.Server` and reached through a client."""
    token = remote.new_token()
    data = {k: v for k, v in fx.items() if k != "backend"}
    server = remote.Server(fx["backend"], remote.default_address(), token, data)
    server.start()
    client = remote.RemoteBackend(server.address, token)
    return {**client.fixture(), "backend": client}


def test_reference_backend_conforms_at_l1_over_the_socket() -> None:
    _assert_conforms_at_l1(_over_socket(sim.fixture()))


def test_reference_backend_conforms_at_l0_over_the_socket() -> None:
    st = _status(_over_socket(sim.fixture_l0()))
    l0 = {"describe", "metrics", "estimate", "typed errors", "level gates"}
    assert {k for k, v in st.items() if v == "pass"} == l0


@pytest.mark.parametrize(
    ("cls", "level", "caught_by"),
    [
        (ReleasesBound, 1, "lifetimes"),
        (IgnoresWaitFor, 1, "ordering"),
        (OverBudget, 1, "budget reporting"),
        (LeaksOnRelease, 1, "reserve/release"),
        (UntypedErrors, 1, "typed errors"),
        (L0WithReserve, 0, "level gates"),
    ],
)  # fmt: skip
def test_violations_are_caught_over_the_socket(
    cls: type[sim.SimBackend], level: int, caught_by: str
) -> None:
    fx = sim.fixture(level)
    fx["backend"].close()
    fx["backend"] = cls(sim.ROOT / "machines" / "h100x8-nvlink.yaml", level)
    st = _status(_over_socket(fx))
    assert st[caught_by] == "fail", st


def test_cli_remote_and_connect(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out = tmp_path / "r.json"
    assert main(["hal-conformance", "lamport.hal.sim:fixture", "--remote", "-o", str(out)]) == 0
    assert "conforms to HAL L1" in capsys.readouterr().out
    assert json.loads(out.read_text(encoding="utf-8"))["transport"] == "socket"
    assert main(["hal-conformance", "--remote"]) == 2
    assert main(["hal-conformance", "lamport.hal.sim:fixture", "--connect", "tcp:127.0.0.1:1"]) == 2


def test_hal_serve_with_connect(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    token = remote.new_token()
    monkeypatch.setenv(remote.TOKEN_ENV, token)
    proc = subprocess.Popen(
        [sys.executable, "-m", "lamport.cli", "hal-serve", "lamport.hal.sim:fixture_l0",
         "--listen", "tcp:127.0.0.1:0"],
        stdout=subprocess.PIPE, text=True,
    )  # fmt: skip
    assert proc.stdout is not None
    line = proc.stdout.readline().strip()
    assert line.startswith(remote.LISTENING), line
    addr = line.removeprefix(remote.LISTENING)
    with pytest.raises(api.HalError) as e:
        remote.RemoteBackend(addr, "wrong-token")
    assert e.value.code == api.Code.UNAVAILABLE and "bad token" in e.value.message
    assert main(["hal-conformance", "--connect", addr]) == 0
    assert proc.wait(30) == 0  # the session ended with the client's close


def test_codec_round_trip() -> None:
    d0, d1 = api.DeviceId(0, 0), api.DeviceId(0, 1)
    exe = api.Executable(3, {(d0, "hbm"): 5, (d1, "hbm"): 7})
    region = api.Region(1, d0, "hbm", 5, "weights")
    value = {
        "loaded": api.Loaded(4, exe, (region,)),
        "compiled": api.CompileResult(True, exe, exe.bytes_used, None, math.inf),
        "estimate": api.Estimate(0.5, {"$weird": 1, "nan": -math.inf}),
        "error": api.HalError(api.Code.CANCELLED, "x"),
        "times": (1.0, 2.0),
        "nested": [{"a": [1, None, True, "s"]}],
    }
    wire = json.dumps(remote.encode(value), allow_nan=False)
    back = remote.decode(json.loads(wire))
    assert back["loaded"] == value["loaded"] and back["compiled"] == value["compiled"]
    assert back["estimate"] == value["estimate"] and back["times"] == (1.0, 2.0)
    assert back["error"].code == api.Code.CANCELLED and back["nested"] == value["nested"]
    for bad in ({"$nope": 1}, {"$dev": [0]}, {"$region": {"id": 1}}, {"$float": "1e999x"}):
        with pytest.raises(remote.ProtocolError):
            remote.decode(bad)
    with pytest.raises(TypeError):
        remote.encode(object())


def test_addresses_are_local_only() -> None:
    for bad in ("tcp:10.0.0.1:80", "tcp:example.com:80", "http://x", "tcp:127.0.0.1:x"):
        with pytest.raises(ValueError):
            remote.Address.parse(bad)
    assert str(remote.Address.parse("tcp:127.0.0.1:9")) == "tcp:127.0.0.1:9"


def _raw(server: remote.Server, token: str) -> socket.socket:
    a = server.address
    s = socket.create_connection((a.host, a.port)) if a.kind == "tcp" else _unix(a.path)
    remote._send(s, {"hello": {"protocol": remote.PROTOCOL, "major": remote.MAJOR,
                               "minor": remote.MINOR, "token": token}})  # fmt: skip
    assert "hello" in (remote._recv(s) or {})
    return s


def _unix(path: str) -> socket.socket:
    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)  # type: ignore[attr-defined,unused-ignore]
    s.connect(path)
    return s


def test_malformed_calls_and_frames() -> None:
    token = remote.new_token()
    server = remote.Server(sim.SimBackend(sim.ROOT / "machines" / "h100x8-nvlink.yaml"),
                           remote.default_address(), token)  # fmt: skip
    server.start()
    s = _raw(server, token)
    for msg, code in [
        ({"id": 1, "op": "format_disk", "args": {}}, "invalid_argument"),
        ({"id": 2, "op": "reserve", "args": {"device": {"$dev": [0, 0]}}}, "invalid_argument"),
        ({"id": 3, "op": "release", "args": {"region": {"$region": {"id": 1}}}},
         "invalid_argument"),
        ({"id": 4, "op": "event.wait", "args": {"event": 99}}, "invalid_argument"),
    ]:  # fmt: skip
        remote._send(s, msg)
        reply = remote._recv(s)
        assert reply is not None and reply["id"] == msg["id"]
        assert reply["error"]["code"] == code, reply
    s.sendall(struct.pack(">I", remote.MAX_FRAME + 1))  # oversized: the server hangs up
    assert remote._recv(s) is None
    s.close()
    client = remote.RemoteBackend(server.address, token)  # other connections are unaffected
    assert client.describe()["hal_level"] == 1
    client.close()


def test_lost_connection_fails_pending_calls_with_unavailable() -> None:
    fx = _over_socket(sim.fixture())
    b: remote.RemoteBackend = fx["backend"]
    exe = b.compile(fx["piece"], fx["plan"]).executable
    assert exe is not None
    regions = [b.reserve(d, t, n, "weights") for (d, t), n in exe.bytes_used.items()]
    out = b.run(b.load(exe, regions), {"seconds": 5.0})
    errors: list[api.HalError] = []

    def wait() -> None:
        try:
            out.event.wait()
        except api.HalError as e:
            errors.append(e)

    t = threading.Thread(target=wait)
    t.start()
    b._sock.shutdown(socket.SHUT_RDWR)  # the server goes away mid-call
    t.join(10)
    assert [e.code for e in errors] == [api.Code.UNAVAILABLE]
    with pytest.raises(api.HalError) as e:
        b.describe()
    assert e.value.code == api.Code.UNAVAILABLE
