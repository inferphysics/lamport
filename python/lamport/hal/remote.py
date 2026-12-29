"""Out-of-process HAL (``docs/hal.md`` §5, ``docs/design/security.md`` §6, decision 0010).

The same L0/L1 operations as :class:`lamport.hal.api.Backend`, over a local stream socket, so a
vendor backend can run in its own process, isolated from Lamport. :class:`Server` wraps any
backend; :class:`RemoteBackend` is a client that implements the ``Backend`` protocol, so the
conformance suite runs through the socket unchanged.

**Wire protocol** (``lamport-hal`` version 0.1):

* **Transport:** a Unix domain socket (``unix:/path``), or loopback TCP (``tcp:127.0.0.1:port``)
  where Unix sockets are unavailable (Windows). Non-loopback addresses are refused at both ends.
* **Framing:** each message is a 4-byte big-endian length, then that many bytes of UTF-8 JSON
  (no NaN or infinity literals). Frames over 16 MiB are a protocol error and close the
  connection.
* **Handshake:** the client's first message is ``{"hello": {"protocol": "lamport-hal",
  "major": 0, "minor": 1, "token": ...}}``. The server compares the token in constant time and
  answers ``{"hello": {"major", "minor"}}``, or ``{"refused": reason}`` and closes. A different
  major version is refused; minor versions only add operations or fields.
* **Calls:** ``{"id": n, "op": name, "args": {...}}``; answers ``{"id": n, "result": value}``
  or ``{"id": n, "error": {"code", "message"}}`` (a :class:`~lamport.hal.api.HalError`) or
  ``{"id": n, "error": {"untyped": text}}`` (the backend raised something else, which the client
  re-raises as :class:`UntypedRemoteError`, not as a ``HalError``, so conformance still catches
  it). Calls on one connection may be in flight concurrently and are answered in any order.
* **Values:** JSON, with single-key tagged objects for what JSON lacks: ``$dev`` (DeviceId),
  ``$region``, ``$exe``, ``$loaded`` (handles, sent by value with their ids), ``$estimate``,
  ``$compile``, ``$error``, ``$event`` (a server-side event id), ``$tuple``, ``$pairs`` (a
  mapping whose keys aren't plain strings, such as ``(device, tier)``), ``$float`` (non-finite).
* **Operations:** ``describe``, ``metrics``, ``estimate``, ``reserve``, ``release``,
  ``compile``, ``load``, ``unload``, ``destroy``, ``run``, ``close``; on events ``event.wait``,
  ``event.poll``, ``event.cancel``, ``event.error``, ``event.times``, ``event.destroy`` and
  ``output.result``; and ``fixture`` (the conformance fixture's data, when the server has one).

Messages carry control data only: step inputs and outputs are small mappings, and tensors stay in
the vendor's runtime. The token is the access control on loopback TCP (any local user can
connect); a Unix socket is also created owner-only.
"""

from __future__ import annotations

import contextlib
import hmac
import itertools
import json
import math
import os
import secrets
import socket
import struct
import subprocess
import sys
import tempfile
import threading
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TypeVar

from lamport.hal.api import (
    Backend,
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

T = TypeVar("T")

PROTOCOL = "lamport-hal"
MAJOR, MINOR = 0, 1
MAX_FRAME = 16 << 20
TOKEN_ENV = "LAMPORT_HAL_TOKEN"
LISTENING = "listening on "
"""The first line ``lamport hal-serve`` prints, followed by its address."""
HANDSHAKE_TIMEOUT_S = 10.0
LOOPBACK = ("127.0.0.1", "::1", "localhost")
MAX_IN_FLIGHT = 256
"""Calls answered concurrently per connection; more wait (back-pressure on the socket)."""
_EVENT_OPS = ("event.wait", "event.poll", "event.cancel", "event.error", "event.times",
              "event.destroy", "output.result")  # fmt: skip
REQUIRED: dict[str, tuple[str, ...]] = {
    "describe": (), "metrics": ("since",), "estimate": ("piece", "plan"),
    "reserve": ("device", "tier", "nbytes", "use"), "release": ("region",),
    "compile": ("piece", "plan"), "load": ("exe", "regions"), "unload": ("loaded",),
    "destroy": ("exe",), "run": ("loaded", "step"), "close": (), "fixture": (),
    **dict.fromkeys(_EVENT_OPS, ("event",)),
}  # fmt: skip
"""Every operation and its required arguments."""


class ProtocolError(Exception):
    """A malformed, oversized or unexpected message; the connection is closed."""


class UntypedRemoteError(RuntimeError):
    """The remote backend raised an exception that is not a ``HalError``."""


# ---------------------------------------------------------------------------- addresses


@dataclass(frozen=True)
class Address:
    """``unix:PATH`` or ``tcp:HOST:PORT`` (loopback only)."""

    kind: str  # "unix" | "tcp"
    path: str = ""
    host: str = ""
    port: int = 0

    @staticmethod
    def parse(text: str) -> Address:
        kind, _, rest = text.partition(":")
        if kind == "unix" and rest:
            if not hasattr(socket, "AF_UNIX"):
                raise ValueError("Unix sockets are unavailable here; use tcp:127.0.0.1:PORT")
            return Address("unix", path=rest)
        if kind == "tcp":
            host, sep, port = rest.rpartition(":")
            host = host.strip("[]")
            if not sep or not port.isdigit() or int(port) > 65535:
                raise ValueError(f"bad address {text!r}: use tcp:127.0.0.1:PORT")
            if host not in LOOPBACK:
                raise ValueError(f"{host!r} is not a loopback address (the HAL socket is local)")
            return Address("tcp", host=host, port=int(port))
        raise ValueError(f"bad address {text!r}: use unix:PATH or tcp:127.0.0.1:PORT")

    def __str__(self) -> str:
        if self.kind == "unix":
            return f"unix:{self.path}"
        host = f"[{self.host}]" if ":" in self.host else self.host
        return f"tcp:{host}:{self.port}"


def default_address() -> Address:
    """A fresh owner-only Unix socket where available, else loopback TCP on a free port."""
    if hasattr(socket, "AF_UNIX"):
        return Address("unix", path=str(Path(tempfile.mkdtemp(prefix="lamport-hal-")) / "hal.sock"))
    return Address("tcp", host="127.0.0.1", port=0)


def _connect(addr: Address) -> socket.socket:
    if addr.kind == "unix":
        s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)  # type: ignore[attr-defined,unused-ignore]
        s.connect(addr.path)
        return s
    s = socket.create_connection((addr.host, addr.port))
    s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    return s


# ---------------------------------------------------------------------------- framing


def _send(sock: socket.socket, msg: Mapping[str, Any]) -> None:
    data = json.dumps(msg, separators=(",", ":"), allow_nan=False).encode("utf-8")
    if len(data) > MAX_FRAME:
        raise ProtocolError(f"message of {len(data)} bytes exceeds {MAX_FRAME}")
    sock.sendall(struct.pack(">I", len(data)) + data)


def _read_exact(sock: socket.socket, n: int) -> bytes | None:
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(min(n - len(buf), 1 << 20))
        if not chunk:
            if buf:
                raise ProtocolError("connection closed mid-message")
            return None
        buf += chunk
    return bytes(buf)


def _recv(sock: socket.socket) -> dict[str, Any] | None:
    """The next message, or ``None`` on a clean end of stream."""
    head = _read_exact(sock, 4)
    if head is None:
        return None
    (n,) = struct.unpack(">I", head)
    if n > MAX_FRAME:
        raise ProtocolError(f"frame of {n} bytes exceeds {MAX_FRAME}")
    body = _read_exact(sock, n)
    if body is None:
        raise ProtocolError("connection closed mid-message")
    try:
        msg = json.loads(body.decode("utf-8"), parse_constant=_no_constant)
    except (UnicodeDecodeError, ValueError) as e:
        raise ProtocolError(f"invalid JSON: {e}") from e
    if not isinstance(msg, dict):
        raise ProtocolError("a message must be a JSON object")
    return msg


def _no_constant(name: str) -> None:
    raise ValueError(f"{name} is not allowed")


# ---------------------------------------------------------------------------- values


def _int(v: Any) -> int:
    if not isinstance(v, int) or isinstance(v, bool):
        raise ProtocolError(f"expected an integer, got {type(v).__name__}")
    return v


def _dev(v: Any) -> DeviceId:
    if not isinstance(v, list) or len(v) != 2:
        raise ProtocolError("a device id is [node, index]")
    return DeviceId(_int(v[0]), _int(v[1]))


Rec = Callable[[Any], Any]
"""Recursion into nested values, carrying the caller's hook."""

_ENCODERS: list[tuple[type, Callable[[Any, Rec], Any]]] = [
    (DeviceId, lambda v, e: {"$dev": [v.node, v.index]}),
    (Region, lambda v, e: {"$region": {"id": v.id, "device": e(v.device), "tier": v.tier,
                                       "nbytes": v.nbytes, "use": v.use}}),
    (Executable, lambda v, e: {"$exe": {"id": v.id, "bytes_used": e(v.bytes_used)}}),
    (Loaded, lambda v, e: {"$loaded": {"id": v.id, "executable": e(v.executable),
                                       "regions": [e(r) for r in v.regions]}}),
    (Estimate, lambda v, e: {"$estimate": {"seconds": e(v.seconds), "detail": e(v.detail)}}),
    (CompileResult, lambda v, e: {"$compile": {
        "ok": v.ok, "executable": e(v.executable), "bytes_used": e(v.bytes_used),
        "reason": v.reason, "estimate_s": e(v.estimate_s)}}),
    (HalError, lambda v, e: {"$error": {"code": v.code.value, "message": v.message}}),
]  # fmt: skip


def _encode_container(v: Any, e: Rec) -> Any:
    if isinstance(v, Mapping):
        if all(isinstance(k, str) and not k.startswith("$") for k in v):
            return {k: e(x) for k, x in v.items()}
        return {"$pairs": [[e(k), e(x)] for k, x in v.items()]}
    if isinstance(v, tuple):
        return {"$tuple": [e(x) for x in v]}
    if isinstance(v, list):
        return [e(x) for x in v]
    raise TypeError(f"{type(v).__name__} can't cross the HAL socket")


def encode(v: Any, hook: Rec | None = None) -> Any:
    """``v`` as a JSON value (module docstring). ``hook`` encodes side-specific objects (events,
    pending outputs) and returns ``NotImplemented`` for the rest."""
    if hook is not None and (r := hook(v)) is not NotImplemented:
        return r

    def e(x: Any) -> Any:
        return encode(x, hook)

    if v is None or isinstance(v, bool | str | int):
        return v
    if isinstance(v, float):
        return v if math.isfinite(v) else {"$float": repr(v)}
    for cls, fn in _ENCODERS:
        if isinstance(v, cls):
            return fn(v, e)
    return _encode_container(v, e)


def _hashable(v: Any) -> Any:
    return tuple(_hashable(x) for x in v) if isinstance(v, list) else v


def _float(body: Any, d: Rec) -> float:
    if body not in ("inf", "-inf", "nan"):
        raise ProtocolError(f"bad $float {body!r}")
    return float(body)


def _region(body: Any, d: Rec) -> Region:
    device = d(body["device"])
    if not isinstance(device, DeviceId):
        raise ProtocolError("region device must be a $dev")
    return Region(_int(body["id"]), device, str(body["tier"]), _int(body["nbytes"]), body["use"])


_DECODERS: dict[str, Callable[[Any, Rec], Any]] = {
    "$float": _float,
    "$dev": lambda b, d: _dev(b),
    "$region": _region,
    "$exe": lambda b, d: Executable(_int(b["id"]), d(b["bytes_used"])),
    "$loaded": lambda b, d: Loaded(_int(b["id"]), d(b["executable"]), tuple(d(b["regions"]))),
    "$estimate": lambda b, d: Estimate(float(d(b["seconds"])), d(b["detail"])),
    "$compile": lambda b, d: CompileResult(bool(b["ok"]), d(b["executable"]),
                                           d(b["bytes_used"]), b.get("reason"),
                                           d(b.get("estimate_s"))),
    "$error": lambda b, d: HalError(Code(b["code"]), str(b["message"])),
    "$tuple": lambda b, d: tuple(d(b)),
    "$pairs": lambda b, d: {_hashable(d(k)): d(x) for k, x in b},
}  # fmt: skip


def decode(v: Any, hook: Callable[[str, Any], Any] | None = None) -> Any:
    """Inverse of :func:`encode`. ``hook(tag, body)`` decodes side-specific tags (and may
    substitute handle objects); it returns ``NotImplemented`` for the rest. Raises
    :class:`ProtocolError` on anything malformed."""

    def d(x: Any) -> Any:
        return decode(x, hook)

    if isinstance(v, list):
        return [d(x) for x in v]
    if not isinstance(v, dict):
        if isinstance(v, float | int | str | bool) or v is None:
            return v
        raise ProtocolError(f"unexpected JSON value {type(v).__name__}")
    tag = next(iter(v)) if len(v) == 1 else None
    if not (isinstance(tag, str) and tag.startswith("$")):
        return {k: d(x) for k, x in v.items()}
    try:
        return _decode_tag(tag, v[tag], d, hook)
    except (KeyError, TypeError, ValueError) as err:
        raise ProtocolError(f"malformed {tag}: {err}") from err


def _decode_tag(tag: str, body: Any, d: Rec, hook: Callable[[str, Any], Any] | None) -> Any:
    if hook is not None and (r := hook(tag, body)) is not NotImplemented:
        return r
    if tag not in _DECODERS:
        raise ProtocolError(f"unknown tag {tag}")
    return _DECODERS[tag](body, d)


# ---------------------------------------------------------------------------- server


@dataclass
class _Handles:
    """Server-side objects the client refers to by id."""

    regions: dict[int, Region]
    executables: dict[int, Executable]
    loaded: dict[int, Loaded]
    outputs: dict[int, Any]  # event id -> the backend's PendingOutput


class Server:
    """Serves one backend session on ``address`` to clients that present ``token``.

    ``fixture`` (optional) is the conformance fixture's data (``piece``, ``plan``, ``step``,
    ``held_step``, ``release_step``, ``slow_step``), returned by the ``fixture`` operation. The
    session ends when a client calls ``close``: the backend is closed and :meth:`serve_forever`
    returns."""

    def __init__(
        self,
        backend: Backend,
        address: Address,
        token: str,
        fixture: Mapping[str, Any] | None = None,
    ) -> None:
        if not token:
            raise ValueError("a token is required")
        self.backend, self._token, self._fixture = backend, token, dict(fixture or {})
        self._h = _Handles({}, {}, {}, {})
        self._lock = threading.Lock()
        self._event_ids = itertools.count(1)
        self._event_of: dict[int, int] = {}  # id(event object) -> event id
        self._closed = threading.Event()
        self._sock = self._listen(address)
        if address.kind == "unix":
            self.address = address
        else:
            host, port = self._sock.getsockname()[:2]
            self.address = Address("tcp", host=host, port=port)

    @staticmethod
    def _listen(addr: Address) -> socket.socket:
        if addr.kind == "unix":
            s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)  # type: ignore[attr-defined,unused-ignore]
            old = os.umask(0o177)  # owner-only socket file
            try:
                s.bind(addr.path)
            finally:
                os.umask(old)
        else:
            family = socket.AF_INET6 if ":" in addr.host else socket.AF_INET
            s = socket.socket(family, socket.SOCK_STREAM)
            s.bind((addr.host, addr.port))
        s.listen(8)
        return s

    def serve_forever(self) -> None:
        """Accept connections until the session is closed."""
        self._sock.settimeout(0.2)
        threads: list[threading.Thread] = []
        try:
            while not self._closed.is_set():
                try:
                    conn, _ = self._sock.accept()
                except TimeoutError:
                    continue
                except OSError:
                    break
                t = threading.Thread(target=self._connection, args=(conn,), daemon=True)
                t.start()
                threads.append(t)
        finally:
            self._sock.close()
            if self.address.kind == "unix":
                with contextlib.suppress(OSError):
                    os.unlink(self.address.path)
            for t in threads:
                t.join(5)

    def start(self) -> threading.Thread:
        """:meth:`serve_forever` on a daemon thread."""
        t = threading.Thread(target=self.serve_forever, daemon=True)
        t.start()
        return t

    def _connection(self, conn: socket.socket) -> None:
        write = threading.Lock()
        slots = threading.BoundedSemaphore(MAX_IN_FLIGHT)

        def answer(msg: dict[str, Any]) -> None:
            try:
                self._answer(conn, write, msg)
            finally:
                slots.release()

        with conn:
            try:
                if not self._handshake(conn):
                    return
                while True:
                    msg = _recv(conn)
                    if msg is None:
                        return
                    slots.acquire()
                    threading.Thread(target=answer, args=(msg,), daemon=True).start()
            except (OSError, ProtocolError):
                return

    def _handshake(self, conn: socket.socket) -> bool:
        conn.settimeout(HANDSHAKE_TIMEOUT_S)
        hello = (_recv(conn) or {}).get("hello")
        conn.settimeout(None)
        reason = None
        if not isinstance(hello, dict) or hello.get("protocol") != PROTOCOL:
            reason = "not a lamport-hal client"
        elif not hmac.compare_digest(str(hello.get("token", "")).encode(), self._token.encode()):
            reason = "bad token"
        elif hello.get("major") != MAJOR:
            reason = f"protocol major {hello.get('major')} unsupported (server speaks {MAJOR})"
        if reason:
            _send(conn, {"refused": reason})
            return False
        _send(conn, {"hello": {"major": MAJOR, "minor": MINOR}})
        return True

    def _answer(self, conn: socket.socket, write: threading.Lock, msg: dict[str, Any]) -> None:
        mid = msg.get("id")
        try:
            result = self._dispatch(str(msg.get("op")), msg.get("args") or {})
            reply: dict[str, Any] = {"id": mid, "result": encode(result, self._encode_hook)}
        except HalError as e:
            reply = {"id": mid, "error": {"code": e.code.value, "message": e.message}}
        except ProtocolError as e:
            reply = {"id": mid, "error": {"code": Code.INVALID_ARGUMENT.value,
                                          "message": f"malformed call: {e}"}}  # fmt: skip
        except Exception as e:  # untyped backend failure: passed on as such (module docstring)
            reply = {"id": mid, "error": {"untyped": f"{type(e).__name__}: {e}"}}
        with write, contextlib.suppress(OSError):
            _send(conn, reply)

    # Handles: results register them, arguments resolve them.
    def _encode_hook(self, v: Any) -> Any:
        with self._lock:
            if isinstance(v, Region):
                self._h.regions[v.id] = v
            elif isinstance(v, Executable):
                self._h.executables[v.id] = v
            elif isinstance(v, Loaded):
                self._h.loaded[v.id] = v
            elif hasattr(v, "event") and hasattr(v, "result") and not isinstance(v, Mapping):
                eid = next(self._event_ids)
                self._h.outputs[eid] = v
                self._event_of[id(v.event)] = eid
                return {"$event": eid}
            elif isinstance(v, Event) and not isinstance(v, Mapping):
                known = self._event_of.get(id(v))
                if known is None:
                    raise TypeError("an event the server didn't create")
                return {"$event": known}
        return NotImplemented

    def _decode_hook(self, tag: str, body: Any) -> Any:
        tables: dict[str, dict[int, Any]] = {
            "$region": self._h.regions, "$exe": self._h.executables, "$loaded": self._h.loaded,
        }  # fmt: skip
        if tag == "$event":
            with self._lock:
                out = self._h.outputs.get(_int(body))
            if out is None:
                raise HalError(Code.INVALID_ARGUMENT, f"unknown or destroyed event {body}")
            return out.event
        if tag in tables:
            value = _decode_tag(tag, body, lambda x: decode(x, self._decode_hook), None)
            with self._lock:
                known = tables[tag].get(value.id)
            # The backend's own object when the client names it exactly; otherwise the value
            # as sent (the backend then decides, e.g. a double release).
            return known if known == value else value
        return NotImplemented

    def _output(self, eid: Any) -> Any:
        with self._lock:
            out = self._h.outputs.get(_int(eid))
        if out is None:
            raise HalError(Code.INVALID_ARGUMENT, f"unknown or destroyed event {eid}")
        return out

    def _dispatch(self, op: str, raw: Any) -> Any:
        if op not in REQUIRED:
            raise HalError(Code.INVALID_ARGUMENT, f"unknown operation {op!r}")
        if not isinstance(raw, dict):
            raise ProtocolError("args must be an object")
        missing = [k for k in REQUIRED[op] if k not in raw]
        if missing:
            raise ProtocolError(f"{op}: missing argument {missing[0]!r}")
        a = {} if op in _EVENT_OPS else {k: decode(v, self._decode_hook) for k, v in raw.items()}
        if op == "event.wait":
            a["timeout"] = decode(raw.get("timeout"))
        b = self.backend
        ops: dict[str, Callable[[], Any]] = {
            "describe": b.describe,
            "metrics": lambda: b.metrics(a["since"]),
            "estimate": lambda: b.estimate(a["piece"], a["plan"]),
            "reserve": lambda: b.reserve(a["device"], a["tier"], a["nbytes"], a["use"]),
            "release": lambda: self._then(b.release, a["region"], self._h.regions),
            "compile": lambda: b.compile(a["piece"], a["plan"], a.get("budget")),
            "load": lambda: b.load(a["exe"], a["regions"]),
            "unload": lambda: self._then(b.unload, a["loaded"], self._h.loaded),
            "destroy": lambda: self._then(b.destroy, a["exe"], self._h.executables),
            "run": lambda: b.run(a["loaded"], a["step"], a.get("blocks"), a.get("wait_for", [])),
            "close": self._close,
            "event.wait": lambda: self._on_event(raw, "wait", a.get("timeout")),
            "event.poll": lambda: self._on_event(raw, "poll"),
            "event.cancel": lambda: self._on_event(raw, "cancel"),
            "event.error": lambda: self._on_event(raw, "error"),
            "event.times": lambda: self._on_event(raw, "times"),
            "event.destroy": lambda: self._destroy_event(raw["event"]),
            "output.result": lambda: self._output(raw["event"]).result(),
            "fixture": lambda: self._fixture,
        }
        return ops[op]()

    def _on_event(self, raw: dict[str, Any], method: str, *args: Any) -> Any:
        return getattr(self._output(raw["event"]).event, method)(*args)

    def _then(self, fn: Callable[[Any], None], obj: Any, table: dict[int, Any]) -> None:
        fn(obj)
        key = obj.id
        with self._lock:
            if table.get(key) is obj:
                del table[key]

    def _destroy_event(self, eid: Any) -> None:
        out = self._output(eid)
        out.event.destroy()
        with self._lock:
            self._h.outputs.pop(_int(eid), None)
            self._event_of.pop(id(out.event), None)

    def _close(self) -> None:
        try:
            self.backend.close()
        finally:
            self._closed.set()


# ---------------------------------------------------------------------------- client


class _Call:
    def __init__(self) -> None:
        self.done = threading.Event()
        self.reply: dict[str, Any] | None = None


class RemoteEvent:
    """A server-side event (implements :class:`~lamport.hal.api.Event`)."""

    def __init__(self, client: RemoteBackend, eid: int) -> None:
        self._c, self.id = client, eid

    def wait(self, timeout: float | None = None) -> None:
        self._c.call("event.wait", event=self.id, timeout=timeout)

    def poll(self) -> bool:
        return bool(self._c.call("event.poll", event=self.id))

    def cancel(self) -> bool:
        return bool(self._c.call("event.cancel", event=self.id))

    def error(self) -> HalError | None:
        e = self._c.call("event.error", event=self.id)
        if e is not None and not isinstance(e, HalError):
            raise HalError(Code.INTERNAL, "event.error: the server sent a non-error")
        return e

    def times(self) -> tuple[float, float] | None:
        t = self._c.call("event.times", event=self.id)
        if t is None:
            return None
        if not isinstance(t, tuple) or len(t) != 2:
            raise HalError(Code.INTERNAL, "event.times: the server sent a malformed value")
        return float(t[0]), float(t[1])

    def destroy(self) -> None:
        self._c.call("event.destroy", event=self.id)


class RemotePendingOutput:
    """``run``'s result on the server (implements :class:`~lamport.hal.api.PendingOutput`)."""

    def __init__(self, event: RemoteEvent) -> None:
        self._event = event

    @property
    def event(self) -> RemoteEvent:
        return self._event

    def result(self) -> Mapping[str, Any]:
        r = self._event._c.call("output.result", event=self._event.id)
        if not isinstance(r, Mapping):
            raise HalError(Code.INTERNAL, "output.result: the server sent a non-mapping")
        return r


class RemoteBackend:
    """A :class:`~lamport.hal.api.Backend` served by another process (module docstring).

    Thread-safe: calls from many threads share one connection and may be in flight at once.
    Every failure is a ``HalError``: a lost connection is ``UNAVAILABLE`` and a malformed answer
    ``INTERNAL``; only a backend's own untyped exception arrives as :class:`UntypedRemoteError`.
    """

    def __init__(self, address: Address | str, token: str) -> None:
        addr = Address.parse(address) if isinstance(address, str) else address
        try:
            self._sock = _connect(addr)
            self._sock.settimeout(HANDSHAKE_TIMEOUT_S)
            _send(self._sock, {"hello": {"protocol": PROTOCOL, "major": MAJOR, "minor": MINOR,
                                         "token": token}})  # fmt: skip
            answer = _recv(self._sock) or {}
            self._sock.settimeout(None)
        except (OSError, ProtocolError) as e:
            raise HalError(Code.UNAVAILABLE, f"can't reach the HAL server at {addr}: {e}") from e
        if "hello" not in answer:
            self._sock.close()
            raise HalError(Code.UNAVAILABLE, f"HAL server refused: {answer.get('refused', answer)}")
        self.server_version = (answer["hello"].get("major"), answer["hello"].get("minor"))
        self._ids = itertools.count(1)
        self._calls: dict[int, _Call] = {}
        self._lock = threading.Lock()
        self._write = threading.Lock()
        self._lost: str | None = None
        self._closed = False
        self._reader = threading.Thread(target=self._read, daemon=True)
        self._reader.start()

    def _read(self) -> None:
        reason = "connection closed by the server"
        try:
            while True:
                msg = _recv(self._sock)
                if msg is None:
                    break
                mid = msg.get("id")
                with self._lock:
                    pending = self._calls.pop(mid, None) if isinstance(mid, int) else None
                if pending is not None:
                    pending.reply = msg
                    pending.done.set()
        except (OSError, ProtocolError) as e:
            reason = f"connection lost: {e}"
        with self._lock:
            self._lost = reason
            calls, self._calls = self._calls, {}
        for c in calls.values():
            c.done.set()

    def call(self, op: str, **args: Any) -> Any:
        """One operation; its decoded result."""
        c = _Call()
        with self._lock:
            if self._lost is not None:
                raise HalError(Code.UNAVAILABLE, f"HAL server: {self._lost}")
            mid = next(self._ids)
            self._calls[mid] = c
        try:
            payload = {k: encode(v, self._encode_hook) for k, v in args.items()}
            with self._write:
                _send(self._sock, {"id": mid, "op": op, "args": payload})
        except (OSError, ProtocolError) as e:
            with self._lock:
                self._calls.pop(mid, None)
            raise HalError(Code.UNAVAILABLE, f"HAL server: {e}") from e
        c.done.wait()
        if c.reply is None:
            raise HalError(Code.UNAVAILABLE, f"HAL server: {self._lost}")
        return self._result(op, c.reply)

    def _result(self, op: str, reply: dict[str, Any]) -> Any:
        if "error" in reply:
            err = reply["error"]
            if isinstance(err, dict) and "untyped" in err:
                raise UntypedRemoteError(f"{op}: {err['untyped']}")
            try:
                raise HalError(Code(err["code"]), str(err["message"]))
            except (KeyError, TypeError, ValueError) as e:
                raise HalError(Code.INTERNAL, f"{op}: malformed error from the server") from e
        try:
            return decode(reply.get("result"), self._decode_hook)
        except ProtocolError as e:
            raise HalError(Code.INTERNAL, f"{op}: malformed answer from the server: {e}") from e

    def _encode_hook(self, v: Any) -> Any:
        if isinstance(v, RemoteEvent):
            if v._c is not self:
                raise HalError(Code.INVALID_ARGUMENT, "an event from another HAL connection")
            return {"$event": v.id}
        return NotImplemented

    def _decode_hook(self, tag: str, body: Any) -> Any:
        if tag == "$event":
            return RemotePendingOutput(RemoteEvent(self, _int(body)))
        return NotImplemented

    # The Backend protocol.
    def describe(self) -> Mapping[str, Any]:
        r: Mapping[str, Any] = self.call("describe")
        return r

    def metrics(self, since: float) -> Mapping[str, Any]:
        r: Mapping[str, Any] = self.call("metrics", since=since)
        return r

    def estimate(self, piece: Piece, plan: Plan) -> Estimate:
        return self._typed(self.call("estimate", piece=piece, plan=plan), Estimate, "estimate")

    def reserve(self, device: DeviceId, tier: str, nbytes: int, use: Use) -> Region:
        r = self.call("reserve", device=device, tier=tier, nbytes=nbytes, use=use)
        return self._typed(r, Region, "reserve")

    def release(self, region: Region) -> None:
        self.call("release", region=region)

    def compile(self, piece: Piece, plan: Plan, budget: Budget | None = None) -> CompileResult:
        r = self.call("compile", piece=piece, plan=plan, budget=budget)
        return self._typed(r, CompileResult, "compile")

    def load(self, exe: Executable, regions: Sequence[Region]) -> Loaded:
        return self._typed(self.call("load", exe=exe, regions=list(regions)), Loaded, "load")

    def unload(self, loaded: Loaded) -> None:
        self.call("unload", loaded=loaded)

    def destroy(self, exe: Executable) -> None:
        self.call("destroy", exe=exe)

    def run(
        self,
        loaded: Loaded,
        step: StepInput,
        blocks: Mapping[str, Any] | None = None,
        wait_for: Sequence[Event] = (),
    ) -> RemotePendingOutput:
        r = self.call("run", loaded=loaded, step=step, blocks=blocks, wait_for=list(wait_for))
        return self._typed(r, RemotePendingOutput, "run")

    def close(self) -> None:
        """Close the backend session on the server, then the connection."""
        if self._closed:
            return
        self._closed = True
        try:
            self.call("close")
        finally:
            with contextlib.suppress(OSError):
                self._sock.shutdown(socket.SHUT_RDWR)
            self._sock.close()
            self._reader.join(5)

    def fixture(self) -> dict[str, Any]:
        """The server's conformance fixture data (empty if it has none)."""
        r = self.call("fixture")
        if not isinstance(r, dict):
            raise HalError(Code.INTERNAL, "fixture: the server sent a non-mapping")
        return r

    @staticmethod
    def _typed(v: Any, cls: type[T], op: str) -> T:
        if not isinstance(v, cls):
            raise HalError(Code.INTERNAL, f"{op}: the server sent {type(v).__name__}, "
                           f"not {cls.__name__}")  # fmt: skip
        return v


def new_token() -> str:
    """A fresh 256-bit token."""
    return secrets.token_hex(32)


def spawn(fixture_spec: str) -> tuple[RemoteBackend, dict[str, Any], subprocess.Popen[str]]:
    """Start ``lamport hal-serve fixture_spec`` in a child process and connect to it: the
    backend runs isolated, and the fixture's data comes back over the socket. Returns the client,
    the fixture data and the process (which exits after the client's ``close``)."""
    token = new_token()
    proc = subprocess.Popen(
        [sys.executable, "-m", "lamport.cli", "hal-serve", fixture_spec, "--listen", "auto"],
        stdout=subprocess.PIPE,
        env={**os.environ, TOKEN_ENV: token},
        text=True,
    )
    assert proc.stdout is not None
    line = proc.stdout.readline().strip()
    if not line.startswith(LISTENING):
        proc.kill()
        proc.wait()
        raise HalError(Code.UNAVAILABLE, f"the HAL server didn't start ({line or 'no output'})")
    try:
        client = RemoteBackend(line.removeprefix(LISTENING), token)
        return client, client.fixture(), proc
    except BaseException:
        proc.kill()
        proc.wait()
        raise
