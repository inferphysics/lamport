# 0010: HAL out-of-process wire protocol: length-prefixed JSON over a local socket

- **Status:** accepted, 2026-12-08. Implements `hal.md` §5's out-of-process mode (#15). Replaces "gRPC" in that section until the C ABI is frozen after the first vendor pilot.
- **Context:** a vendor backend may run in its own process, isolated from Lamport (`security.md` §6). The calls are the L0/L1 operations of `python/lamport/hal/api.py`. They carry control data only: machine documents, plans, budgets, handles, events and small step inputs and outputs. Tensors stay in the vendor's runtime. Lamport has no runtime dependencies (`pyproject.toml`: `dependencies = []`).

## Options

| Option | Evidence | Verdict |
|---|---|---|
| **Length-prefixed JSON over a Unix socket, or loopback TCP where Unix sockets don't exist** | Standard library only, on every platform we ship wheels for (Python on Windows has no `AF_UNIX`). Messages are small control messages, so JSON's cost doesn't matter. Any vendor language can implement it in a few hundred lines | **Chosen** |
| gRPC + protobuf | The usual RPC stack, with generated stubs. It adds `grpcio` and `protobuf` (tens of MB of native wheels) as Lamport's first runtime dependencies, for a protocol that is only a draft until the C ABI freezes | Rejected for now; reconsider when the C ABI freezes |
| `multiprocessing.connection` | Standard library, but it sends pickles: a malicious backend could run code in Lamport, which defeats the isolation | Rejected |
| JSON-RPC 2.0 over HTTP | Needs an HTTP server and client (or a dependency), with no benefit on one local connection | Rejected |

## Protocol (version 0.1)
The full rules are in `python/lamport/hal/remote.py`'s module docstring:
- **Framing:** a 4-byte big-endian length, then UTF-8 JSON; frames over 16 MiB are refused.
- **Handshake:** the protocol name, a major/minor version and a token. Tokens are compared in constant time, and a different major version is refused.
- **Calls:** carry ids, and one connection can have several in flight, so many threads can share it (the conformance suite's concurrency check needs this).
- **Tagged values:** device ids, handles, mappings keyed by `(device, tier)`, and non-finite floats.
- **Untyped errors:** an exception from the backend that isn't a `HalError` reaches the client as `UntypedRemoteError`, not as a typed error. So the "typed errors" conformance check still catches a backend that raises untyped exceptions.

## Security
- **Local only:** both ends refuse non-loopback addresses.
- **Unix socket:** created owner-only (`umask 0o177`), in a fresh `0700` directory with `--listen auto`.
- **Token:** required on every transport, since loopback TCP is reachable by every local user. It is 256 bits from `secrets`, passed in `LAMPORT_HAL_TOKEN` or written to a `0600` token file.
- **Parsing:** strict and bounded. The client treats every answer as untrusted: anything malformed becomes `HalError(INTERNAL)`, never a crash or a wrong type.
- **Server load:** at most 256 calls in flight per connection. Unknown operations and missing arguments are `INVALID_ARGUMENT`.

## Consequences
- `lamport hal-serve FIXTURE --listen ADDRESS` serves any backend.
- `lamport hal-conformance FIXTURE --remote` runs the suite through the socket against the backend in a child process.
- `lamport hal-conformance --connect ADDRESS` runs it against a running server.
- The reference backend passes at L0 and L1 through the socket, and every deliberately broken backend is still caught there (`tests/python/test_hal.py`).
- **Revisit if:** the C ABI freezes and vendors ask for generated stubs, or a step's payload grows beyond control data.
