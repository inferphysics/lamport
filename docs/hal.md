# Lamport HAL specification

Version 0.3 (draft), 2026-12-06. Version 0.3 adds the executable spec and the conformance suite, and reserves L2.

- **Status:** the C ABI (PJRT-style) is **frozen only after the first vendor pilot**. Until then the normative spec is executable:
  - the interface: `python/lamport/hal/api.py`;
  - a reference backend that implements L0 and L1 over a machine file: `python/lamport/hal/sim.py`;
  - the conformance suite (§6): `python/lamport/hal/conformance.py`, run with `lamport hal-conformance module:function`.

## 1. Purpose and levels

The HAL is how Lamport talks to a hardware backend that isn't driven through vLLM/SGLang: our GPU validation backend, the simulator, and vendor runtimes.

| Level | A vendor gains | A vendor implements | Typical effort |
|---|---|---|---|
| **L0** | Pre-silicon and customer sizing; the vendor-neutral plan export (§7); validation of predictions | `describe`, `metrics`; `estimate` optional (may return `Unavailable`) | ≤ 1 engineer-week |
| **L1** | Lamport-planned tier budgets applied by their compiler (as hints with a reported result) | + `reserve`/`release`, `compile`, `load`/`run` | depends on their compiler; scoped in the pilot |
| **L2** | *Dropped by decision 0009* (Q3-HAL: runtime moves gain 1.00–1.06×). Reopened only by a pre-registered test that passes | — | — |

**Vendor execution story:**
- The vendor keeps serving through **their own engine plugin** (e.g. their vLLM platform plugin).
- Lamport connects through the HAL from inside or beside that plugin.
- Lamport doesn't build engine ports for vendors, and doesn't promise SGLang support for HAL backends.

## 2. Object model

| Object | Meaning | Lifetime |
|---|---|---|
| `Backend` | one loaded backend library/session | `open` → `close` |
| `Device` | addressed by `DeviceId = (node, index)`; topology from `describe` | static |
| `Region` | memory reserved on one device and tier, for one use (weights / kv / scratch) | `reserve` → `release`; release fails while in use |
| `Executable` | compiled piece | `compile` → `destroy` |
| `Loaded` | executable resident on devices with bound regions | `load` → `unload` |
| `Event` | completion of an async op | created by the op → `destroy` after `wait`/`poll` |
| `BlockTable` | Lamport's logical KV blocks → (device, region, offset) | owned by Lamport; passed by reference to `run` |

## 3. Operations

```python
class Backend(Protocol):
    # L0
    def describe(self) -> MachineInfo: ...            # machine file, capabilities, devices, topology, hal_level, versions
    def metrics(self, since: Timestamp) -> Metrics: ...
    def estimate(self, what: Piece | Migration, plan: Plan) -> Estimate: ...   # no side effects
    # L1
    def reserve(self, device: DeviceId, tier: str, nbytes: int, use: Use) -> Region: ...
    def release(self, region: Region) -> None: ...
    def compile(self, piece: Piece, plan: Plan, budget: Budget) -> CompileResult: ...
        # result: ok | infeasible(reason); bytes_used per (device, tier); estimate; budget treated as a hint
    def load(self, exe: Executable, regions: list[Region]) -> Loaded: ...
    def run(self, loaded: Loaded, step: StepInput, blocks: BlockTable | None,
            wait_for: list[Event]) -> PendingOutput: ...
        # PendingOutput carries an Event; its StepOutput is readable only after the event completes
    # L2 (move, collective, migrate): reserved names; dropped by decision 0009
```

The exact signatures, return shapes and per-call errors are in `api.py`; this block is a summary.

**Counting honestly:** 8 calls:
- L0: `describe`, `metrics`, `estimate`;
- L1: `reserve`, `release`, `compile`, `load`, `run`.

The infrastructure (`close`, `unload`, `destroy` for executables and events, event `wait`/`poll`/`cancel`/`error`/`times`) is listed separately in §5. A5 limits the **operations a vendor must implement per level**: L0 = 2 (+1 optional), L1 = +5.

**`estimate` at L0 is optional.** Static-compile chips may not be able to estimate without compiling for hours, so `estimate` may return `Unavailable`. Lamport then uses the machine file and calibration.

## 4. Semantics

**Ordering:**
- Every async op (`run`) takes `wait_for` events and starts only after they all complete successfully. There is no implicit ordering between ops.
- A completed event reports its actual start and end times on the backend's monotonic clock.

**Thread safety:**
- All calls are thread-safe on distinct objects.
- Calls on the same `Loaded` are serialised by the caller.

**Errors:**
- Every call returns a typed error on failure: `InvalidArgument`, `ResourceExhausted`, `Infeasible`, `Unavailable`, `Internal`, `DeadlineExceeded`, `Cancelled`, with a message.
- Events carry errors, and a failed event fails all events that wait on it.

**Cancellation and timeouts:**
- Events can be cancelled. Cancellation is best-effort and reported in the event.
- `wait` takes a timeout.

**Budgets:**
- `compile` treats the budget as a **hint**.
- It must report whether the result fits, and the bytes actually used per device and tier. Lamport prunes infeasible plans.

**Plan changes** on HAL backends use drain + reload (`migrate` was dropped with L2).

**Capabilities** (in `describe`):
- `hal_level`;
- `page_tokens` per tier;
- `decode_from_host`;
- `shape_buckets`;
- `weights_bound_to_compute`;
- `supports_block_table`;
- (`min_move_bytes` and `move_windows` went with L2.)

## 5. Versioning and ABI (after the pilot)
- C header `lamport_hal.h`, modelled on PJRT:
  - opaque handles;
  - `struct_size` as the first field of every argument struct;
  - a `major.minor` version handshake at `open`;
  - an extension chain for optional features.
- Compatibility: a minor version adds fields or extensions only; a major version is supported alongside the previous one for ≥ 2 releases.
- **Out-of-process mode (implemented, decision 0010):** the same operations over a local socket, for isolation (`security.md` §6). The protocol is length-prefixed JSON over a Unix socket, or loopback TCP where Unix sockets are unavailable, with a version and token handshake. Its rules are in `python/lamport/hal/remote.py`.
  - `lamport hal-serve vendor_module:fixture --listen ADDRESS` serves a backend. The token comes from `LAMPORT_HAL_TOKEN` or is written to `--token-file`.
  - `remote.RemoteBackend(address, token)` is a client that implements `Backend`.
  - `lamport hal-conformance vendor_module:fixture --remote` runs the suite through the socket against the backend in a child process; `--connect ADDRESS` runs it against a running server.
  - The reference backend passes through the socket at L0 and L1.

## 6. Conformance tests
A vendor provides a **fixture**, a `module:function` returning:
- `backend`: an open backend;
- `piece`, `plan`: something that compiles and runs on it, or that `estimate` accepts;
- `step`: a valid `run` input;
- `held_step` and `release_step` (optional, together): `run` inputs. An event run with `held_step` stays pending until a `release_step` run is issued after it; `release_step` itself completes at once. They let the suite hold an event pending for exactly as long as a check needs, so the checks below don't depend on the host's speed or load (#470). The reference backend's are `{"hold": true}` and `{"release": true}`.
- `slow_step` (optional): a `run` input that takes at least about 1 s, used when the fixture has no `held_step`. Timed holds can still race on a heavily loaded host. Without either, the pending-event checks are reported as **skipped, not passed**. Without it, the pending-event checks are reported as **skipped, not passed**.

`lamport hal-conformance vendor_module:fixture -o results.json` runs 12 checks, in process or, with `--remote`, through the HAL socket (§5). A backend conforms at its level when none fails:

| Check | Rule |
|---|---|
| describe | `hal_level` 0 or 1; unique devices; the machine document passes `lamport check`, and its device count and HAL level match |
| metrics | counters are monotonic totals; timestamps don't go backwards |
| estimate | finite and positive, or `Unavailable`; no side effects |
| typed errors | failures are `HalError`s with a code, never other exceptions |
| level gates | an L0 backend rejects every L1 call with `Unavailable` |
| reserve/release | region contract; double release, zero bytes, unknown tier or use are `InvalidArgument`; beyond capacity is `ResourceExhausted`; after release the whole tier can be reserved (no leaks) |
| budget reporting | `bytes_used` names described devices and tiers; a budget equal to the unconstrained use fits; a tight budget either fits or is infeasible with a reason |
| lifetimes | releasing a bound region and destroying a loaded executable fail; events are destroyed once, after completion |
| pending output and timeouts | `result` before completion and destroying a pending event fail; `wait` with a timeout raises `DeadlineExceeded` |
| ordering | a step starts only after its `wait_for` events end, by the reported times |
| failure propagation | a cancelled step fails with `Cancelled`; a step waiting on it fails without running; its own dependency is unaffected |
| concurrency | runs on two loaded executables and reserve/release churn from four threads succeed, and accounting stays exact |

The reference backend passes at L0 and L1. The tests check that each kind of violation is caught by its check, using deliberately broken backends: releasing a bound region, ignoring `wait_for`, ignoring the budget, leaking capacity, untyped errors, and an L0 backend serving L1 calls.

## 7. Vendor-neutral plan export
Vendor compilers don't consume Shardy or DTensor. So Lamport defines an export any compiler team can map in a few hundred lines.

`lamport export --vendor-neutral plan.json` writes `plan-export-v1.json`:
- **devices and topology:** what the plan uses;
- **parallelism per level:** TP/PP/EP/DP degrees;
- **stage boundaries:** layer ranges per pipeline stage;
- **per-layer-group memory budgets:** bytes per tier for weights, KV and scratch;
- **expert placement and replication** (MoE);
- **KV page size and format per tier;**
- **the predicted step time per stage**, so the compiler team can compare it with their own.

**Implemented (v0.1):** `lamport_core::plan::PlanExport`, derived from the plan IR (`PlanIr`, `schemas/plan-v1.json`). The JSON Schema is `schemas/plan-export-v1.json`. Budgets are per device per layer, so a stage's total is the sum over its layer groups plus the head and embedding on the end stages; a test checks this against the cost model's capacity accounting.

For each public chip (Corsair, SN40L, Fractile), `design/export-translation-notes.md` maps the export onto that vendor's **documented** controls.
- The split, device count and compiled shapes map today.
- Per-tier memory budgets and KV layout have no public counterpart at any vendor, so they are advisory until a pilot.
