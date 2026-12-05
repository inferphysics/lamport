# Lamport HAL specification

Version 0.2 (draft), 2026-12-05. Fixes the first review's F20 and F21, and the second review's R2-21 and R2-23.

- **Status:** a Python reference spec with a full semantic model. The C ABI (PJRT-style) is **frozen only after the first vendor pilot**. Until then, the Python spec and conformance tests are normative.

## 1. Purpose and levels

The HAL is how Lamport talks to a hardware backend that isn't driven through vLLM/SGLang: our GPU validation backend, the simulator, and vendor runtimes.

| Level | A vendor gains | A vendor implements | Typical effort |
|---|---|---|---|
| **L0** | Pre-silicon and customer sizing; the vendor-neutral plan export (§7); validation of predictions | `describe`, `metrics`; `estimate` optional (may return `Unavailable`) | ≤ 1 engineer-week |
| **L1** | Lamport-planned tier budgets applied by their compiler (as hints with a reported result) | + `reserve`/`release`, `compile`, `load`/`run` | depends on their compiler; scoped in the pilot |
| **L2** | *Dropped by decision 0009* (Q3-HAL: runtime moves gain 1.00–1.06×). Reopened only by a pre-registered test that passes | — | — |

**Vendor execution story (F20):**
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
    # L2
    def move(self, blocks: list[BlockMove], priority: Priority, deadline: Timestamp | None,
             wait_for: list[Event]) -> Event: ...
        # BlockMove = (src_device, src_region, src_offset, dst_device, dst_region, dst_offset, nbytes)
    def collective(self, op: CollectiveOp, group: list[DeviceId], buf: list[BufRef],
                   wait_for: list[Event]) -> Event: ...
    def migrate(self, from_plan: Plan, to_plan: Plan) -> Event: ...   # semantics TBD after the first pilot
```

**Counting honestly:** 12 calls in 9 groups:
- L0: `describe`, `metrics`, `estimate`;
- L1: `reserve`, `release`, `compile`, `load`, `run`;
- L2: `move`, `collective`, `migrate`.

The infrastructure (`open`/`close`, `destroy` per object type, event `wait`/`poll`/`cancel`, error access) is listed separately in §5. A5 limits the **operations a vendor must implement per level**: L0 = 2 (+1 optional), L1 = +5, L2 = +3.

**`estimate` at L0 is optional.** Static-compile chips may not be able to estimate without compiling for hours, so `estimate` may return `Unavailable`. Lamport then uses the machine file and calibration.

## 4. Semantics

**Ordering:**
- Every async op takes `wait_for` events and starts only after they complete. There is no implicit ordering between ops.
- A `run` that reads blocks must list the events of the moves that wrote them.

**Deadlines and priority:**
- `move` accepts a priority (`demand`, `prefetch`, `best_effort`) and an optional deadline.
- A backend may defer best-effort moves to free slots (static-schedule chips). The completion `Event` reports the actual start and end times.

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

**`migrate`:** what is drained and what happens to in-flight KV are **to be defined with the first pilot**. Until then, `migrate` is reserved, and plan changes on HAL backends use drain + reload.

**Capabilities** (in `describe`):
- `hal_level`;
- `page_tokens` per tier;
- `min_move_bytes`;
- `decode_from_host`;
- `shape_buckets`;
- `weights_bound_to_compute`;
- `supports_block_table`;
- `move_windows`.

## 5. Versioning and ABI (after the pilot)
- C header `lamport_hal.h`, modelled on PJRT:
  - opaque handles;
  - `struct_size` as the first field of every argument struct;
  - a `major.minor` version handshake at `open`;
  - an extension chain for optional features.
- Compatibility: a minor version adds fields or extensions only; a major version is supported alongside the previous one for ≥ 2 releases.
- **Out-of-process mode:** the same operations over a local socket (gRPC), for isolation (`security.md`).

## 6. Conformance tests
- Every operation's contract, including errors.
- Ordering: moves with and without `wait_for`.
- Concurrency: parallel moves and runs on distinct objects.
- Cancellation, timeouts and failure propagation through event chains.
- Lifetimes: releasing an in-use region fails; destroy after wait.
- Budget reporting: `bytes_used` within the reported budget or `Infeasible`.
- Level checks: an L0 backend passes all L0 tests and rejects L1 calls with `Unavailable`.

## 7. Vendor-neutral plan export (R2-21)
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
