# 0013: Each pipeline stage pays the engine's step overhead

- **Status:** accepted, 2026-12-13. Closes #83.
- **Context:** with one group in flight, `cost-model.md` §5's loop term sums the stage times, adds the hops and charges the engine's fixed step overhead `c0` (in `t_cpu`) once. Engines don't work that way. In vLLM v1 every pipeline-parallel rank is a separate worker: each runs its own `model_runner.execute_model` for every step, and ranks after the first wait on `irecv_tensor_dict` for the previous stage's output (`vllm/v1/worker/gpu_worker.py` and `vllm/v1/worker/gpu_model_runner.py` at v0.32.0). With one batch in flight, a token pays every stage's fixed overhead in series.

## Evidence

4× H100 SXM (NVLink), vLLM 0.32.0, Gemma-3-1B, 64 closed-loop clients on `workloads/azure-conv-2023.yaml`. Each configuration was run twice in mirrored order, 320 measured requests per run, no errors. Run summaries with exact flags: [`experiments/hardware/2026-12-13-h100.json`](../../experiments/hardware/2026-12-13-h100.json).

| Config | Measured mean TPOT | Predicted before | Predicted after |
|---|---|---|---|
| DP4 | 3.02–3.03 ms | 2.50 ms | 2.50 ms |
| TP4 | 5.11–5.19 ms | 3.61 ms | 3.61 ms |
| TP2 | 5.47–5.70 ms | 3.76 ms | 3.76 ms |
| TP1 | 5.88–6.15 ms | 2.80 ms | 2.80 ms |
| PP2 | 7.37–7.43 ms | 2.85 ms | **4.05 ms** |
| PP4 (even, or Lamport's 8/8/8/2 split) | 12.15–12.66 ms | 2.90 ms | **6.51 ms** |

A least-squares line through TP1, PP2 and PP4 gives about 2.2 ms per extra stage. Before, the model charged one hop, about 25 µs. The uneven 8/8/8/2 split measured the same as an even one, so stage balance isn't the cause; fixed cost per stage is.

## Options

| Option | Verdict |
|---|---|
| **Charge `c0` once per extra stage in engine mode (no new parameter)** | **Chosen.** It follows from how engines run stages, and uses the already-calibrated `c0`. It orders PP2 and PP4 below every TP and DP option, as measured. |
| Fit a separate per-stage overhead from the sweep | Rejected for now. One model on one engine version is too little to fit a parameter, and calibration fits only bandwidth, hop latency and `c0`. Reconsider with PP measurements on at least two more models or engines. |
| Stop searching PP on GPUs | Rejected: PP is still needed when a model doesn't fit otherwise, and multi-node deployments use it. |

## Decision

In engine mode, on machines whose `cost_kind` isn't `dataflow`, a plan with `pp > 1` pays `c_stage = c0`:
- `(pp − 1)` times in the one-group loop term;
- once per group in the per-stage bound (`G · (max_s t_stage + c_stage)`).

HAL mode and dataflow machines are unchanged. Implemented identically in `cost/step.rs` and `reference/costmodel.py`; the golden vectors `dense-pp-groups` (+6.1%) and `per-layer-placement` (+37%) are updated accordingly.

## Consequences

- PP stays in the search but no longer wins on these GPUs by mistake. For example, TP4 × PP2 for Llama-3.1-8B on 8× H100 PCIe moves from 6.65 to 7.15 ms. The plan there is TP4 × DP2 at 4.9 ms either way, because of decision 0012.
- **The term is still optimistic:** 1.2 ms charged against 2.2 ms measured per stage on H100.
- **Remaining error:** absolute TPOT is still low for small models, because the fixed step cost is under-calibrated (TP1 Gemma: 2.8 ms predicted, 6.0 ms measured). That's separate work, and so is TP1 being misordered against TP2 and TP4.
- Split pruning bounds don't include `c_stage`, so they stay valid lower bounds.
