# GPU validation backend (HAL mode)

Version 2, 2026-12-05. Fixes review findings F2, F22 and F24 (contradiction 3).

## 1. Purpose and limits
- **What it is.** A **validation executor**, not a serving engine. Users serve with vLLM/SGLang.
- **Its three jobs:**
  1. **Validate the cost model:** run plans exactly as specified on real GPUs and measure the error (N4).
  2. **Reference HAL implementation:** a worked example for vendors and the conformance tests.
  3. **Streaming decode** where physics allows: NVLink-C2C (GH200/GB200) and sparse attention (`cost-model.md` §7). On PCIe GPUs it measures the bound and doesn't claim streaming gains. (Runtime capacity tiering was dropped by decision 0009.)
- **Scope:** a decode and prefill executor with static or simple batching. There is no OpenAI server; the validation harness drives it directly. Continuous batching, sampling options and API serving stay in the engines.
- **Size budget:** ≤ 4k lines plus reused kernels.

## 2. Scope

| In | Out |
|---|---|
| Llama dense GQA; one MoE model (for MoE validation) | broad model coverage |
| Decode and chunked prefill steps driven by the harness | continuous batching server, OpenAI API |
| Tiers: HBM, pinned host (PCIe or C2C), NVMe via host | GPUDirect Storage (v0.3) |
| TP within a node (NCCL/RCCL); PP for validation | multi-node |
| Greedy sampling | other sampling |

## 3. Reading KV from host memory
- **Option A (default): copy, then compute, per layer.** `cudaMemcpyAsync` (DMA) of host blocks into a staging buffer, `k` layers ahead on a copy stream. Then FlashInfer paged decode (NVIDIA) or Triton/AITER (AMD) on the GPU part.
  - DMA is chosen on evidence: vLLM measured DMA ahead of a copy kernel on H100 for large blocks (83.4 vs 68.5 GB/s). That figure is above PCIe Gen5's ~64 GB/s per direction, so it is likely bidirectional aggregate or C2C; the source still has to be confirmed. DMA also doesn't take SMs from compute.
  - Lamport's own copy benchmark (decision 0001, benchmark 5) settles the per-direction numbers on our hardware.
  - KV blocks are laid out contiguously per layer so the copies are large.
- **Split attention with merge.** The GPU part and the staged host part each return their output and log-sum-exp. They are merged with FlashInfer `merge_state`, or a Triton merge kernel on AMD. The result equals full attention up to floating-point rounding.
- **Option B (v0.3 experiment, C2C only):** a zero-copy kernel in CUDA C++/CuTe, streaming host tiles through shared memory. The published evidence (DAK 2026) shows gains only with careful engineering, and naive zero-copy is > 20× slower on PCIe.

## 4. Components
```
python/lamport/backends/gpu/
  hal.py       HAL operations (hal.md), Python reference implementation
  memory.py    regions per device and tier; block pools (pinned host via cudaHostAlloc)
  model.py     minimal forward (safetensors weights), FlashInfer / Triton attention
  stream.py    copy streams, events, layer-ahead prefetch with deadlines
kernels/triton/merge.py   log-sum-exp merge for AMD
```
The block table and the batch state are in `lamport-core` (Rust), so the per-step CPU work is native.

## 5. Acceptance (v0.2)
- Cost-model error ≤ 15% for TPOT on Llama-3.1-8B and the MoE model, across HBM-only and HBM + host placements.
- **PCIe:** measured streamable bytes per step within 15% of the bound `X_max`. This confirms the physics behind N9's PCIe class.
- ≥ 80% of copy time hidden where the model predicts overlap (N8).
- Outputs match an unmodified PyTorch reference within bf16 tolerance.
- Passes HAL conformance at L2.
- **Streaming decode on GH200/GB200** (v0.3): meets N9's C2C class.
