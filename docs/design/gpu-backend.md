# GPU reference backend (HAL mode)

Status: draft, 2026-12-05.

## 1. Purpose and limits
The GPU backend exists for three reasons:
1. **Validation:** run plans exactly as specified, to measure cost-model error (N4).
2. **Demonstration:** show HAL level L2 on hardware everyone has, including **streaming decode from host memory**, which vLLM/SGLang can't do for dense attention today.
3. **Reference:** a worked example of the HAL for vendors, used by the conformance tests.

**It is not a serving engine.** Users serve with vLLM/SGLang (engine mode). If streaming decode proves valuable, the path to users is the upstream RFC to the engines, not growing this backend.

**Size budget:** about 3–4k lines of Python plus kernels reused from libraries.

## 2. Scope

| In scope | Out of scope |
|---|---|
| Llama-family dense GQA (v0.2); MLA/MoE later only if needed for validation | Broad model coverage |
| Decode with simple continuous batching; chunked prefill | Speculative decoding, LoRA, structured output |
| Greedy and top-p sampling | Full sampling parameter set |
| Tiers: GPU memory, pinned host memory, NVMe (through host) | GPUDirect Storage in v0.2 |
| TP within a node (torch.distributed, NCCL/RCCL); PP for validation | Multi-node |
| bf16 / fp8 weights as given | Choosing quantization |
| Minimal HTTP server so the Lamport router can drive it | Production API features |

## 3. How decode reads KV from host memory

Two options, both behind the same `run()` call:

| Option | How | Pros | Cons |
|---|---|---|---|
| **A. Copy-then-compute, per layer** (v0.2 default) | On a separate CUDA stream, copy layer `l+k`'s host KV blocks into a GPU staging buffer while layer `l` computes; then a standard paged decode kernel (FlashInfer) runs on GPU blocks | Reuses proven kernels; overlap measurable | Staging memory; bounded by PCIe bandwidth |
| **B. Zero-copy reads** (experiment) | Attention kernel (Triton) reads pinned host memory directly through unified addressing, for the slow-tier part, and merges with the GPU part (split-softmax merge) | No staging; finer-grained | New kernel; PCIe efficiency for small reads is uncertain |

Both use Lamport's block table. Fast-tier blocks and slow-tier blocks are kept in separate lists per request, and attention merges the partial results (log-sum-exp merge, numerically equivalent to full attention up to floating-point rounding).

## 4. Components
```
backends/gpu/
  hal.py        HAL calls (describe, reserve, release, compile, load, run, move_async, collective, migrate, metrics)
  memory.py     region allocator per tier (GPU, pinned host, NVMe files); block pools
  model.py      minimal Llama forward (weights via safetensors; reuses FlashInfer / PyTorch SDPA)
  stream.py     copy streams, events, per-layer prefetch pipeline
  batcher.py    continuous batching + chunked prefill (used by lamport-worker)
  server.py     minimal OpenAI-compatible endpoint for the router
```
`compile()` on GPUs = choose kernels and capture CUDA graphs per shape bucket. It returns bytes used per tier, so the same contract as vendors is exercised.

## 5. Acceptance (v0.2)
- Llama-3.1-8B on one GPU with KV over GPU + host: TPOT matches the cost model within 15%.
- Streaming decode at ≥ 32k context: ≥ 1.3× tokens/s per user vs vLLM with CPU offload at the same latency target, or ≥ 30% less GPU memory (N9).
- ≥ 80% of copy time hidden behind compute where the model predicts it (N8).
- Outputs match an unmodified PyTorch reference within bf16 tolerance.
- Passes the HAL conformance tests.
