# 0001: Programming languages per module

- **Status:** accepted 2026-12-05; **partly superseded by 0002** (engine policies in Python, llm-d scorer in Go, no Rust endpoint picker, WebAssembly deferred, C ABI frozen after the pilot).
- **Context:** Lamport needs < 10 s plan search on 10⁵–10⁷ evaluations, < 1 ms router overhead at ≥ 10k requests/s, < 100 µs per engine step, and a stable interface vendors can implement.
- **Options:** Python + NumPy; Rust; C++; Go; Julia/Numba.
- **Evidence:** Python planners and simulators take minutes to hours (Vidur, LLMCompass, APEX). LLM routers in SGLang, vLLM, Dynamo and TGI are Rust. Measured p99 added latency: Rust ~0.7 ms, Go ~4.5 ms, Python ~258 ms (vendor benchmark). Vendor runtime interfaces use versioned C ABIs (PJRT, ONNX Runtime, Neuron).
- **Decision:**
  - Rust for the core, router, controller and endpoint picker;
  - a C ABI HAL modelled on PJRT;
  - thin Python shims for the engines and the user API;
  - FlashInfer/Triton for kernels, CUDA C++/CuTe for the zero-copy experiment.
  - Full table: `architecture.md` §8a.
- **Confirming benchmarks:**
  - cost kernel, NumPy vs Rust;
  - router at 10k requests/s with 5k streams;
  - plugin step overhead;
  - tokenization at 32k–128k tokens;
  - DMA vs copy kernel.
- **Revisit if:** any confirming benchmark misses its target, or the engines adopt a different plugin language.
