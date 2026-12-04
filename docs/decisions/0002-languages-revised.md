# 0002: Language choices revised after design review

- **Status:** accepted, 2026-12-05. Supersedes parts of 0001.
- **Context:** review findings F16, F17, F21, F22, F29.
  - Operators extend the llm-d scheduler with Go plugins and won't replace it.
  - Dynamo's Rust endpoint picker has no scorer hook.
  - vLLM upstream won't take cache policies whose logic is in a Rust wheel.
  - Freezing a C ABI before any vendor has used it risks freezing the wrong interface.
- **Decisions:**
  1. **Engine KV policies: pure Python**, written for upstream inclusion. Budget < 100 µs per scheduling step, measured. Native code only if that fails.
  2. **llm-d integration: a Go scorer/filter plugin** (~300 lines of table lookups), checked against the shared golden vectors. The "no Go" rule is reversed: adoption evidence beats language uniformity.
  3. **No Rust endpoint picker.** Dynamo integration waits for an upstream scoring hook, which we propose.
  4. **HAL: Python reference spec** (`hal.md`) with conformance tests. The C ABI is frozen after the first vendor pilot.
  5. **WebAssembly demo deferred** to after v0.2.
  6. **Unchanged:** Rust for `lamport-core` (cost model, planner, simulator, routing logic), the router and the controller; Python API and CLI; FlashInfer/Triton kernels.
- **Confirming benchmarks:**
  - engine policy step cost at 1M blocks and 128k requests (if it fails, the named native fallback is used);
  - Go plugin decision latency inside the llm-d scheduler;
  - cost kernel NumPy vs Rust;
  - DMA vs copy kernel per direction.
  - The router benchmark moves to v0.3 with the router.
- **Revisit if:** engine policy cost exceeds budget; llm-d changes its plugin model; Dynamo adds a scoring hook.
