# 0006: llm-d integration and packaging

- **Status:** accepted, 2026-12-05; **superseded by 0009** the same day (no llm-d plugins: Q3-GPU failed N9).
- **Context** (verified from the llm-d-router source, docs and the issues cited below):
  - **Repo move:** the endpoint picker moved to `llm-d/llm-d-router`.
  - **Compile-time plugins only:** plugins are registered with `plugin.Register` before the runner starts. Out-of-process plugin proposals were closed "not planned" (llm-d-router #162 and #163, GIE #840).
  - **No panic isolation:** a plugin panic crashes the picker (#2105).
  - **Pluggable admission:** `Admitter`, `SaturationDetector`, `Filter`, `Scorer`, `DataProducer` and request/response hooks are all pluggable.
  - **Flow control off by default:** it is experimental (`featureGates: ["flowControl"]`).
  - **Built-ins overlap:** there is already a latency-SLO admitter, deadline ordering and a utilisation detector.
- **Decision:**
  1. Ship **`lamport-epp`**: llm-d-router's runner plus Lamport's plugins, registered as Beta. One release per llm-d-router minor, tested in the compatibility matrix.
  2. Ship the **Go module** with `lamport.RegisterAll()` for operators who build their own picker.
  3. **Admission through an `Admitter`** (works without flow control). The `SaturationDetector` is optional, for flow-control users.
  4. Every plugin entry point **recovers panics** and falls back to a neutral result.
  5. **Upstream track:** propose a table-driven predictor (cost model + simulator tables) that llm-d's built-in SLO plugins can use. Keep in Lamport only what upstream doesn't take, to reduce the custom-image burden over time.
- **Revisit if:** llm-d adds out-of-process plugins; upstream accepts the predictor; or the llm-d-router plugin interfaces change major version.
