# Lamport

The memory-aware planning and orchestration layer for LLM inference.

Lamport sits under vLLM and SGLang. It decides **what lives where**: weights and KV cache across memory tiers, the model split across devices, and the sync patterns between them. It also keeps those decisions right at runtime as context length and load change. It works on GPUs and, through a small hook API, on memory-centric accelerators.

Lamport never compiles, never writes kernels and never changes model outputs.

Status: design phase. See [docs/architecture.md](docs/architecture.md) and [docs/requirements.md](docs/requirements.md).

License: Apache 2.0.
