# Model configs

Hugging Face `config.json` files pinned to exact revisions, so specs and tests are reproducible
without network access. Each directory name is the model name used by Lamport.

| Name | Repository | Revision | Checkpoint `total_size` (bytes) |
|---|---|---|---|
| `llama-3.1-8b` | `unsloth/Meta-Llama-3.1-8B-Instruct` (mirror of `meta-llama/Llama-3.1-8B-Instruct`) | `a2856192dd7c25b842431f39c179a6c2c2f627d1` | 16,060,522,496 |
| `llama-3.1-70b` | `unsloth/Meta-Llama-3.1-70B-Instruct` (mirror of `meta-llama/Llama-3.1-70B-Instruct`) | `1fdd0a465a29664d155aee8a9f77c55a65cc8d5f` | 141,107,412,992 |
| `qwen3-30b-a3b` | `Qwen/Qwen3-30B-A3B` | `ad44e777bcd18fa416d9da3bd8f70d33ebb85d39` | 61,064,245,248 |
| `deepseek-v3` | `deepseek-ai/DeepSeek-V3` | `e815299b0bcbac849fa540c768ef21845365c9eb` | 1,369,062,772,000 |

`total_size` is from each revision's `model.safetensors.index.json`. The tests in
`crates/lamport-core/tests/models.rs` check the specs against it exactly.

The config files are model metadata only (no weights). The models themselves are under their own
licences (Llama 3.1 Community License, Apache-2.0 for Qwen3, the DeepSeek model licence).
