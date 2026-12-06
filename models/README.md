# Model configs

Hugging Face `config.json` files pinned to exact revisions, so specs and tests are reproducible
without network access. Each directory name is the model name used by Lamport.

| Name | Repository | Revision | Checkpoint `total_size` (bytes) |
|---|---|---|---|
| `llama-3.1-8b` | `unsloth/Meta-Llama-3.1-8B-Instruct` (mirror of `meta-llama/Llama-3.1-8B-Instruct`) | `a2856192dd7c25b842431f39c179a6c2c2f627d1` | 16,060,522,496 |
| `llama-3.1-70b` | `unsloth/Meta-Llama-3.1-70B-Instruct` (mirror of `meta-llama/Llama-3.1-70B-Instruct`) | `1fdd0a465a29664d155aee8a9f77c55a65cc8d5f` | 141,107,412,992 |
| `qwen3-30b-a3b` | `Qwen/Qwen3-30B-A3B` | `ad44e777bcd18fa416d9da3bd8f70d33ebb85d39` | 61,064,245,248 |
| `deepseek-v3` | `deepseek-ai/DeepSeek-V3` | `e815299b0bcbac849fa540c768ef21845365c9eb` | 1,369,062,772,000 |
| `llama-3.1-405b` | `NousResearch/Hermes-3-Llama-3.1-405B` (fine-tune with Llama-3.1-405B's architecture; Meta's repository is gated) | `b9fe8ede1f5075f171b2c0a235e20ae4aba33767` | 811,706,777,600 |
| `mistral-7b-v0.1` | `mistralai/Mistral-7B-v0.1` (4,096-token sliding window on every layer) | `27d67f1b5f57dc0953326b2601d68371d40ea8da` | 14,483,464,192 |
| `gpt-oss-20b` | `openai/gpt-oss-20b` (`gpt_oss`; MXFP4 experts, BF16 elsewhere; 128-token windows on alternate layers) | `6cee5e81ee83917806bbde320786a8fb61efebee` | 13,761,264,768 |
| `gpt-oss-120b` | `openai/gpt-oss-120b` (as above, 128 experts) | `b5c939de8f754692c1647ca79fbf85e8c1e70f8a` | 65,248,815,744 |
| `deepseek-v3.2` | `deepseek-ai/DeepSeek-V3.2` (`deepseek_v32`; DeepSeek Sparse Attention: V3 plus a lightning indexer) | `a7e62ac04ecb2c0a54d736dc46601c5606cf10a6` | 1,370,793,842,752 |
| `kimi-k2` | `moonshotai/Kimi-K2-Instruct` (`kimi_k2`, DeepseekV3ForCausalLM; 1.03T parameters) | `fd1984e2b7a3350dbf7305fe73a4ede25c14de50` | 1,029,173,256,720 |

`total_size` is from each revision's `model.safetensors.index.json`. The tests in
`crates/lamport-core/tests/models.rs` check the specs against it exactly.

The config files are model metadata only (no weights). The models themselves are under their own
licences (Llama 3.1 Community License, Apache-2.0 for Qwen3, Mistral and gpt-oss, the DeepSeek model licence, a modified MIT licence for Kimi-K2).
