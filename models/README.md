# Model configs

Hugging Face `config.json` files pinned to exact revisions, so specs and tests are reproducible
without network access. Each directory name is the model name used by Lamport.

| Name | Repository | Revision | Checkpoint `total_size` (bytes) |
|---|---|---|---|
| `llama-3.1-8b` | `unsloth/Meta-Llama-3.1-8B-Instruct` (mirror of `meta-llama/Llama-3.1-8B-Instruct`) | `a2856192dd7c25b842431f39c179a6c2c2f627d1` | 16,060,522,496 |
| `llama-3.2-1b` | `unsloth/Llama-3.2-1B-Instruct` (mirror of `meta-llama/Llama-3.2-1B-Instruct`, gated; tied embeddings; a speculative-decoding draft for Llama 3.1/3.3) | `5a8abab4a5d6f164389b1079fb721cfab8d7126c` | — (one `model.safetensors`, no index; 1,235,814,400 elements in its header) |
| `llama-3.2-3b` | `unsloth/Llama-3.2-3B-Instruct` (mirror of `meta-llama/Llama-3.2-3B-Instruct`, gated; tied embeddings; as 1B) | `006f5dcd1393c3add266de40994ba96225e9689d` | 6,425,499,648 |
| `llama-3.1-70b` | `unsloth/Meta-Llama-3.1-70B-Instruct` (mirror of `meta-llama/Llama-3.1-70B-Instruct`) | `1fdd0a465a29664d155aee8a9f77c55a65cc8d5f` | 141,107,412,992 |
| `qwen3-0.6b-base` | `Qwen/Qwen3-0.6B-Base` (tied embeddings) | `da87bfb608c14b7cf20ba1ce41287e8de496c0cd` | 1,192,099,840 |
| `qwen3-30b-a3b` | `Qwen/Qwen3-30B-A3B` | `ad44e777bcd18fa416d9da3bd8f70d33ebb85d39` | 61,064,245,248 |
| `qwen3-32b` | `Qwen/Qwen3-32B` | `9216db5781bf21249d130ec9da846c4624c16137` | 65,524,246,528 |
| `qwen3-235b-a22b` | `Qwen/Qwen3-235B-A22B-Instruct-2507` (`qwen3_moe`; Qwen3-30B-A3B's architecture at 94 layers, hidden 4096, 64 query / 4 KV heads, 128 experts top 8) | `ac9c66cc9b46af7306746a9250f23d47083d689e` | 470,187,269,120 |
| `deepseek-v3` | `deepseek-ai/DeepSeek-V3` | `e815299b0bcbac849fa540c768ef21845365c9eb` | 1,369,062,772,000 |
| `llama-3.1-405b` | `NousResearch/Hermes-3-Llama-3.1-405B` (fine-tune with Llama-3.1-405B's architecture; Meta's repository is gated) | `b9fe8ede1f5075f171b2c0a235e20ae4aba33767` | 811,706,777,600 |
| `mistral-7b-v0.1` | `mistralai/Mistral-7B-v0.1` (4,096-token sliding window on every layer) | `27d67f1b5f57dc0953326b2601d68371d40ea8da` | 14,483,464,192 |
| `phi-3-mini-4k` | [`microsoft/Phi-3-mini-4k-instruct`](https://huggingface.co/microsoft/Phi-3-mini-4k-instruct/tree/f39ac1d28e925b323eae81227eaba4464caced4e) (`phi3`, 32 query and 32 KV heads) | `f39ac1d28e925b323eae81227eaba4464caced4e` | 7,642,159,104 |
| `phi-3-medium-4k` | [`microsoft/Phi-3-medium-4k-instruct`](https://huggingface.co/microsoft/Phi-3-medium-4k-instruct/tree/48d87cd5e0523b430d77e93becd3655cd6897230) (`phi3`, 40 query and 10 KV heads) | `48d87cd5e0523b430d77e93becd3655cd6897230` | 27,920,476,160 |
| `phi-4` | [`microsoft/phi-4`](https://huggingface.co/microsoft/phi-4/tree/2db69c1c3e91a05d2c64a3185acfbaf36f744e25) (`phi3`, full attention) | `2db69c1c3e91a05d2c64a3185acfbaf36f744e25` | 29,319,014,400 |
| `phi-4-mini` | [`microsoft/Phi-4-mini-instruct`](https://huggingface.co/microsoft/Phi-4-mini-instruct/tree/cfbefacb99257ffa30c83adab238a50856ac3083) (`phi3`, tied input and output weights) | `cfbefacb99257ffa30c83adab238a50856ac3083` | 7,672,043,520 |
| `gpt-oss-20b` | `openai/gpt-oss-20b` (`gpt_oss`; MXFP4 experts, BF16 elsewhere; 128-token windows on alternate layers) | `6cee5e81ee83917806bbde320786a8fb61efebee` | 13,761,264,768 |
| `gpt-oss-120b` | `openai/gpt-oss-120b` (as above, 128 experts) | `b5c939de8f754692c1647ca79fbf85e8c1e70f8a` | 65,248,815,744 |
| `deepseek-v3.2` | `deepseek-ai/DeepSeek-V3.2` (`deepseek_v32`; DeepSeek Sparse Attention: V3 plus a lightning indexer) | `a7e62ac04ecb2c0a54d736dc46601c5606cf10a6` | 1,370,793,842,752 |
| `llama-4-scout` | `unsloth/Llama-4-Scout-17B-16E-Instruct` (mirror of `meta-llama/Llama-4-Scout-17B-16E-Instruct`, gated; `llama4`, 16 experts, 8,192-token chunked attention on 3 of 4 layers) | `afd8e498c87bda51c7ea8ec68ea2f7c066e6340b` | 217,283,587,072 |
| `llama-4-maverick` | `unsloth/Llama-4-Maverick-17B-128E-Instruct` (mirror of `meta-llama/Llama-4-Maverick-17B-128E-Instruct`, gated; 128 experts on alternate layers) | `86c5ecb6f2fbddf604c60120125fb202e09f2556` | 803,167,562,752 |
| `qwen3-next-80b-a3b` | `Qwen/Qwen3-Next-80B-A3B-Instruct` (`qwen3_next`; Gated DeltaNet on 36 of 48 layers, gated attention on the rest, 512 experts, one MTP layer) | `9c7f2fbe84465e40164a94cc16cd30b6999b0cc7` | 162,649,725,440 |
| `qwen3.5-4b` | `Qwen/Qwen3.5-4B` (`qwen3_5`; multimodal dense hybrid, Gated DeltaNet on 24 of 32 layers, gated attention on the rest, tied embeddings, one dense MTP layer) | `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a` | 9,319,737,856 |
| `qwen3.5-27b` | `Qwen/Qwen3.5-27B` (`qwen3_5`; multimodal dense hybrid, Gated DeltaNet on 48 of 64 layers, gated attention on the rest, one dense MTP layer) | `81a287ca484a5e71148f5beb7f367bb5286d70f9` | 55,562,872,800 |
| `qwen3.5-35b-a3b` | `Qwen/Qwen3.5-35B-A3B` (`qwen3_5_moe`; multimodal MoE hybrid, Gated DeltaNet on 30 of 40 layers, 256 experts + gated shared expert, one MTP layer) | `2508b2437e382c605eb0fc52b83f5545960f6b4a` | 71,903,655,008 |
| `qwen3.5-397b-a17b` | `Qwen/Qwen3.5-397B-A17B` (`qwen3_5_moe`; multimodal MoE hybrid, Gated DeltaNet on 45 of 60 layers, 512 experts + gated shared expert, one MTP layer) | `8472618112abcbd45acbcdc58436aff4233c23f7` | 806,795,875,168 |
| `qwen3.6-27b` | `Qwen/Qwen3.6-27B` (`qwen3_5`; Qwen3.5-27B's architecture and shapes with new weights, every tensor BF16) | `1cda14dd71a3f47115850eb790f416f165da1cb5` | 55,562,855,904 |
| `qwen3.6-35b-a3b` | `Qwen/Qwen3.6-35B-A3B` (`qwen3_5_moe`; Qwen3.5-35B-A3B's architecture and shapes with new weights, every tensor BF16) | `345d467b117d1fd5eda9b879a5988de9ae5f47a7` | 71,903,645,408 |
| `gemma-2-9b` | `unsloth/gemma-2-9b-it` (mirror of `google/gemma-2-9b-it`, gated; `gemma2`, 4,096-token windows on alternate layers) | `fc7d4737cda11c3a19af2b722319e846670b4d89` | 18,483,411,968 |
| `gemma-2-27b` | `unsloth/gemma-2-27b-it` (mirror of `google/gemma-2-27b-it`, gated) | `c3d7bab17f14fbda4ad59f1dec764eb7562c7e55` | 54,454,256,640 |
| `gemma-3-1b` | `unsloth/gemma-3-1b-it` (mirror of `google/gemma-3-1b-it`, gated; `gemma3_text`, text only, 512-token windows on 5 of 6 layers) | `5b11413a10db4e486ef16a20101fd028f8f2499c` | — (one `model.safetensors`, no index; 999,885,952 elements in its header) |
| `gemma-3-4b` | `unsloth/gemma-3-4b-it` (mirror of `google/gemma-3-4b-it`, gated; `gemma3`, multimodal, 1,024-token windows on 5 of 6 layers) | `bf46152c47f5dd20b896357cb51abc4c03b8ee8c` | 8,600,158,944 |
| `gemma-3-27b` | `unsloth/gemma-3-27b-it` (mirror of `google/gemma-3-27b-it`, gated; as 4B) | `7a5a3053dbd5d1d58e48159e87b9df2fc545a49a` | 54,864,813,280 |
| `gemma-4-12b` | `google/gemma-4-12B-it` (`gemma4_unified`; encoder-free multimodal, dense, 1,024-token windows on 40 of 48 layers) | `43c9d014b231474fa7212dbb48a762566c2b255d` | — (one `model.safetensors`, no index; 11,959,730,224 elements in its header) |
| `gemma-4-26b-a4b` | `google/gemma-4-26B-A4B-it` (`gemma4`; multimodal, dense MLP beside 128 experts, top 8, on every layer; windows on 25 of 30) | `4d7ae4984b7db7de8f8457170b3f1a419ee76d52` | 51,611,872,412 |
| `gemma-4-31b` | `google/gemma-4-31B-it` (`gemma4`; multimodal, dense, windows on 50 of 60 layers) | `842da3794eaa0b77d5f08bae87a17459d91ff475` | 62,546,177,752 |
| `kimi-k2` | `moonshotai/Kimi-K2-Instruct` (`kimi_k2`, DeepseekV3ForCausalLM; 1.03T parameters) | `fd1984e2b7a3350dbf7305fe73a4ede25c14de50` | 1,029,173,256,720 |
| `nemotron-nano-9b-v2` | `nvidia/NVIDIA-Nemotron-Nano-9B-v2` (`nemotron_h`; Mamba-2 hybrid, one mixer per layer: 27 Mamba-2, 4 GQA attention and 25 non-gated relu² MLP layers) | `6533e8de2c68e4536bf7c411d7a3ce5734111476` | 17,776,454,656 |
| `nemotron-3-nano-30b-a3b` | `nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16` (`nemotron_h`; Mamba-2 / MoE hybrid, one mixer per layer: 23 Mamba-2, 6 GQA attention and 23 MoE layers of 128 non-gated relu² experts, 6 per token, plus one shared expert) | `bf77c3174f68ad409e1c2aa60daeb46e32d1c606` | 63,155,886,464 (`total_parameters` 31,577,937,344; the shard headers also store the 23 `e_score_correction_bias` buffers of 128, which are not parameters) |
| `glm-4.5` | `zai-org/GLM-4.5` (`glm4_moe`; 92 layers: 3 dense + 89 MoE with 160 routed + 1 shared expert, QKV bias, QK norm, 1 MTP layer) | `cbb2c7cfb52fa128a9660cb1a7a78e017899e115` | 358,337,791,296 (elements) |
| `glm-4.5-air` | `zai-org/GLM-4.5-Air` (`glm4_moe`; 46 layers: 1 dense + 45 MoE with 128 routed + 1 shared expert, QKV bias, no QK norm, 1 MTP layer) | `a24ceef6ce4f3536971efe9b778bdaa1bab18daa` | 110,468,824,832 (elements) |
| `glm-4.7` | `zai-org/GLM-4.7` (`glm4_moe`; GLM-4.5 architecture at 202,752 context, 1 MTP layer) | `602d01efcdd332c5238ca4bcede555defbe83eb7` | 358,337,791,296 (elements) |
| `glm-4.7-flash` | `zai-org/GLM-4.7-Flash` (`glm4_moe_lite`; MLA with 20 query heads, 47 layers: 1 dense + 46 MoE with 64 routed + 1 shared expert, 1 MTP layer) | `7dd20894a642a0aa287e9827cb1a1f7f91386b67` | 31,221,488,576 (elements) |

For Qwen3-0.6B-Base the [single file](https://huggingface.co/Qwen/Qwen3-0.6B-Base/blob/da87bfb608c14b7cf20ba1ce41287e8de496c0cd/model.safetensors)
holds 310 BF16 tensors. Their byte ranges sum to 1,192,135,096 file bytes less the 8-byte
length and 35,248-byte header. For sharded checkpoints, `total_size` comes from
each revision's `model.safetensors.index.json`. The tests in
`crates/lamport-core/tests/models.rs` check the specs against it exactly. The Llama 4 checkpoints also hold the vision encoder and projector (871,932,416 elements, summed from the safetensors headers), which Lamport does not model; the tests add them to the language model's count. The multimodal Gemma 3 checkpoints hold a SigLIP vision tower (416,866,032 elements) and a projector (`1152 × hidden + 1152`: 2,950,272 for 4B, 6,194,304 for 27B). These are modelled (`vision_params`, #8): with them the checkpoints match exactly, plans count their memory on the first stage, and workloads with `images_per_request` pay for encoding. Llama 4's vision encoder is not yet modelled, so its plans don't reserve its 1.74 GB (BF16) or count image encoding. The multimodal Qwen3.5 checkpoints also hold a dynamic-resolution ViT and 2×2 spatial merger (333,514,240 elements for 4B, 460,730,096 for 27B, 446,571,248 for 35B-A3B, and 456,010,480 for 397B-A17B, summed from the safetensors headers) and store each Gated DeltaNet layer's `A_log` and `norm.weight` in FP32 (Qwen3.6 stores them in BF16, with the same vision elements as the matching Qwen3.5); the tests account for both and match every checkpoint's `total_size` to the byte, while Qwen3.5's dynamic-resolution vision encoder (~0.67–0.92 GB BF16) is not yet modelled.

Gemma 4's full-attention layers (`attention_k_eq_v`) ship no value projection: the key is reused as the value. vLLM loads the key weights into both halves of its fused QKV projection and caches K and V separately (`vllm/model_executor/models/gemma4.py`), so Lamport costs those layers as ordinary GQA, counting the duplicated projection (110,100,480 elements for 31B, 14,417,920 for 26B-A4B, 15,728,640 for 12B) and both halves of the cache. The checkpoints also store one `layer_scalar` per layer. With those two terms the language model matches the safetensors headers to the element; the vision tower and multimodal embedders (575,743,536 elements for 31B, 572,794,416 for 26B-A4B, 52,379,904 for 12B) are not modelled.

The GLM-4 MoE checkpoints (`glm4_moe` and `glm4_moe_lite`) report element counts in `model.safetensors.index.json` `total_size` (matching the Hugging Face safetensors totals: all tensors BF16 except each MoE and MTP layer's router `e_score_correction_bias` in FP32). As in DeepSeek-V3, the MTP layer stores its own copies of `embed_tokens` and `shared_head.head` (`2 × vocab × hidden`) that serving engines share with the main model; adding those to `total_params + mtp_params` matches every checkpoint to 0 elements.

The four Phi checkpoints use the text-only `phi3` decoder. Their indexes store two bytes per
element. [Phi3Attention and Phi3MLP](https://github.com/huggingface/transformers/blob/v4.57.1/src/transformers/models/phi3/modeling_phi3.py)
concatenate Q/K/V and gate/up rows respectively. The decoder uses the configured attention
window on every layer when present. Only Phi-4 Mini shares its input and output weights
among these four. The Phi-3 Mini 4K config has LF line endings here in place of CRLF.

The config files are model metadata only (no weights). The models themselves are under their own
licences (Llama 3.1 and Llama 4 Community Licenses, the Gemma Terms of Use, Apache-2.0 for Qwen3, Mistral and gpt-oss, MIT for the Phi models, the DeepSeek model licence, a modified MIT licence for Kimi-K2, the NVIDIA Open Model License for Nemotron Nano v2, MIT for GLM-4.5/4.7).
