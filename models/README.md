# Model configs

Hugging Face `config.json` files pinned to exact revisions, so specs and tests are reproducible
without network access. Each directory name is the model name used by Lamport.

| Name | Repository | Revision | Checkpoint `total_size` (bytes) |
|---|---|---|---|
| `llama-3.1-8b` | `unsloth/Meta-Llama-3.1-8B-Instruct` (mirror of `meta-llama/Llama-3.1-8B-Instruct`) | `a2856192dd7c25b842431f39c179a6c2c2f627d1` | 16,060,522,496 |
| `llama-3.2-1b` | `unsloth/Llama-3.2-1B-Instruct` (mirror of `meta-llama/Llama-3.2-1B-Instruct`, gated; tied embeddings; a speculative-decoding draft for Llama 3.1/3.3) | `5a8abab4a5d6f164389b1079fb721cfab8d7126c` | — (one `model.safetensors`, no index; 1,235,814,400 elements in its header) |
| `llama-3.2-3b` | `unsloth/Llama-3.2-3B-Instruct` (mirror of `meta-llama/Llama-3.2-3B-Instruct`, gated; tied embeddings; as 1B) | `006f5dcd1393c3add266de40994ba96225e9689d` | 6,425,499,648 |
| `llama-3.1-70b` | `unsloth/Meta-Llama-3.1-70B-Instruct` (mirror of `meta-llama/Llama-3.1-70B-Instruct`) | `1fdd0a465a29664d155aee8a9f77c55a65cc8d5f` | 141,107,412,992 |
| `granite-3.1-8b-instruct` | `ibm-granite/granite-3.1-8b-instruct` | `4009206d5fc95d2e65a7b7633e159d6e97e25d35` | 16,341,696,512 |
| `smollm3-3b` | `HuggingFaceTB/SmolLM3-3B` (tied embeddings, 36 full-attention layers including nine NoPE layers) | `fcdab600285a1a9288ed2b08a38e2499bb9cca79` | 6,150,197,248 |
| `distilgpt2` | [`distilbert/distilgpt2`](https://huggingface.co/distilbert/distilgpt2/blob/2290a62682d06624634c1f46a6ad5be0f47f38aa/config.json) | `2290a62682d06624634c1f46a6ad5be0f47f38aa` | [327,650,304](#gpt-2-and-distilgpt2) (FP32 parameter bytes) |
| `gpt2` | [`openai-community/gpt2`](https://huggingface.co/openai-community/gpt2/blob/607a30d783dfa663caf39e06633721c8d4cfcd7e/config.json) | `607a30d783dfa663caf39e06633721c8d4cfcd7e` | [497,759,232](#gpt-2-and-distilgpt2) (FP32 parameter bytes) |
| `gpt2-medium` | [`openai-community/gpt2-medium`](https://huggingface.co/openai-community/gpt2-medium/blob/6dcaa7a952f72f9298047fd5137cd6e4f05f41da/config.json) | `6dcaa7a952f72f9298047fd5137cd6e4f05f41da` | [1,419,292,672](#gpt-2-and-distilgpt2) (FP32 parameter bytes) |
| `gpt2-large` | [`openai-community/gpt2-large`](https://huggingface.co/openai-community/gpt2-large/blob/32b71b12589c2f8d625668d2335a01cac3249519/config.json) | `32b71b12589c2f8d625668d2335a01cac3249519` | [3,096,120,320](#gpt-2-and-distilgpt2) (FP32 parameter bytes) |
| `gpt2-xl` | [`openai-community/gpt2-xl`](https://huggingface.co/openai-community/gpt2-xl/blob/15ea56dee5df4983c59b2538573817e1667135e2/config.json) | `15ea56dee5df4983c59b2538573817e1667135e2` | [6,230,444,800](#gpt-2-and-distilgpt2) (FP32 parameter bytes) |
| `gpt-j-6b` | [`EleutherAI/gpt-j-6b`](https://huggingface.co/EleutherAI/gpt-j-6b/blob/47e169305d2e8376be1d31e765533382721b2cc1/config.json) | `47e169305d2e8376be1d31e765533382721b2cc1` | [12,101,765,568](#gpt-j-6b) (FP16 parameter bytes) |
| `opt-350m` | [`facebook/opt-350m`](https://huggingface.co/facebook/opt-350m/blob/08ab08cc4b72ff5593870b5d527cf4230323703c/config.json) | `08ab08cc4b72ff5593870b5d527cf4230323703c` | [662,392,832](#opt) (FP16 tensor bytes) |
| `opt-13b` | [`facebook/opt-13b`](https://huggingface.co/facebook/opt-13b/blob/e515202d1e7750da62d245fbccb2723b9c1790f5/config.json) | `e515202d1e7750da62d245fbccb2723b9c1790f5` | [25,706,946,560](https://huggingface.co/facebook/opt-13b/blob/e515202d1e7750da62d245fbccb2723b9c1790f5/pytorch_model.bin.index.json) |
| `opt-30b` | [`facebook/opt-30b`](https://huggingface.co/facebook/opt-30b/blob/ceea0a90ac0f6fae7c2c34bcb40477438c152546/config.json) | `ceea0a90ac0f6fae7c2c34bcb40477438c152546` | [59,949,080,576](https://huggingface.co/facebook/opt-30b/blob/ceea0a90ac0f6fae7c2c34bcb40477438c152546/pytorch_model.bin.index.json) |
| `bloom-560m` | [`bigscience/bloom-560m`](https://huggingface.co/bigscience/bloom-560m/blob/ac2ae5fab2ce3f9f40dc79b5ca9f637430d24971/config.json) | `ac2ae5fab2ce3f9f40dc79b5ca9f637430d24971` | single FP16 file, 559,214,592 elements |
| `bloom-7b1` | [`bigscience/bloom-7b1`](https://huggingface.co/bigscience/bloom-7b1/blob/6232703e399354503377bf59dfbb8397fd569e4a/config.json) | `6232703e399354503377bf59dfbb8397fd569e4a` | 14,138,032,128 |
| `bloom-176b` | [`bigscience/bloom`](https://huggingface.co/bigscience/bloom/blob/7f10a99ce7c08f03c7719a586cb2cbda1433ac05/config.json) | `7f10a99ce7c08f03c7719a586cb2cbda1433ac05` | 352,494,542,848 |
| `qwen-7b-chat` | `Qwen/Qwen-7B-Chat` (first-generation Qwen, text-only metadata) | `93a65d34827a3cc269b727e67004743b723e2f83` | 15,442,649,088 |
| `qwen2-57b-a14b-instruct` | `Qwen/Qwen2-57B-A14B-Instruct` (`qwen2_moe`; 64 routed experts, top 8, one separately gated shared expert, QKV biases) | `50896d66b39f1425d63720541a66c7df13e053c0` | 114,817,317,888 |
| `qwen3-0.6b-base` | `Qwen/Qwen3-0.6B-Base` (tied embeddings) | `da87bfb608c14b7cf20ba1ce41287e8de496c0cd` | 1,192,099,840 |
| `qwen3-1.7b-base` | `Qwen/Qwen3-1.7B-Base` (tied embeddings) | `ea980cb0a6c2ae4b936e82123acc929f1cec04c1` | 3,441,149,952 |
| `qwen3-30b-a3b` | `Qwen/Qwen3-30B-A3B` | `ad44e777bcd18fa416d9da3bd8f70d33ebb85d39` | 61,064,245,248 |
| `qwen3-4b` | `Qwen/Qwen3-4B` | `1cfa9a7208912126459214e8b04321603b3df60c` | 8,044,936,192 |
| `qwen3-8b` | `Qwen/Qwen3-8B` | `b968826d9c46dd6066d109eabc6255188de91218` | 16,381,470,720 |
| `qwen3-14b` | `Qwen/Qwen3-14B` | `40c069824f4251a91eefaf281ebe4c544efd3e18` | 29,536,614,400 |
| `qwen3-32b` | `Qwen/Qwen3-32B` | `9216db5781bf21249d130ec9da846c4624c16137` | 65,524,246,528 |
| `qwen3-235b-a22b` | `Qwen/Qwen3-235B-A22B-Instruct-2507` (`qwen3_moe`; Qwen3-30B-A3B's architecture at 94 layers, hidden 4096, 64 query / 4 KV heads, 128 experts top 8) | `ac9c66cc9b46af7306746a9250f23d47083d689e` | 470,187,269,120 |
| `deepseek-v3` | `deepseek-ai/DeepSeek-V3` | `e815299b0bcbac849fa540c768ef21845365c9eb` | 1,369,062,772,000 |
| `llama-3.1-405b` | `NousResearch/Hermes-3-Llama-3.1-405B` (fine-tune with Llama-3.1-405B's architecture; Meta's repository is gated) | `b9fe8ede1f5075f171b2c0a235e20ae4aba33767` | 811,706,777,600 |
| `mistral-7b-v0.1` | `mistralai/Mistral-7B-v0.1` (4,096-token sliding window on every layer) | `27d67f1b5f57dc0953326b2601d68371d40ea8da` | 14,483,464,192 |
| `ministral-3-14b` | `mistralai/Ministral-3-14B-Instruct-2512` (`mistral3` with a `ministral3` text decoder and a Pixtral vision tower; FP8; 32 query / 8 KV heads of 128, untied head) | `d5c22c88d8d86ab6a1eb7a0a804720a111810dee` | 15,726,582,880 (FP8 + BF16) |
| `ministral-3-3b` | `mistralai/Ministral-3-3B-Instruct-2512` (as the 14B; tied embeddings, flagged only in `text_config`) | `d07744a1b69c36ce86636d90ac03c7ca710d40d4` | — (one `model.safetensors`, no index; 3,849,090,412 elements in its header) |
| `devstral-2-123b` | `mistralai/Devstral-2-123B-Instruct-2512` (flat `ministral3`, no vision; FP8; 96 query / 8 KV heads of 128, untied head) | `9e1ea36ef022e0eeee598f0edbd27a54b8e09334` | 128,249,391,520 (FP8 + BF16) |
| `phi-4` | `microsoft/phi-4` (`phi3`; dense GQA, 40 query / 10 KV heads, no sliding window, untied head) | `2db69c1c3e91a05d2c64a3185acfbaf36f744e25` | 29,319,014,400 |
| `phi-4-mini-instruct` | `microsoft/Phi-4-mini-instruct` (`phi3`; 24 query / 8 KV heads, tied embeddings, 262,144-token sliding window on every layer, `partial_rotary_factor` 0.75) | `cfbefacb99257ffa30c83adab238a50856ac3083` | 7,672,043,520 |
| `phi-3-mini-4k-instruct` | `microsoft/Phi-3-mini-4k-instruct` (`phi3`; multi-head attention, 2,047-token sliding window on every layer, untied head) | `f39ac1d28e925b323eae81227eaba4464caced4e` | 7,642,159,104 |
| `phi-3-medium-4k-instruct` | `microsoft/Phi-3-medium-4k-instruct` (`phi3`; 40 query / 10 KV heads, 2,047-token sliding window on every layer, untied head) | `48d87cd5e0523b430d77e93becd3655cd6897230` | 27,920,476,160 |
| `phi-3.5-mini-instruct` | `microsoft/Phi-3.5-mini-instruct` (`phi3`; Phi-3-mini-4k's shapes with a 262,144-token sliding window and longrope scaling for 131,072 context, untied head) | `2fe192450127e6a83f7441aef6e3ca586c338b77` | 7,642,159,104 |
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
| `kimi-linear-48b-a3b-instruct` | `moonshotai/Kimi-Linear-48B-A3B-Instruct` (`kimi_linear`; 3:1 hybrid of 20 KDA linear layers and 7 NoPE MLA layers, 1 dense + 26 MoE layers with 256 routed experts top-8 and one shared expert) | `e1df551a447157d4658b573f9a695d57658590e9` | 98,245,528,576 (`total_parameters` 49,122,681,728) |
| `nemotron-nano-9b-v2` | `nvidia/NVIDIA-Nemotron-Nano-9B-v2` (`nemotron_h`; Mamba-2 hybrid, one mixer per layer: 27 Mamba-2, 4 GQA attention and 25 non-gated relu² MLP layers) | `6533e8de2c68e4536bf7c411d7a3ce5734111476` | 17,776,454,656 |
| `nemotron-3-nano-30b-a3b` | `nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16` (`nemotron_h`; Mamba-2 / MoE hybrid, one mixer per layer: 23 Mamba-2, 6 GQA attention and 23 MoE layers of 128 non-gated relu² experts, 6 per token, plus one shared expert) | `bf77c3174f68ad409e1c2aa60daeb46e32d1c606` | 63,155,886,464 (`total_parameters` 31,577,937,344; the shard headers also store the 23 `e_score_correction_bias` buffers of 128, which are not parameters) |
| `glm-4.5` | `zai-org/GLM-4.5` (`glm4_moe`; 92 layers: 3 dense + 89 MoE with 160 routed + 1 shared expert, QKV bias, QK norm, 1 MTP layer) | `cbb2c7cfb52fa128a9660cb1a7a78e017899e115` | 358,337,791,296 (elements) |
| `glm-4.5-air` | `zai-org/GLM-4.5-Air` (`glm4_moe`; 46 layers: 1 dense + 45 MoE with 128 routed + 1 shared expert, QKV bias, no QK norm, 1 MTP layer) | `a24ceef6ce4f3536971efe9b778bdaa1bab18daa` | 110,468,824,832 (elements) |
| `glm-4.7` | `zai-org/GLM-4.7` (`glm4_moe`; GLM-4.5 architecture at 202,752 context, 1 MTP layer) | `602d01efcdd332c5238ca4bcede555defbe83eb7` | 358,337,791,296 (elements) |
| `glm-4.7-flash` | `zai-org/GLM-4.7-Flash` (`glm4_moe_lite`; MLA with 20 query heads, 47 layers: 1 dense + 46 MoE with 64 routed + 1 shared expert, 1 MTP layer) | `7dd20894a642a0aa287e9827cb1a1f7f91386b67` | 31,221,488,576 (elements) |
| `deepseek-v4-flash` | `deepseek-ai/DeepSeek-V4-Flash` (`deepseek_v4`; 284B params, 13B active, 43 layers: MLA over 512-wide entries with a 128-token sliding window and per-layer compressed KV cache — CSA (ratio 4, overlapping, lightning indexer top-512) and HCA (ratio 128, read in full), window-only layers 0, 1 and 42 — grouped low-rank output, 256 routed + 1 shared expert per layer, 6 per token, hash routing on the first 3 layers, 1 MTP layer; routed experts FP4, shared/attention/indexer/MTP projections FP8 with 128×128 blocks) | `60d8d70770c6776ff598c94bb586a859a38244f1` | 159,609,485,896 bytes (index `total_size`; FP4 + FP8 mixed, see `crates/lamport-core/tests/models.rs`) |
| `deepseek-v4-pro` | `deepseek-ai/DeepSeek-V4-Pro` (`deepseek_v4`; 1.6T params, hidden 7168, 61 layers: first two layers HCA, then alternating CSA / HCA, last layer window-only; 128 query heads in 16 output groups, 384 routed + 1 shared expert, 6 per token, 1 MTP layer) | `b5968e9190ef611bbf34a7229255be88a0e937c1` | 864,704,792,696 bytes (index `total_size`; see `tests/models.rs`) |
| `minimax-m2` | `MiniMaxAI/MiniMax-M2` (`minimax_m2`; 62 MoE layers of 256 routed experts, top 8, no shared expert; 48 query and 8 KV heads of 128 on a 3,072 hidden size) | `2a6104622dd83ee7e424e7d218736021a56745bd` | 228,689,764,864 (elements; see MiniMax-M2) |
| `minimax-m2.5` | `MiniMaxAI/MiniMax-M2.5` (`minimax_m2`; MiniMax-M2's shapes with new weights) | `36f171c15db66576b4b40a4011eb77fe9ac770c2` | 228,689,764,864 (elements; see MiniMax-M2) |
| `ernie-4.5-21b-a3b` | `baidu/ERNIE-4.5-21B-A3B-PT` (`ernie4_5_moe`; 28 layers: 1 dense + 27 MoE with 64 routed experts top-6 and a shared expert two wide, tied embeddings, 1 dense MTP layer) | `87db95487941cb39592ee0abca3b9155a6d19c5c` | 43,906,162,432 |

For Qwen3-0.6B-Base the [single file](https://huggingface.co/Qwen/Qwen3-0.6B-Base/blob/da87bfb608c14b7cf20ba1ce41287e8de496c0cd/model.safetensors)
holds 310 BF16 tensors. Their byte ranges sum to 1,192,135,096 file bytes less the 8-byte
length and 35,248-byte header. For sharded checkpoints, `total_size` comes from
each revision's `model.safetensors.index.json`. The tests in
`crates/lamport-core/tests/models.rs` check the specs against it exactly. The Llama 4 checkpoints also hold the vision encoder and projector (871,932,416 elements, summed from the safetensors headers), which Lamport does not model; the tests add them to the language model's count. The multimodal Gemma 3 checkpoints hold a SigLIP vision tower (416,866,032 elements) and a projector (`1152 × hidden + 1152`: 2,950,272 for 4B, 6,194,304 for 27B). These are modelled (`vision_params`, #8): with them the checkpoints match exactly, plans count their memory on the first stage, and workloads with `images_per_request` pay for encoding. Llama 4's vision encoder is not yet modelled, so its plans don't reserve its 1.74 GB (BF16) or count image encoding. The multimodal Qwen3.5 checkpoints also hold a dynamic-resolution ViT and 2×2 spatial merger (333,514,240 elements for 4B, 460,730,096 for 27B, 446,571,248 for 35B-A3B, and 456,010,480 for 397B-A17B, summed from the safetensors headers) and store each Gated DeltaNet layer's `A_log` and `norm.weight` in FP32 (Qwen3.6 stores them in BF16, with the same vision elements as the matching Qwen3.5); the tests account for both and match every checkpoint's `total_size` to the byte, while Qwen3.5's dynamic-resolution vision encoder (~0.67–0.92 GB BF16) is not yet modelled.

The Phi-3 family (`phi3`: Phi-3, Phi-4 and Phi-4-mini) is a dense GQA decoder whose Q/K/V and
gate/up projections are fused along their output dimension (`qkv_proj`, `gate_up_proj`), with no
attention or MLP biases, a SwiGLU MLP and two RMSNorms per layer, so it counts exactly as the
unfused dense GQA shape. A positive `sliding_window` windows every layer (Phi-4-mini's 262,144
exceeds any context it is served at, but the span is still recorded); Phi-4 has none.
`partial_rotary_factor` (0.75 on Phi-4-mini) only says how much of each head RoPE rotates, so it
changes neither the parameter count nor the KV cache. The Phi-3-mini and Phi-4-mini configs name
remote code in `auto_map`; Lamport never executes it — the config is read as data, and only the
standard Phi-3 classes (and Phi-4-mini's tokenizer) are accepted there, anything else is refused.
Five pinned checkpoints match exactly (Phi-4, Phi-4-mini, Phi-3-mini-4k, Phi-3-medium-4k and
Phi-3.5-mini; the last shares Phi-3-mini-4k's shapes and byte count, differing in window and
rope scaling). Two published-latency checks (`tests/python/test_phi3.py`) report their gaps
rather than fitting them. The torchao serving tutorial's vLLM latency for unquantized
Phi-4-mini on H100 (input 256, output 256) is 1.64 s at batch 1 and 3.1 s at batch 128;
Lamport's uncalibrated single-device BF16 estimates are 0.766 s (-53.3%) and 2.052 s (-33.8%),
and with the shipped public H100 vLLM calibration (fitted on other models, no Phi point in its
corpus) 1.028 s (-37.3%) and 2.487 s (-19.8%). Microsoft's ONNX Runtime FP16 table for
Phi-3-mini-4k on one A100 80 GB (batch 1/4/16, prompts 16–2,048, first 256 tokens) is
underestimated by 43–59% uncalibrated at every point. Neither source states every version
detail, so these are scale checks, not accuracy claims.

Gemma 4's full-attention layers (`attention_k_eq_v`) ship no value projection: the key is reused as the value. vLLM loads the key weights into both halves of its fused QKV projection and caches K and V separately (`vllm/model_executor/models/gemma4.py`), so Lamport costs those layers as ordinary GQA, counting the duplicated projection (110,100,480 elements for 31B, 14,417,920 for 26B-A4B, 15,728,640 for 12B) and both halves of the cache. The checkpoints also store one `layer_scalar` per layer. With those two terms the language model matches the safetensors headers to the element; the vision tower and multimodal embedders (575,743,536 elements for 31B, 572,794,416 for 26B-A4B, 52,379,904 for 12B) are not modelled.

The GLM-4 MoE checkpoints (`glm4_moe` and `glm4_moe_lite`) report element counts in `model.safetensors.index.json` `total_size` (matching the Hugging Face safetensors totals: all tensors BF16 except each MoE and MTP layer's router `e_score_correction_bias` in FP32). As in DeepSeek-V3, the MTP layer stores its own copies of `embed_tokens` and `shared_head.head` (`2 × vocab × hidden`) that serving engines share with the main model; adding those to `total_params + mtp_params` matches every checkpoint to 0 elements.

ERNIE 4.5's index `total_size` counts real bytes: 21,948,655,808 elements, all BF16 except each MoE layer's router (`gate.weight` and `moe_statics.e_score_correction_bias`, 4,425,408 elements) in FP32. The head is tied, so no `lm_head` is stored. `total_params` (21,825,437,888) plus `mtp_params` (123,217,920) is the element count. The MTP module has a dense MLP and two norms of its own (`mtp_emb_norm`, `mtp_hidden_norm`) and, unlike DeepSeek's and GLM's, no shared-head norm.

Kimi Linear's index `total_size` counts real bytes: every tensor is BF16 except each KDA layer's `A_log` (32 values) and `dt_bias` (4,096 values), stored in FP32 (82,560 elements over 20 layers, 165,120 extra bytes). Its `total_parameters` (49,122,681,728) counts stored elements; 2 × that plus the FP32 extra bytes equals `total_size` to the byte. The 7 MLA full-attention layers cache the latent and rope key (512 + 64 elements per token), so the hybrid stores 7/27 of an all-MLA model's KV.

DeepSeek-V4 (`deepseek_v4`) is a mixed FP4 + FP8 checkpoint: routed expert matrices (main and
MTP) are FP4 (one I8 byte per two values, plus one F8_E8M0 scale per 32 input elements); the
shared expert, attention projections (`wq_a`, `wq_b`, `wkv`, `wo_a`, `wo_b`), the indexer's
`wq_b`, and the MTP attention, shared-expert, `e_proj` and `h_proj` projections are FP8 with
128×128 blocks (their scales are also F8_E8M0); norms, router gate weights, compressor
projections (`wkv`, `wgate`) and norms, the indexer's `weights_proj` and compressor
weights/norms, embeddings and the LM head are BF16; the mHC vectors, attention sinks, compressor
position gates (`ape`) and non-hash router biases are FP32; and the hash layers' `tid2eid` tables
are I64. `total_params` (main model) and `mtp_params`
count the logical weight elements exactly (FP4 unpacked): 284,334,567,511 + 6,610,048,891 for
Flash and 1,572,999,528,803 + 25,840,145,979 for Pro; adding the storage scales (8,858,737,664
and 49,150,268,416) matches every tensor in the index's shard headers
(see `crates/lamport-core/tests/models.rs`). The compressed CSA/HCA cache stores
one head-dim-wide entry per `ratio` tokens from token 0 (plus the 128-token sliding window), with
CSA's indexer keys one `index_head_dim`-wide entry per `ratio` tokens on ratio-4 layers; the first
`num_hash_layers` layers route by their `vocab × top_k` lookup table and have no router bias.

DeepSeek-V4 also has a published-latency check (`tests/python/test_model.py::test_deepseek_v4_published_latency_trust_check`). It is not an accuracy claim: the test asserts feasibility for every candidate and checks the selected point only, and seven of the 10 published points it lists are outside 20%. The check passes on 1 of 10 (the selected InferenceX SGLang B200 DeepSeek-V4-Pro point at conc 1, public calibration error -19.37%; uncalibrated -80.32%); conc 16 (-16.82%) and conc 32 (-13.83%) stay inside the 20% bound without passing the check. At high concurrency the public calibration is off by -61.21% (Flash, 4 GPUs, conc 1024), -30.90% (Flash, 4 GPUs, conc 4096), +25.54% and +78.63% (Pro, 8 GPUs, conc 1024 and 4096); the uncalibrated datasheet model is 43.60% to 81.68% below the published TPOT except Pro 8 GPUs conc 4096 at +25.04%. Reproduce them by stepping `lamport._core.CostModel` from `DSV4_PUBLISHED_LATENCY` in `tests/python/test_model.py` as that test does (`ctx = 8192 + 1024/2`, `prefill_tokens = 0`, uncalibrated and public calibrations); the per-point errors are listed in the PR body.

The config files are model metadata only (no weights). The models themselves are under their own
licences (Llama 3.1 and Llama 4 Community Licenses, the Gemma Terms of Use, [Qwen-7B-Chat terms](https://huggingface.co/Qwen/Qwen-7B-Chat/blob/93a65d34827a3cc269b727e67004743b723e2f83/LICENSE) for original Qwen, Apache-2.0 for Granite, Qwen2, Qwen3, Mistral and gpt-oss, the DeepSeek model licence, a modified MIT licence for Kimi-K2, the NVIDIA Open Model License for Nemotron Nano v2, MIT for GLM-4.5/4.7, a modified MIT licence for MiniMax-M2 and M2.5, MIT for Phi-3/Phi-4, Apache-2.0 for ERNIE 4.5).

## GPT-2 and DistilGPT2

The five `gpt2` checkpoints store a learned absolute position table in addition
to the token table. Only the token table supplies the output weights.
[OpenAI's model](https://github.com/openai/gpt-2/blob/9b63575ef42771a015060c964af2c3da4cf7c8ab/src/model.py#L145-L173)
looks up one row from each at input and multiplies by the token table at output.
Each block uses two affine layer norms, full attention and two GELU feed-forward
projections. All four projections (fused QKV, output, up, down) have biases.
For hidden size `h`, vocabulary `v`, position count `p` and `n` blocks of
default inner width `4h`, the tied model has
`(v + p + 2)h + n(12h² + 13h)` learned parameters.

| Checkpoint | File bytes | Prefix and header bytes | Mask bytes | Learned elements |
|---|---:|---:|---:|---:|
| [distilgpt2](https://huggingface.co/distilbert/distilgpt2/blob/2290a62682d06624634c1f46a6ad5be0f47f38aa/model.safetensors) | 352,824,413 | 8,285 | 25,165,824 | 81,912,576 |
| [gpt2](https://huggingface.co/openai-community/gpt2/blob/607a30d783dfa663caf39e06633721c8d4cfcd7e/model.safetensors) | 548,105,171 | 14,291 | 50,331,648 | 124,439,808 |
| [gpt2-medium](https://huggingface.co/openai-community/gpt2-medium/blob/6dcaa7a952f72f9298047fd5137cd6e4f05f41da/model.safetensors) | 1,519,984,962 | 28,994 | 100,663,296 | 354,823,168 |
| [gpt2-large](https://huggingface.co/openai-community/gpt2-large/blob/32b71b12589c2f8d625668d2335a01cac3249519/model.safetensors) | 3,247,159,078 | 43,814 | 150,994,944 | 774,030,080 |
| [gpt2-xl](https://huggingface.co/openai-community/gpt2-xl/blob/15ea56dee5df4983c59b2538573817e1667135e2/model.safetensors) | 6,431,829,964 | 58,572 | 201,326,592 | 1,557,611,200 |

The four OpenAI community configurations carry the MIT label. DistilGPT2
is from Hugging Face's DistilBERT team under Apache 2.0. The checkpoints are
single FP32 files. Each stores a causal mask per layer, shape `[1, 1, p, p]`.
Transformers registers it as a [buffer](https://github.com/huggingface/transformers/blob/174890280b340b89c5bfa092f6b4fb0e2dc2d7fc/src/transformers/models/gpt2/modeling_gpt2.py#L124-L135).
The learned QKV bias is a different tensor. The [vLLM loader](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/model_executor/models/gpt2.py#L187-L211)
also drops the saved masks. For each file the header, mask bytes and four
bytes per learned element account for the exact file length.

Run `python experiments/gpt2/checkpoint.py` to check the pinned revisions
over HTTP byte ranges. It verifies all 1,658 tensor names, shapes, dtypes and
offsets, including DistilGPT2's `transformer.` prefix, without loading weights.
The [T4 latency comparison](../experiments/gpt2/README.md) uses public
synthetic-weight measurements.

## GPT-J 6B

[EleutherAI's configuration](https://huggingface.co/EleutherAI/gpt-j-6b/blob/47e169305d2e8376be1d31e765533382721b2cc1/config.json)
is unchanged (Apache-2.0). The
[Transformers implementation](https://github.com/huggingface/transformers/blob/v4.18.0/src/transformers/models/gptj/modeling_gptj.py)
has 28 blocks of width `h = 4096`. The 16 heads have width 256. Rotary position
encoding covers 64 coordinates per head and adds no learned positions. Each
block feeds one affine LayerNorm result to both attention and the MLP. The
four attention projections have no bias. The two MLP projections have biases,
and the checkpoint's null `n_inner` gives `i = 4h`. For vocabulary `v = 50,400`,

- A block holds `4h² + 2hi + i + h + 2h` parameters.
- The input embedding, final affine norm and separate biased head add
  `vh + 2h + v(h+1)`.
- This gives **6,050,882,784 parameters** and **229,376 KV elements per token**
  (`28 × 2 × 16 × 256`).

### Checkpoint evidence

The [card's hyperparameter table](https://huggingface.co/EleutherAI/gpt-j-6b/blob/47e169305d2e8376be1d31e765533382721b2cc1/README.md)
lists 6,053,381,344. The two released Transformers archives agree with the
smaller count above. Both contain 285 parameter storages plus one shared
2048 × 2048 byte causal mask and one shared scalar `masked_bias`. The last two
are registered buffers in `GPTJAttention`. The figures below sum the uncompressed
`archive/data/` entries, excluding ZIP framing, padding and serialization metadata.

| [PyTorch archives](https://huggingface.co/EleutherAI/gpt-j-6b/tree/47e169305d2e8376be1d31e765533382721b2cc1) | Storage bytes | Buffer bytes | Learned bytes |
|---|---:|---:|---:|
| [FP16](https://huggingface.co/EleutherAI/gpt-j-6b/tree/b71ae8bc86cac13154e03e92b5855203086b722e) | 12,105,959,874 | 4,194,306 | 12,101,765,568 |
| [FP32](https://huggingface.co/EleutherAI/gpt-j-6b/tree/47e169305d2e8376be1d31e765533382721b2cc1) | 24,207,725,444 | 4,194,308 | 24,203,531,136 |

Run `python experiments/gptj/checkpoint.py` for the optional network check.
It requests the final 64 KiB of each pinned ZIP64 file, verifies each range
and its digest, then checks the full multiset of storage sizes. No checkpoint
objects are deserialized. The ordinary model tests are offline.

### Time to first token

[NVIDIA's TensorRT-LLM 0.5.0 table](https://nvidia.github.io/TensorRT-LLM/1.4.0rc4/blogs/H100vsA100.html)
reports four GPT-J first-token times, all with 128 input tokens, one 80 GB
SXM GPU and TP 1. Use the stock `a100x8-nvlink` and `h100x8-nvlink` machines,
one GPU per plan. A100 uses FP16 and H100 uses FP8 for dense weights and
compute. Assume FP16 for KV, activation storage and the sampled vocabulary
projection. There is no fitted calibration.

| GPU | Batch | Published ms | Estimated ms | Estimate / published − 1 |
|---|---:|---:|---:|---:|
| A100 | 1 | 12.5 | 7.030 | −43.76% |
| A100 | 64 | 481 | 477.808 | −0.66% |
| H100 | 1 | 7.1 | 2.463 | −65.31% |
| H100 | 64 | 102 | 88.923 | −12.82% |

Reproduce with `uv run pytest -q -s tests/python/test_gptj.py -k published`.
Each estimate is one `sampled_step` cycle with `128 × batch` input tokens and
one logit row per request. Batch one is a single prompt. At batch 64 the
state represents the input as a contiguous prefill, so it charges excess
attention pairs across prompts. The small A100 batch-64 gap can therefore
mask offsetting errors. The step lacks detailed engine launch and sampling
costs. No overlap discount is assumed between the two parallel branches.

## OPT

[Transformers v4.56.2](https://github.com/huggingface/transformers/blob/v4.56.2/src/transformers/models/opt/modeling_opt.py)
uses full multi-head attention, an ungated two-layer MLP and two affine LayerNorms
per block. With hidden size `H`, feed-forward width `F` and projection biases
enabled, a block has `4H² + 2HF + 9H + F` parameters. Each layer caches `2H`
elements per token. The vocabulary matrix is tied by default.

OPT-350M stores 50,272 token vectors of width 512. Its position table has
2,050 rows of width 1,024, including two reserved rows. It projects from 512
to 1,024 and back with separate bias-free matrices. The post-norm decoder
has no extra final norm. OPT-13B and OPT-30B use full-width token vectors,
no such projections and an affine final norm. See [the sharding rules](../docs/design/cost-model.md#14-interpretations-fixed-by-the-reference-implementation-v01).

The three configs above are unchanged. For the two sharded checkpoints,
divide the linked index's `metadata.total_size` by two for FP16. For
[OPT-350M](https://huggingface.co/facebook/opt-350m/tree/08ab08cc4b72ff5593870b5d527cf4230323703c),
the 388 uncompressed `archive/data/` entries sum to 662,392,832 bytes,
or **331,196,416 parameters**. ZIP metadata and alignment padding are excluded.
The optional online check verifies the configs and indices and reads the final
64 KiB of the single-file archive to check the complete multiset of storage
sizes. It never deserializes the checkpoint.

```sh
python -m experiments.opt.checkpoint
uv run pytest -q -s tests/python/test_opt.py
```

### FP16 context latency

[Xiao et al., SmoothQuant, Table 10](https://proceedings.mlr.press/v202/xiao23c/xiao23c.pdf#page=9)
reports the PyTorch FP16 baseline for a batch of four on one A100 80 GB.
The [context-stage protocol](https://proceedings.mlr.press/v202/xiao23c/xiao23c.pdf#page=7)
times one forward pass for all hidden states. Each row below is milliseconds
per batch. All four FP16 cases are shown.

| Model | Tokens per prompt | Published ms | Estimated ms | Estimate / published − 1 |
|---|---:|---:|---:|---:|
| OPT-13B | 256 | 152.6 | 113.390 | −25.69% |
| OPT-13B | 512 | 296.3 | 230.417 | −22.24% |
| OPT-30B | 256 | 343.0 | 263.995 | −23.03% |
| OPT-30B | 512 | 659.9 | 534.605 | −18.99% |

Use one device from the stock [A100 SXM machine](../machines/a100x8-nvlink.yaml),
TP = PP = DP = 1, FP16 weights, compute, activations and KV, with no calibration.
The SXM variant and default efficiencies are assumptions. The test calls
`sampled_step` once with `4 × length` prefill tokens, four output rows and no
prior context. This approximates the paper's timing boundary. Lamport charges
attention over one packed chunk and includes the four sampled logits. It
does not simulate PyTorch's kernel dispatch or materialization of intermediate
tensors. These are planner estimates, with a systematic underestimate on this
comparison. No efficiency was fitted to the measurements.

## BLOOM

BLOOM-176B has **176,247,271,424 parameters** and stores **2,007,040 KV elements**
per token. The configs above retain the checkpoint's original dimension names.
[BloomConfig](https://github.com/huggingface/transformers/blob/bbe53e34545eb896f75ba3ce3d5b8e621ca19a2b/src/transformers/models/bloom/configuration_bloom.py#L52-L77)
maps `n_embed`, `n_layer` and `n_head` to the hidden width, layer count and head count.
The 560M and 176B configs use `n_embed` and `num_attention_heads`. The 7B1 config
uses `hidden_size` and `n_head`. The adapter rejects conflicting dimensions.

With hidden width `h`, vocabulary `v` and `n` blocks, the count comes from three parts.

- [Multi-head attention](https://github.com/huggingface/transformers/blob/bbe53e34545eb896f75ba3ce3d5b8e621ca19a2b/src/transformers/models/bloom/modeling_bloom.py#L224-L225)
  stores `4h² + 4h` weights and biases per block. ALiBi adds no learned positions.
- The [GELU MLP](https://github.com/huggingface/transformers/blob/bbe53e34545eb896f75ba3ce3d5b8e621ca19a2b/src/transformers/models/bloom/modeling_bloom.py#L281-L288)
  uses two projections, up to `4h` and back down to `h`, for `8h² + 5h` parameters.
- Two [LayerNorms](https://github.com/huggingface/transformers/blob/bbe53e34545eb896f75ba3ce3d5b8e621ca19a2b/src/transformers/models/bloom/modeling_bloom.py#L309-L317)
  store a scale and bias each, adding `4h` per block. The
  [embedding and final norms](https://github.com/huggingface/transformers/blob/bbe53e34545eb896f75ba3ce3d5b8e621ca19a2b/src/transformers/models/bloom/modeling_bloom.py#L385-L392)
  add another `4h` once. The [shared head](https://github.com/huggingface/transformers/blob/bbe53e34545eb896f75ba3ce3d5b8e621ca19a2b/src/transformers/models/bloom/modeling_bloom.py#L537-L542)
  adds no storage to the `vh` input table.

Together that gives `vh + 4h + n(12h² + 13h)`. The
[560M tensor metadata](https://huggingface.co/api/models/bigscience/bloom-560m/revision/ac2ae5fab2ce3f9f40dc79b5ca9f637430d24971),
[7B1 index](https://huggingface.co/bigscience/bloom-7b1/blob/6232703e399354503377bf59dfbb8397fd569e4a/model.safetensors.index.json) and
[176B index](https://huggingface.co/bigscience/bloom/blob/7f10a99ce7c08f03c7719a586cb2cbda1433ac05/model.safetensors.index.json)
match exactly. For the two indexed models the checks count two bytes per element.
Their indices contain 365 and 845 tensors respectively, or `12n + 5`.
The model repositories specify the BigScience BLOOM RAIL 1.0 licence.
These fixtures include only configuration metadata.

### Generation time on eight A100s

Hugging Face published [FP16 DeepSpeed-Inference timings](https://huggingface.co/blog/bloom-inference-pytorch-scripts)
on eight 80 GB A100s. For batch 128 the table gives **0.69 ms per generated token**
across all requests. Each request therefore averages **88.32 ms per output position**,
including the first. The planner estimates 36.38 ms. Here are all six completed batches.

| Batch | Published ms/token | Model ms/token | Published ms/position | Model ms/position | Gap |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 44.02 | 22.904 | 44.02 | 22.904 | −47.97% |
| 8 | 5.70 | 2.967 | 45.60 | 23.736 | −47.95% |
| 16 | 3.01 | 1.544 | 48.16 | 24.703 | −48.71% |
| 32 | 1.68 | 0.837 | 53.76 | 26.797 | −50.15% |
| 64 | 1.00 | 0.471 | 64.00 | 30.138 | −52.91% |
| 128 | 0.69 | 0.284 | 88.32 | 36.379 | −58.81% |

For the prompt lengths, the [script available on the publication date](https://github.com/huggingface/transformers-bloom-inference/blob/2a1d3d8a5f99f557ed28c28ef8831e1d4fd4aea6/bloom-inference-scripts/bloom-ds-inference.py#L212-L249)
repeats eight inputs and pads the batch to its longest prompt. With the
[September 2022 tokenizer](https://huggingface.co/bigscience/bloom/blob/0f24f9137e290a99b22e30a1af3f3b8b74f5fe66/tokenizer.json)
those lengths before padding are 7, 4, 3, 3, 6, 8, 9 and 6. The script asks for
100 new tokens. The comparison assumes all 100 are generated and uses one prefill
and 99 decode steps. It uses TP 8, FP16 weights and KV, the stock
[A100 profile](../machines/a100x8-nvlink.yaml), and no fitted correction.

The [timed loop](https://github.com/huggingface/transformers-bloom-inference/blob/2a1d3d8a5f99f557ed28c28ef8831e1d4fd4aea6/bloom-inference-scripts/bloom-ds-inference.py#L276-L293)
includes tokenization, generation and decoding to text. Lamport estimates device work.
Both times exceed the time to stream the dense matrices once per decode step at
peak aggregate bandwidth. The growing gap also shows that a constant delay per step
cannot explain the whole difference. This check does not pin the cause on any one kernel.

```sh
cargo test -p lamport-core --test models
uv run --no-sync pytest -q -s tests/python/test_bloom.py
```

## Granite 3.1 8B Instruct

The dense [Granite decoder](https://huggingface.co/ibm-granite/granite-3.1-8b-instruct/blob/4009206d5fc95d2e65a7b7633e159d6e97e25d35/config.json)
uses 40 full-attention layers with 32 query heads and eight KV heads of width 128.
Each layer stores 2 × 8 × 128 KV elements per token, for 81,920 across the model.
The [attention and MLP projections](https://github.com/huggingface/transformers/blob/v4.47.0/src/transformers/models/granite/modeling_granite.py#L172-L239)
fit the dense GQA adapter. The embedding, attention, residual and logit multipliers
are scalar settings. Lamport omits their elementwise runtime cost.

IBM's [checkpoint index](https://huggingface.co/ibm-granite/granite-3.1-8b-instruct/blob/4009206d5fc95d2e65a7b7633e159d6e97e25d35/model.safetensors.index.json)
contains 362 tensors totaling 16,341,696,512 bytes, or 8,170,848,256 BF16 parameters.
This checkpoint explicitly ties the output head to the 49,155-row embedding table.
The head still contributes a matrix multiply at each decode step. Configs without
`tie_word_embeddings` use [GraniteConfig's untied default](https://github.com/huggingface/transformers/blob/v4.47.0/src/transformers/models/granite/configuration_granite.py#L132).

**Latency check.** [Red Hat AI](https://huggingface.co/RedHatAI/granite-3.1-8b-instruct-quantized.w8a8/blob/7b86cd616520fde9c26038cabd75a75a7ea46d05/README.md#L521-L620)
reports seven single-stream latencies for the original model alongside its quantized
variants. We use the original A100 row in full. GuideLLM ran against vLLM 0.6.6.post1.
The table gives the GPU family only. We assume one 80 GB SXM4 from
[a100x8-nvlink](../machines/a100x8-nvlink.yaml), TP=1, BF16 weights and KV.
The uncalibrated estimate adds prefill with one sampled position to every
subsequent decode step at its own context length.

| Input tokens | Output tokens | Published (s) | Lamport (s) | Relative error |
|---:|---:|---:|---:|---:|
| 256 | 1024 | 13.6 | 9.026 | -33.6% |
| 768 | 128 | 1.8 | 1.173 | -34.8% |
| 1024 | 1024 | 13.7 | 9.143 | -33.3% |
| 1024 | 128 | 1.8 | 1.194 | -33.7% |
| 256 | 128 | 1.7 | 1.132 | -33.4% |
| 512 | 256 | 3.4 | 2.279 | -33.0% |
| 4096 | 512 | 7.3 | 4.956 | -32.1% |

Lamport underestimates all seven times. At both 256 and 1,024 input tokens,
lengthening the response from 128 to 1,024 tokens adds 11.9 s in the published
table. Lamport adds 7.89 s and 7.95 s respectively. A fixed prefill or request
overhead alone cannot explain that difference.

Streaming 8,170,516,480 active matrix
parameters once per step at peak bandwidth alone takes 8.01 ms on the assumed
SXM4, or 10.51 ms on a 40 GB A100 ([NVIDIA specifications, p. 1](https://www.nvidia.com/content/dam/en-zz/Solutions/Data-Center/a100/pdf/nvidia-a100-datasheet-us-nvidia-1758950-r4-web.pdf)).
The table cannot separate the effect of the GPU variant from serving overhead.
No coefficients were fitted to these timings.

Reproduce offline with `python -m pytest -q -s tests/python/test_model.py -k granite_published`.

## First-generation Qwen

The [Qwen-7B-Chat fixture](qwen-7b-chat/config.json) contains the shape and attention metadata
from the [original config](https://huggingface.co/Qwen/Qwen-7B-Chat/blob/93a65d34827a3cc269b727e67004743b723e2f83/config.json).
It omits runtime options and remote-code entry points. This is the original `qwen` text
decoder. A `qwen2` config gives a different meaning to the MLP width.

- [QWenAttention](https://huggingface.co/Qwen/Qwen-7B-Chat/blob/93a65d34827a3cc269b727e67004743b723e2f83/modeling_qwen.py#L255-L273)
  uses a biased fused projection for Q, K and V, even when `no_bias` is true. The output
  projection has no bias. All 32 query heads have their own K and V, with width 128.
- [QWenMLP](https://huggingface.co/Qwen/Qwen-7B-Chat/blob/93a65d34827a3cc269b727e67004743b723e2f83/modeling_qwen.py#L556-L575)
  has two input projections of width 22,016 / 2 = 11,008 and a down projection. Using
  22,016 for each branch would double the MLP parameter count.
- Each block stores 202,395,648 parameters, including two RMSNorms. The 32 blocks,
  independent 151,936 × 4,096 embedding and head, and final 4,096-element RMSNorm
  sum to 7,721,324,544. [BF16 metadata](https://huggingface.co/api/models/Qwen/Qwen-7B-Chat/revision/93a65d34827a3cc269b727e67004743b723e2f83?expand=safetensors&expand=sha)
  and the [checkpoint index](https://huggingface.co/Qwen/Qwen-7B-Chat/blob/93a65d34827a3cc269b727e67004743b723e2f83/model.safetensors.index.json)
  agree exactly at 15,442,649,088 tensor bytes. The total file size also includes headers.
  Each cached token needs 32 × 2 × 32 × 128 = 262,144 KV elements.
- This adapter covers plain, untied, full multi-head text models with an explicit
  `kv_channels` and even combined MLP width. Shared tags such as Qwen-VL, Qwen-Audio
  and checkpoints declaring a quantization config are rejected. Dynamic NTK scaling
  and log attention change numerical behavior without changing the stored shapes.
  The check uses config metadata only. It does not load weights or run remote code.

**Generation-time check.** The [model card](https://huggingface.co/Qwen/Qwen-7B-Chat/blob/93a65d34827a3cc269b727e67004743b723e2f83/README.md#L186-L200)
reports both BF16 speeds below for FlashAttention 2. For 8,192 new tokens it specifies
one input token, a single A100-SXM4-80G, PyTorch 2.0.1 and CUDA 11.8. The
[2,048-token report](https://github.com/QwenLM/Qwen/blob/2df8e8ac450fa185c421a08b0090ef81826caa6e/README.md#L554-L616)
also names this hardware. We assume one input token at the shorter length, consistent
with the [contemporary profiling example](https://github.com/QwenLM/Qwen/issues/645).
That example has different attention settings. The model card is the source for both rates.

| New tokens | Published tokens/s | Reciprocal, ms/token | Estimated ms/token | Signed time error |
| ---: | ---: | ---: | ---: | ---: |
| 2,048 | 40.93 | 24.4320 | 7.9108 | −67.62% |
| 8,192 | 36.14 | 27.6702 | 8.7007 | −68.56% |

Use one device of `a100x8-nvlink`, TP=DP=PP=1, one sequence, BF16 weights and KV, and
the uncalibrated defaults. A one-token prefill produces the first token. Add the cycle
times for contexts 2 through N and divide the total by N. The comparison is with the
reciprocal of each reported average rate. It cannot recover latency for an individual step.
The estimate is substantially faster in both cases. For example, the
[original implementation](https://huggingface.co/Qwen/Qwen-7B-Chat/blob/93a65d34827a3cc269b727e67004743b723e2f83/modeling_qwen.py#L458-L500)
concatenates the unquantized KV history. Lamport models paged cache traffic. These runs
do not isolate the effect of that difference. Neither number was used to adjust the model.

```sh
uv run --no-sync pytest -q -s -n 0 tests/python/test_qwen_original.py
cargo test -p lamport-core --locked --test models qwen
```

## Qwen2 MoE

[Qwen2-57B-A14B-Instruct](https://huggingface.co/Qwen/Qwen2-57B-A14B-Instruct/blob/50896d66b39f1425d63720541a66c7df13e053c0/config.json)
has 28 layers. Each token selects eight of 64 routed experts (width 2,560)
and always uses a shared expert (width 20,480). Its [separate sigmoid gate](https://github.com/huggingface/transformers/blob/v4.40.1/src/transformers/models/qwen2_moe/modeling_qwen2_moe.py#L809-L815)
adds 28 × 3,584 weights. [Q, K and V have biases](https://github.com/huggingface/transformers/blob/v4.40.1/src/transformers/models/qwen2_moe/modeling_qwen2_moe.py#L309-L312)
and the output projection has none. The [checkpoint index](https://huggingface.co/Qwen/Qwen2-57B-A14B-Instruct/blob/50896d66b39f1425d63720541a66c7df13e053c0/model.safetensors.index.json)
gives 114,817,317,888 bytes, exactly 57,408,658,944 BF16 parameters.
Lamport counts 13,704,527,872 active matrix parameters for one token.

All 28 layers use full attention. For other `qwen2_moe` configs that enable
windowing, provide explicit `layer_types`. [Transformers 4.40.1](https://github.com/huggingface/transformers/blob/v4.40.1/src/transformers/models/qwen2_moe/modeling_qwen2_moe.py#L594-L598)
and [5.0.0](https://github.com/huggingface/transformers/blob/v5.0.0/src/transformers/models/qwen2_moe/configuration_qwen2_moe.py#L206-L213)
use different schedules. The two engine profiles also cap different groups at
the expert count. [vLLM](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/model_executor/models/qwen2_moe.py#L133-L141)
checks attention TP and [SGLang](https://github.com/sgl-project/sglang/blob/168f85b3a1d85935da845cef2dd7fdd777329db1/python/sglang/srt/models/qwen2_moe.py#L300-L310)
checks the full TP group.

**Latency check.** The uncalibrated model underestimates time by 75–84% on
all four [Qwen speed measurements](https://github.com/QwenLM/Qwen3/blob/5c4e69cb61953a590ea724e0f0f0fcb06fa979e7/docs/source/benchmark/speed_benchmark.rst#L310-L322).
The [setup](https://github.com/QwenLM/Qwen3/blob/5c4e69cb61953a590ea724e0f0f0fcb06fa979e7/docs/source/benchmark/speed_benchmark.rst#L19-L37)
uses vLLM 0.4.2, BF16, two A100 80 GB GPUs and one request generating 2,048
tokens. We assume TP=2 on two GPUs of [a100x8-nvlink](../machines/a100x8-nvlink.yaml).
That [vLLM version](https://github.com/vllm-project/vllm/blob/c7f2cf2b7f67bce5842fedfdba508440fe257375/vllm/config.py#L559-L567)
doesn't support pipeline parallelism. Qwen doesn't specify the interconnect
or whether timing includes prefill. The table gives both predictions in
ms per output token. Each signed gap uses 1,000 divided by the published
tokens/s as its denominator.

| Input tokens | Tokens/s | Published reciprocal | Decode (gap) | Including prefill (gap) |
|---:|---:|---:|---:|---:|
| 1 | 31.44 | 31.807 | 7.514 (−76.4%) | 7.514 (−76.4%) |
| 6,144 | 31.77 | 31.476 | 7.601 (−75.9%) | 7.780 (−75.3%) |
| 14,336 | 21.25 | 47.059 | 7.716 (−83.6%) | 8.170 (−82.6%) |
| 30,720 | 20.24 | 49.407 | 7.946 (−83.9%) | 9.055 (−81.7%) |

Estimate mean decode time from the first, middle and last of 2,047 steps
with weights 1:4:1. For the second estimate, add the prefill that produces
the first token to the 2,047 decode steps and divide by 2,048.

Streaming the active BF16 weights once at peak bandwidth takes
`2 × 13,704,527,872 / (2 × 2,039 GB/s) = 6.72 ms`. The check bounds each
estimate between this idealized cost and the reciprocal above. Even at the
longest input, including prefill adds just 1.11 ms per output token. The
timing ambiguity alone cannot explain the gap. Use these results to check
scale and memory fit. None is within 20% of the published reciprocal.

Reproduce offline with `python -m pytest -q -s tests/python/test_model.py -k qwen2_moe_published`.

## SmolLM3

[SmolLM3-3B](https://huggingface.co/HuggingFaceTB/SmolLM3-3B/blob/fcdab600285a1a9288ed2b08a38e2499bb9cca79/config.json)
has 16 query heads, four KV heads and a tied output projection. Its
[index](https://huggingface.co/HuggingFaceTB/SmolLM3-3B/blob/fcdab600285a1a9288ed2b08a38e2499bb9cca79/model.safetensors.index.json)
lists 326 tensors, 3,075,098,624 BF16 elements. Every fourth layer omits
rotary embeddings. All 36 layers still attend to the full context.
[Transformers](https://github.com/huggingface/transformers/blob/v4.57.1/src/transformers/models/smollm3/configuration_smollm3.py)
uses the zero flags in `no_rope_layers` for sliding attention only when
windowing is enabled and the config supplies no explicit `layer_types`.
Rotary operations have no learned weights.

**Latency check.** On [one A10G, BF16, vLLM 0.18.0](https://github.com/varad-more/inference-engine-benchmark-system/tree/c86ed614677c06d1e6ace2b5cc842ada83340e8b),
the [published median wall time](https://github.com/varad-more/inference-engine-benchmark-system/blob/c86ed614677c06d1e6ace2b5cc842ada83340e8b/results/smollm3-3b/single_request_latency_vllm_1775022166.json)
for 50 sequential requests is 1,881.665644 ms. With one token per chunk
the 127 steps after the first output at the median length would spend
1,301.728461 ms just streaming weights at peak bandwidth.
The median within-request gap after first text was 14.630345 ms. The client [counts nonempty streamed chunks](https://github.com/varad-more/inference-engine-benchmark-system/blob/c86ed614677c06d1e6ace2b5cc842ada83340e8b/engines/base_client.py).
If each carries one token, streaming the model's 6,149,898,240 active
matrix bytes once per token would require 420.35 GB/s, 70.06% of
[the 600 GB/s peak AWS reports](https://aws.amazon.com/blogs/machine-learning/accelerate-generative-ai-inference-on-amazon-sagemaker-ai-with-g7e-instances/).
The ideal 10.249830 ms covers weights alone. This checks scale only.
KV traffic, compute, scheduling and transport all contribute to the observed
gap, and the result file doesn't identify exact token boundaries.

Reproduce from the repository root with the Lamport environment active.

```sh
curl -fsSL https://raw.githubusercontent.com/varad-more/inference-engine-benchmark-system/c86ed614677c06d1e6ace2b5cc842ada83340e8b/results/smollm3-3b/single_request_latency_vllm_1775022166.json -o /tmp/smollm3-a10g.json
python experiments/smollm3/check.py /tmp/smollm3-a10g.json
```

## Ministral 3 and Devstral 2

Their text decoder is Mistral's: GQA and a SwiGLU MLP with no biases, two RMSNorms per layer and
one final norm. Lamport plans it as `mistral`, so a positive `sliding_window` windows every layer
(these checkpoints have `null`). YaRN rope scaling adds no parameters and no KV. Inside
`mistral3`, only `ministral3` text decoders are accepted; older Mistral Small (`mistral`) was not
checked against a checkpoint and is refused.

The text decoder's elements match each checkpoint's safetensors headers exactly:

| Model | F8_E4M3 (attention, MLP) | BF16 (embedding, head, norms) | Vision tower + projector (BF16) | Scale scalars (BF16) |
|---|---:|---:|---:|---:|
| `ministral-3-14b` | 12,163,481,600 | 1,342,592,000 | 403,305,472 + 35,652,608 | 560 |
| `ministral-3-3b` | 3,026,190,336 | 402,816,000 | 403,305,472 + 16,778,240 | 364 |
| `devstral-2-123b` | 121,802,588,160 | 3,223,400,448 | none | 1,232 |

The FP8 quantization scales (14 scalars a layer) are stored beside the weights and are not
parameters. The Pixtral vision tower and projector are not modelled, so plans don't reserve their
memory (about 0.88 GB in BF16 on the 14B) or count image encoding. Both Ministral 3 model cards
state Apache-2.0. Devstral 2 123B is under a
[modified MIT licence](https://huggingface.co/mistralai/Devstral-2-123B-Instruct-2512/blob/9e1ea36ef022e0eeee598f0edbd27a54b8e09334/LICENSE)
that grants no rights to companies with more than $20 million of monthly global revenue.

The [SGLang Cookbook](https://github.com/sgl-project/sglang/blob/168f85b3a1d85935da845cef2dd7fdd777329db1/docs/cookbook/autoregressive/Mistral/Ministral-3.mdx)
reports three median TPOTs for the 14B on one MI300X at TP 1 (SGLang 0.5.7, random prompts). They
are compared with the shipped `mi300x8-xgmi.sglang` calibration, fitted on other models, and with
no calibration. Nothing is fitted to these points. Each is a pure decode step (the figures are
medians, see [`public-calibration.md`](../docs/design/public-calibration.md)), assuming the
checkpoint's FP8 weights, BF16 KV, and effective concurrency equal to max concurrency (the runs
measured 13.72 at 16 and 93.04 at 100), at the run's mean prompt length plus half its mean output.

| Concurrency | Mean input / output | Published ms | Calibrated ms | Estimate / published − 1 | Uncalibrated ms | Estimate / published − 1 |
|---:|---|---:|---:|---:|---:|---:|
| 1 | 610 / 422 | 6.64 | 16.69 | +151.4% | 3.18 | −52.2% |
| 16 | 496 / 510 | 10.10 | 17.94 | +77.6% | 3.60 | −64.4% |
| 100 | 500 / 505 | 34.73 | 24.99 | −28.1% | 5.97 | −82.8% |

The median absolute error is **77.6% calibrated** and **64.4% uncalibrated**: this is a miss, not
an accuracy claim. The test has no accuracy bound; it asserts only that all three points are
modelled. The Cookbook's
[Devstral 2 page](https://github.com/sgl-project/sglang/blob/168f85b3a1d85935da845cef2dd7fdd777329db1/docs/cookbook/autoregressive/Mistral/Devstral-2.mdx)
names no GPU model, so its numbers are not used. Reproduce with
`uv run pytest -q -s tests/python/test_model.py -k ministral3_published`.

## OLMo 2

AI2's OLMo 2 (`model_type: "olmo2"`) uses dense GQA with untied embeddings,
no attention or MLP biases, post-attention and post-feedforward RMSNorms (two
hidden-size norms per layer, same count as pre-norm dense GQA), and
full-width QK RMSNorms (`q_norm` of size `num_attention_heads * head_dim` and
`k_norm` of size `num_key_value_heads * head_dim`, rather than Qwen3's per-head
`head_dim` norms).

All four pinned BF16 checkpoints match Hugging Face `safetensors.total` exactly:

| Model | Pinned commit | BF16 elements (bytes / 2) |
|---|---|---:|
| `olmo-2-0425-1b-instruct` | [`48d788eca847`](https://huggingface.co/allenai/OLMo-2-0425-1B-Instruct/blob/48d788eca847d4d7548f375ad03d3c9312f6139e/config.json) | 1,484,916,736 |
| `olmo-2-1124-7b-instruct` | [`470b1fba1ae0`](https://huggingface.co/allenai/OLMo-2-1124-7B-Instruct/blob/470b1fba1ae01581f270116362ee4aa1b97f4c84/config.json) | 7,298,617,344 |
| `olmo-2-1124-13b-instruct` | [`3a5c85baefbb`](https://huggingface.co/allenai/OLMo-2-1124-13B-Instruct/blob/3a5c85baefbb1896a54d56fe2e76c0395627ddf4/config.json) | 13,716,198,400 |
| `olmo-2-0325-32b-instruct` | [`6be039a1d9a0`](https://huggingface.co/allenai/OLMo-2-0325-32B-Instruct/blob/6be039a1d9a088cf7f1b835cf1f570d0eac956f8/config.json) | 32,234,279,936 |

**Latency check.** Pinned SGLang FA3 measurement on one NVIDIA H200
([`e2e_runs.json`](https://github.com/gujialiang123/end2end-optimization/blob/aba6252ff461de9ad8ecb581dc63c84b37adca05/results/lfm_fusion/e2e/olmo2_olmo/A_low_batch_decode/e2e_runs.json),
[`plan.json`](https://github.com/gujialiang123/end2end-optimization/blob/aba6252ff461de9ad8ecb581dc63c84b37adca05/results/lfm_fusion/e2e/olmo2_olmo/A_low_batch_decode/plan.json)):
`OLMo-2-0425-1B-Instruct`, BF16, TP=1, CUDA graphs enabled, 8 prompts of 100
input / 256 output tokens. Median across 6 baseline reps: TPOT `1.4773 ms`
(range `1.4759–1.4780 ms`), TTFT `13.7327 ms`, output throughput `653.43 tok/s`.

Reproduce offline with `python -m pytest -q -s tests/python/test_olmo2_latency.py`.

## MiniMax-M2

`model_type: "minimax_m2"` (`MiniMaxM2ForCausalLM`) differs from the other MoE decoders here in
its shapes:

- 48 query heads of width 128 are 6,144 wide on a 3,072 hidden size. Only 8 KV heads.
- Q/K RMSNorms span all heads (`q_norm` 6,144, `k_norm` 1,024), not one head as in Qwen3.
- Every layer is MoE: 256 experts, top 8, each narrower (1,536) than the hidden size, and no
  shared expert. A sigmoid router adds a per-expert `e_score_correction_bias`.

The configs set `use_mtp`, but the checkpoints hold no MTP layer, so none is modelled. Partial
RoPE (`rotary_dim` 64) changes no weight or KV size. Lamport refuses linear-attention layers
(`attn_type_list` 0), shared experts, sliding windows and biased projections rather than guess.
The framework sharding export has no rules for this family and says so.

**Parameter count.** The safetensors headers of all 125 shards (read with range requests, at the
pinned revisions) give the same totals for M2 and M2.5:

| Stored as | Tensors | Elements |
|---|---|---:|
| FP8 | attention projections and experts | 227,410,968,576 |
| BF16 | embeddings, LM head, norms | 1,230,021,632 |
| FP32 | router gate and `e_score_correction_bias` | 48,774,656 |
| **Total** | matches Hugging Face's `safetensors.total` | **228,689,764,864** |

The shards also store 13,880,064 FP32 block scales (`weight_scale_inv`), which are not
parameters: 230,121,630,720 bytes in all. The `total_size` in each index
(480,836,588,544 for M2, 466,083,044,352 for M2.5) does not match the shards and is not used.

**Latency check.** Every GPU speed benchmark in the
[SGLang Cookbook's MiniMax-M2.5 page](https://github.com/sgl-project/sglang/blob/4775d5672993396156efed5e87f1d007e8715b3a/docs/cookbook/autoregressive/MiniMax/MiniMax-M2.5.mdx)
(section 5.1): 8x B200 on SGLang 0.5.8 and 8x H100 on 0.5.9, `--tp 8 --ep 8`, random dataset,
median TPOT. Lamport steps `b200x8-nvlink` or `h100x8-nvlink` at the mean decode context (input
plus half the output, per request), with FP8 weights and BF16 KV (the launch sets no KV dtype;
assumed) and no prefill in the step. No MiniMax measurement is in any calibration.

| GPU | Concurrency | Mean input / output | Published (ms) | Datasheet (gap) | B200 SGLang calibration (gap) |
|---|---:|---|---:|---:|---:|
| B200 | 1 | 609 / 422 | 9.89 | 1.55 (-84.3%) | 6.82 (-31.0%) |
| B200 | 16 | 495 / 510 | 16.06 | 3.30 (-79.5%) | 11.25 (-29.9%) |
| B200 | 100 | 499 / 505 | 34.29 | 5.99 (-82.5%) | 17.21 (-49.8%) |
| B200 | 1 | 4,194 / 422 | 10.01 | 1.57 (-84.3%) | 6.86 (-31.5%) |
| B200 | 16 | 3,750 / 521 | 16.61 | 3.50 (-78.9%) | 11.80 (-28.9%) |
| B200 | 64 | 3,981 / 531 | 32.69 | 6.26 (-80.8%) | 18.46 (-43.5%) |
| H100 | 1 | 610 / 422 | 8.08 | 2.01 (-75.1%) | none shipped for SGLang |
| H100 | 16 | 496 / 510 | 14.98 | 6.04 (-59.7%) | none shipped for SGLang |
| H100 | 100 | 500 / 505 | 30.09 | 11.77 (-60.9%) | none shipped for SGLang |

Lamport is too fast at all nine points. The calibrated B200 errors are 29-50%, outside 20% at
every one. Don't use these predictions for MiniMax latency without a measurement of your own.
The step leaves out prefill work that shares the engine at high concurrency; we haven't
separated how much of the gap that is.

Reproduce offline with `python -m pytest -q -s tests/python/test_model.py -k minimax_m2_published`.

## ERNIE 4.5

[Baidu's configuration](https://huggingface.co/baidu/ERNIE-4.5-21B-A3B-PT/blob/87db95487941cb39592ee0abca3b9155a6d19c5c/config.json)
is unchanged (Apache-2.0). The layer rule and shapes follow Transformers 5.0.0
([`modeling_ernie4_5_moe.py`](https://github.com/huggingface/transformers/blob/v5.0.0/src/transformers/models/ernie4_5_moe/modeling_ernie4_5_moe.py),
`Ernie4_5_MoeDecoderLayer`; its config class reads `moe_layer_end_index: -1` as the last layer).

The [SGLang Cookbook](https://github.com/sgl-project/sglang/blob/695903161e9d89a3117805ab9fc4756ff45adf4a/docs/cookbook/autoregressive/Baidu/Ernie4.5.mdx)
reports nine median TPOTs on one MI300X at TP 1 (SGLang 0.5.7, random prompts). They are compared
with the shipped `mi300x8-xgmi.sglang` calibration, which was fitted on other models, and with no
calibration. Nothing is fitted to these points, and they are not in the calibration corpus. The
figures are medians, so by the rule in [`public-calibration.md`](../docs/design/public-calibration.md)
each is predicted as a pure decode step with no prefill. Assume BF16 weights and KV, MTP off,
effective concurrency equal to max concurrency (the runs measured less: 14.1, 14.4 and 14.4 at 16;
57 and 59 at 64; 90 at 100), and every request at the run's mean prompt length plus half its mean
output (the random dataset's means are well below the nominal lengths).

| Input / output | Concurrency | Published ms | Calibrated ms | Estimate / published − 1 | Uncalibrated ms | Estimate / published − 1 |
|---|---:|---:|---:|---:|---:|---:|
| 1000 / 1000 | 1 | 4.09 | 12.65 | +209.2% | 1.94 | −52.7% |
| 1000 / 1000 | 16 | 12.16 | 31.37 | +158.0% | 7.51 | −38.2% |
| 1000 / 1000 | 100 | 24.62 | 39.50 | +60.5% | 10.21 | −58.5% |
| 1000 / 8000 | 1 | 4.13 | 12.72 | +208.0% | 1.96 | −52.6% |
| 1000 / 8000 | 16 | 12.09 | 32.39 | +167.9% | 7.81 | −35.4% |
| 1000 / 8000 | 64 | 19.15 | 42.46 | +121.7% | 10.95 | −42.8% |
| 8000 / 1000 | 1 | 4.22 | 12.78 | +202.8% | 1.97 | −53.2% |
| 8000 / 1000 | 16 | 14.24 | 33.28 | +133.7% | 8.07 | −43.3% |
| 8000 / 1000 | 64 | 28.31 | 46.49 | +64.2% | 12.14 | −57.1% |

The median absolute error is **158.0% calibrated** and **52.6% uncalibrated**: this is a miss, not
an accuracy claim. Every calibrated estimate is too slow and every uncalibrated one too fast. The
calibration's fixed per-step offset (`c0_s`, 8.17 ms) equals about 95% of the calibrated excess at
concurrency 1, but only 40–43% at 16 and 35–55% at 64 and 100. The likely cause, not a proven one,
is that the fit describes a different setup: its memory bandwidth is 1.56 TB/s against the data
sheet's 5.3 TB/s, and 15 of the 19 fit points committed here are 8-GPU runs (the other 4 are on
one GPU), while ERNIE ran on one GPU. The fit used 34 points; the InferenceMAX ones are not in the
repository, so their GPU counts are not checked here. The test has no accuracy bound, since one
chosen after seeing these errors would be arbitrary; it asserts only that all nine points are
modelled. Reproduce with `uv run pytest -q -s tests/python/test_model.py -k ernie45_published`.
