# Traces

Downloaded by `experiments/headroom/fetch_traces.py`, which verifies every SHA-256 below. The files themselves are not committed.

| File | Source (pinned revision) | SHA-256 | Licence |
|---|---|---|---|
| `AzureLLMInferenceTrace_conv.csv` | `Azure/AzurePublicDataset@77ed9f007086c68a9780a2091a1259523fef508d:data/` | `2f1e5b666d4e3055fdbba98598ce2ec307767b9064e03e2fa46676dbcc7d0bf8` | CC-BY-4.0 |
| `AzureLLMInferenceTrace_code.csv` | same | `54e9a6d2a4bd06ba1e060304b900abbc74cbea53de96506e60fe5bb4f2277fb6` | CC-BY-4.0 |
| `mooncake_mooncake_trace.jsonl` | `kvcache-ai/Mooncake@2e4f2c8fbf63d78d2f9594e59e4504b3d5f488af:FAST25-release/arxiv-trace/mooncake_trace.jsonl` | `b434f1816a707f4bac697235588184ebc374c9907cb981bb65fb0643471fe711` | Apache-2.0 |
| `mooncake_conversation_trace.jsonl` | same revision, `FAST25-release/traces/conversation_trace.jsonl` | `b8cbb061a85206d729d91cdc2981f43c9e0d99209dce588d3af5f7934408b9df` | Apache-2.0 |
| `mooncake_toolagent_trace.jsonl` | same revision, `FAST25-release/traces/toolagent_trace.jsonl` | `48a2db1a13d3bc05e6330140c64f604ba366df20d3c9e128b5c35a01c1fa5f71` | Apache-2.0 |
| `BurstGPT_1.csv` | `HPMLL/BurstGPT@d895a53bb7b8ec137d0d2fe203b335835a78c10a:data/BurstGPT_1.csv` | `46fc9480ef0b748ecb2b51d512ff08c196b031782cbe6f78e28044d768e86d5a` | CC-BY-4.0 |
| `BurstGPT_2.csv` | `HPMLL/BurstGPT@v2.0:BurstGPT_2.csv` | `44bf5942b03fca42c01a226a545ad3a750ec62688faecd67b6831c56a8928bf7` | CC-BY-4.0 |

Azure rows are `TIMESTAMP, ContextTokens, GeneratedTokens`. Mooncake rows are JSON with `timestamp` (ms), `input_length`, `output_length` and `hash_ids` (512-token prefix blocks, which give prefix reuse). BurstGPT rows are `Timestamp, Model, Request tokens, Response tokens, Total tokens, Log Type`: the prompt is `Request tokens` and the output is `Response tokens`, and failed exchanges (zero `Response tokens`) are dropped.
