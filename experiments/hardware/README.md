# Hardware runs

Measurements of real deployments, used to check the cost model's predictions ([accuracy statement](../../docs/accuracy.md#measured-on-hardware)).

| File | What |
|---|---|
| `2026-12-13-h100.json` | 42 vLLM 0.32.0 runs on 1× and 4× H100 80GB SXM: Qwen3-30B-A3B (1 GPU, plan vs default), Llama-3.1-8B (TP1/TP2/TP4, TP4 vs DP4), Gemma-3-1B (TP1/2/4, PP2/PP4, DP4). Each run lists its exact vLLM flags, environment and summary (TPOT, TTFT, output tokens/s, errors). |

Runs were made with `lamport bench ab` and `lamport bench run` against `workloads/azure-conv-2023.yaml`, 64 closed-loop clients. Per-request records and engine logs are kept out of the repository because of their size; the summaries are the evidence for decisions 0012 and 0013.

**Run order:** the second engine start on a box ran 3–7% slower. Every comparison was run in both orders; `order_in_pair` and `round` record which ran first.

`python experiments/hardware/replay.py` replays each measured configuration through the serving simulator on the same requests (seed 0, 64 warm-up + 320 measured, 64 closed-loop clients) with the H100 public calibration, and prints measured vs simulated TPOT, median TTFT and output tokens/s.
