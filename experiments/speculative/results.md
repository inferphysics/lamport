
### uncalibrated

| Case | Published | Lamport | TPOT |
|---|---|---|---|
| DeepSeek-V3 MTP, k=3, length 2.18 (a=0.601) | 1.60x | 1.33x | 15.3 -> 11.5 ms |
| DeepSeek-V3 MTP, k=4, length 2.44 (a=0.631) | 1.61x | 1.41x | 15.3 -> 10.8 ms |
| 70B + llama-3.2-1b, k=10 | 3.55x | implied a=0.787 (4.36 tokens/step) | plain 15.47 ms |
| 70B + llama-3.2-3b, k=10 | 3.16x | implied a=0.817 (4.88 tokens/step) | plain 15.47 ms |
| 70B + llama-3.1-8b, k=10 | 2.63x | implied a=0.853 (5.62 tokens/step) | plain 15.47 ms |

### public vLLM calibration

| Case | Published | Lamport | TPOT |
|---|---|---|---|
| DeepSeek-V3 MTP, k=3, length 2.18 (a=0.601) | 1.60x | 1.40x | 23.5 -> 16.7 ms |
| DeepSeek-V3 MTP, k=4, length 2.44 (a=0.631) | 1.61x | 1.49x | 23.5 -> 15.7 ms |
| 70B + llama-3.2-1b, k=10 | 3.55x | implied a=0.780 (4.25 tokens/step) | plain 22.68 ms |
| 70B + llama-3.2-3b, k=10 | 3.16x | implied a=0.807 (4.69 tokens/step) | plain 22.68 ms |
| 70B + llama-3.1-8b, k=10 | 2.63x | implied a=0.841 (5.35 tokens/step) | plain 22.68 ms |
