# Prefill/decode sizing

This walkthrough compares colocated and prefill/decode layouts with the shipped Llama 3.1 8B
config, H100 machine file, and Mooncake conversation workload.

Run it from the repository root.

## Compare two layouts

Mean TTFT and TPOT targets are passed in milliseconds:

```sh
lamport pd \
  --model models/llama-3.1-8b \
  --machine machines/h100x8-nvlink.yaml \
  --workload workloads/mooncake-conversation.yaml \
  --ttft-target-ms 1000 \
  --tpot-target-ms 100 \
  -o pd.json
```

```text
uncalibrated model (add --calibration public, or a calibrate-fit file)
targets: TTFT 1000 ms (mean), TPOT 100 ms
colocated: 11.50 req/s on 8 devices (2 colocated)
  colocated: 4 devices (tp=4 dp=1 pp=1), 5.75 req/s each; TTFT 1000 ms, TPOT 11.7 ms; batch 32 (22.7 decoding on average), prefill utilisation 0.74, prefill work 58% of the time, decode step 4.9 ms, slot wait 23 ms, prefix cache 1.66M tokens, hit 5%
  energy: 1.13 req/s per kW, 2.64 J per output token at 10.20 kW (power figures: assumed)
disaggregated: 8.17 req/s on 8 devices (3 prefill, 1 decode)
  prefill: 2 devices (tp=2 dp=1 pp=1), 2.72 req/s each; TTFT 1000 ms; utilisation 0.58, mean prefill 214.2 ms, KV transfer 1.7 ms, prefix cache 0.96M tokens, hit 6%
  decode: 2 devices (tp=2 dp=1 pp=1), 10.28 req/s each; TPOT 18.5 ms; batch 64
  energy: 0.80 req/s per kW, 3.71 J per output token at 10.20 kW (power figures: assumed)
verdict: colocate (disaggregated / colocated = 0.71x)
wrote pd.json
```

The Mooncake workloads carry a prefix-cache curve measured on their trace, so each instance prefills only the part of each prompt its free KV doesn't already hold. Here that is 5–6% of prompt tokens. `--no-prefix-cache` turns it off ([decision 0019](../decisions/0019-prefix-reuse-planning-input.md)).

The verdict compares sustainable request rates and device counts. It is not a claim that
disaggregation is always better. Tighten or loosen the targets and rerun to see the split change.

## Size pre-silicon hardware

P/D sizing compares pools on existing machine files. The `size` command varies a machine
parameter instead. This example varies on-chip SRAM on the shipped two-card Corsair file:

```sh
lamport size \
  --model models/llama-3.1-70b \
  --machine machines/corsair-2card-bridged.yaml \
  --vary "tier.sram.capacity_bytes=1GB,2GB,4GB,8GB" \
  --concurrency 8 \
  --context 4096 \
  --weights mxint4 \
  --kv fp8
```

```text
        tier.sram.capacity_bytes   ms/token      tok/s  split            bottleneck
                             1GB     44.964        178  tp16 dp1 pp1     read:lpddr_bus
                             2GB     25.965        308  tp16 dp1 pp1     read:lpddr_bus
                             4GB      1.662       4815  tp4 dp1 pp4      compute
                             8GB      1.357       5897  tp4 dp2 pp2      compute
```

In this sweep, increasing SRAM from 2 GB to 4 GB removes the LPDDR bottleneck and changes the best
split from TP 16 to TP 4 plus PP 4. Use `-o sizing.json` to keep the full row data.

## Different prefill and decode machines

For a heterogeneous deployment, add `--decode-machine` and its required KV connection bandwidth:

```sh
lamport pd \
  --model models/llama-3.1-8b \
  --machine machines/h100x8-nvlink.yaml \
  --decode-machine machines/h200x8-nvlink.yaml \
  --link-bytes-per-s 50GB/s \
  --workload workloads/mooncake-conversation.yaml \
  --ttft-target-ms 1000 \
  --tpot-target-ms 100 \
  --deployment deployment.json
```

With `--decode-machine`, the verdict is either `pair the machines` or `run each separately`. Lamport
writes the `deployment-v2` record only when the verdict is `pair the machines`; if it recommends
running separately, plan each machine with its own `lamport pd` command.
