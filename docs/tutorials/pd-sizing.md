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
colocated: 9.33 req/s on 8 devices (2 colocated)
  colocated: 4 devices (tp=4 dp=1 pp=1), 4.66 req/s each; TTFT 1000 ms, TPOT 12.3 ms; batch 32, prefill utilisation 0.68, mixed step 22.2 ms, decode step 6.2 ms
disaggregated: 6.34 req/s on 8 devices (3 prefill, 1 decode)
  prefill: 2 devices (tp=2 dp=1 pp=1), 2.11 req/s each; TTFT 1000 ms; utilisation 0.51, mean prefill 239.6 ms, KV transfer 1.8 ms
  decode: 2 devices (tp=2 dp=1 pp=1), 8.68 req/s each; TPOT 18.6 ms; batch 64
verdict: colocate (disaggregated / colocated = 0.68x)
wrote pd.json
```

The verdict compares sustainable request rates and device counts. It is not a claim that
disaggregation is always better. Tighten or loosen the targets and rerun to see the split change.

## Size pre-silicon hardware

P/D sizing compares pools on existing machine files. The `size` command varies a machine
parameter instead. This example varies HBM-adjacent SRAM on the shipped two-card Corsair file:

```sh
lamport size \
  --model models/llama-3.1-70b \
  --machine machines/corsair-2card-bridged.yaml \
  --vary tier.sram.capacity_bytes=1GB,2GB,4GB,8GB \
  --concurrency 8 \
  --context 4096 \
  --weights mxint4 \
  --kv fp8
```

```text
        tier.sram.capacity_bytes   ms/token      tok/s  split            bottleneck
                             1GB     44.964        178  tp16 dp1 pp1     read:lpddr_bus
                      2147483648     23.162        345  tp16 dp1 pp1     read:lpddr_bus
                      4294967296      1.662       4815  tp4 dp1 pp4      compute
                      8589934592      1.357       5897  tp4 dp2 pp2      compute
```

In this sweep, increasing SRAM from 2 GB to 4 GB removes the LPDDR bottleneck and changes the best
split from TP 16 to TP 4 plus PP 4. Use `-o sizing.json` to keep the full row data.

## Different prefill and decode machines

For a heterogeneous deployment, add `--decode-machine` and optionally a KV connection bandwidth:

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

The command may write a `deployment-v1` record. If the verdict is `neither` or `colocated`, there
is no paired deployment record: plan the layout again using its own machine file.
