# Can a cached prefix reach a Trillium slice in time?

On a `ct6e-standard-8t` VM, a 4,096-token Llama 3.1 8B prefix has a
chance to fit a 3 ms restore window at TP8. At TP4 even the port ceiling
rules it out. For Qwen3-30B-A3B, doubling TP from 4 to 8 doubles the
aggregate traffic without shortening the port transfer.

Run from the repository root with Lamport installed. No TPU or model
weights are required.

```sh
python experiments/trillium/restore.py --window-ms 3
python experiments/trillium/restore.py --window-ms 3 --shared-gb-s 160
python experiments/trillium/restore.py --window-ms 3 --pool-gib 0.5
```

## One cold restore

One TP group needs a complete BF16 prefix before the first decode step.
Each rank reads its own copy in parallel. There is no host deduplication,
chip multicast or overlap with decode. Google's [single-host example](https://github.com/google/tpu-sync/tree/73b493fb824a93caf95cff181c99723d71099c54/examples/kv_host_offloading)
illustrates the save and restore operation. This calculation abstracts away
its runtime, allocator and block layout.

For each model, subtract the HBM use of an empty context from that of
the full one in `CostModel.step`. This counts replicated KV heads. Check
the result against `analyse`'s serial byte budget on the PCIe path, with
the time target set to resident TPOT plus the restore window. This is a
one-time delay. Subsequent resident tokens incur no restore charge.

| Model | TP | MiB per rank | MiB across ranks | Port minimum, ms | Host GB/s needed in 3 ms |
|---|---:|---:|---:|---:|---:|
| Llama 3.1 8B | 4 | 128 | 512 | 4.25984 | 178.957 |
| Llama 3.1 8B | 8 | 64 | 512 | 2.12992 | 178.957 |
| Qwen3-30B-A3B | 4 | 96 | 384 | 3.19488 | 134.218 |
| Qwen3-30B-A3B | 8 | 96 | 768 | 3.19488 | 268.435 |

Llama has eight KV heads. Qwen has four, so TP8 replicates them.
With `B` bytes per rank, a port ceiling `P` and a shared read ceiling `S`,
the transfer needs at least `max(B/P, TP*B/S)` seconds. Supplying a
hypothetical 160 GB/s shared ceiling rules out even Llama TP8. The
3 ms window and 160 GB/s are example inputs. An `open` result only
passes these necessary conditions. Measure actual DMA throughput and
startup, NUMA contention, simultaneous reads and HBM headroom before
counting on it.

## What the machine file can support

- [Cloud TPU v6e](https://docs.cloud.google.com/tpu/docs/v6e) lists a
  Gen5 x8 host interface per chip. [Intel 863931, Fig. 12](https://cdrdv2-public.intel.com/863931/863931_Platform%20Evaluation%20Guide%20for%20Multi-ARC%20Solution_Rev1p0.pdf#page=20)
  gives the encoding and line rate. In one direction, `32e9 * 8 * (128/130) / 8`
  is 31.508 GB/s before packet overhead. The eight ports share a host.
- The physical host has 1,536 GiB. [Compute Engine](https://docs.cloud.google.com/compute/docs/tpus/tpu-machines)
  assigns 1,440 GiB to this VM. Equal shares across all eight chips cap
  each at 180 GiB before OS and runtime use. At 96 MiB per copy this
  lowers the nominal ceiling from 2,048 to 1,920 slots per rank. Use
  `--pool-gib` for the total available staging pool. With 0.5 GiB, each
  rank gets 64 MiB, enough for just one Llama TP8 copy.
- Host memory is scratch only. The planner still has to fit every active
  weight and KV byte in the 31.25 GiB of usable HBM per chip. The
  single-chip file is unchanged.

Run `python experiments/trillium/check.py` for the separate resident TPOT
comparisons and their source links in the script. The model still
underestimates those published latencies by 31–71%. No transfer
measurement or calibration is inferred from them.
