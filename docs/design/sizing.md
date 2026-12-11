# Pre-silicon sizing

`lamport size` answers two questions about hardware that may not exist yet. Both run the full planner (split search and exact placement) on what-if copies of a machine file.

- **Sweep:** how do the best plan and its bottleneck change as one parameter varies?
- **Inverse:** what is the cheapest machine whose best plan meets a TPOT target, and which resources bind?

## Parameters

Parameters are named by path. Their values follow the machine-file unit rules (`256MB`, `2TB/s`, or plain numbers). Every parameter is **per device**: per chiplet on Corsair, per socket on SN40L, per GPU otherwise.

| Path | Meaning | Sweep | Inverse |
|---|---|---|---|
| `tier.<name>.capacity_bytes` | Tier capacity | yes | yes, priced |
| `tier.<name>.read_bytes_per_s` | Bandwidth of the tier's path (shared by tiers on that path) | yes | yes, priced |
| `level.<name>.bytes_per_s` | Link bandwidth at a topology level | yes | yes, priced |
| `level.<name>.devices` | Units at a level, e.g. cards on a bridge; `device_count` follows | yes | yes |
| `level.<name>.hop_ns` | Link latency | yes | no |
| `peak.<format>` | Peak FLOPS in a format | yes | yes, priced |
| `efficiency.<kind>` | Fraction of peak | yes | no |

A varied machine is hypothetical, so its `vendor_totals` are dropped. A machine whose shared nodes list device ids can't vary `level.*.devices`, because a different device count would make those ids invalid.

## Sweep

```sh
lamport size --model models/llama-3.1-70b --machine machines/corsair-2card-bridged.yaml \
  --vary tier.sram.capacity_bytes=1GB,2GB,4GB,8GB --concurrency 8 --context 4096 --weights mxint4 --kv fp8
```

This prints the best plan's TPOT, throughput, split and bottleneck at each value.

## Inverse

```sh
lamport size --model models/llama-3.1-70b --machine machines/corsair-2card-bridged.yaml \
  --prices prices/illustrative-relative.yaml --tpot-target-ms 50,20,5 \
  --vary tier.sram.capacity_bytes=64MB,128MB,256MB,512MB,1GB,2GB,4GB \
  --vary tier.lpddr.read_bytes_per_s=25GB/s,50GB/s,100GB/s,200GB/s \
  --vary level.bridge.devices=1,2,4 --concurrency 8 --context 4096 --weights mxint4 --kv fp8
```

The command takes:
- a **grid**, the product of the `--vary` value lists;
- a **price file**;
- one or more **TPOT targets**;
- optionally, a **TTFT target** (`--ttft-target-ms`, with `--prompt` tokens, default the context) that every answer must also meet.

### TTFT target

With a TTFT target, a machine qualifies only if some plan meets both targets. The plan has to bring one `--prompt`-token request, alone on the deployment, to its first token within the TTFT target: the same unloaded TTFT that `lamport plan` reports.

The Rust split search (`CostModel::search_within`) returns the lowest-TPOT plan among those meeting the TTFT target. Each split is judged on its TPOT-optimal placement. The search's bounds are TPOT bounds, so pruning stays exact (`crates/lamport-core/tests/search.rs` checks this against enumeration).

The two targets can pull apart. On the 2-card Corsair with Llama-3.1-70B, the lowest-TPOT plan is tensor parallelism over all 16 chiplets: 73 ms TPOT, 824 ms TTFT for an 8,192-token prompt. A TTFT target 10% tighter selects TP=8 with two pipeline stages instead: 99 ms TPOT, 655 ms TTFT.

For each target it reports:
- the cheapest machine on the grid whose best plan meets the target;
- that machine's plan and bottleneck;
- the **binding** parameters: stepping one of them down a grid value misses the target, and the report gives the TPOT it would reach and the cost saved;
- what one step **up** in each parameter would buy, as TPOT and added cost;
- the parameters left at the grid's smallest value. The grid may need to go lower for these, since a cheaper machine might exist below them.

Several targets together trace the cost/TPOT frontier.

### Calibrated sizing

`--calibration <name>.calib.yaml` (from `lamport calibrate fit`, for this machine file) runs every sweep or search on the calibrated model:
- **Measured bandwidths** become a fraction of the machine file's nominal figure, and that fraction carries over to each what-if machine. A memory system measured at 75% of its datasheet bandwidth is assumed to reach 75% of a faster one's. The same goes for measured link bandwidths.
- **Efficiencies, link latencies and overheads** are applied as measured, as `lamport plan --calibration` does.
- **Prices** apply to the nominal figures: what you would build or buy.

**`--bracket`** also runs the search with every fitted value at the end of its 95% interval that makes the machine slowest (lower bandwidths and efficiencies, higher latencies and overheads), and again at the fastest end. TPOT is monotone in each value, so the two runs bracket the answer: when the pessimistic, estimated and optimistic runs pick the same machine, the answer holds within the calibration's uncertainty. When they differ, more measurements are needed before choosing. A value fitted without an interval stays at its estimate in both runs.

At the unvaried machine this matches `lamport plan --calibration` exactly (`tests/python/test_sizing.py`). Carrying a measured fraction over to a different design is an assumption, and the report says which calibration was used.

### Price files (`prices-v1`)

Lamport does not know what silicon, memory or links cost; the vendor does. A price file gives:
- an optional fixed price per device;
- a linear price per device for each priced parameter: `price` per `per`, e.g. 400 per `1GB` of SRAM.

```
machine cost = device_count × (per_device + Σ price × value / per)
```

The sum runs over every priced parameter, varied or not. Each figure carries a `source` with a confidence level, as in machine files. The file is parsed strictly in the Rust core (`crates/lamport-core/src/prices.rs`), and its schema is `schemas/prices-v1.json`. `currency` names the unit: a currency, or `relative`.

`prices/illustrative-relative.yaml` is **not sourced**. Every figure in it is assumed, chosen only so that SRAM costs far more per byte than LPDDR and bandwidth isn't free. Replace it with your own costs. No public cost model covers memory IP, masks, packaging and yield.

### Algorithm and exactness

The search is exact on the grid. It relies on two properties:

1. **The best plan's TPOT never gets worse as a capacity, bandwidth or peak grows.**
   - More capacity only adds feasible placements.
   - More bandwidth or compute never slows any plan.
   - The split search and placement are exact.
2. **Cost grows along every axis.** Every varied parameter except a device count must have a positive price, and the cost scales with the device count.

The search then runs as follows:
- **Largest machines first.** For each combination of device counts, the largest machine on the grid is planned. If none of them meets the target, the answer is "no machine on the grid" with no further planning.
- **Cheapest first.** Machines are popped from a heap in cost order. Before planning a machine, the search checks whether a machine at least as large on every monotone axis, with the same device counts, has already missed the target. If so, the machine is skipped without planning (property 1). Otherwise it is planned.
- **First hit is optimal.** The first machine that meets the target is returned. Every cheaper machine was either planned and missed, or ruled out by a larger one that missed.

More devices aren't assumed to help, so pruning never crosses device counts.

Plans are memoised, so several targets share work. Property 1 is checked on every comparable pair of planned machines. A violation, for example from solver tolerance, is reported as a warning, and the answer is then not guaranteed exact.

`tests/python/test_sizing.py` compares the answer with brute force over every machine on a grid. On the 84-machine Corsair grid above, the targets 50, 20, 5 and 2 ms together plan 68 machines.

### Compared with one parameter at a time

`experiments/sizing/one_at_a_time.py` compares the exact search with sizing by hand, made as strong as possible. The baseline:
- starts from the largest machine on the grid;
- lowers one parameter at a time to the smallest value that still meets the target;
- repeats until nothing changes;
- runs in every parameter order.

The setup:
- **Models:** Llama-3.1-8B, Llama-3.1-70B and Qwen3-30B-A3B.
- **Machines:**
  - Corsair, 2 cards: a grid of 84 machines over SRAM size, LPDDR bandwidth and card count.
  - SN40L: a grid of 144 machines over SRAM size, HBM size, HBM bandwidth and socket count.
- **Targets:** five TPOT targets each, from 1.05× to 4× the largest machine's TPOT.
- **Shared:** both methods use the same planner, grid and illustrative prices.

The full table is in `results/sizing/one-at-a-time.md`.

| | Cases where one-at-a-time costs more | Worst ratio |
|---|---|---|
| Best parameter order | **0 of 30** | 1.00× |
| Worst parameter order | 26 of 30 | 3.27× |

**Reading.**
- **No cost gain over the best order.** On these grids, one parameter at a time finds the cheapest machine if the parameters are taken in the right order. So the exact search does not beat it on cost.
- **The order matters, and isn't known in advance.** A wrong order costs up to 3.27× more. Finding the right one means trying every order (6 for three parameters, 24 for four), and each order plans 8–13 machines.
- **What the exact search adds.** One run, which planned 9–57 machines here, gives:
  - the cheapest machine with a proof that it is the cheapest on the grid;
  - the binding resources;
  - the other targets of the frontier from the same plans.
- **Its value is the guarantee and the explanation, not a lower cost than a careful engineer's best order.** Grids with more parameters or interacting resources may change this; these grids don't show it.

### Limits

- **TTFT is unloaded.** It is one request alone, not TTFT under queueing; `lamport pd` and the trace simulator cover TTFT under load.
- **TTFT uses each split's TPOT-optimal placement.** More resources can, in principle, move that placement to one with a slower prefill. The exactness argument then rests on the monotonicity check, which warns if this happens.
- **The answer is the cheapest machine on the grid,** not in a continuous space. Vendors choose from discrete options (SRAM macros, memory stacks, link counts), and capacity matters in steps (weights fit or not), so a grid matches the decision.
- **Prices are linear per device.** Volume discounts, yield and non-linear area costs need a price file per scenario.
- **The binding report is a finite difference on the grid,** not a dual price.
- **Predictions are uncalibrated,** as everywhere else in Lamport. Use the answers to compare designs. Use `lamport calibrate` with measurements from the silicon to tighten them.
