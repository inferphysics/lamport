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

Several targets together trace points of the cost/TPOT frontier; `--frontier` gives all of it ([below](#exact-frontier)).

### Calibrated sizing

`--calibration <name>.calib.yaml` (from `lamport calibrate fit`, for this machine file) runs every sweep or search on the calibrated model:
- **Measured bandwidths** become a fraction of the machine file's nominal figure, and that fraction carries over to each what-if machine. A memory system measured at 75% of its datasheet bandwidth is assumed to reach 75% of a faster one's. The same goes for measured link bandwidths.
- **Efficiencies, link latencies and overheads** are applied as measured, as `lamport plan --calibration` does.
- **Prices** apply to the nominal figures: what you would build or buy.

**`--bracket`** also runs the search with every fitted value at the end of its 95% interval that makes the machine slowest (lower bandwidths and efficiencies, higher latencies and overheads), and again at the fastest end. TPOT is monotone in each value, so the two runs bracket the answer: when the pessimistic, estimated and optimistic runs pick the same machine, the answer holds within the calibration's uncertainty. When they differ, more measurements are needed before choosing. A value fitted without an interval stays at its estimate in both runs.

**`--confidence P`** (with `--tpot-target-ms`) answers a different question: the cheapest machine whose plan meets each target with confidence at least `P` over the fitted values. It is described [below](#sizing-at-a-confidence-level).

At the unvaried machine this matches `lamport plan --calibration` exactly (`tests/python/test_sizing.py`). Carrying a measured fraction over to a different design is an assumption, and the report says which calibration was used.

### Price files (`prices-v1`)

Lamport does not know what silicon, memory or links cost; the vendor does. A price file gives:
- an optional fixed price per device;
- a linear price per device for each priced parameter: `price` per `per`, e.g. 400 per `1GB` of SRAM.

```
machine cost = device_count × (per_device + Σ price × value / per)
```

The sum runs over every priced parameter, varied or not. Each figure carries a `source` with a confidence level, as in machine files. The file is parsed strictly in the Rust core (`crates/lamport-core/src/prices.rs`), and its schema is `schemas/prices-v1.json`. `currency` names the unit: a currency, or `relative`.

A **`silicon-v1`** file can stand in for a price file wherever `--prices` is taken. It replaces the linear prices with a silicon cost model: die area, yield, memory, packaging, power, and the reticle and power limits ([silicon cost model](silicon-cost.md)).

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

**Design cuts (#548).** Before a machine is planned, its TPOT floor is compared with the target: per split the search tries, the split's roofline bound, tightened by the capacity-aware LP relaxation of its placement (the bound the search itself prunes by, #365), minimised over the splits. It costs a few LPs and no MILP. A floor above the target means every plan misses it, so the machine is ruled out, and so is every machine no larger on any monotone axis (property 1). A TTFT target only narrows the plans, so the floor holds with one. Cuts are off with a drafter (speculative decoding) and with `LAMPORT_DESIGN_CUTS=0`.
- **Measured** on three five-axis frontiers (Llama 3.1 8B): Corsair (360 machines: SRAM and LPDDR capacity, LPDDR and bridge bandwidth, cards), 244 plans without cuts and 31 with; SN40L-16 (108: SRAM, HBM and DDR capacity, HBM bandwidth, sockets), 30 and 14; Fractile-like (162: SRAM and stacked-DRAM capacity, stacked-DRAM and card-link bandwidth, devices), 104 and 28. The frontiers are identical.
- Not yet: bounds carried from one design to the next without an LP (the placement relaxation's multipliers), and rejected designs written out with what rejected them.

Plans are memoised, so several targets share work. Property 1 is checked on every comparable pair of planned machines. A violation, for example from solver tolerance, is reported as a warning, and the answer is then not guaranteed exact.

`tests/python/test_sizing.py` compares the answer with brute force over every machine on a grid. On the 84-machine Corsair grid above, the targets 50, 20, 5 and 2 ms together plan 68 machines.

### Sizing at a confidence level

`lamport size --calibration FILE --confidence 0.95 --tpot-target-ms T --prices P --vary ...` gives, per target:
- the cheapest machine on the calibration's estimates;
- the cheapest machine whose plan meets the target **with confidence at least 0.95**, its plan, and its TPOT at the bound;
- the premium the confidence costs (the second cost over the first, minus one);
- the first machine's TPOT at the bound, which shows whether it would already have been enough.

**The bound.**
1. The calibration has `k` fitted values with an interval (tier bandwidths, efficiencies, overheads, host time, link latency and bandwidth).
2. Each value is set at its one-sided bound on the slow side at level `1 − (1 − P)/k`. By Bonferroni, all `k` true values are on the fast side of their bounds at once with confidence at least `P`, whether or not the fits are independent.
3. TPOT never shrinks as a value moves to its slow side. So the plan chosen at the bound meets the target on the true values whenever all `k` are on the fast side, and the machine meets the target with confidence at least `P`.

**How the bounds are computed.**
- The fit's intervals are Student t intervals: a mean has `n − 1` degrees of freedom, an OLS coefficient `n − 2`.
- The bound at another level is rescaled from the stored interval with the exact t quantile (`python/lamport/tdist.py`).
- For efficiencies and link bandwidths, which are reciprocals of a fitted slope, the rescale is done on the slope.
- At `P = 1 − 0.025k` every bound is the slow end of the 95% interval, so the run equals the pessimistic run of `--bracket`. It differs only by the core's rounding of the t table, and the bound here is slightly further out.
- A value with no interval (too few points) stays at its estimate. The output lists it as **assumed exact**, so the statement is conditional on it. A tier bandwidth whose bound reaches zero is refused: measure more.

**Certificate: is it the cheapest?** The same command also runs the exact search with every fitted value at its **fast-side** bound, at the same level. A machine that misses the target even there misses it on the true values with confidence at least `P`. So with that confidence, no machine on the grid cheaper than this search's answer meets the target. Per target, the output says one of three things:
- **Certified.** The two answers cost the same, so with confidence at least `2P − 1` (Bonferroni over both sides), the robust machine is the cheapest on the grid that meets the target.
- **Not certified.** It gives the cost interval: the cheapest machine meeting the target costs at least the fast-side answer, and the robust answer meets it. More measurements narrow the interval.
- **No machine meets it**, even at the fast side. This certifies that the target is out of reach on the grid.

A fast-side efficiency is capped at 1, since no unit beats its peak. A fast-side link bandwidth whose slope interval reaches zero is refused: measure more.

**Which measurement to take next** (`--which-to-measure [--extra-runs 8]`, `measure.which_to_measure`):
- **What it does.** For each fitted value with an interval, it projects `N` more runs of that value alone, then sizes again at the same confidence. It ranks the values by what the runs would save, summed over targets, and by the certificates they would gain.
- **The projection** is the standard power calculation:
  - the new runs have the old ones' spread, so the standard error shrinks by `sqrt(n/(n+N))`;
  - the interval uses Student t at the new degrees of freedom;
  - efficiencies and link bandwidths are narrowed on the fitted slope.
- **It goes through the real path.** Each projected calibration is written out and read back by the strict loader, then sized by the same exact search.
- **Guaranteed properties.** A narrower interval can't make the answer dearer, the lower bound cheaper, or a certificate disappear. The tests check all three.
- **Values without an interval** are listed apart: measuring them makes the statement unconditional, not cheaper.
- **The estimate itself will move** with real runs. The projection says where measuring is worth it, not what it will find.

**What it covers.** Only uncertainty in the fitted values, under the fit's assumptions (independent, roughly Gaussian timing noise). It does not cover error in the model's form. Lamport's GPU predictions are not yet validated against measurements ([accuracy statement](../accuracy.md)), so the confidence is about the calibration, not about the model.

**Checks** (`tests/python/test_sizing_guarantees.py`):
- **Known truth.** 400 synthetic calibrations are drawn through the real Rust fit from a known bandwidth and efficiency with Gaussian noise.
  - Both true values are on the fast side of the joint 90% bounds in at least 90% of trials.
  - Each one-sided 95% bound covers its value 95% ± 3.5% of the time.
- **Brute force.** Both answers equal brute force over every machine on the grid.
- **Monotonicity.** Every machine planned on both the estimate and the bound is checked: TPOT must not shrink at the bound. A violation is reported as a warning.

### Exact frontier

`lamport size --frontier --prices P --vary ...` lists every machine on the grid that no other machine matches or beats on both cost and TPOT, from the cheapest machine with any plan to the fastest. Pairs with equal cost and equal TPOT are reported once. Each point gives:
- the machine and its plan;
- the **cost per millisecond of TPOT saved** over the previous point. This is a finite difference along the frontier: the discrete counterpart of a shadow price.

**Algorithm.** The frontier is found by repeated exact searches, run as described [above](#algorithm-and-exactness).
1. Search for the cheapest machine with any plan.
2. Search again for the cheapest machine whose TPOT is strictly lower than the last answer's.
3. Repeat until no machine is faster.

A later answer at the same cost replaces the earlier one, because it is faster. The searches share their plans, so the whole frontier costs little more than its fastest point: 11 of 18 machines planned on the Corsair test grid. A TTFT target applies to every point.

**`--bracket`** (with `--calibration`) also finds the frontier at the slow and fast ends of every 95% interval, and gives each point:
- its TPOT range across the intervals;
- whether it is **robust** or **fragile**. A point is fragile at an end where another machine on the grid is as cheap and at least as fast. At that end a different choice would be at least as good, so the choice depends on measurement uncertainty.

The ends move every fitted value together, so this checks two corners of the uncertainty, not every combination.

**Checks** (`tests/python/test_sizing_guarantees.py`):
- The frontier equals the Pareto set from brute force over every machine.
- Each point is the cheapest answer at its own TPOT.
- The costs per ms match the finite differences.
- The robust and fragile flags match brute-force dominance at each end.

### Necessary floors and slack

`--floors` (with `--tpot-target-ms`) adds two things per target, both found **off the grid**:

- **Necessary floor of each varied capacity, bandwidth and peak.**
  - Every other parameter is set to its largest grid value, with every combination of device counts tried. A search then finds the value below which the best plan misses the target.
  - The best plan's TPOT only improves as a resource grows. So *any* machine whose other parameters are within the grid's ranges needs more than the floor, on the grid or between its values. Example: "any machine needs more than 3.245 TB/s of HBM".
  - With `--confidence P`, the search runs with every fitted value at its fast-side bound, so each floor holds with confidence at least `P`.
- **Slack at the cheapest machine.**
  - This is the same search with the rest of that machine held fixed: how far each of its resources could shrink and still meet the target.
  - It is the continuous form of the binding report. It shows when the grid is too coarse. In the H100 example, the cheapest grid machine for 4 ms has 8 TB/s, but 5.44 TB/s would do.

**Search.**
- The search is a parallel k-section in log space. Each round plans one point per worker, until the bracket is within `rel_tol` (0.1%).
- It reports the bracket as **"needs more than A (B suffices)"**: A is a value where the target is missed, B one where it is met.
- The search starts at 1e-4 × the largest value, or at the least value the machine file allows, whichever is higher. For example, a tier must stay faster than the next one, so HBM bandwidth can't go below the host tier's.
- A floor is not proved sufficient: with everything else at its maximum, the floor can be a weak condition ("no floor").

**Checks** (`tests/python/test_sizing_guarantees.py`):
- Every bracket is re-planned directly: the target is missed at A and met at B.
- Off-grid machines below the floor all miss the target.
- The slack is never below the floor.
- 1 and 4 workers give overlapping brackets.
- The search stops at the machine file's limits instead of failing.

**Why not hand-written roofline bounds.** A lower bound written outside the cost model could overestimate the model's own TPOT. Examples:
- dataflow machines read SRAM-resident weights for free;
- MoE uses an expected maximum over devices;
- node sharing, LoRA and the pipeline cycle all add terms.

One unsound bound would silently void a certificate. So every bound here is the planner itself on a relaxed machine (larger resources, or fast-side calibration). That is sound wherever the monotonicity the search already checks holds.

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
- **Price files are linear per device.** For die area, yield, reticle and power limits, use a `silicon-v1` file instead ([silicon cost model](silicon-cost.md)). Volume discounts still need a file per scenario.
- **The binding report and the frontier's cost per ms are finite differences on the grid,** not dual prices.
- **Confidence and fragility cover the calibration's fitted values only,** not error in the model's form.
- **Predictions are uncalibrated,** as everywhere else in Lamport. Use the answers to compare designs. Use `lamport calibrate` with measurements from the silicon to tighten them.
