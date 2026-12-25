# Changelog

Notable changes per release. Release notes with examples are on the [releases page](https://github.com/inferphysics/lamport/releases). Predictions are uncalibrated by default in every release; public calibrations and their held-out errors are in the [accuracy statement](docs/accuracy.md).

## Unreleased

### Added
- **Desktop and workstation cards** (`rtx4060ti-16g-1`, `rtx5060ti-16g-1`, `arc-pro-b60-1`): one GeForce RTX 4060 Ti 16GB (288 GB/s), RTX 5060 Ti 16GB (448 GB/s) or Intel Arc Pro B60 24GB (456 GB/s), resident inference. Memory, bandwidth, PCIe and power come from NVIDIA, Intel and board-partner data sheets. Neither vendor publishes a dense FP16 matrix rate for these cards, so compute is derived and labelled `assumed`: NVIDIA's AI TOPS scaled by the RTX 4090's and 5090's whitepaper ratios, and half the B60's published 197 INT8 TOPS. Decode on these cards is bandwidth-bound, so the assumption reaches mainly prefill and TTFT; measured rates replace it when someone runs the RTX 4060 probe on one.
- **A prefix cache across memory tiers** (`pd --prefix-cache-tier TIER`, `--decode-prefix-cache-tier`, a graph pool's `prefix_cache_tier`; #337): the prefix cache extends past the KV tier into a lower tier of the machine file, such as an H100 server's host memory or SN40L's DDR, as KV offloading does (vLLM's offloading connector, LMCache, SGLang HiCache). The hit rate comes from the workload's curve at the total size. LRU keeps exactly what a cache of the KV tier's size would hold there, so hits beyond that share come from the lower tier and wait for their KV to be read back over its path; the wait counts toward TTFT, as the hand-off does. The simulator delays such requests by the same read-back, and replays traces through a two-level LRU. On 8x H100 (TTFT 2 s, TPOT 30 ms, calibrated), host memory takes Llama-3.1-70B on the tool-and-agent trace from 1.75 to 2.27 req/s (+30%): the hit rate goes from 42% to 57%, the trace's ceiling, with a 2.4 ms mean read-back. Off by default, as it is in the engines. A tier on the decode machine that serves whole sessions (SN40L-16's DDR beside H100 prefill) met both of #337's kill criteria on this trace: it saved no prefill machines, and SN40L-16 alone still meets no layout, so Lamport does not plan one yet ([decision 0020](docs/decisions/0020-prefix-cache-tiers.md)).
- **Prefix caching in sizing** (`workload-v1` `prefix_cache`, decision 0019, #93): a workload can say how its prompts reuse prefixes, either as a fixed `hit_rate` or as a curve measured on a trace: per prompt-length bin, the share of prompt tokens an LRU cache serves at each cache size, in seconds of traffic. The Mooncake workloads now ship such curves (`experiments/fit_workloads.py`). `lamport pd`, `--decode-machine` and `--deployment-graph` prefill only each prompt's uncached suffix. Each instance's cache is its plan's free KV beside its batch, so its rate and hit rate are solved together, and a plan that frees KV (FP8 KV, fewer weight replicas) hits more. The simulator starts each prompt after its cached prefix, and can replay a trace's prefix blocks through per-instance LRU caches. On 8x H100 (TTFT 2 s, TPOT 50 ms), the colocated rate rises 32% for Llama-3.1-8B and 50% for Llama-3.1-70B on the tool-and-agent trace, and 3% and 18% on the conversation trace. The curves treat a prompt's blocks as used tail first, so a prefix's head is evicted last, as in vLLM (corrected in #337). Workloads without `prefix_cache` plan exactly as before; `pd --no-prefix-cache` ignores it. The router is assumed prefix-aware, and the record says so ([decision](docs/decisions/0019-prefix-reuse-planning-input.md)).
- **Launch settings in graph records** (`pd --deployment-graph --engine vllm --deployment FILE`, #321): every role on a pool with engines (`--engine`, or a pool's `engines` in the graph file) carries its launch settings, one launch per machine; a role on several machines fills each of them, so it may run more instances than the solve needs, never fewer ([record](docs/design/deployment-record.md)).
- **Draft machine files from the schema**: `lamport schema --draft [--name NAME]` prints a draft machine file generated from the machine schema. Every field appears once, with required ones empty and optional ones commented out. Every block that carries figures has an empty `source: {ref, confidence}`, and each field gives its allowed values, unit and default. There are no figures. `lamport vendor init DIR --name NAME` without `--from` now writes this draft to the private workspace's `machines/NAME.yaml`, instead of leaving `machines/` empty. A draft fails `lamport check` until it is filled in ([machine file](docs/design/machine-file.md#starting-a-new-file)).
- **`pd --deployment-graph --simulate N`** (#321): the solve's highest-rate deployment checked by simulation, as `pd --simulate` checks one machine: every instance on its own pool's cost model, prefill handing off over the queued links. It reports the metrics at the solve's rate and the highest simulated rate meeting the mean targets.
- **P99 tail planning for deployment graphs** (`pd --deployment-graph --tail`, decision 0018 step 7, #310): the outer solve's highest-rate deployment is certified by replicated simulation, every instance on its own pool's cost model and each prefill instance's KV on its pool pair's queued link, the graph link's `bytes_per_s` shared by every hand-off crossing it. A two-pool graph simulates exactly as `pd --decode-machine` does. With it are certified up to `--candidates` re-solves that leave out the answer's busiest link, every link, the prefill configurations it hands off from, a pool it uses, or colocated instances; the pick is the highest certified rate (#322; [design](docs/design/tail.md#deployment-graphs)). Since the solve counts the link's queue (#319), its answer has certified highest on every case we ran, including #318's 10 GB/s case (156.4 req/s, where it certified at no rate before); the candidates guard against deployments the mean-target solve still ranks wrongly, and show which re-solves fail.
- **Deployment graphs** (`lamport pd --deployment-graph FILE`, decision 0018 step 6): a `deployment-graph-v1` file lists machine pools (a machine file and a count, with optional prices, calibration and formats per pool, and what each may run: prefill, decode, colocated, or prefill and decode inside one machine) and the links between them. The outer solve picks how many machines of each pool run what, and where the KV goes: the highest rate, or with `--target-rps` (prices on every pool) the cheapest deployment for each rate. It covers any number of pools, mixes of pools serving whole requests and pools paired over links, and each prefill instance's hand-off to its decode instance. Above 5 pools or 6 decode targets the solve is exact only over those its relaxation uses most, and the output says so; `--exact` lifts the limit. A two-pool file gives `pd --decode-machine`'s paired rate on every shipped case. With `--deployment FILE` it writes a `deployment-v2` record of kind `graph` (#308): a pool per graph pool in use, a role per configuration chosen, and a KV link from each prefill role to its decode role; links over one graph link share it as a `fabric`. `--simulate` and `--tail` check it, and `--engine` writes launch settings (above), and `lamport export` refuses graph records for now ([design](docs/design/heterogeneous-graph.md), example `graphs/h100-a100-sn40l.yaml`).
- **The cheapest mix of two machine types through the outer solve** (#309): `pd --decode-machine --target-rps` now also solves the two machines as a graph, so it can split the fleet (some machines of one type colocated, a machine of the other on its own, and paired machines together) and mix instance sizes. It replaces the one-pair options only when cheaper; on the shipped cases it was 5.6-20% cheaper at 400 req/s in 5 of 12 price settings and the same elsewhere. `--deployment` then writes a `graph` record. Graph-file links without `bytes_per_s` are the machines' own lanes: `device_bytes_per_s` per device on the machines that send and receive over them, as `--decode-machine` assumes without `--link-capacity-bytes-per-s`.
- **Multi-model residency** (#233): `lamport pd --mix MODEL=SHARE` (repeatable; `--reconfig-ms`) sizes several models on one machine as a whole. A machine file now says how a device holds several models (`device.multi_model`: a hot tier for the active model, a store tier for all of them; set on `sn40l-8` and `sn40l-16` from arXiv 2405.07518v2), and only such a machine can be sized for a mix. Each model is sized on the hot tier with its footprint taken from its own plan; the machine serves one model at a time, so models share its time: each model's wait for the server (from the polling model in `polling.py`, checked against a simulated server) comes out of its TTFT, the output gives the total rate the mix sustains, each model's tier footprint and switch-in time, and which models do not run at all. The TTFT target is reported as given, with the wait beside it. `lamport plan --mix` plans each model on the hot tier (footprint, switch-in, cold-start TTFT) and writes `<plan>.mix.json`. `--mix` is refused with `--tail`, `--simulate`, `--engine`, `--deployment`, `--target-rps` and `--decode-machine`. No shipped machine file sets `reconfig_ns` (no source states it): until `--reconfig-ms` or a sourced value is given, reconfiguration is costed as zero and the output says so.
- **Export to orchestrators** (`lamport export RECORD --to dynamo|llm-d`, #235): a prefill/decode deployment record becomes NVIDIA Dynamo's `DynamoGraphDeployment` (v1.8.0) or llm-d's `DisaggregatedSet` and router values (v1.1.0). Each role runs exactly its recorded vLLM arguments. A role whose machine has no engine given is plan-only: sized placeholder pods, annotated. llm-d's `peakPrefillThroughput` comes from Lamport's predicted prefill rate. Deployment records now carry each role's launch settings (`pd --engine`, and `--decode-engine` for the decode machine) and its prefill tokens/s ([design](docs/design/deployment-record.md#exporting-to-orchestrators)).
- **Energy per token** (#232): machine files take an optional `power` block (device idle and full-rate watts, host watts, a required source). `lamport pd` reports requests/s per kW and joules per output token for each layout, and `pd --decode-machine` for the paired layout and for the two machines run separately. `lamport plan` reports tokens/s per kW. Prefill instances draw power in proportion to their load; decode and colocated instances draw full-rate power, an upper bound. Power figures ship for `h100x8-nvlink`, `h200x8-nvlink`, `b200x8-nvlink`, `a100x8-nvlink` (DGX system maxima) and `sn40l-8`/`sn40l-16` (SambaRack datasheet), with idle power assumed ([machine file](docs/design/machine-file.md#power)).
- **P99 tail planning for mixed layouts** (`pd --decode-machine --tail`, #231): each paired candidate is certified by replicated simulation, with every instance on its own machine's cost model and each prompt's KV hand-off on the link. The verdict compares the best certified paired rate with the sum of each machine's best certified rate alone, on the same devices, and the report says which wins. `--tail` with `--simulate`, `--deployment` or `--target-rps` is still refused ([design](docs/design/tail.md#mixed-machines)).
- **KV hand-off between machines** (`pd --decode-machine --link-overhead-us N --kv-relayout --kv-layerwise`, #230): the connector's fixed cost per request (measured), re-blocking the KV on arrival when the engines' page size or head layout differ, and layer-wise streaming that overlaps prefill. The overlap exposes only what the remaining `(L-1)/L` of each prompt's prefill can't hide, and never less than one layer's share. All three are off by default, written to the deployment record's link, and used by `--simulate` and `--target-rps`.
- **Per-role formats** (`pd --decode-machine --decode-weights/--decode-kv/--decode-experts`, #229): each machine keeps its own formats, for example FP8 prefill on GPUs and BF16 decode on SN40L. When the KV formats differ, the KV crosses in the prefill format and the decode machine converts it. The conversion is charged at the bandwidth of the tiers where its plan keeps KV, and flagged when lossy. A decode machine with no tier for that KV format is refused, and the deployment record's link carries the conversion.
- **Sizing a mix of machines** (`lamport pd --decode-machine --target-rps R1,R2 --prices A --decode-prices B`, #228): for each target rate, the cheapest number of copies of each machine. Prefill copies run prefill instances and decode copies run decode instances, and an instance never spans two copies. This is compared with buying only one machine type, each copy running its best layout, so the answer says when pairing pays at your prices.
- **Deployment record** (`deployment-v1`, #227): `lamport pd --deployment FILE` writes the recommended layout as one file. It holds every role (colocated, or prefill and decode), the machine each runs on, its instances and their devices, the `plan-v1` IR it runs, the link between roles, and the binding role. It is validated in Rust before it is written: one model, roles that fit their machines without overlapping, and a KV link from prefill to decode ([design](docs/design/deployment-record.md)).
- **`lamport pd --decode-machine`** (#221): prefill instances on one machine file, decode instances on another (for example GPU prefill and another vendor's decode), the KV crossing a link you give (`--link-bytes-per-s`, `--link-latency-us`), each machine with its own calibration (`--decode-calibration`). It reports the paired layout, which pool binds, each machine's best layout on its own, and whether to pair the machines or run each separately ([cost model](docs/design/cost-model.md), [decision 0015](docs/decisions/0015-heterogeneous-deployments.md)).
- **Gemma 4** (`gemma-4-12b`, `gemma-4-26b-a4b`, `gemma-4-31b`; #136): `gemma4` and `gemma4_unified` configs, with wider full-attention layers on their own KV heads and, on 26B-A4B, a dense MLP beside 128 routed experts. Full layers that reuse the key as the value are costed as vLLM runs them (both projections, both cache halves). The language model matches each checkpoint to the element; vision and audio encoders are not modelled.
- **Qwen3.6** (`qwen3.6-27b`, `qwen3.6-35b-a3b`): pinned configs; Qwen3.5's architecture with new weights, matching both checkpoints to the byte (#139).
- **SGLang public calibration on 8× B200** (hackathon challenge 7): 27 sourced SGLang Cookbook points for Qwen3-235B-A22B (nine runs, plain `--tp 8`, pinned commit) take the B200 SGLang corpus to four models and its held-out-model error from 55% to 25%, so `b200x8-nvlink.sglang.calib.yaml` ships. `models/qwen3-235b-a22b` added (exact parameter count).
- **Dev container** (#121): `.devcontainer/` with Python 3.12, uv, Rust and the CMake/libclang toolchain HiGHS needs, so building from source needs only Docker. CI builds the image and runs the test suite inside it, and publishes `ghcr.io/inferphysics/lamport-dev` from `main` and releases ([CONTRIBUTING](CONTRIBUTING.md#dev-container)).
- **Tenstorrent p300x2** (TT-QuietBox 2, 4 Blackhole chips) machine file, and a check against tt-inference-server's measured results ([accuracy](docs/accuracy.md#tenstorrent-blackhole-against-measured-results); #124).
- **`lamport calibrate import --from tt-inference-server`** (#125): the `measured` entries in Tenstorrent's tt-inference-server `model_performance_reference.json` become a public-calibration corpus. Each run's layout comes from `release_model_spec.json` (`--spec`), and theoretical targets are never read ([design](docs/design/public-calibration.md#importing-tt-inference-server-results)).
- **`lamport calibrate public --json`** (#44, #55, by muziyongshixin): the fit as JSON on stdout (schema `calib-public-v1`), for scripts and CI.
- **`single_batch` corpus points:** a run that sends all its prompts at once is predicted with no prompts arriving during decode, and with its prompts queued for prefill (#124).
- **Tenstorrent per-model check** (`experiments/tenstorrent/per_model.py`; #142): every measured p300x2 result for a model Lamport ships, 22 points. Dense decode fits BF16 weights; MoE decode is 3–6× slower than predicted, so MoE points stay out of any Tenstorrent calibration ([accuracy](docs/accuracy.md#every-measured-model)).

### Changed

- **Shipped workloads use the trace's own lengths.** `workloads/*.yaml` gave prompt and output lengths as lognormals through each trace's median and p99, which misstate the mean: the Mooncake tool-and-agent trace's mean output is 182 tokens, and its lognormal gave 87; its mean prompt is 8,597 and the lognormal gave about 10,200. `experiments/fit_workloads.py` now writes each distribution as 1,024 equal-count strata of the trace's sorted lengths, each as its mean (`samples`), so means match the trace to rounding. Prefix-cache curves are unchanged. Plans on these workloads move: on 8x H100, Llama-3.1-8B on `azure-code-2023` at TTFT 300 ms and TPOT 8 ms no longer disaggregates (1.03x, inside the tie band, against 1.17x before), and no shipped workload disaggregates Llama-3.1-8B on one 8x H100 by more than the tie band. Figures quoted in entries below for #317, #319, #322, #310, #309 and #327, and in the design notes' evidence sections, were measured on the lognormal workloads and are not rerun; the #93 and #337 figures above are. The old Azure code workload is kept as a test fixture (`tests/python/fixtures/azure-code-lognormal.yaml`) for tests of the disaggregated path.
- **Simulator routing ties are spread** (#310, #317): among instances equally loaded (idle prefill instances, say), a request goes to the one given the fewest requests so far, then to the first listed, as a round-robin router would. Before, ties went by memory address, which in practice sent nearly every request to the first idle prefill instance (407 of 600 in one run), so all KV left on that instance's lanes; runs now also repeat exactly. With instances of different speeds (a deployment graph's), routing picks the one that would drain its work soonest.
- **The outer solve counts the link's queue too** (#319): `pd --deployment-graph`, and the graph solve behind `pd --decode-machine`, rate each decode configuration at a load per link and decode size, and each prefill configuration at that load less the link's M/G/1 queueing (sending lanes, receiving lanes, any given capacity). A configuration rated at a given link's load holds that link to it. Loads come from the paired sizer at every machine of both pools, then at the machine counts each solve used, re-solving until no new load appears. A two-pool graph gives `pd --decode-machine`'s rate on every shipped case, to 1e-9, with the same instances; before, it took the pools' rates at a full link.
- **`pd --decode-machine` counts the link's lanes and queue** (#317): a hand-off lands on its own instances' devices, so a paired layout now has enough prefill and decode instances for the KV's bandwidth at each end, and its mean TTFT includes M/G/1 queueing on the sending lanes, the receiving lanes and any given link capacity. Instances are added to carry it, and the rate is lowered only when whole machines can't. `--target-rps` sizing buys the same instances. Over 2 GB/s per device (`llama-3.1-8b`, `azure-code-2023`, H100 prefill, SN40L decode, TTFT 2 s, TPOT 50 ms), the best layout moves from three 1-device prefill instances feeding one 1-device decode instance to one 8-device instance on each side, at 64.5 req/s, and certifies at P99 at 54–60 req/s; the old layouts certified at 3.3–7.6 (with the routing ties above). The analytic mean TTFT is within 40% of the simulated one up to 95% lane use. Over 50 GB/s nothing changes (190.8 req/s, certified 178.9).
- **KV links queue in the simulator** (decision 0018 step 7, #310): `pd --decode-machine --tail` and `--simulate` send each hand-off over the link as a transfer that shares the prefill and decode instances' lanes with every other transfer in flight (max-min fair), instead of a fixed delay per request. A hand-off alone takes the same time as before. A busy link now queues: on `llama-3.1-8b` with `azure-code-2023`, H100 prefill and SN40L decode over 2 GB/s per device (four 2-device instances each side), P99 TTFT is 378 ms against 351 ms with the delay at 10% of the analytic rate, 1.0 s at 50% and 2.7 s at the analytic rate, where the lanes run at 95%; the delay stays at 351–355 ms throughout. Over 50 GB/s the two agree within 4% of P99 TTFT up to the analytic rate. Simulation results report the P99 hand-off time (`SimResult.handoff`).
- **`pd` JSON always has `targets.ttft_charge_s`** (#233): the switch time charged to the TTFT target by `--mix`, in seconds. It is 0 without `--mix`; `targets.ttft_s` stays the target as given.

### Fixed
- **Prefill beside speculating decodes** (#327): a colocated mixed step's prefill chunk took the step's time per accepted token, not its wall time, so with `--spec-k` colocated prefill came out about `tokens_per_step` times too fast (3.3x at k=4, acceptance 0.79). `prefill_time` now sums each step's wall time, and a colocated layout's TPOT divides its mixed-step time by the tokens each decode accepts. Prefill-only pools and runs without speculation are unchanged. On `llama-3.1-70b` (H100 prefill with public calibration, SN40L-16 decode, both speculating with a Llama 3.2 1B draft, k=4, acceptance 0.79 assumed), the H100 alone falls from 39.8 to 16.2 req/s at TPOT 30 ms (`azure-conv-2023`, TTFT 500 ms), and pairing over running each machine alone goes from 0.53x to 1.09x; at TPOT 15 ms from 0.66x to 1.23x; at TPOT 20 ms on `azure-code-2023` (TTFT 1 s) from 0.40x to 0.92x; at TPOT 8 ms unchanged at 1.49x.
- **Tenstorrent p150x4 figures** (#124), corrected by Tenstorrent: Ethernet is 50 GB/s per link per direction (the file had summed the ports to 400 GB/s), collectives use tt-metal's measured line all-reduce fit (58 GB/s, about 2.6 µs per step), p150a SRAM is 210 MB, and P150x4 runs as a (1, 4) line.

## 0.4.0 (2026-12-15)

### Added
- **First measurements on hardware** (#87, #89): 42 vLLM runs on 1× and 4× H100 SXM, every run with its flags in `experiments/hardware/`, and `experiments/hardware/replay.py`, which replays them request for request through the serving simulator. TPOT is within 8% for Llama-3.1-8B and Qwen3-30B-A3B and 18–41% optimistic for Gemma-3-1B ([accuracy](docs/accuracy.md#measured-on-hardware)).
- **New machine files:** Google TPU v6e (1 and 8 chips, checked against published decode times; #71), Intel Gaudi 3 (8 cards over RoCE; #57), and 8× L40S and 8× H100 PCIe hosts (#54).
- **New models:** Qwen3.5 (`qwen3_5`, `qwen3_5_moe`) with exact checkpoint parity (#58), and Qwen3-32B (#107).
- **SGLang public calibration:** a sourced SGLang corpus (106 points) and an 8× MI300X SGLang calibration (#60).
- **A sourced 3 nm silicon model** (`silicon/`), with each figure labelled (#59).
- **`lamport calibrate public --list`** shows every shipped calibration with its measured accuracy (#53).
- **Worked guide:** Qwen3-30B-A3B on 2× H100 with `--calibration public` (#56).
- **`lamport calibrate import --from furiosa-perf`** (#107): FuriosaAI's furiosa-perf results (`record.json`) become a public-calibration corpus. Corpus points take `pp`, and public calibration reads weights from a machine's largest fast tier (HBM on RNGD). `models/qwen3-32b` added (exact parameter count).
- **RNGD against FuriosaAI's published figures** (#108): `experiments/rngd/published_check.py` and a section in the accuracy statement. Lamport is optimistic by about 1.1–2.4× on the current SDK; the range comes from unpublished prompt lengths. Validation only, not fitted.
- **Hackathon.** [HACKATHON.md](HACKATHON.md) sets out nine scored challenges. `experiments/hackathon/score.py` scores each one as a single number, and [the leaderboard](docs/hackathon/leaderboard.md) records the baselines and entries.
- **The serving simulator, validated under load.** `experiments/public_calibration/serving.py` replays 186 published vLLM runs at 32–256 concurrent requests through the simulator `lamport pd` uses.
  - Calibrated, output throughput per GPU is 5–24% off by median, against 53–121% uncalibrated; it was never fitted.
  - TTFT under load is under-predicted by 18–42% even with serving overhead added. This is documented as an optimistic bias of TTFT-bound capacity.
  - The simulator gains closed-loop arrivals (`concurrency=C`), and batches requests that arrive at the same instant.
- **Prefill calibrated from TTFT.** Public calibration gains a second stage. It fits prefill efficiency, plus a per-request serving overhead that is reported but not applied, to published median TTFT at concurrency ≤ 16, with decode held at the TPOT fit.
  - The efficiency ships only where it beats the default-plus-overhead baseline on both held-out tests: B200, MI300X and MI355X, at 0.20–0.58 against the 0.75 default. There, held-out TTFT error is 17–37%, against 69–76% uncalibrated.
  - On H100, H200 and MI325X the default stays.
  - `--calibration public` prints the TTFT accuracy, and `calibrate public --prefill` runs the stage for any corpus.
- **Calibrated capacity planning.** `lamport pd` and `lamport afd` take `--calibration FILE|public`, and `afd` also `--ffn-calibration` for a second machine.
  - Every cost model they build is calibrated: pool sizing, prefill and decode times, the trace simulator, the P99 planner and the launch settings.
  - The output says whether the model is calibrated, and the JSON records the calibration's hash.
- **`--calibration public`** on `plan`, `size` and `report` picks the shipped public calibration for the machine (and engine), and prints its measured accuracy with the prediction: held-out runs, a held-out model and external sources, from `calibrations/public/index.json`. Machines without one are refused, with the list of those available.
- **Silicon cost model.** `lamport size --prices` also takes a `silicon-v1` file ([design](docs/design/silicon-cost.md)).
  - Cheapest then means cheapest to build: die area from SRAM, compute, memory interfaces and links; yielded die cost from wafer price, dies per wafer and a negative-binomial yield; plus memory, packaging and optional lifetime energy.
  - Designs whose die exceeds the reticle, or whose power exceeds a cap, are excluded from the answer.
  - Optionally, a design may be split into chiplets. The cheapest split that fits the reticle is used, with a die-to-die overhead and an assembly cost per chiplet.
  - The search stays exact (checked against exhaustive planning with the reticle binding), and the answer is printed with its per-device breakdown.
  - `silicon/illustrative-n3.yaml` is a 3 nm-class example. Each figure is labelled primary, estimate or assumed.
- **Public calibration.** `lamport calibrate public CORPUS --machine M` fits achieved bandwidth, hop latency and host time per step to published end-to-end measurements, through the planner's own cost model, and writes a `calib-v1` file with cluster-robust 95% intervals ([design](docs/design/public-calibration.md)).
  - Fits to 1,116 InferenceMAX points. They are downloaded by `experiments/public_calibration/fetch_inferencemax.py`, not redistributed, because no licence is stated for that data.
  - Ships 470 sourced NVIDIA NIM and AMD ROCm-blog points, used for validation only.
  - Ships fitted vLLM calibrations for 8× H100, H200, B200, MI300X, MI325X and MI355X.
  - Held-out error by benchmark run is 5–15% (30% on MI325X), against 42–60% uncalibrated. On a model outside the fit it is 8–10% on H100 and H200, and 21–35% on B200 and AMD. Against NIM and AMD's published numbers, never fitted, it is 6–16%, down from 36–55%.
  - `experiments/public_calibration/` reproduces it.
- **Ranking and choice, measured.** `experiments/public_calibration/ranking.py` scores 1,255 pairs of tensor-parallel sizes from published runs, each predicted by a calibration that never saw its run.
  - Pairs predicted more than 10% apart are ordered correctly 98.7% of the time; within 10%, only 67%. The 10% tie band is now measured on GPUs, not a placeholder.
  - Under a 20 ms TPOT target, Lamport's choice of TP was the best measured one in 86% of 254 decisions. It missed the target in 7% (4% with a 10% margin). Always choosing TP=8 gave 56% less output per GPU.
- Machine files for 8× H200, B200 and A100 (NVLink) and 8× MI325X and MI355X (Infinity Fabric), built from the shipped datasheet figures.
- **Sizing at a confidence level.** `lamport size --calibration FILE --confidence 0.95 --tpot-target-ms ...` finds the cheapest machine whose plan meets each target with confidence at least 0.95 over the calibration's fitted values.
  - Each value sits at its one-sided Student t bound, Bonferroni over all of them, so no independence is assumed.
  - Prints the premium over the estimate's answer and whether the estimate's machine would have been enough.
  - Values without an interval are listed as assumed exact. Error in the model's form is not covered.
  - Checked by a known-truth coverage simulation through the real fit, and against brute force.
- **Exact cost/TPOT frontier.** `lamport size --frontier` lists every Pareto-optimal machine on the grid with the cost per ms of TPOT saved, equal to brute force.
  - `--bracket` gives each point its TPOT range across the calibration's intervals, and flags it robust or fragile.
- **Cheapest-machine certificate.** With `--confidence`, the search also runs with every fitted value at its fast-side bound. Per target it then says one of three things:
  - **certified:** with confidence ≥ 2P−1, the answer is the cheapest machine on the grid that meets the target;
  - **not certified:** the cheapest machine meeting the target costs at least the fast-side answer's cost;
  - **out of reach:** no machine on the grid meets the target.

  Checked against brute force.
- **Necessary floors and slack** (`lamport size --floors`). Per target, the least of each capacity, bandwidth and peak that any machine within the grid's ranges needs, found off the grid by a parallel search.
  - With `--confidence`, the floors hold at that confidence.
  - Also reports how far each resource of the cheapest machine could shrink.
  - The search stays within the machine file's rules.
- `lamport report` renders the certificate and the floors.
- **P99 planning for prefill/decode layouts** (`lamport pd --tail`). TTFT and TPOT targets become P99 targets.
  - The analytic sizer screens candidate layouts. A rate is accepted only when replicated simulations put the one-sided upper confidence bound of each P99 within its target (Student t over the replications, Bonferroni over the two metrics).
  - Arrivals are Poisson, gamma (`--cv`), or a replayed timestamped trace (`--trace`: BurstGPT, Azure LLM inference, Mooncake, generic), with each window scaled to the rate.
  - The same random numbers are used at every rate, and prefill and decode pools are judged together.
  - Example: on 8× H100 with the Azure code trace, colocated layouts certify at about 1 req/s and disaggregated ones at 11.4, against 132 with Poisson arrivals ([tail.md](docs/design/tail.md)).
- **Attention-FFN disaggregation** (`lamport afd`). Decode with attention instances and an FFN instance (ping-pong micro-batches), compared with colocated decode on the same machine.
  - It also runs with attention on one machine file and the FFN on another (`--ffn-machine`, with the link between them).
  - Both halves are costed by the unchanged model through `Inventory::part` / `CostModel.part`. Every `(attention instances, devices, FFN devices, micro-batches)` is planned exactly.
  - On 8× H100, colocated decode wins for Qwen3-30B-A3B and Llama-3.1-8B ([afd.md](docs/design/afd.md)).
- **KV capacity with a probability** (`lamport plan --workload W --kv-probability 0.99`). Plans used to size KV to the steady-state batch, whose total is the mean, so a batch of real requests overflows about half the time.
  - With a probability, each rank holds the quantile of its requests' KV. The quantile comes from a Cornish-Fisher correction on the exact moments of the length-biased context distribution (closed form for lognormal lengths). It feeds the placement MILP's capacity rows.
  - Checked against the workload's own sampler: the 99% quantile covers 99.1–99.9% of independent batches on the Azure and Mooncake workloads.
  - At 64 requests the 99% reserve is 18% more KV than the mean on Azure conversation and 69% more on Mooncake conversation.
- **Exact uneven pipeline stages** (`lamport plan --exact-stages`). Every division of the layers among pipeline stages is searched, exactly and jointly with placement, by a lazy branch-and-bound over per-stage placements, equal to brute force.
  - Example: Llama-3.1-8B on two Corsair cards gets 17/15 layers, 4.3% faster than the rebalancing heuristic's 16/16.
  - It is opt-in: seconds on dense models, minutes on large MoE models. `SplitSpace::stages` (`Even`, `Rebalanced`, `Exact`) replaces `uneven_pp`.
  - The architecture doc had claimed exact uneven stages before they existed; it now says what is built.
- **Which measurement to take next** (`lamport size --confidence P --which-to-measure`). Ranks the calibration's fitted values by what more runs of each would save at the confidence level (power calculation, same spread), and by the certificates they would gain.
- Repaired mis-encoded comments in `placement.rs`.
- The cost model's tensor-parallel all-reduce count now follows from which halves a layer has; whole layers are unchanged.
- `sizing.cheapest_with_confidence`, `sizing.frontier`, `sizing.floors`, `sizing.load_confidence` (slow or fast side), and `lamport.tdist` (Student t CDF and quantile, no new dependency).

### Changed
- **Block-scaled formats** use their native compute peak, and attention runs at the activation format's peak (#64); public calibrations refitted after it (#73).
- **Machine files built from datasheets** are labelled `vendor_doc`, never `measured`, unless generated on the host (#67).
- **Silicon figures published as a range** are taken at the midpoint of the range, which is recorded (#68).
- **RNGD server topology** (#104): `machines/furiosa-rngd8.yaml` now models two 4-card PCIe switch groups at FuriosaAI's reported ~54 GB/s, joined by a slower link through the CPU root complex (assumed until measured), and records Furiosa-LLM's parallelism rules. Llama-3.1-70B TP across all 8 cards goes from 10.3 to 13.6 ms/token (uncalibrated) and now ties TP4 with 2 replicas.
- **Pipeline stages pay the engine's step overhead** ([decision 0013](docs/decisions/0013-pp-stage-engine-overhead.md), #83). In engine mode each extra pipeline stage now adds `c0` in series, as vLLM v1 runs every stage as its own worker step. Measured on 4× H100 SXM (vLLM 0.32, Gemma-3-1B): PP4 took 12.4 ms per token against 5.15 ms for TP4, where the old prediction had PP4 faster. PP2 and PP4 now predict 4.05 and 6.51 ms (were 2.85 and 2.90), ordered below every TP and DP option as measured. Still optimistic: about 2.2 ms per stage measured against 1.2 ms charged. Golden vectors `dense-pp-groups` and `per-layer-placement` updated.
- **Dense models are searched with independent replicas** ([decision 0012](docs/decisions/0012-dense-replicas-in-search.md), #81). The split search now enumerates `dp` for dense models, not only MoE. On 4× H100 SXM, measured with vLLM 0.32: Gemma-3-1B now plans as 4 replicas (measured 1.70× faster per token than the TP4 default, where the old pick, PP4, was 2.4× slower), and Llama-3.1-8B stays TP4 (measured 1.15× faster than 4 replicas).

### Fixed
- Wheels declare their runtime dependencies, NumPy and PyYAML; a clean install failed on the first command (#114).
- `lamport plan` printed "(calibrated model, uncalibrated)" without a calibration (#97).
- The serving replay seeded its runs with Python's per-process `hash()`, so Challenge 3 scores varied between runs (#79).

## 0.3.1 (2026-12-11)

### Added
- **Inverse sizing.** `lamport size --tpot-target-ms --prices` finds the cheapest machine on a grid of several parameters whose best plan meets each TPOT target, exactly (checked against brute force).
  - Reports the binding resources and what one step up in each would buy.
  - Optional unloaded-TTFT target (`--ttft-target-ms`, `--prompt`).
  - New `prices-v1` format, and a `level.<name>.devices` parameter for card count.
- **TTFT-limited split search** in the Rust core (`CostModel::search_within`).
- **Calibrated sizing** (`lamport size --calibration`, plus `--bracket`, which also sizes at both ends of every fitted value's 95% interval). Measured bandwidths carry over to what-if machines as a fraction of nominal, and prices stay nominal.
- **Parallel inverse sizing** (`--jobs`). The Rust search releases the GIL, and the answer is the same for any number of workers.
- **Comparison with one parameter at a time** (`experiments/sizing/one_at_a_time.py`, `results/sizing/`):
  - with the best parameter order, the baseline matches the exact cost in all 30 cases;
  - with the worst order, it costs up to 3.27× more.
- **Machine files from public documentation:** Tenstorrent Blackhole (4× p150), FuriosaAI RNGD (8 cards), Rebellions Rebel100 (8 cards).
- **Docs:** how to model common memory systems (SRAM, stacked DRAM, HBM, CXL-attached memory, host memory) in a machine file.
- **`lamport report`**: one Markdown report from a plan, a sizing run, a calibration and the machine file's sources, with the hash of every input.
- **`lamport vendor init`**: private vendor workspaces.
  - Refuses to create one inside the public repository.
  - Commands warn when outputs leave the workspace.
  - Pre-commit hook `tools/hooks/pre-commit`.
- **Docs:** `SECURITY.md` (private vulnerability reporting), `docs/accuracy.md`, `docs/vendor-guide.md`, `docs/pilot.md`.
- **Release artifacts:** a CycloneDX SBOM per wheel platform (`tools/sbom.py`), and GitHub build-provenance attestations for every release file.
- **Tests:** the planning commands are tested to open no network connection.

### Fixed
- `lamport plan` said "(uncalibrated model)" even with `--calibration`; it now names the calibration's hash.
- The trace simulator retries a prefill step that doesn't fit with half the prefill tokens, as the engines' schedulers do. `lamport pd --simulate` previously failed on Llama-3.1-70B over 8 H100s.

### Changed
- Docs cite public sources instead of private notes.

## 0.3.0 (2026-12-09)

### Added
- **Model families:** Gemma 2 and 3, Llama 4 (chunked attention), gpt-oss (attention sinks, MXFP4 experts), DeepSeek-V3.2 (sparse attention), Qwen3-Next (Gated DeltaNet). Sliding-window attention throughout.
- **Gemma 3's vision encoder:** weights, plus per-image encoder time (`images_per_request`).
- **LoRA serving:** `--max-loras`, `--max-lora-rank`.
- **TTFT under load** from a trace simulation (`lamport plan --workload`).
- **Prefill/decode pool sizing** (`lamport pd`), with launch settings and `--simulate`.
- **Plan exports:** JAX/Shardy and PyTorch DTensor (`--export-shardy`, `--export-dtensor`).
- **`lamport detect`** for AMD Instinct hosts.
- **HAL:** a conformance suite (`lamport hal-conformance`) and out-of-process backends (`lamport hal-serve`).
- **Releases:** prebuilt wheels for Linux x86_64/aarch64 and Windows x64. The macOS arm64 wheel is pending, waiting on GitHub runner capacity.

## 0.2.0 (2026-12-05)

### Added
- `lamport detect`: a machine file from `nvidia-smi`.
- `lamport serve`: launches vLLM or SGLang with a plan's settings, allow-listed and with no shell.
- `lamport bench`: A/B measurement against the engine's default, with confidence intervals.

## 0.1.0 (2026-12-05)

First release: the planner and sizer.
- `lamport plan`: split search, placement as a MILP and vLLM/SGLang launch settings.
- `lamport size`: one-parameter sweeps.
- `lamport calibrate`: the vendor calibration kit and fit.
- The vendor-neutral export.
- Machine files and model specs.
- The pre-registered headroom experiment (`docs/headroom-report.md`).
