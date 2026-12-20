# 0015: A deployment can span machines from different vendors

- **Status:** accepted, 2026-12-19. Issue #221.
- **Context:** Serving one model across chips from different vendors is in production. Since December 2026, Gimlet Labs has run prefill on NVIDIA GB300 NVL72 and decode on Cerebras CS-3 as one service ([Cerebras, 16 December 2026](https://www.cerebras.ai/blog/gimlet-labs-deploys-ultrafast-inference-cluster-powered-by-nvidia-and-cerebras-into-production)). Lamport already costs attention on one machine and the FFN on another (`lamport afd --ffn-machine`). But `lamport pd`, sizing and the plan IR each assumed one machine file per deployment.

## What Lamport does and doesn't do

Lamport plans and sizes. It does not run traffic, and it doesn't become a serving runtime or a cloud. What a mixed deployment needs from a planner is to answer, before anyone buys or builds:
- which machines to pair, and for which role;
- how many instances of each, and the split on each;
- where the weights and KV live on each;
- what crosses between them, and whether pairing beats running each machine on its own.

## Decision

1. **Roles name their machine.** Any command that sizes or plans a deployment takes one machine file per role, when the roles differ. Today these are prefill and decode (`pd --decode-machine`) and attention and FFN (`afd --ffn-machine`). Its output records the machine of each role.
2. **The link between machines is explicit.** The bandwidth and latency between two machines are inputs (`--link-bytes-per-s`, `--link-latency-us`), not read from either machine file, because they depend on how the machines are cabled. Every byte that crosses is charged to that link.
3. **Calibration is per machine.** Each machine keeps its own calibration (`--decode-calibration`, `--ffn-calibration`). An output says which sides are calibrated.
4. **Compare on the same hardware.** A mixed layout is judged against each machine running its own best layout on the same devices. That needs no prices. Price comparisons, when wanted, go through the price files that sizing already uses.
5. **Refuse what isn't modelled.** A single-machine feature (engine launch files, at first also P99 tail planning) is refused for a mixed deployment, with the reason, rather than run as if both sides were the same machine.

## Consequences and next steps

- `lamport pd --decode-machine` is the first mixed-vendor sizing (#221). `--simulate` runs each instance on its own machine's cost model.
- To follow, in this order:
  - **plan IR per role:** a deployment record that names each role's machine, split and placement. Done for `pd` as `deployment-v1` ([design](../design/deployment-record.md), #227); `afd` follows;
  - **inverse sizing over a mix:** the cheapest count of each machine meeting the targets. Done as `pd --target-rps` (#228);
  - **tail planning for mixed layouts.** Done as `pd --decode-machine --tail` (#231): paired candidates are certified with each instance on its own machine, against each machine's certified rate alone ([design](../design/tail.md#mixed-machines));
  - **energy per token:** requests/s per kW and joules per output token, paired and separately, from power figures in machine files. Done (#232, [machine file](../design/machine-file.md#power));
  - **export to the orchestrators that run mixed pools**, rather than a Lamport runtime. Done as `lamport export --to dynamo|llm-d` (#235, [design](../design/deployment-record.md#exporting-to-orchestrators)).
- Launch settings are per engine and per machine. A role whose machine has no engine given is plan-only: a plan, not a launch.
