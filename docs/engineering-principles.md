# Engineering principles

Lamport is **production software, not a proof of concept**. Every choice must be optimal and scalable from the start: language, library, algorithm, data structure, protocol, file format, dependency and deployment model. This document is the rule for making and recording those choices.

## 1. The decision rule
For any choice that affects speed, scale or the public interface:

1. **Criteria first:** optimal (best achievable result or performance) and scalable (stays good as models, devices, instances, requests and contributors grow). Ease of implementation is a tie-breaker only, never the reason.
2. **Evidence:** research how leading systems solve it and what was measured. Prefer measured numbers over claims, and label vendor or unverified numbers.
3. **Targets:** state the measurable target the choice must meet (latency, throughput, memory, scale limit). Targets come from `requirements.md` (N1–N14) or the design docs.
4. **Benchmark before depending on it:** a choice on a hot path is confirmed by a benchmark before other code builds on it. If the benchmark misses the target, the choice is reopened.
5. **Record it:** write a decision record (§4).

## 2. Standing requirements for all code
- **Hot paths are native** (Rust or vendor C/C++). Python is only the user surface and engine shims. One coarse call across a language boundary per step or per search, never per element.
- **Complexity is stated:** every algorithm and data structure has its time and memory complexity in its doc comment. Nothing above linear on a per-request or per-step path.
- **Built to scale out:** stateless services where possible; no single process that must see all traffic; state that can be rebuilt in seconds.
- **No shortcuts that must be rewritten later:** no "temporary" Python hot paths, global locks, unbounded queues, polling loops where events exist, or formats without versions.
- **Bounded everything:** queues, caches, retries and memory have explicit limits and back-pressure.
- **Versioned interfaces:** plan IR, machine file, HAL, policy tables (architecture §8).
- **Observable:** every component exports metrics and explains decisions (A8).
- **Safe by default:** pass-through when unsure; never worse than the engine default (A2, A9).
- **Reproducible:** results record inputs, versions and calibration (N13).

## 3. Performance and scale gates in CI
- Microbenchmarks for each hot path (cost-model evaluation, routing decision, plugin step, KV policy update) run in CI. A regression beyond 5% against the stored baseline fails the build.
- Scale tests run on every release: the planner on the largest model × machine in `machines/`; the controller with 1,000 simulated instances; the router at the target request rate.
- Golden test vectors keep the Rust, Python reference and WebAssembly builds identical.

## 4. Decision records
Each significant choice gets a short record in `docs/decisions/NNNN-title.md`:
- the context;
- the options considered;
- the evidence (with sources);
- the target it must meet;
- the decision;
- the benchmark that confirms it;
- what would make us revisit it.

Records are never deleted; a superseded record links to its replacement.

## 5. Review checklist (every pull request)
- [ ] Does this change touch a hot path? If so, is there a benchmark and is it within target?
- [ ] Is the algorithm's complexity stated and acceptable at the largest target scale?
- [ ] Are all queues, caches and retries bounded?
- [ ] Is any interface change versioned and backward compatible?
- [ ] Could this become a bottleneck at 10× the current target scale? If so, is that documented with a plan?
- [ ] Is a new dependency justified by evidence, maintained, and licence-compatible (Apache 2.0)?
