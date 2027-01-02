"""``lamport pd --tail``: prefill/decode layouts that meet P99 targets, with confidence.

The analytic sizer (:mod:`lamport.disagg`) queues prefill as M/G/1 and targets mean TTFT and
TPOT. Tails behave differently: a colocated instance whose mean TPOT meets a target can miss
its P99 several times over, because prefill chunks interleave with decodes. This module
accepts a layout at a request rate only on simulated evidence about the P99s.

1. **Screen.** The analytic sizer ranks every colocated and disaggregated layout on the
   machine; the best ``candidates`` of each kind go on. The screen only ranks and brackets.
   It never accepts.
2. **Replications.** At a rate, ``replications`` independent runs of ``requests`` requests,
   from a workload file (seeded arrivals and lengths, Poisson or gamma with coefficient of
   variation ``cv``) or from consecutive windows of a timestamped trace, each scaled in time
   to the rate (its bursts kept, its mean rate set).
   The first ``warmup`` share of each run's requests is dropped. Each run gives one P99 TTFT
   and one P99 TPOT (per request, as engines' benchmarks report it).
3. **Acceptance.** Every run is stable, and the one-sided upper confidence bound of the
   replications' P99 TTFT and P99 TPOT (Student t, Bonferroni over the two) meets each
   target at ``confidence``.
4. **Rate.** Bisection on the rate. The same random numbers are used at every rate (arrival
   times scale with the rate), which keeps the comparison between rates clean. Prefill and
   decode pools are judged together, in one simulation.

What the confidence covers: sampling noise in the simulated P99, under Lamport's cost model
and simulator. It does not cover the model's error against real hardware. Bisection assumes
that a layout meeting its targets at one rate meets them at any lower rate.
"""

from __future__ import annotations

import csv
import json
import math
import statistics
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from lamport import disagg, simulate, tdist


@dataclass(frozen=True)
class TraceRequest:
    """One request of a timestamped trace."""

    arrival_s: float
    prompt: int
    output: int


# Column names per known trace format: (arrival, prompt tokens, output tokens).
_ALIASES = {
    "arrival": ("arrival_s", "timestamp", "TIMESTAMP", "Timestamp", "arrival_time", "time"),
    "prompt": ("prompt_tokens", "input_length", "ContextTokens", "Request tokens",
               "input_tokens", "prompt"),
    "output": ("output_tokens", "output_length", "GeneratedTokens", "Response tokens",
               "output"),
}  # fmt: skip


def _pick_key(keys: Sequence[str], what: str, path: Path) -> str:
    for k in _ALIASES[what]:
        if k in keys:
            return k
    raise ValueError(f"{path}: no {what} column (looked for {', '.join(_ALIASES[what])})")


def _seconds(v: Any, key: str) -> float:
    """Arrival time in seconds: a number, or a date-time string (Azure's traces)."""
    if isinstance(v, int | float):
        return float(v) / 1e3 if key == "timestamp" else float(v)  # Mooncake: milliseconds
    text = str(v).strip()
    try:
        return float(text)
    except ValueError:
        pass
    head, _, frac = text.partition(".")
    stamp = datetime.fromisoformat(head + ("." + frac[:6] if frac else ""))
    return stamp.timestamp()


def load_trace(path: str | Path) -> list[TraceRequest]:
    """Read a timestamped trace: CSV with a header (BurstGPT's ``Timestamp, Request tokens,
    Response tokens``; Azure LLM inference's ``TIMESTAMP, ContextTokens, GeneratedTokens``) or
    JSON lines (Mooncake's ``timestamp`` in ms, ``input_length``, ``output_length``; or
    ``arrival_s, prompt_tokens, output_tokens``). Sorted by arrival, starting at 0; requests
    with no prompt are dropped and outputs are at least one token."""
    p = Path(path)
    text = p.read_text(encoding="utf-8")
    rows: list[dict[str, Any]]
    if p.suffix in (".jsonl", ".json") or text.lstrip().startswith("{"):
        rows = [json.loads(line) for line in text.splitlines() if line.strip()]
    else:
        rows = list(csv.DictReader(text.splitlines()))
    if not rows:
        raise ValueError(f"{path}: no requests")
    keys = list(rows[0])
    ka, kp, ko = (_pick_key(keys, w, p) for w in ("arrival", "prompt", "output"))
    out = []
    for r in rows:
        prompt = int(float(r[kp]))
        if prompt < 1:
            continue
        out.append(TraceRequest(_seconds(r[ka], ka), prompt, max(1, int(float(r[ko])))))
    if len(out) < 2:
        raise ValueError(f"{path}: needs at least two requests with a prompt")
    out.sort(key=lambda r: r.arrival_s)
    t0 = out[0].arrival_s
    return [TraceRequest(r.arrival_s - t0, r.prompt, r.output) for r in out]


def trace_rate(trace: Sequence[TraceRequest]) -> float:
    """Mean arrival rate of a trace, requests per second."""
    span = trace[-1].arrival_s - trace[0].arrival_s
    if not span > 0:
        raise ValueError("the trace's arrivals all share one timestamp")
    return (len(trace) - 1) / span


def _p99(xs: Sequence[float]) -> float:
    """``bench.percentile(xs, 99)``, infinite when it would interpolate towards an infinite
    value (where plain interpolation can give NaN)."""
    s = sorted(xs)
    pos = (len(s) - 1) * 0.99
    if math.isinf(s[min(math.floor(pos) + (pos > math.floor(pos)), len(s) - 1)]):
        return math.inf
    return simulate._pct(s, 99)


def ucb(xs: Sequence[float], level: float) -> float:
    """One-sided upper confidence bound on the mean of ``xs`` (Student t)."""
    if len(xs) < 2:
        raise ValueError("an upper confidence bound needs at least two replications")
    m, sd = statistics.fmean(xs), statistics.stdev(xs)
    return m + tdist.quantile(level, len(xs) - 1) * sd / math.sqrt(len(xs))


@dataclass(frozen=True)
class Check:
    """A layout at one rate: per-replication P99s, their upper confidence bounds, and whether
    the rate is accepted."""

    rate: float
    stable: bool
    p99_ttft_s: list[float]
    p99_tpot_s: list[float]
    ttft_ucb_s: float
    tpot_ucb_s: float | None
    accepted: bool
    rejected: int = 0  # requests too long for an instance's KV, over all replications


@dataclass(frozen=True)
class Candidate:
    """One screened layout: its analytic (mean-target) rate and the rate certified at P99."""

    kind: str
    analytic_rate: float
    certified_rate: float
    check: Check | None  # at the certified rate
    layout: disagg.Layout
    lowest_rate_tried: float = 0.0


class TailPlanner:
    """P99 acceptance of the analytic sizer's best layouts (see the module docstring)."""

    def __init__(
        self,
        sizer: disagg.Sizer,
        *,
        confidence: float = 0.95,
        replications: int = 8,
        requests: int = 1000,
        warmup: float = 0.1,
        iterations: int = 6,
        candidates: int = 2,
        trace: Sequence[TraceRequest] | None = None,
        cv: float = 1.0,
        seed: int = 0,
    ) -> None:
        if not 0 < confidence < 1:
            raise ValueError("the confidence must be strictly between 0 and 1")
        if replications < 2 or requests < 10 or not 0 <= warmup < 0.9 or iterations < 1:
            raise ValueError("need >= 2 replications, >= 10 requests, warmup in [0, 0.9), "
                             ">= 1 iteration")  # fmt: skip
        if trace is not None and len(trace) < replications * requests:
            raise ValueError(f"the trace has {len(trace)} requests; {replications} windows of "
                             f"{requests} need {replications * requests}")  # fmt: skip
        self.sizer, self.confidence = sizer, confidence
        self.replications, self.requests, self.warmup = replications, requests, warmup
        self.iterations, self.candidates = iterations, candidates
        self.halvings = 12
        self.trace, self.cv, self.seed = trace, cv, seed
        self.metrics = 1 if sizer.tpot is None else 2
        self.level = 1.0 - (1.0 - confidence) / self.metrics
        self.step_time = simulate.cached(sizer.cm.step_time)
        self.simulations = 0
        self.floor_skipped = 0  # layouts rejected at their floor rate before certification

    def _runs(self, rate: float) -> list[list[simulate.Req]]:
        """The replications' requests at ``rate``: the same random numbers at every rate."""
        s = self.sizer
        if self.trace is None:
            return [simulate.arrivals(str(s.workload), rate, self.requests, seed=self.seed + i,
                                      cv=self.cv, max_model_len=s.max_model_len,
                                      images=s.images)
                    for i in range(self.replications)]  # fmt: skip
        cap = s.max_model_len
        runs = []
        for i in range(self.replications):
            # Each window is scaled to the rate on its own: its bursts are kept, and every
            # replication runs at the same mean rate (so they are alike, as the bound needs).
            window = self.trace[i * self.requests : (i + 1) * self.requests]
            scale = trace_rate(window) / rate
            t0 = window[0].arrival_s
            runs.append([simulate.Req((r.arrival_s - t0) * scale,
                                      min(r.prompt, cap - 1) if cap else r.prompt,
                                      r.output, s.images) for r in window])  # fmt: skip
        return runs

    def _p99s(self, reqs: list[simulate.Req]) -> tuple[float, float]:
        """P99 TTFT and TPOT over the measured requests. A rejected request (too long for an
        instance's KV) is a miss on both, counted as infinite; a request admitted but not
        finished means the run didn't keep up, and both P99s are infinite."""
        kept = reqs[int(len(reqs) * self.warmup) :]
        served = [r for r in kept if not r.rejected]
        if any(r.finish is None or r.first_token is None for r in served):
            return math.inf, math.inf
        misses = [math.inf] * (len(kept) - len(served))
        ttft = [r.first_token - r.arrival for r in served] + misses  # type: ignore[operator]
        tpot = [(r.finish - r.first_token) / (r.output - 1) for r in served  # type: ignore[operator]
                if r.output > 1] + misses  # fmt: skip
        return _p99(ttft), _p99(tpot) if tpot else 0.0

    def _instances(self, lay: disagg.Layout | _Solved,
                   rate: float | None = None) -> tuple[list[Any], Any]:  # fmt: skip
        assert isinstance(lay, disagg.Layout)
        return disagg._instances(self.sizer, lay, rate)

    def check(self, lay: disagg.Layout | _Solved, rate: float) -> Check:
        """Simulate every replication at ``rate`` and apply the acceptance rule."""
        s = self.sizer
        ttfts, tpots, stable, rejected = [], [], True, 0
        for reqs in self._runs(rate):
            insts, xfer = self._instances(lay, rate)
            res = simulate.simulate(self.step_time, insts, reqs, transfer_s=xfer)
            self.simulations += 1
            stable &= res.stable
            rejected += res.rejected
            a, b = self._p99s(reqs)
            ttfts.append(a)
            tpots.append(b)
        finite = all(math.isfinite(x) for x in ttfts + tpots)
        t_ucb = ucb(ttfts, self.level) if finite else math.inf
        p_ucb = None if s.tpot is None else (ucb(tpots, self.level) if finite else math.inf)
        ok = (stable and t_ucb <= s.ttft
              and (s.tpot is None or (p_ucb is not None and p_ucb <= s.tpot)))  # fmt: skip
        return Check(rate, stable, ttfts, tpots, t_ucb, p_ucb, ok, rejected)

    def certify(self, lay: disagg.Layout | _Solved) -> tuple[float, Check | None, float]:
        """The highest accepted rate, the check there, and the lowest rate tried.

        The search starts at 1.5 times the analytic rate (a P99 target is at least as hard as
        a mean one) and doubles while that is accepted, or halves until a rate is accepted
        (down to ``2**-halvings`` of it); then bisects between the accepted rate and the
        rejected one above it."""
        hi = 1.5 * lay.requests_per_s
        lo, at, lowest = 0.0, None, hi
        c = self.check(lay, hi)
        if c.accepted:
            lo, at = hi, c
            for _ in range(3):
                c = self.check(lay, 2.0 * lo)
                if not c.accepted:
                    hi = 2.0 * lo
                    break
                lo, at = 2.0 * lo, c
            else:
                return lo, at, lowest
        else:
            for _ in range(self.halvings):
                lowest = hi / 2.0
                c = self.check(lay, lowest)
                if c.accepted:
                    lo, at = lowest, c
                    break
                hi = lowest
            else:
                return 0.0, None, lowest
        for _ in range(self.iterations):
            mid = (lo + hi) / 2
            c = self.check(lay, mid)
            if c.accepted:
                lo, at = mid, c
            else:
                hi = mid
        return lo, at, lowest

    def floor_rate(self, lay: disagg.Layout | _Solved) -> float:
        """The lowest rate :meth:`certify` tries: a layout rejected here certifies at zero."""
        return 1.5 * lay.requests_per_s / 2.0**self.halvings

    def screen(self, layouts: Sequence[disagg.Layout]) -> list[disagg.Layout]:
        """The ``candidates`` highest-rate layouts that can pass at all: each must be accepted
        at :meth:`floor_rate`, where queues are empty, so the P99 there is the layout's own
        latency floor (its longest prompts' prefill, the hand-off, its steps). A layout
        rejected there certifies at zero whatever its mean rate (#340), so skipping it loses
        nothing and lets a slower layout that can pass take its place."""
        out: list[disagg.Layout] = []
        for lay in sorted(layouts, key=lambda x: -x.requests_per_s):
            if len(out) >= self.candidates:
                break
            if self.check(lay, self.floor_rate(lay)).accepted:
                out.append(lay)
            else:
                self.floor_skipped += 1
        return out

    def run(self) -> dict[str, Any]:
        s = self.sizer
        colo, dis = s.layouts()
        screened = self.screen(colo) + self.screen(dis)
        found = []
        for lay in screened:
            rate, at, lowest = self.certify(lay)
            found.append(Candidate(lay.kind, lay.requests_per_s, rate, at, lay, lowest))
        best = {k: max((c for c in found if c.kind == k), key=lambda c: c.certified_rate,
                       default=None) for k in ("colocated", "disaggregated")}  # fmt: skip
        rc = best["colocated"].certified_rate if best["colocated"] else 0.0
        rd = best["disaggregated"].certified_rate if best["disaggregated"] else 0.0
        verdict = disagg._verdict(rc, rd)
        out = {
            "schema": "pd-tail-v1",
            "targets": {"p99_ttft_s": s.ttft, "p99_tpot_s": s.tpot},
            "confidence": self.confidence,
            "per_metric_level": self.level,
            "method": {
                "replications": self.replications, "requests": self.requests,
                "warmup": self.warmup, "iterations": self.iterations,
                "candidates_per_kind": self.candidates,
                "skipped_at_floor": self.floor_skipped,
                "arrivals": ("trace" if self.trace is not None
                             else f"workload, gamma cv {self.cv:g}"),
                "seed": self.seed, "simulations": self.simulations,
                "covers": "simulated P99 sampling noise under Lamport's model, not the model's "
                          "error against hardware",
            },
            "candidates": [_candidate(c) for c in found],
            "colocated": None if best["colocated"] is None else _candidate(best["colocated"]),
            "disaggregated": (None if best["disaggregated"] is None
                              else _candidate(best["disaggregated"])),
            "ratio": None if rc == 0 else rd / rc,
            "verdict": verdict,
        }  # fmt: skip
        if s.engines:
            if verdict == "disaggregate" and best["disaggregated"] is not None:
                out.update(s.pool_launches(best["disaggregated"].layout))
            elif rc > 0 and best["colocated"] is not None:
                out.update(s.colocated_launches(best["colocated"].layout))
        return out


def _candidate(c: Candidate) -> dict[str, Any]:
    return {"kind": c.kind, "analytic_requests_per_s": c.analytic_rate,
            "certified_requests_per_s": c.certified_rate,
            "check": None if c.check is None else asdict(c.check),
            "lowest_requests_per_s_tried": c.lowest_rate_tried,
            "layout": asdict(c.layout)}  # fmt: skip


def _rejected_words(check: dict[str, Any], method: dict[str, Any]) -> str:
    n = check.get("rejected", 0)
    if not n:
        return ""
    total = method["replications"] * method["requests"]
    return f" ({n} of {total} requests too long for an instance's KV, counted as misses)"


def report(r: dict[str, Any]) -> str:
    """Plain-text summary of :meth:`TailPlanner.run`."""
    t = r["targets"]
    tpot = "" if t["p99_tpot_s"] is None else f", P99 TPOT <= {t['p99_tpot_s'] * 1e3:.1f} ms"
    m = r["method"]
    lines = [
        f"P99 targets: TTFT <= {t['p99_ttft_s'] * 1e3:.0f} ms{tpot}; a rate is accepted when "
        f"every run is stable and the {r['confidence']:.0%} upper confidence bound of each P99 "
        f"meets its target ({m['replications']} replications x {m['requests']} requests, "
        f"{m['warmup']:.0%} warm-up dropped, arrivals: {m['arrivals']}; {m['simulations']} "
        "simulations)",
    ]
    for c in r["candidates"]:
        lay = c["layout"]
        shape = ", ".join(f"{n} x {lay['pools'][k]['devices']} dev ({k})"
                          for k, n in lay["instances"].items())  # fmt: skip
        ch = c["check"]
        if ch is None:
            tail = f"not accepted down to {c['lowest_requests_per_s_tried']:.3g} req/s"
        else:
            p = "" if ch["tpot_ucb_s"] is None else f", P99 TPOT <= {ch['tpot_ucb_s'] * 1e3:.2f} ms"
            tail = (
                f"P99 TTFT <= {ch['ttft_ucb_s'] * 1e3:.0f} ms{p} at "
                f"{c['certified_requests_per_s']:.2f} req/s{_rejected_words(ch, m)}"
            )
        lines.append(f"  {c['kind']:<13s} {shape}: analytic {c['analytic_requests_per_s']:.2f} "
                     f"req/s (mean targets) -> certified {c['certified_requests_per_s']:.2f} "
                     f"req/s; {tail}")  # fmt: skip
    lines.append(
        f"verdict: {r['verdict']}"
        + ("" if r["ratio"] is None else f" (certified ratio {r['ratio']:.2f})")
    )
    lines.append("  covers sampling noise in the simulated P99s under Lamport's model, not the "
                 "model's error against hardware")  # fmt: skip
    return "\n".join(lines)


class HeteroTailPlanner(TailPlanner):
    """P99 acceptance for prefill on one machine and decode on another (#231).

    The best ``candidates`` paired layouts (by analytic rate) are certified the same way as a
    single machine's, each simulated instance on its own machine's cost model. Each machine
    alone is certified with :class:`TailPlanner` on its own. The verdict compares the paired
    certified rate with the two machines' certified rates added, on the same devices."""

    def __init__(self, hs: disagg.HeteroSizer, **kw: Any) -> None:
        super().__init__(hs.prefill, **kw)
        self.hs, self.kw = hs, kw

    def _instances(self, lay: disagg.Layout | _Solved,
                   rate: float | None = None) -> tuple[list[Any], Any]:  # fmt: skip
        assert isinstance(lay, disagg.Layout)
        return disagg.paired_instances(self.hs, lay, rate)

    def run(self) -> dict[str, Any]:
        hs = self.hs
        pairs = [x for p in hs.prefill.sizes() for d in hs.decode.sizes()
                 if (x := hs.paired(p, d)) is not None]  # fmt: skip
        pairs.sort(key=lambda x: x.devices_used)  # ties on the rate: fewer devices first
        found = []
        for lay in self.screen(pairs):
            rate, at, lowest = self.certify(lay)
            found.append(Candidate("paired", lay.requests_per_s, rate, at, lay, lowest))
        best = max(found, key=lambda c: c.certified_rate, default=None)
        alone = {"prefill_machine": TailPlanner(hs.prefill_alone, **self.kw).run(),
                 "decode_machine": TailPlanner(hs.decode, **self.kw).run()}  # fmt: skip
        rates = {k: max((v[kind]["certified_requests_per_s"] for kind in ("colocated",
                         "disaggregated") if v[kind] is not None), default=0.0)
                 for k, v in alone.items()}  # fmt: skip
        separate = sum(rates.values())
        paired = best.certified_rate if best else 0.0
        s = self.sizer
        return {
            "schema": "pd-hetero-tail-v1",
            "machines": {"prefill": str(hs.prefill.machine_path),
                         "decode": str(hs.decode.machine_path)},
            "targets": {"p99_ttft_s": s.ttft, "p99_tpot_s": s.tpot},
            "confidence": self.confidence,
            "per_metric_level": self.level,
            "method": {
                "replications": self.replications, "requests": self.requests,
                "warmup": self.warmup, "iterations": self.iterations,
                "candidates": self.candidates, "seed": self.seed,
                "skipped_at_floor": self.floor_skipped,
                "simulations": self.simulations + sum(v["method"]["simulations"]
                                                      for v in alone.values()),
                "covers": "simulated P99 sampling noise under Lamport's model, not the model's "
                          "error against hardware",
            },
            "candidates": [_candidate(c) for c in found],
            "paired": None if best is None else _candidate(best),
            "separate": {"requests_per_s": separate,
                         "by_machine": {k: {"certified_requests_per_s": rates[k],
                                            "verdict": v["verdict"]}
                                        for k, v in alone.items()}},
            "ratio": None if separate == 0 else paired / separate,
            "verdict": disagg._hetero_verdict(separate, paired),
        }  # fmt: skip


def hetero_report(r: dict[str, Any]) -> str:
    """Plain-text summary of :meth:`HeteroTailPlanner.run`."""
    t = r["targets"]
    tpot = "" if t["p99_tpot_s"] is None else f", P99 TPOT <= {t['p99_tpot_s'] * 1e3:.1f} ms"
    lines = [f"P99 targets: TTFT <= {t['p99_ttft_s'] * 1e3:.0f} ms{tpot} at {r['confidence']:.0%} "
             f"confidence ({r['method']['simulations']} simulations)"]  # fmt: skip
    for c in r["candidates"]:
        lay = c["layout"]
        shape = ", ".join(f"{n} x {lay['pools'][k]['devices']} dev ({k})"
                          for k, n in lay["instances"].items())  # fmt: skip
        rej = "" if c["check"] is None else _rejected_words(c["check"], r["method"])
        lines.append(f"  paired {shape}: analytic {c['analytic_requests_per_s']:.2f} -> "
                     f"certified {c['certified_requests_per_s']:.2f} req/s{rej}")  # fmt: skip
    for k, v in r["separate"]["by_machine"].items():
        lines.append(f"  {k.replace('_', ' ')} alone: certified "
                     f"{v['certified_requests_per_s']:.2f} req/s")  # fmt: skip
    lines.append(f"verdict: {r['verdict']}"
                 + ("" if r["ratio"] is None else f" (certified paired / separate = "
                    f"{r['ratio']:.2f}x)"))  # fmt: skip
    lines.append("  covers sampling noise in the simulated P99s under Lamport's model, not the "
                 "model's error against hardware")  # fmt: skip
    return "\n".join(lines)


@dataclass(frozen=True)
class _Solved:
    """A deployment graph's raw solution, as :meth:`TailPlanner.certify` takes a layout."""

    requests_per_s: float
    sol: dict[str, Any]


class GraphTailPlanner(TailPlanner):
    """P99 acceptance for a deployment graph (decision 0018, step 7; #322).

    Each candidate is certified as a single machine's layouts are: replicated simulations of
    every instance it runs, each on its own pool's cost model, each prefill instance's KV on
    its pool pair's queued link (:meth:`graph.GraphSizer.instances`), bisected on the rate.

    The candidates are the outer solve's highest-rate deployment, then up to ``candidates``
    re-solves that leave out what can make its tail worse than its mean, in this order: the
    busiest link it hands KV over, every link (each pool alone), the prefill configurations
    it hands off from (larger instances hand off over more lanes), each pool it uses (one
    whose own latency misses the tail), and colocated configurations (prefill interfering
    with decode). Re-solves that find nothing, or a deployment already listed, are skipped.
    The pick is the highest certified rate, the solve's answer on ties."""

    def __init__(self, gs: Any, *, exact: bool = False, **kw: Any) -> None:
        super().__init__(next(iter(gs.sizers.values())), **kw)
        self.gs, self.exact = gs, exact

    def _instances(self, lay: disagg.Layout | _Solved,
                   rate: float | None = None) -> tuple[list[Any], Any]:  # fmt: skip
        assert isinstance(lay, _Solved)
        return self.gs.instances(lay.sol, rate), lambda _: 0.0

    def alternatives(self, sol: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
        """The re-solves to certify beside ``sol``, in order, without repeats (at most
        ``candidates``)."""
        gs, opts = self.gs, self.gs.options()
        load: dict[tuple[str, str], float] = {}
        for c in sol["chosen"]:
            o = opts[c["config"]]
            if (way := gs.hand_off(o)) is not None:
                sent = c["instances"] * o.rate * (o.kv_bytes_per_request or 0.0)
                load[way] = load.get(way, 0.0) + sent
        tries: list[tuple[str, Any]] = []
        used = [opts[c["config"]] for c in sol["chosen"]]
        if load:
            way = max(load, key=lambda w: (load[w], w))
            tries.append((f"without the {way[0]} -> {way[1]} link",
                          lambda o, way=way: gs.hand_off(o) == way))  # fmt: skip
            tries.append(("every pool alone (no links)", lambda o: o.to is not None))
            sent = {id(o) for o in used if o.to is not None}
            tries.append(("without the prefill configurations it hands off from",
                          lambda o, sent=sent: id(o) in sent))  # fmt: skip
        pools = sorted({o.pool for o in used})
        if len(pools) > 1:
            tries += [(f"without the {p} pool", lambda o, p=p: o.pool == p) for p in pools]
        if any(o.kind == "colocated" for o in used):
            tries.append(("without colocated instances", lambda o: o.kind == "colocated"))
        seen = [_key(sol)]
        out: list[tuple[str, dict[str, Any]]] = []
        for why, drop in tries:
            if len(out) >= self.candidates:
                break
            alt = gs.raw(exact=self.exact, drop=drop)
            if alt is None or alt["requests_per_s"] <= 0 or _key(alt) in seen:
                continue
            seen.append(_key(alt))
            out.append((why, alt))
        return out

    def run(self) -> dict[str, Any]:
        gs, s = self.gs, self.sizer
        sol = gs.raw(exact=self.exact)
        rows: list[dict[str, Any]] = []
        if sol is not None and sol["requests_per_s"] > 0:
            for why, x in [("the solve's answer", sol), *self.alternatives(sol)]:
                rate, at, lowest = self.certify(_Solved(x["requests_per_s"], x))
                rows.append({"candidate": why, "analytic": gs.read(x),
                             "certified_requests_per_s": rate,
                             "check": None if at is None else asdict(at),
                             "lowest_requests_per_s_tried": lowest})  # fmt: skip
        pick = max(range(len(rows)), key=lambda i: (rows[i]["certified_requests_per_s"], -i),
                   default=None)  # fmt: skip
        best = None if pick is None or rows[pick]["check"] is None else rows[pick]
        return {
            "schema": "pd-graph-tail-v1",
            "graph": str(gs.path),
            "targets": {"p99_ttft_s": s.ttft, "p99_tpot_s": s.tpot},
            "confidence": self.confidence,
            "per_metric_level": self.level,
            "method": {
                "replications": self.replications, "requests": self.requests,
                "warmup": self.warmup, "iterations": self.iterations,
                "arrivals": ("trace" if self.trace is not None
                             else f"workload, gamma cv {self.cv:g}"),
                "seed": self.seed, "simulations": self.simulations,
                "links": "queued: per-device lanes at each end, the graph link as a fabric",
                "covers": "simulated P99 sampling noise under Lamport's model, not the model's "
                          "error against hardware",
                "certifies": "the solve's highest-rate deployment, and re-solves without its "
                             "busiest link, links, its prefill configurations, a pool it uses, "
                             "or colocated instances",
            },
            "candidates": rows,
            "picked": None if best is None else best["candidate"],
            "analytic": None if best is None else best["analytic"],
            "certified_requests_per_s": 0.0 if best is None else best["certified_requests_per_s"],
            "check": None if best is None else best["check"],
        }  # fmt: skip


def _key(sol: dict[str, Any]) -> list[tuple[int, int]]:
    """What a raw solution runs: (configuration, instances) in order."""
    return [(c["config"], c["instances"]) for c in sol["chosen"]]


def graph_report(r: dict[str, Any]) -> str:
    """Plain-text summary of :meth:`GraphTailPlanner.run`."""
    from lamport import graph  # noqa: PLC0415

    t, m = r["targets"], r["method"]
    tpot = "" if t["p99_tpot_s"] is None else f", P99 TPOT <= {t['p99_tpot_s'] * 1e3:.1f} ms"
    lines = [f"P99 targets: TTFT <= {t['p99_ttft_s'] * 1e3:.0f} ms{tpot} at {r['confidence']:.0%} "
             f"confidence ({m['replications']} replications x {m['requests']} requests, "
             f"{m['simulations']} simulations; KV links queued)"]  # fmt: skip
    if not r["candidates"]:
        lines.append("no deployment meets the targets")
        return "\n".join(lines)
    for row in r["candidates"]:
        a, ch = row["analytic"], row["check"]
        lines.append(f"{row['candidate']} (analytic {a['requests_per_s']:.2f} req/s, mean "
                     "targets):")  # fmt: skip
        lines += ["  " + x for x in graph._solution_lines(a)]
        if ch is None:
            lines.append(f"  certified: not accepted down to "
                         f"{row['lowest_requests_per_s_tried']:.3g} req/s")  # fmt: skip
        else:
            p = "" if ch["tpot_ucb_s"] is None else f", P99 TPOT <= {ch['tpot_ucb_s'] * 1e3:.2f} ms"
            got = row["certified_requests_per_s"]
            ttft = ch["ttft_ucb_s"] * 1e3
            lines.append(f"  certified: {got:.2f} req/s (P99 TTFT <= {ttft:.0f} ms{p})"
                         f"{_rejected_words(ch, m)}")  # fmt: skip
    if r["picked"] is None:
        lines.append("pick: none certified")
    else:
        lines.append(f"pick: {r['picked']}, {r['certified_requests_per_s']:.2f} req/s certified")
    lines.append("  covers sampling noise in the simulated P99s under Lamport's model, not the "
                 "model's error against hardware")  # fmt: skip
    return "\n".join(lines)
