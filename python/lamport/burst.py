"""Does a plan recover from a burst? A session replay estimate (#485, decision 0025).

A pool planned above its all-miss rate relies on prefix hits. Under FCFS with an LRU cache,
a queue that grows stretches the gap between a session's turns, the cache evicts more in that
time, fewer prompts hit, and the queue grows further (arXiv 2612.29390). The theorem there has
no deadline, so whether a given plan comes back after a burst is a question for a replay.

``recovery`` replays sessions through the simulator's instances (``simulate.Req.session``:
each turn sent ``think_s`` after the last one finishes, its blocks through each instance's LRU
``BlockCache``), starts ``burst`` extra sessions at ``burst_at_s``, and measures, per window,
the prompt tokens served from cache and the requests outstanding. It recovers when both come
back within tolerance of their level before the burst; the answer per seed is the time that
took, or None if it didn't within the horizon. It is a model estimate with the spread over
seeds, not a guarantee.

Sessions are copies of the given templates, each with its own block ids, so a copy reuses
only its own blocks: prefixes shared across sessions (a system prompt) are not reused, which
makes hits, and so recovery, conservative.
"""

from __future__ import annotations

import json
import math
import random
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from lamport import prefix
from lamport import simulate as sim

if TYPE_CHECKING:
    from lamport import disagg


@dataclass(frozen=True)
class Turn:
    """One turn of a session template: its prompt and output tokens, its prompt's prefix
    blocks, and the seconds its client waits after the previous turn's answer."""

    prompt: int
    output: int
    blocks: tuple[int, ...]
    think_s: float = 0.0


def _copy(template: Sequence[Turn], session: int, start: float) -> list[sim.Req]:
    out = []
    for k, t in enumerate(template):
        # Block ids of this copy only: ``session`` in the high bits.
        blocks = tuple((session << 32) | (b & 0xFFFFFFFF) for b in t.blocks)
        out.append(sim.Req(arrival=start if k == 0 else math.inf, prompt=t.prompt,
                           output=t.output, blocks=blocks, session=session,
                           think_s=t.think_s))  # fmt: skip
    return out


def sessions(templates: Sequence[Sequence[Turn]], rate: float, horizon_s: float, *,
             seed: int, burst: int = 0, burst_at_s: float = 0.0) -> list[sim.Req]:  # fmt: skip
    """Sessions started as a Poisson process at ``rate`` per second up to ``horizon_s``, each
    a template drawn uniformly, plus ``burst`` more started together at ``burst_at_s``."""
    if rate <= 0 or horizon_s <= 0:
        raise ValueError("rate and horizon_s must be > 0")
    if not templates or any(not t for t in templates):
        raise ValueError("give at least one template, each with at least one turn")
    rng = random.Random(seed)
    starts = []
    t = rng.expovariate(rate)
    while t < horizon_s:
        starts.append(t)
        t += rng.expovariate(rate)
    starts += [burst_at_s] * burst
    starts.sort()
    out: list[sim.Req] = []
    for s, start in enumerate(starts):
        out += _copy(templates[rng.randrange(len(templates))], s, start)
    return out


@dataclass(frozen=True)
class Window:
    """One window of the replay: the share of prompt tokens that arrived in it and were served
    from cache, and the requests sent but not finished at its end."""

    end_s: float
    hit: float | None
    outstanding: int


def windows(reqs: Sequence[sim.Req], width_s: float, horizon_s: float) -> list[Window]:
    sent = [r for r in reqs if math.isfinite(r.arrival)]
    out = []
    n = max(1, math.ceil(horizon_s / width_s))
    for i in range(n):
        lo, hi = i * width_s, (i + 1) * width_s
        inside = [r for r in sent if lo <= r.arrival < hi and r.prefilled >= r.prompt]
        tokens = sum(r.prompt for r in inside)
        hit = sum(r.cached for r in inside) / tokens if tokens else None
        busy = sum(1 for r in sent if r.arrival < hi and not r.rejected
                   and (r.finish is None or r.finish >= hi))  # fmt: skip
        out.append(Window(hi, hit, busy))
    return out


def _recovered_after(ws: Sequence[Window], burst_at_s: float, warmup_s: float, *,
                     hit_tol: float, queue_tol: float) -> float | None:  # fmt: skip
    """Seconds from the burst to the first window back at the pre-burst level, or None."""
    base = [w for w in ws if warmup_s < w.end_s <= burst_at_s]
    if not base:
        raise ValueError("no window between the warm-up and the burst: start the burst later")
    hits = [w.hit for w in base if w.hit is not None]
    hit0 = sum(hits) / len(hits) if hits else None
    q0 = sum(w.outstanding for w in base) / len(base)
    for w in ws:
        if w.end_s <= burst_at_s:
            continue
        ok_hit = hit0 is None or (w.hit is not None and w.hit >= hit0 - hit_tol)
        if ok_hit and w.outstanding <= q0 * (1 + queue_tol) + 1:
            return w.end_s - burst_at_s
    return None


def recovery(step_time: sim.StepTime, make: Callable[[], list[sim.Instance]],
             templates: Sequence[Sequence[Turn]], *, rate: float, burst: int,
             burst_at_s: float, horizon_s: float, window_s: float, tau_s: float,
             seeds: Sequence[int] = (0, 1, 2), warmup_s: float = 0.0,
             hit_tol: float = 0.02, queue_tol: float = 0.5,
             transfer_s: Callable[[int], float] = lambda _: 0.0) -> dict[str, Any]:  # fmt: skip
    """Whether ``make()``'s instances come back within ``tau_s`` of a burst of ``burst`` extra
    sessions at ``burst_at_s``, with sessions starting at ``rate`` per second (see the module
    docstring). Per seed: the recovery time in seconds (None: not within the horizon). Also
    the share of seeds recovered within ``tau_s``, the median and range of the times, and the
    pre-burst levels. Back means the window's hit share at most ``hit_tol`` below the pre-burst
    mean and its outstanding requests at most ``queue_tol`` above it (plus one)."""
    if not 0 < burst_at_s < horizon_s or window_s <= 0 or tau_s <= 0:
        raise ValueError("need 0 < burst_at_s < horizon_s, window_s > 0 and tau_s > 0")
    times: list[float | None] = []
    for seed in seeds:
        reqs = sessions(templates, rate, horizon_s, seed=seed, burst=burst,
                        burst_at_s=burst_at_s)  # fmt: skip
        sim.simulate(step_time, make(), reqs, transfer_s=transfer_s, horizon_s=horizon_s)
        ws = windows(reqs, window_s, horizon_s)
        times.append(_recovered_after(ws, burst_at_s, warmup_s, hit_tol=hit_tol,
                                      queue_tol=queue_tol))  # fmt: skip
    done = sorted(t for t in times if t is not None)
    within = sum(1 for t in times if t is not None and t <= tau_s) / len(times)
    return {
        "rate": rate, "burst": burst, "burst_at_s": burst_at_s, "horizon_s": horizon_s,
        "tau_s": tau_s, "seeds": list(seeds), "recovery_s": times,
        "recovered_within_tau": within,
        # Unrecovered seeds count as infinitely slow.
        "median_s": done[(len(times) - 1) // 2] if (len(times) - 1) // 2 < len(done) else None,
        "range_s": [done[0], done[-1]] if done else None,
        "estimate": "model replay; not a guarantee",
    }  # fmt: skip


def load_sessions(path: str | Path) -> list[dict[str, Any]]:
    """A session trace: JSON lines, each a request with ``start_s``, ``complete_s``,
    ``session``, ``input_length``, ``output_length`` and ``hash_ids`` (prefix-chained, one per
    ``hash_tokens`` tokens), as ``experiments/prefix_cache/sessions.py`` reads the FreeInference
    trace and :func:`lamport.prefix.curve_from_sessions` takes."""
    out = []
    with Path(path).open(encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            if not line.strip():
                continue
            r = json.loads(line)
            missing = [k for k in ("start_s", "complete_s", "session", "input_length",
                                   "output_length", "hash_ids") if k not in r]  # fmt: skip
            if missing:
                raise ValueError(f"{path}:{n}: no {', '.join(missing)}")
            out.append(r)
    if not out:
        raise ValueError(f"{path}: no requests")
    return out


def templates(requests: Sequence[dict[str, Any]], *, block_tokens: int,
              hash_tokens: int = 16) -> list[list[Turn]]:  # fmt: skip
    """Session templates from a session trace (:func:`load_sessions`): each session's turns in
    the order they started, blocks regrouped to ``block_tokens`` (:func:`prefix.reblock`), and
    each turn's think time the gap from the previous turn's completion to its start (at least
    0). A request with no session is a session of one turn."""
    by: dict[Any, list[dict[str, Any]]] = {}
    for i, r in enumerate(requests):
        by.setdefault(r["session"] if r["session"] is not None else ("one", i), []).append(r)
    out = []
    for turns in by.values():
        turns.sort(key=lambda r: (r["start_s"], r["complete_s"]))
        t: list[Turn] = []
        for k, r in enumerate(turns):
            x = int(r["input_length"])
            think = 0.0 if k == 0 else max(0.0, r["start_s"] - turns[k - 1]["complete_s"])
            t.append(Turn(prompt=x, output=max(1, int(r["output_length"])),
                          blocks=tuple(prefix.reblock(r["hash_ids"], x, hash_tokens,
                                                      block_tokens)),
                          think_s=think))  # fmt: skip
        out.append(t)
    return out


def layout_recovery(sizer: disagg.Sizer, lay: disagg.Layout, trace: Sequence[dict[str, Any]], *,
                    burst: int, tau_s: float, horizon_s: float, window_s: float = 10.0,
                    hash_tokens: int = 16, seeds: Sequence[int] = (0, 1, 2),
                    block_tokens: int | None = None) -> dict[str, Any]:  # fmt: skip
    """:func:`recovery` for a sized layout: its instances with LRU block caches of the size
    the sizer solved (:func:`lamport.disagg.block_instances`), sessions from ``trace`` started
    so that requests arrive at the layout's rate, and ``burst`` more sessions at a third of
    the horizon (the first sixth a warm-up)."""
    from lamport import disagg as d  # noqa: PLC0415

    bt = block_tokens or (sizer.prefix.block_tokens if sizer.prefix is not None else None)
    if not bt:
        raise ValueError("the replay needs the cache's block size: a prefix_cache curve with "
                         "block_tokens")  # fmt: skip
    tpl = templates(trace, block_tokens=bt, hash_tokens=hash_tokens)
    turns = sum(len(t) for t in tpl) / len(tpl)
    rate = lay.requests_per_s / turns
    step = sim.cached(sizer.cm.step_time)
    _, xfer = d.block_instances(sizer, lay, bt)
    out = recovery(step, lambda: d.block_instances(sizer, lay, bt)[0], tpl, rate=rate,
                   burst=burst, burst_at_s=horizon_s / 3, horizon_s=horizon_s,
                   window_s=window_s, tau_s=tau_s, seeds=seeds, warmup_s=horizon_s / 6,
                   transfer_s=xfer)  # fmt: skip
    return {"layout": lay.kind, "requests_per_s": lay.requests_per_s,
            "sessions_per_s": rate, "turns_per_session": turns, "block_tokens": bt,
            "templates": len(tpl), **out}  # fmt: skip


def report(r: dict[str, Any]) -> str:
    times = ", ".join("never" if t is None else f"{t:.0f} s" for t in r["recovery_s"])
    return (
        f"burst recovery ({r['layout']}, {r['requests_per_s']:.3g} req/s, "
        f"{r['burst']} more sessions at {r['burst_at_s']:.0f} s): back within "
        f"{r['tau_s']:.0f} s in {r['recovered_within_tau']:.0%} of {len(r['seeds'])} "
        f"replays ({times}); {r['estimate']}"
    )
