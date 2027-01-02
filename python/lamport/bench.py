"""``lamport bench``: measure a plan against the engine's defaults on your hardware (A12).

Three parts, usable separately:

* :func:`measure` drives an OpenAI-compatible ``/v1/completions`` endpoint (vLLM, SGLang) with a
  closed loop of ``concurrency`` clients. Requests come from a ``workload-v1`` file (or fixed
  lengths), seeded, so two runs send the *same* requests. Prompts are random token ids (exact
  lengths, no prefix-cache hits) and outputs are forced to their sampled length (``min_tokens``
  and ``ignore_eos``). Per request it records TTFT, TPOT and end-to-end time.
* :func:`compare` puts two measurements side by side: the ratio plan/baseline of mean TPOT,
  median and p99 TTFT and output throughput, each with a 95% bootstrap confidence interval
  (throughput over equal time windows, i.e. batch means; latencies by resampling whole blocks
  of requests started in the same window, since requests in flight together share a queue).
  A metric is "better" or "worse" only when its interval excludes no change and it moved by at
  least ``MIN_EFFECT``; a smaller change whose interval excludes no change is "within 1%".
* :func:`ab` starts the engine twice on the same devices, once with the baseline (the engine
  with the plan's model formats and tensor parallel over all the plan's devices, the vendor
  rule, unless a baseline launch file is given) and once with the plan's launch settings,
  measures each with the same requests, stops it, and compares.

Standard library only (``http.client`` and threads); timings use ``time.perf_counter``.
"""

from __future__ import annotations

import http.client
import json
import math
import os
import random
import shutil
import subprocess
import threading
import time
import urllib.parse
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import IO, Any

from lamport import _core, serve

Z99 = 2.326_347_874_040_841
TOKEN_IDS = (1000, 30000)  # prompt ids: ordinary tokens in any vocabulary of >= 32k
BOOTSTRAP = 2000
WINDOWS = 10
# The least change that earns a verdict. Restarting the same engine moves median TTFT by
# 0.1-0.4% on a deterministic replay (#489's default-vs-default controls), well inside this.
MIN_EFFECT = 0.01


class BenchError(RuntimeError):
    """The benchmark can't run (bad input, engine not starting, endpoint failing)."""


@dataclass(frozen=True)
class Request:
    """One request: prompt and output lengths, tokens."""

    prompt_tokens: int
    output_tokens: int


@dataclass
class Record:
    """What one request measured. Times are seconds from the start of the run."""

    prompt_tokens: int
    output_tokens: int  # requested
    start_s: float
    first_s: float | None = None
    end_s: float | None = None
    generated: int = 0  # reported by the server (usage), else chunks with text
    error: str | None = None

    @property
    def ok(self) -> bool:
        return self.error is None and self.first_s is not None and self.end_s is not None

    @property
    def ttft_s(self) -> float | None:
        return None if self.first_s is None else self.first_s - self.start_s

    @property
    def tpot_s(self) -> float | None:
        if not self.ok or self.generated < 2:
            return None
        assert self.first_s is not None and self.end_s is not None
        return (self.end_s - self.first_s) / (self.generated - 1)


# ---------------------------------------------------------------------------------- requests


def _draw(lengths: Mapping[str, Any] | int, rng: random.Random) -> int:
    if isinstance(lengths, int):
        return lengths
    if "fixed" in lengths:
        return int(lengths["fixed"])
    if "lognormal" in lengths:
        med, p99 = lengths["lognormal"]["median"], lengths["lognormal"]["p99"]
        sigma = math.log(p99 / med) / Z99
        return max(1, round(rng.lognormvariate(math.log(med), sigma)))
    return int(rng.choice(lengths["samples"]))


def requests_from(
    n: int,
    seed: int,
    *,
    workload: str | Path | None = None,
    prompt_tokens: int | None = None,
    output_tokens: int | None = None,
    max_model_len: int | None = None,
) -> tuple[list[Request], dict[str, Any]]:
    """``n`` requests drawn (seeded) from a ``workload-v1`` file or fixed lengths, and the
    workload description (concurrency, TPOT target, provenance). Requests longer than
    ``max_model_len`` are redrawn, so every request is one the engine accepts."""
    rng = random.Random(seed)
    if workload is not None:
        if prompt_tokens is not None or output_tokens is not None:
            raise BenchError("give a workload file or fixed lengths, not both")
        text, sha = _core.load_workload(str(workload))
        w = json.loads(text)
        target = w.get("tpot_target_ms")
        info = {"workload": str(workload), "sha256": sha, "concurrency": w["concurrency"],
                "tpot_target_s": target / 1e3 if target else None}  # fmt: skip
        pairs = w.get("requests")

        def draw() -> Request:
            if pairs:
                p, o = rng.choice(pairs)
                return Request(int(p), int(o))
            return Request(_draw(w["prompt_tokens"], rng), _draw(w["output_tokens"], rng))
    else:
        if prompt_tokens is None or output_tokens is None:
            raise BenchError("give a workload file, or both prompt and output lengths")
        if prompt_tokens < 1 or output_tokens < 1:
            raise BenchError("prompt and output lengths must be >= 1")
        info = {"prompt_tokens": prompt_tokens, "output_tokens": output_tokens}

        def draw() -> Request:
            return Request(prompt_tokens, output_tokens)

    out: list[Request] = []
    for _ in range(n):
        for _attempt in range(1000):
            r = draw()
            if max_model_len is None or r.prompt_tokens + r.output_tokens <= max_model_len:
                break
        else:
            raise BenchError(f"the workload has almost no requests within {max_model_len} tokens")
        out.append(r)
    return out, info


# ----------------------------------------------------------------------------------- client


def _endpoint(url: str) -> tuple[str, str, int, str]:
    u = urllib.parse.urlsplit(url)
    if u.scheme not in ("http", "https") or not u.hostname:
        raise BenchError(f"not an http(s) URL: {url!r}")
    port = u.port or (443 if u.scheme == "https" else 80)
    return u.scheme, u.hostname, port, u.path.rstrip("/")


def _connection(url: str, timeout: float) -> tuple[http.client.HTTPConnection, str]:
    scheme, host, port, path = _endpoint(url)
    cls = http.client.HTTPSConnection if scheme == "https" else http.client.HTTPConnection
    return cls(host, port, timeout=timeout), path


def _one(
    url: str,
    model: str,
    req: Request,
    prompt: list[int],
    *,
    t0: float,
    timeout: float,
    api_key: str | None,
) -> Record:
    rec = Record(req.prompt_tokens, req.output_tokens, time.perf_counter() - t0)
    body = json.dumps({
        "model": model, "prompt": prompt, "max_tokens": req.output_tokens,
        "min_tokens": req.output_tokens, "ignore_eos": True, "temperature": 0.0,
        "stream": True, "stream_options": {"include_usage": True},
    })  # fmt: skip
    headers = {"Content-Type": "application/json", "Accept": "text/event-stream"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    conn, path = _connection(url, timeout)
    try:
        conn.request("POST", f"{path}/v1/completions", body=body, headers=headers)
        resp = conn.getresponse()
        if resp.status != 200:
            rec.error = f"HTTP {resp.status}: {resp.read(300).decode(errors='replace')}"
            return rec
        chunks, usage = 0, None
        for raw in resp:
            line = raw.strip()
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                break
            event = json.loads(data)
            if event.get("usage"):
                usage = event["usage"].get("completion_tokens")
            choices = event.get("choices") or []
            if choices and choices[0].get("text"):
                chunks += 1
                if rec.first_s is None:
                    rec.first_s = time.perf_counter() - t0
        rec.end_s = time.perf_counter() - t0
        rec.generated = int(usage) if usage is not None else chunks
        if rec.first_s is None:
            rec.error = "no tokens returned"
    except (OSError, http.client.HTTPException, ValueError) as e:
        rec.error = f"{type(e).__name__}: {e}"
    finally:
        conn.close()
    return rec


def measure(
    urls: Sequence[str],
    model: str,
    requests: Sequence[Request],
    concurrency: int,
    *,
    seed: int = 0,
    warmup: int | None = None,
    timeout: float = 600.0,
    api_key: str | None = None,
) -> dict[str, Any]:
    """Send ``requests`` through ``concurrency`` closed-loop clients (client ``i`` uses
    ``urls[i % len(urls)]``, one URL per replica) and summarise. The first ``warmup`` requests
    (default: ``concurrency``) fill the batch and are not counted."""
    if concurrency < 1 or not urls:
        raise BenchError("need concurrency >= 1 and at least one URL")
    for u in urls:
        _endpoint(u)
    warm = concurrency if warmup is None else warmup
    rng = random.Random(seed ^ 0x5EED)
    prompts = [[rng.randrange(*TOKEN_IDS) for _ in range(r.prompt_tokens)] for r in requests]
    records: list[Record | None] = [None] * len(requests)
    lock, nxt = threading.Lock(), [0]
    t0 = time.perf_counter()

    def client(i: int) -> None:
        while True:
            with lock:
                k = nxt[0]
                nxt[0] += 1
            if k >= len(requests):
                return
            records[k] = _one(urls[i % len(urls)], model, requests[k], prompts[k], t0=t0,
                              timeout=timeout, api_key=api_key)  # fmt: skip

    threads = [threading.Thread(target=client, args=(i,), daemon=True) for i in range(concurrency)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    done = [r for r in records if r is not None]
    counted = done[warm:] if len(done) > warm else []
    return {
        "schema": "bench-result-v1",
        "model": model,
        "urls": list(urls),
        "concurrency": concurrency,
        "seed": seed,
        "warmup": min(warm, len(done)),
        "summary": summarise(counted),
        "records": [asdict(r) for r in counted],
    }


# ------------------------------------------------------------------------------- statistics


def percentile(xs: Sequence[float], q: float) -> float:
    """Linear-interpolated percentile, ``q`` in [0, 100]."""
    if not xs:
        return math.nan
    s = sorted(xs)
    pos = (len(s) - 1) * q / 100
    lo = math.floor(pos)
    hi = min(lo + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (pos - lo)


def _mean(xs: Sequence[float]) -> float:
    return sum(xs) / len(xs) if xs else math.nan


def _windows(recs: Sequence[Record], n: int = WINDOWS) -> list[float]:
    """Output tokens/s in ``n`` equal windows over the run; a request's tokens are spread evenly
    over its decode (batch means, for a throughput confidence interval)."""
    ok = [r for r in recs if r.ok]
    if not ok:
        return []
    t_lo = min(r.start_s for r in ok)
    t_hi = max(r.end_s or 0.0 for r in ok)
    width = (t_hi - t_lo) / n
    if width <= 0:
        return []
    tokens = [0.0] * n
    for r in ok:
        assert r.first_s is not None and r.end_s is not None
        a, b = r.first_s, r.end_s
        span = max(b - a, 1e-12)
        for w in range(n):
            lo, hi = t_lo + w * width, t_lo + (w + 1) * width
            overlap = max(0.0, min(b, hi) - max(a, lo))
            tokens[w] += r.generated * overlap / span
    return [t / width for t in tokens]


def summarise(recs: Sequence[Record]) -> dict[str, Any]:
    """Latency percentiles, throughput and how many requests ended short."""
    ok = [r for r in recs if r.ok]
    ttft = [r.ttft_s for r in ok if r.ttft_s is not None]
    tpot = [r.tpot_s for r in ok if r.tpot_s is not None]
    dur = (max(r.end_s or 0 for r in ok) - min(r.start_s for r in ok)) if ok else 0.0
    out_tok = sum(r.generated for r in ok)
    return {
        "requests": len(recs),
        "errors": len(recs) - len(ok),
        "ended_short": sum(1 for r in ok if r.generated < r.output_tokens),
        "duration_s": dur,
        "output_tok_s": out_tok / dur if dur > 0 else math.nan,
        "requests_per_s": len(ok) / dur if dur > 0 else math.nan,
        "ttft_s": {"p50": percentile(ttft, 50), "p90": percentile(ttft, 90),
                   "p99": percentile(ttft, 99)},
        "tpot_s": {"mean": _mean(tpot), "p50": percentile(tpot, 50), "p90": percentile(tpot, 90),
                   "p99": percentile(tpot, 99)},
    }  # fmt: skip


def _ratio_ci(
    base: Sequence[Sequence[float]],
    plan: Sequence[Sequence[float]],
    stat: Callable[[Sequence[float]], float],
    rng: random.Random,
) -> tuple[float, float, float]:
    """``stat(plan) / stat(base)`` over all values and its 95% percentile-bootstrap interval,
    resampling whole blocks (a block of one value is the ordinary bootstrap)."""

    def flat(blocks: Sequence[Sequence[float]]) -> list[float]:
        return [x for b in blocks for x in b]

    point = stat(flat(plan)) / stat(flat(base))
    ratios = []
    for _ in range(BOOTSTRAP):
        b = stat(flat(rng.choices(base, k=len(base))))
        p = stat(flat(rng.choices(plan, k=len(plan))))
        ratios.append(p / b if b > 0 else math.inf)
    return point, percentile(ratios, 2.5), percentile(ratios, 97.5)


def _blocks(recs: Sequence[Record], value: Callable[[Record], float | None],
            n: int = WINDOWS) -> list[list[float]]:  # fmt: skip
    """Each request's ``value`` (skipped when None), in blocks of the requests started in each
    of ``n`` equal windows of the run's start times; empty blocks dropped."""
    got = [(r.start_s, v) for r in recs if r.ok and (v := value(r)) is not None]
    if not got:
        return []
    lo = min(t for t, _ in got)
    width = (max(t for t, _ in got) - lo) / n
    out: list[list[float]] = [[] for _ in range(n)]
    for t, v in got:
        out[min(n - 1, int((t - lo) / width)) if width > 0 else 0].append(v)
    return [b for b in out if b]


def _verdict(point: float, lo: float, hi: float, higher_better: bool) -> str:
    """ "better" or "worse" when the interval excludes no change and the change is at least
    ``MIN_EFFECT``; "within 1%" when it excludes no change by less."""
    if lo <= 1 <= hi:
        return "no significant difference"
    if abs(point - 1) < MIN_EFFECT:
        return f"within {MIN_EFFECT:.0%}"
    return "better" if (point > 1) == higher_better else "worse"


def _records(result: Mapping[str, Any]) -> list[Record]:
    return [Record(**r) for r in result["records"]]


def compare(base: Mapping[str, Any], plan: Mapping[str, Any], seed: int = 0) -> dict[str, Any]:
    """Plan/baseline ratios with 95% bootstrap intervals and a verdict per metric."""
    rb, rp = _records(base), _records(plan)
    rng = random.Random(seed)

    def tpot(r: Record) -> float | None:
        return r.tpot_s

    def ttft(r: Record) -> float | None:
        return r.ttft_s

    metrics: list[tuple[str, list[list[float]], list[list[float]], Callable[..., float],
                        bool]] = [
        # Throughput windows are already batch means: one per block.
        ("output_tok_s", [[x] for x in _windows(rb)], [[x] for x in _windows(rp)], _mean, True),
        ("tpot_mean_s", _blocks(rb, tpot), _blocks(rp, tpot), _mean, False),
        ("ttft_p50_s", _blocks(rb, ttft), _blocks(rp, ttft), lambda x: percentile(x, 50), False),
        ("ttft_p99_s", _blocks(rb, ttft), _blocks(rp, ttft), lambda x: percentile(x, 99), False),
    ]  # fmt: skip
    rows: dict[str, dict[str, Any]] = {}
    for name, b, p, stat, higher_better in metrics:
        if sum(map(len, b)) < 2 or sum(map(len, p)) < 2 or len(b) < 2 or len(p) < 2:
            rows[name] = {"verdict": "not enough data"}
            continue
        point, lo, hi = _ratio_ci(b, p, stat, rng)
        flat_b, flat_p = [x for k in b for x in k], [x for k in p for x in k]
        verdict = _verdict(point, lo, hi, higher_better)
        rows[name] = {"baseline": stat(flat_b), "plan": stat(flat_p), "ratio": point,
                      "ci95": [lo, hi], "verdict": verdict}  # fmt: skip
    warnings = []
    for label, res in (("baseline", base), ("plan", plan)):
        s = res["summary"]
        if s["errors"]:
            warnings.append(f"{label}: {s['errors']} of {s['requests']} requests failed")
        if s["ended_short"]:
            warnings.append(
                f"{label}: {s['ended_short']} requests ended before their output length "
                "(the engine may ignore min_tokens/ignore_eos); throughput is not comparable"
            )
    return {"schema": "bench-compare-v1", "metrics": rows, "warnings": warnings}


# ------------------------------------------------------------------------------------- A/B


def baseline_launch(launch: Mapping[str, Any]) -> dict[str, Any]:
    """The vendor rule on the plan's devices: the engine's defaults with tensor parallel over all
    of them, keeping the plan's model formats and context limit (inputs, not choices)."""
    engine = launch["engine"]
    devices = launch["replicas"] * launch["devices_per_replica"]
    keep = {"--dtype", "--quantization", "--kv-cache-dtype", "--max-model-len", "--context-length"}
    tp = "--tensor-parallel-size" if engine == "vllm" else "--tp-size"
    args, a = [tp, str(devices)], list(launch["args"])
    i = 0
    while i < len(a):
        takes_value = serve.ALLOWED_FLAGS[engine][a[i]] is not None
        if a[i] in keep:
            args += a[i : i + 1 + takes_value]
        i += 1 + takes_value
    return {**launch, "replicas": 1, "devices_per_replica": devices, "args": args, "env": {},
            "realisable": True, "approximations": [], "unrealised": []}  # fmt: skip


def _start(cmd: serve.Command, log: IO[bytes]) -> subprocess.Popen[bytes]:
    if not Path(cmd.argv[0]).exists() and shutil.which(cmd.argv[0]) is None:
        raise BenchError(f"engine executable {cmd.argv[0]!r} not found (use --engine-bin)")
    return subprocess.Popen(cmd.argv, env={**os.environ, **cmd.env}, stdout=log, stderr=log)


def wait_ready(url: str, proc: subprocess.Popen[bytes], timeout: float) -> None:
    """Poll ``GET /health`` until 200, the process exits, or ``timeout`` seconds pass."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise BenchError(f"the engine exited with status {proc.returncode} (see its log)")
        conn, path = _connection(url, 5.0)
        try:
            conn.request("GET", f"{path}/health")
            if conn.getresponse().status == 200:
                return
        except (OSError, http.client.HTTPException):
            pass
        finally:
            conn.close()
        time.sleep(1.0)
    raise BenchError(f"{url} not ready after {timeout:.0f} s")


def _stop(procs: Sequence[subprocess.Popen[bytes]]) -> None:
    for p in procs:
        if p.poll() is None:
            p.terminate()
    for p in procs:
        try:
            p.wait(timeout=60)
        except subprocess.TimeoutExpired:
            p.kill()
            p.wait()


Starter = Callable[[serve.Command, IO[bytes]], "subprocess.Popen[bytes]"]


def run_arm(
    launch: Mapping[str, Any],
    model: str,
    requests: Sequence[Request],
    concurrency: int,
    *,
    log_prefix: Path,
    extra: Sequence[str] = (),
    port: int | None = None,
    engine_bin: str | None = None,
    host: str = "127.0.0.1",
    startup_timeout: float = 1800.0,
    seed: int = 0,
    start: Starter = _start,
) -> dict[str, Any]:
    """Start every replica of ``launch``, wait until all are healthy, measure, stop them."""
    cmds = serve.commands(launch, model, extra, port=port, engine_bin=engine_bin, base_env={})
    procs: list[subprocess.Popen[bytes]] = []
    logs: list[IO[bytes]] = []
    try:
        urls = []
        for c in cmds:
            log: IO[bytes] = Path(f"{log_prefix}.{c.replica}.log").open("wb")  # noqa: SIM115
            logs.append(log)
            procs.append(start(c, log))
            urls.append(f"http://{host}:{c.argv[c.argv.index('--port') + 1]}")
        for u, p in zip(urls, procs, strict=True):
            wait_ready(u, p, startup_timeout)
        return measure(urls, model, requests, concurrency, seed=seed)
    finally:
        _stop(procs)
        for f in logs:
            f.close()


def ab(
    launch: Mapping[str, Any],
    model: str,
    requests: Sequence[Request],
    concurrency: int,
    *,
    out_prefix: Path,
    baseline: Mapping[str, Any] | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
    """Baseline then plan on the same devices with the same requests; both results and the
    comparison. ``kwargs`` go to :func:`run_arm`."""
    base_launch = baseline_launch(launch) if baseline is None else baseline
    serve.validate(base_launch)
    if base_launch["engine"] != launch["engine"]:
        raise BenchError("the baseline and the plan must use the same engine")
    results = {}
    for arm, lf in (("baseline", base_launch), ("plan", launch)):
        results[arm] = run_arm(lf, model, requests, concurrency,
                               log_prefix=Path(f"{out_prefix}.{arm}"), **kwargs)  # fmt: skip
        results[arm]["launch"] = {"args": lf["args"], "env": lf["env"],
                                  "replicas": lf["replicas"]}  # fmt: skip
    return {**results, "comparison": compare(results["baseline"], results["plan"])}


def finite(doc: Any) -> Any:
    """``doc`` with NaN and infinities (metrics without data) replaced by ``None``, for JSON."""
    if isinstance(doc, float):
        return doc if math.isfinite(doc) else None
    if isinstance(doc, dict):
        return {k: finite(v) for k, v in doc.items()}
    if isinstance(doc, list | tuple):
        return [finite(v) for v in doc]
    return doc


def _fmt(key: str, v: float) -> str:
    return f"{v:,.0f}" if key == "output_tok_s" else f"{v * 1e3:.1f} ms"


def report(cmp: Mapping[str, Any]) -> str:
    """A plain-text table of a comparison."""
    names = {"output_tok_s": "output tokens/s", "tpot_mean_s": "mean TPOT",
             "ttft_p50_s": "median TTFT", "ttft_p99_s": "p99 TTFT"}  # fmt: skip
    lines = [
        f"{'metric':<16} {'baseline':>11} {'plan':>11} {'plan/base':>10}  95% CI         verdict"
    ]
    for key, label in names.items():
        m = cmp["metrics"].get(key, {})
        if "ratio" not in m:
            lines.append(f"{label:<16} {'-':>11} {'-':>11} {'-':>10}  {'':<14} {m.get('verdict')}")
            continue
        ci = f"[{m['ci95'][0]:.3f}, {m['ci95'][1]:.3f}]"
        lines.append(f"{label:<16} {_fmt(key, m['baseline']):>11} {_fmt(key, m['plan']):>11} "
                     f"{m['ratio']:>10.3f}  {ci:<14} {m['verdict']}")  # fmt: skip
    lines += [f"! {w}" for w in cmp["warnings"]]
    return "\n".join(lines)
