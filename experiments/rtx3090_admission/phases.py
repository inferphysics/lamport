"""Optional server-side timing check. Does not change the official score."""

from __future__ import annotations

import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean
from typing import Any

from client import MATRIX

HERE = Path(__file__).resolve().parent
ROLES = ("baseline", "plan")
KEY = ("role", "index", "at_ns")
COUNTS = (
    "request_success_total",
    "request_prompt_tokens_count",
    "request_generation_tokens_count",
    "request_prefill_kv_computed_tokens_count",
    "request_queue_time_seconds_count",
)
COMPUTED = "request_prefill_kv_computed_tokens_sum"
NAMES = ("queue", "prefill", "decode")
TIMES = tuple(f"request_{name}_time_seconds_sum" for name in NAMES)
FIELDS = (*KEY, *COUNTS, COMPUTED, *TIMES)


def check(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def read(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def collect(
    polls: list[dict[str, str]],
    server: list[dict[str, str]],
    prompt: int,
    elapsed: int,
) -> tuple[dict[str, Any], dict[int, tuple[float, ...]]]:
    """Reject ambiguous boundaries while retaining the full sequence of samples."""
    check(len(polls) == len(server) > 0, "missing polls")
    groups = defaultdict(list)
    mixed = []
    previous: tuple[float, ...] = ()
    stamp = -1
    gap = 0
    for i, (v, r) in enumerate(zip(polls, server, strict=True)):
        check(set(v) == set(FIELDS), "schema")
        check(all(v[k] == r[k] for k in KEY + COUNTS[:1]), "server anchor")
        check(v["index"] == str(i), "sequence")
        t = int(v["at_ns"])
        check(stamp < t <= elapsed, "clock")
        gap = max(gap, t - max(0, stamp))
        stamp = t
        values = tuple(float(v[k]) for k in (*COUNTS, COMPUTED, *TIMES))
        check(all(math.isfinite(x) and x >= 0 for x in values), "nonfinite or negative")
        if previous:
            check(all(x >= y for x, y in zip(values, previous, strict=True)), "counter reset")
        previous = values
        counts = values[: len(COUNTS)]
        tokens = values[len(COUNTS)]
        check(all(x.is_integer() and x <= 96 for x in counts), "invalid count")
        check(tokens.is_integer() and tokens <= 96 * prompt, "impossible input count")
        seconds = values[-3:]
        check(sum(seconds) <= 96 * elapsed / 1e9, "impossible aggregate time")
        n = int(counts[0])
        consistent = all(c == n for c in counts) and tokens == n * prompt
        if not consistent:
            mixed.append(i)
        groups[n].append(seconds if consistent else None)

    supported = {}
    unstable = []
    for n, group in groups.items():
        # Success is monotone, so all samples for this count are consecutive.
        if None in group or len(set(group)) > 1:
            unstable.append(n)
        elif len(group) >= 2:
            supported[n] = group[0]
    gap = max(gap, elapsed - stamp)
    if gap > 2_000_000_000:
        supported.clear()
    details = {
        "polls": len(polls),
        "last_success": max(groups),
        "max_gap_ns": gap,
        "mixed_indices": mixed,
        "unstable_counts": unstable,
        "polls_at_16_80": [len(groups[n]) for n in (16, 80)],
        "missing_at": [n for n in (16, 80) if n not in supported],
    }
    return details, supported


def means(points: dict[int, tuple[float, ...]], n: int) -> list[float]:
    return [(b - a) / (n - 16) for a, b in zip(points[16], points[n], strict=True)]


def compare(root: Path, seed: int) -> dict[str, Any]:
    folder = root / "observations"
    audit = json.loads((folder / f"{seed}.json").read_text())
    pair = json.loads((root / ("ab.json" if seed == 320301 else f"pairs/{seed}.json")).read_text())
    check(seed == audit["seed"] and pair["order"] == audit["order"], "wrong pair")
    raw = read(folder / f"{seed}-phases.tsv")
    server = read(folder / f"{seed}-server.tsv")
    result: dict[str, Any] = {"seed": seed, "order": pair["order"]}
    points = []
    check({r["role"] for r in raw} == {r["role"] for r in server} == set(ROLES), "roles")
    for name in ROLES:
        arm = pair[name]
        check(arm["seed"] == seed and len(arm["records"]) == 80, "client identity")
        (prompt,) = {r["prompt_tokens"] for r in arm["records"]}
        cut = [v for v in raw if v["role"] == name]
        source = [v for v in server if v["role"] == name]
        check(len(cut) == audit[name]["metrics"], "missing samples")
        details, support = collect(cut, source, prompt, audit[name]["elapsed_ns"])
        details["mean_seconds"] = None if details["missing_at"] else means(support, 80)
        result[name] = details
        points.append(support)
    a, b = points
    shared = sorted(n for n in a.keys() & b.keys() if 16 < n <= 80 and 16 in a and 16 in b)
    deltas = [[y - x for x, y in zip(means(a, n), means(b, n), strict=True)] for n in shared]
    result["right_boundaries"] = shared
    result["paired_ranges_s"] = [[min(d), max(d)] for d in zip(*deltas, strict=True)]
    return result


def client_means(seed: int) -> dict[str, list[float]]:
    """The 80 counted client requests, independently of server completion order."""
    file = "ab.json" if seed == 320301 else f"pairs/{seed}.json"
    pair = json.loads((HERE / file).read_text())
    result = {}
    for role in ROLES:
        rows = pair[role]["records"]
        check(len(rows) == 80, "client count")
        first = mean(r["first_s"] - r["start_s"] for r in rows)
        rest = mean(r["end_s"] - r["first_s"] for r in rows)
        total = mean(r["end_s"] - r["start_s"] for r in rows)
        check(math.isclose(first + rest, total, abs_tol=1e-12), "client times")
        result[role] = [first, rest, total]
    return result


def main() -> None:
    for kind in ("server", "phases"):
        files = {p.name for p in (HERE / "observations").glob(f"*-{kind}.tsv")}
        check(files == {f"{seed}-{kind}.tsv" for seed in MATRIX}, f"{kind} coverage")
    for seed, (order, _) in MATRIX.items():
        info = compare(HERE, seed)
        check(info["order"] == order, "launch order")
        info["client_means_s"] = client_means(seed)
        print(json.dumps(info, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
