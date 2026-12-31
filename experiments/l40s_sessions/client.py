"""Separate, conservative client check. Imported only on a raw replay with --clients."""

from __future__ import annotations

import json
from pathlib import Path


def isolated(rows: list[dict], canaries: list[tuple[float, float]]) -> list[tuple]:
    """Use complete requests disjoint from every other recorded request on the box."""
    rows.sort(key=lambda x: x["t_send"])
    latest = rows[0]["t_send"] + 10
    cutoff = rows[-1]["t_send"] - 10
    keep = []
    for i, row in enumerate(rows[:-1]):
        times = row["token_times"]
        start, end = row["t_send"], times[-1]
        if not start <= times[0] <= end:
            raise ValueError("invalid client times")
        clear = latest < start and end < min(rows[i + 1]["t_send"], cutoff)
        # Even a short or otherwise ineligible request can overlap a later one.
        latest = max(latest, end)
        if not clear or any(lo <= end and hi >= start for lo, hi in canaries):
            continue
        n = row["out_tok"]
        if n < 16 or len(times) != n + 1:
            continue
        # Published harness counts every content event. Also show the effect of
        # dropping the initial extra event (which may be an empty delta).
        tpot = 1000 * (end - times[0]) / n
        drop = 1000 * (end - times[1]) / (n - 1)
        if min(tpot, drop) <= 0:
            raise ValueError("zero-length stream")
        keep.append((row["in_tok"], n, tpot, drop))
    return keep


def control(data: Path) -> str:
    import pyarrow.parquet as pq
    from extract import SESSIONS, arms, check, windows

    lines = ["session,arm,level,isl,osl,tpot_ms,skip_first_ms"]
    cols = ["t_send", "token_times", "in_tok", "out_tok", "status"]
    for name, _, length in SESSIONS:
        for arm in arms(name):
            d = data / "runs" / name / arm
            _, levels = windows(d, length)
            for tag in levels:
                p = d / "levels" / tag
                n = json.loads(p.with_suffix(".json").read_text())["n"]
                rows = pq.read_table(p.with_suffix(".parquet"), columns=cols).to_pylist()
                check(
                    len(rows) == n and all(x["status"] == "ok" and x["token_times"] for x in rows),
                    f"incomplete {p}",
                )
                probes = []
                for line in p.with_suffix(".canary.jsonl").read_text().splitlines():
                    canary = json.loads(line)
                    check(canary["status"] == "ok", "incomplete canary")
                    t = canary["t_send"]
                    probes.append((t, t + canary["ttft_s"] + 10))
                check(bool(probes), "missing canary times")
                for i, o, a, b in isolated(rows, probes):
                    lines.append(f"{name[9:13]},{arm},{tag},{i},{o},{a:.8f},{b:.8f}")
    return "\n".join(lines) + "\n"
