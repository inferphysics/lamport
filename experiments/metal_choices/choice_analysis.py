"""Reduce at launch level. All clocks in the archive are relative integer microseconds."""

import hashlib
import json
import math
import re
from datetime import datetime
from statistics import geometric_mean, mean, median

from choice_engine import validate
from choice_pairs import location, verify_pair
from choice_waves import COUNTERS, check_metrics, fingerprint, where
from choices_design import ORDERS, OUTPUT, PAIRS, PROMPT, SHAMS, SHAPES, C, prompts, read, schedule


def interval(proof):
    start, end = (datetime.fromisoformat(proof[k]["utc"]) for k in ("before", "after"))
    assert start.tzinfo and end.tzinfo and start < end
    return start, end


def stock(root):
    pairs = []
    manifest = root / "stock-digests.json"
    digests = read(manifest) if manifest.is_file() else None
    last = None
    for i, order in enumerate(PAIRS):
        raw = read(root / location(i))
        if digests is not None:
            # Restore the CLI's whitespace where the repeated pairs use one line per record.
            original = (json.dumps(raw, indent=2) + "\n").encode()
            assert hashlib.sha256(original).hexdigest() == digests[location(i).as_posix()]
        proof = read(root / f"proof/stock-{i:02d}.json")
        verify_pair(root, i, raw, proof)
        start, end = interval(proof)
        assert last is None or start >= last
        last = end
        assert raw["requests_from"] == {"prompt_tokens": PROMPT, "output_tokens": OUTPUT}
        tput = raw["comparison"]["metrics"]["output_tok_s"]
        x, y = (raw[k]["summary"]["output_tok_s"] for k in ("baseline", "plan"))
        assert math.isclose(tput["ratio"], y / x, rel_tol=1e-12)
        pairs.append(
            {
                "id": i,
                "order": order,
                "first": x,
                "second": y,
                "ratio": x / y if order == "RD" else y / x,
            }
        )
    return pairs, {
        name: geometric_mean(p["ratio"] for p in pairs if p["order"] in orders)
        for name, orders in (("DR", ["DR"]), ("RD", ["RD"]), ("all", ["DR", "RD"]))
    }


def summarise_calls(rows, expected):
    first_token, starts, sent, finishes = [], [], [], {}
    outputs = {}
    for row, spec in zip(rows, expected, strict=True):
        group, offset, seed, digest, begin, write, done, p, out, kids = row
        target, child, ids, initial, n = spec
        assert (group, offset, seed, digest) == (target, child, initial, fingerprint(ids))
        assert 0 <= begin <= write <= done and p == len(ids) == PROMPT
        assert out == n * OUTPUT and len(kids) == n
        starts.append(begin)
        sent.append(write)
        for index, (token, end, length, signature) in enumerate(kids, offset):
            assert write <= token <= end <= done and length == OUTPUT
            assert re.fullmatch("[0-9a-f]{24}", signature)
            assert (group, index) not in outputs
            outputs[group, index] = signature
            first_token.append(token)
            finishes.setdefault(group, []).append(end)
    assert sorted(finishes) == list(range(C))
    return {
        "token_ms": mean(first_token) / 1000,
        "first_ms": mean(min(t) for t in finishes.values()) / 1000,
        "last_ms": mean(max(t) for t in finishes.values()) / 1000,
        # Exploratory endpoints defined in EXPLORATION.md. Never rank across waves.
        "earliest_set_ms": min(max(t) for t in finishes.values()) / 1000,
        "wave_ms": max(max(t) for t in finishes.values()) / 1000,
        "span_ms": mean(max(t) - min(t) for t in finishes.values()) / 1000,
        "release_ms": max(sent) / 1000,
        "send_spread_ms": (max(sent) - min(starts)) / 1000,
    }, outputs


def launch(data, block, label):
    arm = "D" if block in SHAMS else label
    assert (data["block"], data["label"], data["arm"]) == (block, label, arm)
    prev = data["initial"]
    assert prev == dict.fromkeys(COUNTERS, 0)
    table = {k: [] for k in SHAPES}
    outputs = {}
    calls = 0
    for row, (rep, shape) in zip(data["waves"], schedule(block), strict=True):
        assert (row["rep"], row["shape"]) == (rep, shape)
        values, fingerprints = summarise_calls(row["calls"], prompts(block, rep, shape))
        calls += len(row["calls"])
        size = len(fingerprints)
        assert size == C * int(shape[-1])
        diff = check_metrics(prev, row["counters"], size)
        prev = row["counters"]
        if rep < 0:
            continue
        outputs[rep, shape] = fingerprints
        table[shape].append(
            values
            | {
                "queue_ms": diff["wait_s"] * 1000 / size,
                "hits": diff["hits"],
                "queries": diff["queries"],
                "preemptions": diff["preempted"],
            }
        )
    validate(data["server"], arm, calls)
    results = {}
    for shape, rows in table.items():
        assert len(rows) == 4
        results[shape] = {key: mean(r[key] for r in rows) for key in rows[0]}
        for k in ("hits", "queries", "preemptions"):
            results[shape][k] = sum(r[k] for r in rows)
        results[shape]["max_release_ms"] = max(r["release_ms"] for r in rows)
    matches = sum(
        sig == outputs[rep, "U4"][key]
        for rep in range(4)
        for key, sig in outputs[rep, "G4"].items()
    )
    assert 0 <= matches <= 64
    return results, matches


def waves(root):
    results = {}
    matches = dict.fromkeys(("D", "R", "S", "sham"), 0)
    last = None
    for i, order in enumerate(ORDERS):
        for label in order:
            data = read(root / where(i, label))
            start, end = interval(data)
            assert last is None or start >= last
            last = end
            results[i, label], n = launch(data, i, label)
            matches["sham" if i in SHAMS else label] += n
    return results, matches


def effects(results, shape, key, contrast, *, controls=False):
    """Second minus first in the named contrast, pairing launches within a block."""
    a, b = contrast
    return [
        results[i, b][shape][key] - results[i, a][shape][key]
        for i in range(len(ORDERS))
        if (i in SHAMS) == controls
    ]


def spread(values):
    low, high = 2, 9
    assert len(values) == 12
    ordered = sorted(values)
    return median(values), ordered[low], ordered[high]


def followup(data, block):
    """In shams, R and S refer only to nominal labels. All three launches are D."""
    d, r, s = (data[block, k] for k in "DRS")
    return {
        "G4 earliest set R-D": r["G4"]["earliest_set_ms"] - d["G4"]["earliest_set_ms"],
        "G4 whole wave R-D": r["G4"]["wave_ms"] - d["G4"]["wave_ms"],
        "G4 whole wave S-R": s["G4"]["wave_ms"] - r["G4"]["wave_ms"],
        "R span U4-G4": r["U4"]["span_ms"] - r["G4"]["span_ms"],
        "G1 whole wave R-D": r["G1"]["wave_ms"] - d["G1"]["wave_ms"],
        "R whole wave U4-G4": r["U4"]["wave_ms"] - r["G4"]["wave_ms"],
    }
