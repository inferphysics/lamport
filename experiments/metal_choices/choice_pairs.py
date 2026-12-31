"""Collect stock comparisons. Keep both arms exactly as measured, even in reverse order."""

import subprocess
import sys
from pathlib import Path

from choice_engine import evidence, snapshot, validate, verify_backend
from choice_fit import check_cell, sums, verify_launches
from choices_design import (
    COUNT,
    EXTRA,
    LAUNCH,
    MODEL,
    OUTPUT,
    PAIRS,
    PROMPT,
    C,
    port,
    read,
    save,
    stage_model,
)


def location(index):
    return Path(f"pairs/{index:02d}.json" if index else "ab.json")


def command(index, number):
    first, second = PAIRS[index]
    leader = [] if first + second == "DR" else ["--baseline", LAUNCH[first]]
    return [
        "lamport",
        "bench",
        "ab",
        LAUNCH[second],
        *leader,
        "--model",
        MODEL,
        "--concurrency",
        str(C),
        "--prompt-tokens",
        str(PROMPT),
        "--output-tokens",
        str(OUTPUT),
        "--requests",
        str(COUNT),
        "--seed",
        str(76100 + index),
        "--startup-timeout",
        "240",
        "--port",
        str(number),
        "-o",
        str(location(index)),
        "--",
        *EXTRA,
    ]


def verify_pair(root, index, raw, proof):
    args = proof["command"]
    number = int(args[args.index("--port") + 1])
    assert args == command(index, number)
    assert not raw["comparison"]["warnings"]
    for slot, arm in zip(("baseline", "plan"), PAIRS[index], strict=True):
        cell = raw[slot]
        check_cell(cell, 76100 + index, C, PROMPT, OUTPUT, COUNT)
        assert cell["urls"] == [f"http://127.0.0.1:{number}"]
        doc = read(root / LAUNCH[arm])
        assert cell["launch"] == {k: doc[k] for k in ("args", "env", "replicas")}
        validate(proof[slot], arm, C + COUNT)
    sums["comparison_matches"](raw["comparison"], raw["baseline"], raw["plan"])


def collect(index):
    out = location(index)
    out.parent.mkdir(parents=True, exist_ok=True)
    evidence_file = Path(f"proof/stock-{index:02d}.json")
    if out.exists() or evidence_file.exists():
        raise FileExistsError(out)
    args = command(index, port())
    proof = {"command": args, "before": snapshot()}
    if proof["before"]["pressure_free_pct"] < 30:
        raise RuntimeError("Wait for more free memory before launching")
    subprocess.run(args, check=True)
    proof["after"] = snapshot()
    for slot in ("baseline", "plan"):
        proof[slot] = evidence(f"{out.with_suffix('')}.{slot}.0.log")
    save(evidence_file, proof)
    verify_pair(Path.cwd(), index, read(out), proof)


if __name__ == "__main__":
    start, stop = map(int, sys.argv[1:3])
    assert 0 <= start < stop <= len(PAIRS)
    stage_model(Path.cwd())
    verify_launches(Path.cwd())
    verify_backend(Path.cwd(), read("backend.json"))
    for i in range(start, stop):
        print("pair", i, PAIRS[i], flush=True)
        collect(i)
