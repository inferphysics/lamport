"""Check every pair from its request records and print the README's tables. CPU only.

usage: python replay.py
"""

from __future__ import annotations

import json
import math
from pathlib import Path

from lamport import bench, serve

HERE = Path(__file__).resolve().parent
COMMON = ["--gpu-memory-utilization", "0.78"]
OFF = [*COMMON, "--no-enable-prefix-caching"]
FIXED = [*COMMON, "--num-gpu-blocks-override", "1192"]
# Tokens of KV cache vLLM made from the same memory budget under each cap.
KV_TOKENS = {"default": 76288, "plan": 80384, "q99": 80384, "full": 80896}
# pair: (first arm, second arm, engine arguments shared by both, seed), in the order they ran
PAIRS = {
    "1-dp": ("default", "plan", COMMON, 50601),
    "2-pd": ("plan", "default", COMMON, 50601),
    "3-dd": ("default", "default", COMMON, 50601),
    "4-qf": ("q99", "full", COMMON, 50601),
    "5-nc-dp": ("default", "plan", OFF, 50601),
    "6-nc-pd": ("plan", "default", OFF, 50601),
    "7-fq": ("full", "q99", COMMON, 50601),
    "8-pd": ("plan", "default", COMMON, 50601),
    "9-dp": ("default", "plan", COMMON, 50601),
    "s2-dp": ("default", "plan", COMMON, 50602),
    "s3-pd": ("plan", "default", COMMON, 50603),
    "s4-dp": ("default", "plan", COMMON, 50604),
    "s5-pd": ("plan", "default", COMMON, 50605),
    "k1-dp": ("default", "plan", FIXED, 50601),
    "k2-pd": ("plan", "default", FIXED, 50601),
}
CACHE_ON = ("1-dp", "2-pd", "8-pd", "9-dp")
CACHE_OFF = ("5-nc-dp", "6-nc-pd")
NEW_SEEDS = ("s2-dp", "s3-pd", "s4-dp", "s5-pd")
EQUAL_KV = ("k1-dp", "k2-pd")
CLIENTS, COUNTED = 48, 192


def need(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError(message)


def check(name: str, pair: dict, watch: dict) -> None:
    """The pair is the one the protocol names, is complete, and its summaries follow from it."""
    first, second, extra, seed = PAIRS[name]
    need((watch["first"], watch["second"]) == (first, second), f"{name}: wrong arms")
    need(watch["extra"] == extra, f"{name}: wrong engine arguments")
    kv = [KV_TOKENS["default"] if extra == FIXED else KV_TOKENS[a] for a in (first, second)]
    need(watch["kv_tokens"] == kv, f"{name}: KV cache size")
    need(watch["exit"] == 0, f"{name}: the command failed")
    # The client draws the warm-ups and the counted requests in one go; the last 192 are counted.
    drawn, _ = bench.requests_from(
        CLIENTS + COUNTED, seed, workload=HERE / "workload.yaml", max_model_len=4096
    )
    want = [(r.prompt_tokens, r.output_tokens) for r in drawn[CLIENTS:]]
    for side, arm in (("baseline", first), ("plan", second)):
        res, launch = pair[side], serve.load(HERE / f"{arm}.vllm.json")
        need(res["launch"] == {k: launch[k] for k in res["launch"]}, f"{name} {side}: launch")
        need((res["concurrency"], res["warmup"], res["seed"]) == (CLIENTS, CLIENTS, seed),
             f"{name} {side}: client settings")  # fmt: skip
        recs = [bench.Record(**r) for r in res["records"]]
        need([(r.prompt_tokens, r.output_tokens) for r in recs] == want, f"{name} {side}: requests")
        need(all(r.ok and r.generated == r.output_tokens for r in recs), f"{name} {side}: short")
        need(bench.summarise(recs) == res["summary"], f"{name} {side}: summary")
    need(bench.compare(pair["baseline"], pair["plan"]) == pair["comparison"], f"{name}: comparison")


def arm_row(result: dict, server: dict) -> dict[str, float]:
    s = result["summary"]
    e2e = sorted(r["end_s"] - r["start_s"] for r in result["records"])
    busy = [i for i, n in enumerate(server["running"]) if n]
    # All 48 clients have a request in the server: no ramp-up and no drain at the end.
    load = [i for i in busy if server["running"][i] + server["waiting"][i] == CLIENTS]
    a, b = load[0], load[-1]
    gen, t = server["generated_tokens"], server["t"]
    return {
        "tok_s": s["output_tok_s"],
        "full_load_tok_s": (gen[b] - gen[a]) / (t[b] - t[a]),
        "tpot_ms": s["tpot_s"]["mean"] * 1e3,
        "ttft_p50_s": s["ttft_s"]["p50"],
        "ttft_p99_s": s["ttft_s"]["p99"],
        "e2e_mean_s": sum(e2e) / len(e2e),
        "e2e_p95_s": bench.percentile(e2e, 95),
        "preemptions": server["preemptions"][-1],
        "peak_running": max(server["running"]),
        "mean_running": sum(server["running"][i] for i in busy) / len(busy),
        "kv_used": sum(server["kv_used"][i] for i in busy) / len(busy),
        "prefix_hits": server["prefix_hits"][-1],
    }


def load(name: str) -> tuple[dict, dict]:
    docs = [json.loads((HERE / "data" / f"{name}{s}").read_text(encoding="utf-8"))
            for s in (".json", ".watch.json")]  # fmt: skip
    return docs[0], docs[1]


def rows(name: str, pair: dict, watch: dict) -> list[tuple[str, dict[str, float]]]:
    sides = ("baseline", "plan")
    return [(PAIRS[name][i], arm_row(pair[sides[i]], watch["servers"][i])) for i in (0, 1)]


def over(name: str, top: str, bottom: str, key: str, table: dict) -> float:
    """Ratio of two arms of one pair, whichever ran first."""
    arms = dict(table[name])
    return arms[top][key] / arms[bottom][key]


def geomean(xs: list[float]) -> float:
    return math.exp(sum(map(math.log, xs)) / len(xs))


def differs(ratios: list[float], aa: float) -> bool:
    """All on one side of 1, and their geometric mean further from 1 than default/default."""
    same_side = all(x > 1 for x in ratios) or all(x < 1 for x in ratios)
    return same_side and abs(math.log(geomean(ratios))) > aa


def main() -> None:
    table = {}
    for name in PAIRS:
        pair, watch = load(name)
        check(name, pair, watch)
        table[name] = rows(name, pair, watch)
    print(f"{len(table)} pairs: launches, requests, summaries and comparisons all follow\n")
    keys = list(table["1-dp"][0][1])
    print("| Pair | Arm | " + " | ".join(keys) + " |\n" + "| --- " * (len(keys) + 2) + "|")
    for name, arms in table.items():
        for arm, r in arms:
            print(f"| {name} | {arm} | " + " | ".join(f"{r[k]:,.3f}" for k in keys) + " |")
    print("\nplan / default")
    for label, names in (("cache on", CACHE_ON), ("cache off", CACHE_OFF), ("seeds", NEW_SEEDS),
                         ("equal KV", EQUAL_KV)):  # fmt: skip
        for key in ("tok_s", "full_load_tok_s", "tpot_ms", "ttft_p50_s", "ttft_p99_s",
                    "e2e_mean_s", "e2e_p95_s"):  # fmt: skip
            x = [over(n, "plan", "default", key, table) for n in names]
            print(f"  {label:9} {key:16} " + " ".join(f"{v:.3f}" for v in x)
                  + f"  geomean {geomean(x):.3f}")  # fmt: skip
    (_, a), (_, b) = table["3-dd"]
    print("\ndefault / default (3-dd): " + ", ".join(f"{k} {b[k] / a[k]:.3f}" for k in
          ("tok_s", "full_load_tok_s", "tpot_ms", "ttft_p50_s", "e2e_mean_s")))  # fmt: skip
    aa = abs(math.log(b["tok_s"] / a["tok_s"]))
    on = [over(n, "plan", "default", "tok_s", table) for n in CACHE_ON]
    print(f"protocol rule, a difference: {'yes' if differs(on, aa) else 'no'}")
    new = [over(n, "plan", "default", "tok_s", table) for n in NEW_SEEDS]
    print(f"addendum rule, holds beyond one sequence: {'yes' if all(x > 1 for x in new) else 'no'}")
    kv = [over(n, "plan", "default", "tok_s", table) for n in EQUAL_KV]
    print(f"addendum 2 rule, an effect of the cap alone: {'yes' if differs(kv, aa) else 'no'}; "
          f"{math.log(geomean(kv)) / math.log(geomean(on)):.0%} of the log ratio")  # fmt: skip


if __name__ == "__main__":
    main()
