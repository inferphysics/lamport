"""Does ``lamport plan --rank-by serving`` pick the faster split? Replay on measured splits.

    python experiments/rank_by_serving/check.py [OUT.json]

Runs the planner with both rankings on every shipped study that measured two or more splits of
the same GPUs, and compares each pick with the measured output tokens/s. ``two_gpu_split`` is
where the rule was proposed, so it is not independent evidence; the other studies are.
No GPU needed.
"""

from __future__ import annotations

import json
import statistics
import sys
import tempfile
from pathlib import Path
from typing import Any

import yaml
from lamport import _core, planner

ROOT = Path(__file__).resolve().parents[2]
EXP = ROOT / "experiments"
sys.path[:0] = [str(EXP / "two_gpu_split"), str(EXP / "hardware")]
Split = tuple[int, int, int]  # tp, dp, pp
TP2, DP2, PP2 = (2, 1, 1), (1, 2, 1), (1, 1, 2)
EQUAL = 0.03  # measured speeds this close count as equal


def fixed(prompt: int, output: int, users: int) -> dict[str, Any]:
    return {"schema": "workload-v1", "concurrency": users, "prompt_tokens": {"fixed": prompt},
            "output_tokens": {"fixed": output}}  # fmt: skip


def case(
    study: str,
    name: str,
    model: str,
    machine: str,
    calibration: str | None,
    workload: dict[str, Any],
    speed: dict[Split, float],
    **plan: Any,
) -> dict[str, Any]:
    return {"study": study, "case": name, "model": ROOT / "models" / model,
            "machine": ROOT / "machines" / machine, "workload": workload, "speed": speed,
            "calibrations": [None] + ([ROOT / calibration] if calibration else []),
            "plan": plan}  # fmt: skip


def two_l40s() -> list[dict[str, Any]]:
    import predict
    import study

    doc = json.loads((EXP / "two_gpu_split/data/analysis.json").read_text("utf-8"))
    ratio = {(tuple(r["point"]), r["setup"]): r["ratio"] for r in doc["ratios"]}
    out = []
    for point in study.POINTS:
        prompt, output, users = point
        w = fixed(prompt, output, users)
        if not prompt:
            drawn = study.requests(*point, seed=predict.SEED)
            w = {"schema": "workload-v1", "concurrency": users,
                 "requests": [[r.prompt_tokens, r.output_tokens] for r in drawn]}  # fmt: skip
        speed = {TP2: 1.0, DP2: ratio[point, "dp2"], PP2: ratio[point, "pp2"]}
        out.append(case("2x L40S (source of the rule)", f"{prompt or 'chat mix'} / {users}",
                        "qwen3-4b", "l40sx2-pcie.yaml",
                        "calibrations/public/l40sx2-pcie.sglang.calib.yaml", w, speed))  # fmt: skip
    return out


def two_t4() -> list[dict[str, Any]]:
    # Output tokens/s of two replicas over tp=2: experiments/t4x2_ab/README.md, "All pairs" and
    # "Boundary point". The primary point was measured on two kinds of host.
    points = (("SmolLM3-3B 256 (host A)", "smollm3-3b", 256, 1.172),
              ("SmolLM3-3B 256 (host B)", "smollm3-3b", 256, 1.229),
              ("Qwen3-4B 128", "qwen3-4b", 128, 1.077),
              ("SmolLM3-3B 8", "smollm3-3b", 8, 0.722))  # fmt: skip
    return [case("2x Tesla T4", name, model, "t4x2-pcie-fp16.yaml",
                 "experiments/t4x2_ab/t4x2-pcie-fp16.vllm.calib.yaml", fixed(384, 128, users),
                 {TP2: 1.0, DP2: ratio}, weight_format="fp16", kv_format="fp16")
            for name, model, users, ratio in points]  # fmt: skip


def four_h100() -> list[dict[str, Any]]:
    import replay

    runs = replay.measured()
    w = {**yaml.safe_load(replay.WORKLOAD.read_text("utf-8")), "concurrency": replay.CLIENTS}
    out = []
    for model in ("llama-3.1-8b", "gemma-3-1b"):
        speed = {}
        for (m, config), (tp, pp, dp, stages) in replay.CONFIGS.items():
            if m == model and tp * pp * dp == 4 and config != "pp4l" and (m, config) in runs:
                speed[tp, dp, pp] = statistics.mean(r["output_tok_s"] for r in runs[m, config])
                assert stages is None or len(stages) == pp
        out.append(case("4x H100 NVLink", model, model, "h100x8-nvlink.yaml",
                        "calibrations/public/h100x8-nvlink.vllm.calib.yaml", w, speed,
                        devices=4))  # fmt: skip
    return out


def four_4090() -> list[dict[str, Any]]:
    out = []
    for users in (128, 32):
        doc = json.loads((EXP / f"rtx4090x4_ab/ab-c{users}.json").read_text("utf-8"))
        ratio = doc["comparison"]["metrics"]["output_tok_s"]["ratio"]
        launch = json.loads((EXP / f"rtx4090x4_ab/plan{'' if users == 128 else '-c32'}.json")
                            .read_text("utf-8"))["split"]  # fmt: skip
        speed = {(4, 1, 1): 1.0, (launch["tp"], launch["dp"], launch["pp"]): ratio}
        out.append(case("4x RTX 4090", f"gpt-oss-20b {users}", "gpt-oss-20b", "rtx4090x4.yaml",
                        None, fixed(3840, 256, users), speed, expert_format="mxfp4"))  # fmt: skip
    return out


def key(split: dict[str, Any]) -> Split:
    return split["tp"], split["dp"], split["pp"]


def predicted(c: dict[str, Any], calibration: Path | None, workload: Path) -> dict[str, Any]:
    """Output tokens/s of each measured split over the first, by decode step and by serving: the
    rule written out from the cost model, apart from the planner's own code."""
    cm = _core.CostModel(f"{c['model']}/config.json", str(c["machine"]), "{}",
                         None if calibration is None else str(calibration))  # fmt: skip
    ws = json.loads(cm.workload_state(str(workload), None))
    state, users = ws["state"], len(ws["state"]["contexts"])
    prompt, output = round(ws["mean_prompt_tokens"]), ws["mean_output_tokens"]
    moe = "expert_format" in c["plan"]
    formats = {k: c["plan"].get(k, "bf16") for k in ("weight_format", "kv_format")}
    rows: dict[str, list[float]] = {"tpot": [], "serving": []}
    for tp, dp, pp in c["speed"]:
        plan = {"tp": tp, "dp": dp, "pp": pp, **formats}
        if moe:
            plan |= {"expert_format": c["plan"]["expert_format"], "expert_parallel": dp > 1}
        text = json.dumps(plan)
        decode = cm.cycle(text, json.dumps(state))
        read = 0.0
        for done in range(0, prompt, 2048):
            chunk = {"prefill_tokens": min(2048, prompt - done), "prefill_context": done}
            read += cm.cycle(text, json.dumps({**state, **chunk})) - decode
        reads = users if moe else -(-users // dp)
        rows["tpot"].append(1 / decode)
        rows["serving"].append(1 / (decode + reads * read / output))
    return {k: [round(x / v[0], 3) for x in v] for k, v in rows.items()}


def run(c: dict[str, Any], calibration: Path | None) -> dict[str, Any]:
    row: dict[str, Any] = {"study": c["study"], "case": c["case"],
                           "calibrated": calibration is not None,
                           "measured": {"/".join(map(str, k)): round(v, 4)
                                        for k, v in c["speed"].items()}}  # fmt: skip
    fastest = max(c["speed"].values())
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp, "workload.yaml")
        path.write_text(yaml.safe_dump(c["workload"]), "utf-8")
        row["predicted"] = predicted(c, calibration, path)
        for rank in ("tpot", "serving"):
            r = planner.plan(c["model"], c["machine"], workload=path, mode="engine",
                             engines=("vllm",), calibration=calibration, rank_by=rank,
                             **c["plan"])  # fmt: skip
            assert r is not None
            pick = key(r["ir"]["split"])
            got = c["speed"].get(pick)
            row[rank] = {"pick": "/".join(map(str, pick)),
                         "ties": ["/".join(map(str, key(t))) for t in r["ties"]["plans"]],
                         "lost": None if got is None else round(1 - got / fastest, 4)}  # fmt: skip
    return row


def main(out: Path | None) -> None:
    rows = [run(c, k) for c in (*two_l40s(), *two_t4(), *four_h100(), *four_4090())
            for k in c["calibrations"]]  # fmt: skip
    print("Splits are tp/dp/pp. 'Lost': output tokens/s below the fastest measured split.\n")
    print("| Study | Case | Calibrated | Measured | One step: pick, lost | Serving: pick, lost |")
    print("|---|---|---|---|---|---|")

    def cell(x: dict[str, Any]) -> str:
        lost = "not measured" if x["lost"] is None else f"{x['lost']:.0%}"
        return f"{x['pick']}, {lost}" + (f" (tie: {', '.join(x['ties'])})" if x["ties"] else "")

    for r in rows:
        measured = ", ".join(f"{k} {v:g}" for k, v in r["measured"].items())
        print(f"| {r['study']} | {r['case']} | {'yes' if r['calibrated'] else 'no'} | {measured} "
              f"| {cell(r['tpot'])} | {cell(r['serving'])} |")  # fmt: skip
    print("\nSpeed over the first split listed: measured, by one decode step, by serving")
    for r in rows:
        first, *rest = r["measured"].values()
        for i, (name, v) in enumerate(zip(list(r["measured"])[1:], rest, strict=True), 1):
            p = r["predicted"]
            kind = "calibrated" if r["calibrated"] else "uncalibrated"
            print(f"  {r['study']}, {r['case']}, {kind}, "
                  f"{name}: {v / first:.2f}, {p['tpot'][i]:.2f}, "
                  f"{p['serving'][i]:.2f}")  # fmt: skip
    print("\n| Cases | Ranking | Fastest split picked, or equal | Slower | Pick not measured | "
          "Worst lost |")  # fmt: skip
    print("|---|---|---|---|---|---|")
    own = "2x L40S (source of the rule)"
    for label, keep in (("2x L40S", lambda r: r["study"] == own),
                        ("Other studies", lambda r: r["study"] != own)):  # fmt: skip
        for calibrated in (False, True):
            at = [r for r in rows if keep(r) and r["calibrated"] is calibrated]
            for rank in ("tpot", "serving"):
                lost = [r[rank]["lost"] for r in at if r[rank]["lost"] is not None]
                right = sum(x <= EQUAL for x in lost)
                print(f"| {label}, {'calibrated' if calibrated else 'uncalibrated'} | {rank} | "
                      f"{right} of {len(at)} | {len(lost) - right} | {len(at) - len(lost)} | "
                      f"{max(lost):.1%} |")  # fmt: skip
    if out:
        out.write_text(json.dumps(rows, indent=1) + "\n", "utf-8")


if __name__ == "__main__":
    main(Path(sys.argv[1]) if sys.argv[1:] else None)
