"""Retrospective check with the existing simulator, separate from the fixed forecasts."""

import json
from statistics import mean, median

from closed_loop import HERE
from corpus import load_lines
from design import CELLS, ORDERS
from evidence import check_launch
from lamport import _core, planner, simulate
from replay import read
from server import check


def setup():
    root = HERE.parents[1]
    config = root / "models/qwen3-0.6b-base/config.json"
    gpu = root / "machines/rtx4090-admission.yaml"
    fit = HERE / "calibrations/public/rtx4090-admission.vllm.calib.yaml"
    result = planner.plan(
        config,
        gpu,
        concurrency=8,
        context=1024,
        compute_format="bf16",
        mode="engine",
        max_model_len=1024,
        engines=["vllm"],
        export=True,
        calibration=fit,
    )
    check(result is not None, "plan failed")
    target = read("plan.json")
    check(result["ir"]["prediction"] == target["prediction"], "prediction")
    check(result["ir"]["split"] == target["split"], "split")
    check(result["ir"]["placement"] == target["placement"], "placement")
    check(result["ir"]["provenance"]["calibration"] == target["provenance"]["calibration"], "fit")
    model = _core.CostModel(str(config), str(gpu), "{}", str(fit))
    return model.step_time, json.dumps(result["plan"])


def run(engine, size, lengths, at=None):
    step, plan = engine
    reqs = [simulate.Req(0.0, 128, k) for k in lengths]
    if at is not None:
        reqs.append(simulate.Req(at, 64, 16))
    # Enough tokens to prefill the entire aligned group in one step.
    # Capture the actual service cost of the step that carries the
    # newcomer's 64 tokens. Other prefills are at least 128.
    costs = []

    def trace(p, s):
        cost = step(p, s)
        if json.loads(s).get("prefill_tokens") == 64:
            costs.append(cost)
        return cost

    server = simulate.Instance("colocated", plan, size, 1024)
    simulate.simulate(trace, [server], reqs)
    check(
        all(r.finish is not None and not r.rejected and r.generated == r.output for r in reqs),
        "incomplete simulation",
    )
    check(len(costs) == int(at is not None), "unexpected prefill")
    return reqs, costs


def matched(engine, cell, size):
    # Finish after the trigger IDs in a first run. Use the same time as
    # the newcomer's arrival in the full run. No measured latencies enter.
    probe, _ = run(engine, size, [cell.trigger] * cell.n)
    t = probe[0].finish
    check(all(r.finish == t for r in probe), "alignment")
    rows, (cost,) = run(engine, size, cell.outputs(1), t)
    # Equal-time events run in insertion order. The newcomer is already
    # enqueued when the decode step at t ends.
    wait = rows[-1].first_token - t - cost
    residue = min(r.finish for r in rows[:-1]) - t if cell.n == size else 0.0
    check(abs(wait - residue) < 1e-9 and cost > 0, "simulated admission")
    return max(0.0, wait) * 1000, cost * 1000


def compare():
    engine = setup()
    error = []
    measured = {"P": [], "D": []}
    for i, order in enumerate(ORDERS, 1):
        if order == "DD":
            continue
        for j, arm in enumerate(order, 1):
            rows = load_lines(HERE / "observations" / f"run-{i:02}-{j}.jsonl")
            _, results = check_launch(rows, i, j)
            measured[arm].append(results)
    for cell in CELLS:
        for arm, limit in [("P", 8), ("D", 9)]:
            # Nine is a non-binding surrogate. At most nine arrive.
            queue, service = matched(engine, cell, limit)
            values = [cells[cell.label, True] for cells in measured[arm]]
            if cell.n == limit:
                error.extend(abs(queue - r["queue"]) for r in values)
            data = [
                queue,
                median(v["queue"] for v in values),
                service,
                median(v["service"] for v in values),
            ]
            print(
                cell.label,
                arm,
                "queue then service, simulated then observed",
                *(round(v, 3) for v in data),
            )
    print("mean queue absolute error, eight active on plan", mean(error))


if __name__ == "__main__":
    compare()
