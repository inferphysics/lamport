"""Does the split gain survive realistic collective latency? (follow-up to trust check C-70B)

C-70B implies ~20 us per small all-reduce on 8x H100, against the 2 us hop the machine file
assumes. If link latency is underestimated by that much on memory-centric machines too, the model
overvalues wide TP, which is where many of L-static's gains over vendor rules come from. This
reruns the core Q1 comparison with every topology level's hop latency multiplied by 1, 5 and 10.

Writes results/headroom/latency_stress.json.
"""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))

from cells import FORMATS, OUTPUT, summarise
from common import RESULTS, load_machine, load_model, provenance
from contenders import CONTENDERS, family
from lamport.reference.costmodel import Calib, CostModel, State

MACHINES = ["corsair-2card-bridged", "corsair-4card", "sn40l-16"]
MODELS = ["llama-3.1-8b", "llama-3.1-70b", "qwen3-30b-a3b"]
FACTORS = [1.0, 5.0, 10.0]


def main() -> int:
    calib = Calib()
    out: dict[str, Any] = {}
    for f in FACTORS:
        rows: list[dict[str, Any]] = []
        for mname in MACHINES:
            machine = copy.deepcopy(load_machine(mname)[0])
            for lvl in machine["topology"]:
                lvl["hop_ns"] *= f
            base = FORMATS[family(machine)]
            for model_name in MODELS:
                cm = CostModel(load_model(model_name)[0], machine, calib)
                for b in (1, 8, 32):
                    state = State(contexts=np.full(b, float(32768 + OUTPUT)))
                    for name, fn in CONTENDERS.items():
                        r = fn(cm, base, state)
                        row: dict[str, Any] = {
                            "machine": mname,
                            "model": model_name,
                            "popularity": "uniform",
                            "context": 32768,
                            "concurrency": b,
                            "contender": name,
                            "feasible": r is not None,
                        }
                        if r is not None:
                            row |= {
                                "tpot_ms": r[1].tpot * 1e3,
                                "throughput": r[1].throughput,
                                "tp": r[0].tp,
                                "pp": r[0].pp,
                            }
                        rows.append(row)
        s = summarise(rows)
        out[f"x{f:g}"] = s["gains"]
        g = s["gains"]
        vs_b1 = g["l_static_vs_b1"]["median"] if g["l_static_vs_b1"] else float("nan")
        q1 = g["q1_all"]["median"] if g["q1_all"] else float("nan")
        print(f"hop latency x{f:g}: vs B1 median {vs_b1:.3f}, Q1 median {q1:.3f}", flush=True)
    out["provenance"] = provenance(calib, machines=MACHINES, models=MODELS, factors=FACTORS)
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "latency_stress.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
