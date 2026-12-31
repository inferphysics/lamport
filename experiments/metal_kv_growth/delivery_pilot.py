"""Exploratory controller timing at a single off-grid setting. Exclude from scoring."""

import os
from importlib.metadata import version
from itertools import permutations
from pathlib import Path
from random import Random
from statistics import median
from time import perf_counter_ns

import mlx.core as mx
from growth_capture import capacity, load_model, prepare, status
from growth_design import fingerprint, save, utc, verify_weights
from mlx.utils import tree_flatten

B, L, N, W = 6, 320, 128, 16


def run(policy, batch):
    token, cache = prepare(model, batch, W)
    assert capacity(cache, B, L) == 512
    keep = []
    answers = []
    mx.synchronize()
    start = perf_counter_ns()
    for i in range(N):
        token = mx.argmax(model(token, cache=cache)[:, -1, :], axis=-1)[:, None]
        keep.append(token)
        if policy == "S":
            answers.append(token.tolist())
        else:
            mx.async_eval(token)
            if policy == "P" and i:
                answers.append(keep[-2].tolist())
    for i in range(len(answers), N):
        answers.append(keep[i].tolist())
    elapsed = perf_counter_ns() - start
    assert len(answers) == N and all(len(z) == B for z in answers)
    assert capacity(cache, B, L + N) == 512
    assert mx.get_peak_memory() < 12 * (1 << 30)
    return dict(policy=policy, ns=elapsed, digest=fingerprint(answers))


if __name__ == "__main__":
    out = Path("pilot.json")
    before = status()
    print("memory at entry", before, flush=True)
    assert not out.exists() and __debug__
    if before["free_pct"] < 35:
        raise SystemExit(70)
    weights = Path(os.environ["W"])
    assert mx.metal.is_available() and mx.default_device() == mx.gpu
    assert mx.__version__ == "0.32.5" and version("mlx-lm") == "0.32.3.dev12+g4cfc64784"
    raw = dict(
        before=status(), start=utc(), hash=verify_weights(weights), b=B, l=L, n=N, w=W, blocks=[]
    )
    mx.set_cache_limit(2 << 30)
    model, config = load_model(weights, lazy=False, strict=True, trust_remote_code=False)
    model.eval()
    assert config["tie_word_embeddings"] and config["model_type"] == "qwen3"
    assert {a.dtype for _, a in tree_flatten(model.parameters())} == {mx.bfloat16}
    prepare(model, [list(range(500, 628))], 16)
    for cycle in range(3):
        order = list(permutations("SPE"))
        Random(135 + cycle).shuffle(order)
        for seq in order:
            i = len(raw["blocks"])
            r = Random(f"m5pilot1:{i}")
            batch = [[r.randrange(500, 22000) for _ in range(L - W)] for _ in range(B)]
            cells = [run(p, batch) for p in seq]
            assert len(set(c["digest"] for c in cells)) == 1
            print(i, *(f"{c['policy']} {c['ns'] / N / 1e6:.3f}" for c in cells), flush=True)
            raw["blocks"].append(cells)
        assert status()["free_pct"] >= 30
    raw.update(end=utc(), after=status(), peak=mx.get_peak_memory())
    save(out, raw)
    for p in "SPE":
        v = [c["ns"] / N / 1e6 for b in raw["blocks"] for c in b if c["policy"] == p]
        print(p, *(round(f, 4) for f in (min(v), median(v), max(v))))
