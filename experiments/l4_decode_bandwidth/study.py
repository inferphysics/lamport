"""Second L4 study: prompts of 1024 to 3072 tokens, read bandwidth taken from the decode steps.

It runs the kit of ../l4_a10_decode unchanged. Only the grid, the cache size, the number of blocks,
two time limits and the source of the read bandwidth differ. See PROTOCOL.md.

    study.py measure SHA256        the one run; SHA256 is that of the published PROTOCOL.md
    study.py practice              the practice run, both ways of fitting
    study.py fit | freeze | heldout | blocks
"""

from __future__ import annotations

import functools
import hashlib
import itertools
import json
import statistics
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
KIT = HERE.parent / "l4_a10_decode"
sys.path.insert(0, str(KIT))

import collect  # noqa: E402
from cards import CARDS  # noqa: E402

CARD = CARDS["l4"]
FIT = ([1024, 2048, 3072], [8, 11, 13, 16])
# Every batch size between 8 and 16 that is not studied, at two prompt lengths never measured.
HELDOUT = ([1280, 2816], [9, 10, 12, 14, 15])
PRACTICE_TEST = ([1536, 2560], [9, 12, 15])

# The kit reads these when it runs, so they are set before anything else of it is imported.
collect.GRID = {"fit": FIT, "heldout": HELDOUT}
collect.SPLITS = {**collect.GRID, "practice5_fit": FIT, "practice5": PRACTICE_TEST}
collect.BLOCKS = 8
collect.CELLS = 3328  # per-sequence KV cells: max prompt 3072 + 64 steps, rounded up to 256
collect.EXPECTED_KV_MAX = {k: collect.CELLS * max(b) for k, (_, b) in collect.SPLITS.items()}
collect.TIME_LIMIT_S = 90 * 60
collect.FROZEN_CODE = ["cards.py", "collect.py", "probe.py", "replay.py",
                       f"../{HERE.name}/PROTOCOL.md", f"../{HERE.name}/study.py"]  # fmt: skip
# In practice the card once took four minutes to cool to the gate. The kit waits up to ten.
collect.wait_gpu_ready = functools.partial(collect.wait_gpu_ready, max_wait_s=20 * 60)


def measure(sha256: str) -> None:
    if hashlib.sha256((HERE / "PROTOCOL.md").read_bytes()).hexdigest() != sha256:
        raise SystemExit("PROTOCOL.md is not the published one")
    engine, model = Path("/work/engine/llama-batched-bench"), Path("/work/model.gguf")
    collect.run_all(CARD, engine, model, HERE / "l4", host="Google Cloud g2-standard-8, Docker")


def kv_bytes_per_token(replay) -> int:
    c = json.loads(replay.CONFIG.read_text(encoding="utf-8"))
    return 2 * c["num_hidden_layers"] * c["num_key_value_heads"] * c["head_dim"] * 2  # K, V; FP16


def step_reads(replay, points) -> list[dict]:
    """One read-bandwidth row per batch: the extra KV bytes of the longest prompt over the shortest,
    and the extra time of one decode step."""
    t = {(p.isl, p.concurrency): p.value for p in points}
    low, high = min(isl for isl, _ in t), max(isl for isl, _ in t)
    size = kv_bytes_per_token(replay) * (high - low)
    return [
        {"tier": "gddr", "bytes": size * c, "seconds": t[high, c] - t[low, c]}
        for c in sorted({c for _, c in t})
    ]


def corpus(replay, split: str, groups, data: Path, path: Path):
    from lamport import public

    rows = [replay.point(CARD, split, *key, times, data) for key, times in groups.items()]
    replay.save(path, {"points": rows})
    return public.load_corpus(path)


def calibrate(replay, points, data: Path, out: Path, how: str) -> Path:
    """Write measurements.yaml and the calibration. ``how``: "steps" (this study) or "probe"."""
    from lamport import _core

    with tempfile.TemporaryDirectory() as directory:
        tmp = Path(directory)
        doc = replay.kit(CARD, points, tmp, data)
        if how == "steps":
            doc["bandwidth"] = step_reads(replay, points)
            replay.save(tmp / "b.yaml", {k: v for k, v in doc.items() if k != "steps"})
            (tmp / "b.calib.yaml").write_text(_core.calibrate_fit(str(tmp / "b.yaml")))
            for row, p in zip(doc["steps"], points, strict=True):
                device = replay.predict(CARD, str(tmp / "b.calib.yaml"), p)[0]
                row["predicted_device_seconds"] = device
    replay.save(out / "measurements.yaml", doc)
    calib = replay.calib_path(CARD, out)
    calib.write_text(_core.calibrate_fit(str(out / "measurements.yaml")), encoding="utf-8")
    return calib


def errors(replay, calib: Path | None, points) -> list[float]:
    path = None if calib is None else str(calib)
    return [replay.predict(CARD, path, p)[1] / p.value - 1 for p in points]


def compare(replay, train, test, data: Path) -> dict[str, list[float]]:
    result = {}
    for how in ("steps", "probe"):
        with tempfile.TemporaryDirectory() as directory:
            result[how] = errors(replay, calibrate(replay, train, data, Path(directory), how), test)
    return result


def middle(values) -> float:
    return statistics.median(map(abs, values))


def without(groups, block: int):
    return {key: times[:block] + times[block + 1 :] for key, times in groups.items()}


def main(argv: list[str]) -> None:
    step = argv[0] if argv else ""
    if step == "measure" and len(argv) == 2:
        return measure(argv[1])
    data = Path(argv[1]).resolve() if len(argv) == 2 else HERE / "l4"
    if step not in ("practice", "fit", "freeze", "heldout", "blocks") or len(argv) > 2:
        raise SystemExit(__doc__)
    import replay

    replay.SOURCE = f"https://github.com/inferphysics/lamport/blob/main/experiments/{HERE.name}"
    with tempfile.TemporaryDirectory() as directory:
        tmp = Path(directory)
        load = functools.partial(corpus, replay, path=tmp / "points.yaml")
        if step == "practice":
            data = HERE / "practice"
            train, test = (
                load(s, replay.observations(s, data, blocks=4), data)
                for s in ("practice5_fit", "practice5")
            )
            both = compare(replay, train, test, data)
            for p, new, old in zip(test, both["steps"], both["probe"], strict=True):
                print(f"{p.concurrency:2d} {p.isl:4d}  steps {new:+.2%}  probe {old:+.2%}")
            print(f"median |error|  steps {middle(both['steps']):.2%}  "
                  f"probe {middle(both['probe']):.2%}")  # fmt: skip
            return
        record = data / "freeze.json"
        if step in ("fit", "freeze") and record.exists():
            raise SystemExit(f"already frozen: {record}")
        if step == "fit":
            points = load("fit", replay.observations("fit", data), data)
            calibrate(replay, points, data, data, "steps")
            return
        if step == "freeze":
            hashes = replay.frozen(CARD, data, data)
            collect.save_json(record, {"utc": collect.utc(), "sha256": hashes})
            print(record.read_text())
            return
        replay.check_freeze(CARD, data, data)
        fit, held = replay.observations("fit", data), replay.observations("heldout", data)
        train = load("fit", fit, data)
        if step == "heldout":
            test = corpus(replay, "heldout", held, data, data / "heldout.yaml")
            replay.report(CARD, test, held, replay.calib_path(CARD, data))
            both = compare(replay, train, test, data)
            print(f"median |error|  steps {middle(both['steps']):.3%}  "
                  f"probe {middle(both['probe']):.3%}  "
                  f"uncalibrated {middle(errors(replay, None, test)):.1%}")  # fmt: skip
            return
        for block in range(collect.BLOCKS):
            train = load("fit", without(fit, block), data)
            test = load("heldout", without(held, block), data)
            value = middle(compare(replay, train, test, data)["steps"])
            print(f"omit block {block + 1}   median {value:.3%}")


def grid(split: tuple[list[int], list[int]]) -> set[tuple[int, int]]:
    return set(itertools.product(*split))


if __name__ == "__main__":
    main(sys.argv[1:])
