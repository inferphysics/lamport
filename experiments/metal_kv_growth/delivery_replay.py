"""Pack, validate and replay paired streaming windows. See DELIVERY.md."""

import argparse
import hashlib
import json
import math
import re
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from statistics import mean

import yaml
from delivery import BATCHES, BLOCKS, LIVE, POLICIES, WIDTH, cells, order, prompts
from growth_design import ARRIVALS, CONFIG, HERE, MACHINE, fingerprint, read, save
from growth_device import build
from growth_replay import MACHINE_PATH, dump, kit, measurement_times, predict
from hardware_check import ORDERS
from lamport import public

RAW = HERE / "delivery"
HOST = read(HERE / "fit/block-00.json")["host"]
DIGEST = next(
    p["Sha256"] for p in read(ARRIVALS / "checkpoint.json") if p["Path"] == "model.safetensors"
)
# Pin the original Challenge 5 inputs. hardware_check.py also reconstructs the sums.
NATIVE = (
    "9b06eb2ca622052b5ea87d8d2c82f4e1590771643b73ac145cf8b757270e5056",
    "114c735318131e9e7806d49c40e12f4b4f77e6e935037abc43e545c01d973b7e",
    "467578136826f62ecd08259bf11c63e24509846e2e2dbe6ca224046a46fe8250",
    "4ee3f3f6c50085e01e5e6a05c3f1f62c0eaaca163b94b106244d2f63664756b8",
)


def native():
    rates = []
    for i, (order_mib, sha) in enumerate(zip(ORDERS, NATIVE, strict=True)):
        path = HERE / "native" / f"native-{i}.json"
        assert hashlib.sha256(path.read_bytes()).hexdigest() == sha
        data = read(path)
        assert data["gpu"] == HOST["gpu"] and data["seed"] == 9400 + i
        for mib, row in zip(order_mib, data["runs"], strict=True):
            assert mib == row["mib"] and len(row["ns"]) == 25
            for gpu, wall in row["ns"][4:]:
                assert 0 < gpu <= wall
                rates.append(dict(tier="unified", bytes=mib << 20, seconds=gpu * 1e-9))
    assert len(rates) == 336
    build_id = read(HERE / "device/device-2.json")["host"]["build"]
    return {
        "machine": MACHINE,
        "environment": (
            f"MLX {HOST['mlx']}, MLX-LM {HOST['mlx-lm']}, macOS {HOST['os']} "
            f"({build_id}), Metal command-buffer GPU time"
        ),
        "bandwidth": rates,
    }


def validate_block(data, split, i, previous):
    assert (data["split"], data["block"], data["model_sha256"]) == (split, i, DIGEST)
    assert data["host"] == HOST
    start, begin, end = (datetime.fromisoformat(data[k]) for k in ("start", "measuring", "end"))
    assert previous <= start <= begin < end
    assert 0 < data["peak_bytes"] <= read(HERE / "device/device-2.json")["host"]["ram"]
    assert 35 <= data["pre"]["free_pct"] <= 100 and 0 <= data["post"]["free_pct"] <= 100
    for key in ("Swapins", "Swapouts"):
        assert 0 <= data["pre"][key] <= data["post"][key]
    seen = {}
    elapsed = 0
    for row, (rep, b, policy) in zip(data["streams"], order(split, i), strict=True):
        assert (row["rep"], row["batch"], row["policy"]) == (rep, b, policy)
        assert row["prompt"] == fingerprint(prompts(split, i, rep, b))
        for (offset, ns, digest), live in zip(row["windows"], LIVE[split], strict=True):
            assert offset == live and type(ns) is int and ns > 0
            assert re.fullmatch("[0-9a-f]{64}", digest)
            assert seen.setdefault((rep, b, live), digest) == digest
            elapsed += ns
    assert elapsed * 1e-9 <= (end - begin).total_seconds() + 0.001
    return end


def validate(archive, split, blocks):
    assert len(blocks) == BLOCKS
    if split == "fit":
        last = read(RAW / "pilot.json")
    else:
        last = read(archive / "fit.json")[-1]
        assert last["block"] == BLOCKS - 1 and last["split"] == "fit"
    prev = datetime.fromisoformat(last["end"])
    for i, data in enumerate(blocks):
        prev = validate_block(data, split, i, prev)
    return prev.date().isoformat()


def pack(directory, archive, split):
    paths = [directory / split / f"{i:02d}.json" for i in range(BLOCKS)]
    assert sorted((directory / split).glob("*.json")) == paths
    lines = [p.read_text(encoding="utf-8").strip() for p in paths]
    validate(archive, split, [json.loads(line) for line in lines])
    archive.mkdir(parents=True, exist_ok=True)
    with (archive / f"{split}.json").open("x", encoding="utf-8") as out:
        out.write("[\n" + ",\n".join(lines) + "\n]\n")


def samples(blocks):
    """A pair is two matched streams. A launch contains both orderings."""
    rows = defaultdict(list)
    for launch in blocks:
        for row in launch["streams"]:
            for live, ns, _ in row["windows"]:
                rows[row["batch"], live, row["policy"]].append(ns)
    return dict(rows)


def spec(split, b, live, policy):
    assert policy in POLICIES and (b, live) in cells(split)
    return dict(
        id=f"stream-{split}-{policy}-b{b}-l{live}",
        engine="mlx-lm",
        engine_version=HOST["mlx-lm"],
        model=CONFIG,
        machine=MACHINE,
        weight_format="bf16",
        kv_format="bf16",
        tp=1,
        concurrency=b,
        isl=live,
        osl=WIDTH,
        metric="tpot",
        statistic="mean",
        single_batch=True,
    )


def corpus(split, values, policy, rev, date):
    assert re.fullmatch("[a-f0-9]{40}", rev)
    url = f"https://github.com/yonabeya/lamport/blob/{rev}/experiments/metal_kv_growth/delivery/{split}.json"
    pts = []
    for b, live in cells(split):
        group = values[b, live, policy]
        assert len(group) == 2 * BLOCKS
        pts.append(
            dict(
                **spec(split, b, live, policy),
                source=dict(url=url, kind="open-benchmark", date=date, evidence="raw-file"),
                value=mean(group) / WIDTH * 1e-9,
                unit="s",
            )
        )
    return {"points": pts}


def generate(archive, out, split, rev):
    assert build(HERE / "device") == yaml.safe_load(MACHINE_PATH.read_text())
    blocks = read(archive / f"{split}.json")
    date = validate(archive, split, blocks)
    values = samples(blocks)
    out.mkdir(parents=True, exist_ok=True)
    for policy in POLICIES:
        path = out / f"{policy}-{split}.yaml"
        dump(path, corpus(split, values, policy, rev, date))
        pts = public.load_corpus(path)
        assert len(pts) == len(cells(split))
        assert {p.concurrency for p in pts} == set(BATCHES[split])
        if split == "fit":
            doc, times = measurement_times(native(), pts)
            dump(out / f"{policy}-kit.yaml", kit(doc, pts, times))


def forecasts(out):
    # Only the launch configuration enters the predictor. No readings are required.
    pts = [
        public.Point(
            **spec("test", b, live, p), source=public.Source("", "pending", "", ""), value=math.nan
        )
        for p in POLICIES
        for b, live in cells("test")
    ]
    return {
        name: predict(None if name == "stock" else out / f"{name}.calib.yaml", pts)
        for name in ("stock", "S", "P")
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("fit", "test", "freeze"))
    parser.add_argument("--archive", type=Path, default=RAW)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--pack", type=Path, help="Pack fresh launch files into the archive first.")
    parser.add_argument("--rev", help="Git commit containing this split's raw file")
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Enable assertions.")
    if not args.pack and not args.out:
        parser.error("Provide --out to replay or freeze.")
    if args.action == "freeze":
        assert not args.rev and not args.pack
        save(args.out / "predictions.json", forecasts(args.out), pretty=True)
    elif args.pack:
        assert not args.rev
        pack(args.pack, args.archive, args.action)
    elif args.rev:
        generate(args.archive, args.out, args.action, args.rev)
    else:
        parser.error("Provide --rev to replay or --pack to archive the split.")


if __name__ == "__main__":
    main()
