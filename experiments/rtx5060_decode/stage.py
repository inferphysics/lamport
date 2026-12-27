"""Stage the frozen inputs in a new directory for the unchanged capture program."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from shutil import copyfile

import plan


def stage(root: Path) -> Path:
    """Keep the original capture names local. Never rewrite the scored files."""
    dest = root / "experiments" / plan.HERE.name
    root.mkdir()
    dest.mkdir(parents=True)
    legacy = plan.NAME
    public = legacy + "-1"
    config = Path("models") / plan.MODEL / "config.json"
    paths = {
        "machine": (
            plan.ROOT / "machines" / f"{public}.yaml",
            root / "machines" / f"{legacy}.yaml",
        ),
        "model_config": (plan.ROOT / config, root / config),
    }
    for key in plan.FROZEN:
        name = f"{public}.calib.yaml" if key == f"{legacy}.calib.yaml" else key
        paths[key] = (plan.HERE / name, dest / key)
    seal = copyfile(plan.HERE / "freeze.json", dest / "freeze.json")
    expected = json.loads(seal.read_text(encoding="utf8"))["files"]
    for src, target in paths.values():
        target.parent.mkdir(parents=True, exist_ok=True)
        copyfile(src, target)
    if {k: plan.digest(target) for k, (_, target) in paths.items()} != expected:
        raise ValueError("Staged files do not match the frozen inputs")
    return dest / "capture.py"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("new_directory", type=Path)
    print(stage(parser.parse_args().new_directory))
