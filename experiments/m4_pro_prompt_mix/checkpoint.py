"""Fetch only the public artifact list, or audit an existing local copy with --offline."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from design import MODEL


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    manifest = json.loads(Path(__file__).with_suffix(".json").read_text(encoding="utf-8"))
    root = Path(MODEL)
    for name, record in manifest["files"].items():
        path = root / name
        if not args.offline and not path.exists():
            from huggingface_hub import hf_hub_download

            hf_hub_download(
                repo_id=manifest["repo"],
                filename=name,
                revision=manifest["revision"],
                local_dir=root,
                token=False,
            )
        if path.stat().st_size != record["size"] or sha256(path) != record["sha256"]:
            raise ValueError(f"checkpoint mismatch: {name}")
        print(name, "ok")


if __name__ == "__main__":
    main()
