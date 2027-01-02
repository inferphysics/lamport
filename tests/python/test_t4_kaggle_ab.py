"""Offline integrity checks for the Tesla T4 Kaggle Challenge 1 AB/BA run (c=32)."""

import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parents[2] / "experiments" / "t4_kaggle_ab"


def test_t4_kaggle_ab_and_reverse_integrity() -> None:
    ab = json.loads((HERE / "ab.json").read_text(encoding="utf-8"))
    rev = json.loads((HERE / "reverse.json").read_text(encoding="utf-8"))
    for doc in (ab, rev):
        assert doc["comparison"]["warnings"] == []
        for side in ("baseline", "plan"):
            s = doc[side]["summary"]
            assert s["requests"] == 160
            assert s["errors"] == 0
            assert s["ended_short"] == 0
    # Forward baseline omits --max-num-seqs; forward plan adds --max-num-seqs 32 (reverse swaps)
    assert "--max-num-seqs" not in ab["baseline"]["launch"]["args"]
    assert "--max-num-seqs" in ab["plan"]["launch"]["args"]
    assert ab["plan"]["launch"]["args"] == rev["baseline"]["launch"]["args"]
    assert ab["baseline"]["launch"]["args"] == rev["plan"]["launch"]["args"]

    manifest = json.loads((HERE / "sha256_manifest.json").read_text(encoding="utf-8"))
    for name, expected in manifest.items():
        actual = hashlib.sha256((HERE / name).read_bytes()).hexdigest()
        assert actual == expected, f"sha256 mismatch for {name}"
