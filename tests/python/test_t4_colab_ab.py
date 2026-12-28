"""Offline integrity checks for the Tesla T4 Colab Challenge 1 AB/BA run."""

import json
from pathlib import Path

HERE = Path(__file__).resolve().parents[2] / "experiments" / "t4_colab_ab"


def test_t4_ab_and_reverse_integrity() -> None:
    ab = json.loads((HERE / "ab.json").read_text(encoding="utf-8"))
    rev = json.loads((HERE / "reverse.json").read_text(encoding="utf-8"))
    for doc in (ab, rev):
        assert doc["comparison"]["warnings"] == []
        for side in ("baseline", "plan"):
            s = doc[side]["summary"]
            assert s["requests"] == 40
            assert s["errors"] == 0
            assert s["ended_short"] == 0
    # Forward baseline omits --max-num-seqs; forward plan adds --max-num-seqs 8 (reverse swaps them)
    assert "--max-num-seqs" not in ab["baseline"]["launch"]["args"]
    assert "--max-num-seqs" in ab["plan"]["launch"]["args"]
    assert ab["plan"]["launch"]["args"] == rev["baseline"]["launch"]["args"]
    assert ab["baseline"]["launch"]["args"] == rev["plan"]["launch"]["args"]
