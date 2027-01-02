"""Offline regression tests for the fixed calibration split."""

import copy
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import replay


def test_locked_replay(capsys):
    replay.verify_fit()
    replay.report()
    summary = capsys.readouterr().out
    assert "384: median signed +1.35%, median absolute 6.49%" in summary
    assert "1536: median signed -21.91%, median absolute 21.91%" in summary
    assert "all: median signed -13.25%, median absolute 18.86%" in summary


@pytest.mark.parametrize("cell", [(384, 1), (128, 2)])
def test_checks_both_axes(cell):
    test = replay.blocks("heldout")
    test[cell] = test.pop((384, 2))
    with pytest.raises(ValueError, match="split leak"):
        replay.check_split(replay.blocks("fit"), test)


def test_incomplete_or_reordered_trace():
    raw = (replay.HERE / "heldout.jsonl").read_bytes().splitlines()
    meta, *rows = map(json.loads, raw)
    with pytest.raises(ValueError, match="records"):
        replay.check_trace(meta, rows[:-1], meta["plan"])
    damaged = copy.deepcopy(rows)
    damaged[0], damaged[1] = damaged[1], damaged[0]
    with pytest.raises(ValueError, match="wrong"):
        replay.check_trace(meta, damaged, meta["plan"])


def test_trace_uses_individual_step_medians():
    data = replay.blocks("heldout")
    assert len(data) == 8
    assert all(len(values) == 7 for values in data.values())
    for p in replay.public.load_corpus(replay.HERE / "heldout.yaml"):
        assert p.value == sorted(data[p.isl, p.concurrency])[3]
        assert p.single_batch and p.osl == 64
        assert p.tp == p.pp == p.dp == 1
