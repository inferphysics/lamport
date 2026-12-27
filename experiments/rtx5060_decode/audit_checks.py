"""Failure cases for the scored files. Only copies in fresh temporary directories change."""

from __future__ import annotations

import json
import unittest
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
from unittest.mock import patch

import audit
import plan
import yaml
from replay import read


class TimingPairs(unittest.TestCase):
    def test_order_changes_the_group_but_not_the_sign(self):
        short = {"elapsed_ns": 10_000_000 * plan.STEPS, "cuda_ms": 9 * plan.STEPS}
        long = {"elapsed_ns": 15_000_000 * plan.STEPS, "cuda_ms": 13 * plan.STEPS}
        block = {(10, 640): short, (10, 1024): long}
        predictions = {(10, 640): 0.007, (10, 1024): 0.010}
        for rows, first in ((block, 640), (dict(reversed(block.items())), 1024)):
            with self.subTest(first=first):
                order, wall, cuda = audit.paired_excess(rows, predictions, 10)
                self.assertEqual(order, first)
                self.assertAlmostEqual(wall, 2.0)
                self.assertAlmostEqual(cuda, 1.0)

    def test_zero_and_negative_excess_remain_visible(self):
        zero = {"elapsed_ns": 8_000_000 * plan.STEPS, "cuda_ms": 8 * plan.STEPS}
        slow = {"elapsed_ns": 10_000_000 * plan.STEPS, "cuda_ms": 7 * plan.STEPS}
        order, wall, cuda = audit.paired_excess(
            {(8, 640): zero, (8, 1024): slow}, {(8, 640): 0.0, (8, 1024): 0.002}, 8
        )
        self.assertEqual(order, 640)
        self.assertAlmostEqual(wall, 0.0)
        self.assertAlmostEqual(cuda, -3.0)


class Archive(unittest.TestCase):
    def setUp(self):
        scratch = TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.dest = Path(scratch.name)
        for suffix in ("json", "yaml"):
            for src in plan.HERE.glob(f"*.{suffix}"):
                copyfile(src, self.dest / src.name)

    def reject(self, message):
        with (
            TemporaryDirectory() as out,
            patch.object(audit, "HERE", self.dest),
            self.assertRaisesRegex(ValueError, message),
        ):
            audit.audit(Path(out))

    def test_replay_never_overwrites_the_reference(self):
        with patch.object(audit, "HERE", self.dest), self.assertRaisesRegex(ValueError, "separate"):
            audit.audit(self.dest)

    def test_changed_wall_time(self):
        path = self.dest / "heldout.yaml"
        table = yaml.safe_load(path.read_bytes())
        table["points"][0]["value"] *= 0.5
        path.write_bytes(yaml.safe_dump(table, sort_keys=False, width=180).encode())
        self.reject("heldout.yaml differs")

    def test_removed_boundary_case(self):
        path = self.dest / "boundary.yaml"
        table = yaml.safe_load(path.read_bytes())
        table["points"].pop()
        path.write_bytes(yaml.safe_dump(table, sort_keys=False, width=180).encode())
        self.reject("boundary.yaml differs")

    def test_changed_sensitivity_result(self):
        path = self.dest / "evaluation.json"
        doc = read(path)
        doc["omit_one"][3]["heldout"]["median_abs"] = 0.001
        path.write_bytes(json.dumps(doc).encode())
        self.reject(r"omit_one\[3\].heldout.median_abs")

    def test_changed_archive(self):
        path = self.dest / "heldout.json"
        path.write_bytes(path.read_bytes().replace(b'"process": 6', b'"process": 0'))
        self.reject("heldout archive changed")

    def test_cross_grid_order(self):
        held = read(self.dest / "heldout.json")
        boundary = read(self.dest / "boundary.json")
        audit.chronological(held, boundary)
        boundary["blocks"][0]["started"] = held["blocks"][-1]["measurements"][-1]["end"]
        with self.assertRaisesRegex(ValueError, "overlapping grids"):
            audit.chronological(held, boundary)

    def test_independent_refit_catches_changed_omission(self):
        raw = {s: audit.rows_by_shape(read(self.dest / f"{s}.json")) for s in plan.GRID}
        fit = read(self.dest / "fit-report.json")
        evaluation = read(self.dest / "evaluation.json")
        audit.verify_statistics(fit, evaluation, raw)
        evaluation["omit_one"][5]["c1_s"] *= 0.9
        with self.assertRaisesRegex(ValueError, "slope"):
            audit.verify_statistics(fit, evaluation, raw)


if __name__ == "__main__":
    unittest.main()
