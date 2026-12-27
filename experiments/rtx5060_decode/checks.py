"""CPU checks on real fit records only. No CUDA, weight download or held-out reads."""

from __future__ import annotations

import json
import unittest
from dataclasses import replace
from datetime import timedelta
from itertools import combinations
from pathlib import Path
from statistics import linear_regression, median
from tempfile import TemporaryDirectory
from unittest.mock import patch

import plan
import replay
import yaml


class Records(unittest.TestCase):
    def setUp(self):
        self.raw = replay.read(plan.HERE / "fit.json")
        self.after = replay.check_probes()

    def collect(self):
        return replay.observations(self.raw, "fit", self.after)[0]

    def test_disjoint_axes_and_seeds(self):
        for left, right in combinations(plan.GRID.values(), 2):
            for a, b in zip(left, right, strict=True):
                self.assertTrue(set(a).isdisjoint(b))
        seeds = [
            plan.seed(b, n, i)
            for label in plan.GRID
            for i in range(plan.RUNS)
            for b, n in plan.order(label, i)
        ]
        self.assertEqual(len(set(seeds)), 7 * (9 + 18 + 4))

    def test_capture_order_and_environment(self):
        block = self.raw["blocks"][0]
        row = block["measurements"][0]
        for target, key, bad in (
            (block, "process", 1),
            (block, "machine", replay.NAME),
            (block, "scripts", {}),
            (block, "weights", "wrong"),
            (block, "seal", "premature"),
            (row, "seed", 0),
            (row, "elapsed_ns", True),
            (row, "cuda_ms", float("nan")),
            (row, "kv_bytes", 0),
            (row, "free_bytes", row["kv_bytes"]),
            (row, "end", block["started"]),
            (row["before"], "temperature.gpu", 69),
            (row["after"], "ac", "battery"),
            (row, "input_sha256", block["measurements"][1]["input_sha256"]),
        ):
            with (
                self.subTest(key=key),
                patch.dict(target, {key: bad}),
                self.assertRaises(ValueError),
            ):
                self.collect()

    def test_no_partial_or_reordered_blocks(self):
        blocks = self.raw["blocks"]
        with patch.dict(self.raw, blocks=blocks[:-1]), self.assertRaises(ValueError):
            self.collect()
        rows = blocks[-1]["measurements"]
        for bad in (rows[:-1], rows[::-1], [*rows, rows[-1]]):
            with patch.dict(blocks[-1], measurements=bad), self.assertRaises(ValueError):
                self.collect()

    def test_wall_clock_and_leave_one_process_out(self):
        groups = self.collect()
        self.assertEqual(len(groups), 9)
        for (batch, prompt), rows in groups.items():
            self.assertEqual(len(rows), 7)
            for omitted in (None, *range(7)):
                ns = [
                    r["elapsed_ns"]
                    for block in self.raw["blocks"]
                    if block["process"] != omitted
                    for r in block["measurements"]
                    if (r["batch"], r["prompt"]) == (batch, prompt)
                ]
                result = replay.timings(rows, omitted)
                self.assertAlmostEqual(result["wall_s"], median(ns) / 64e9)
                self.assertAlmostEqual(
                    result["mad_s"], median(abs(t - median(ns)) for t in ns) / 64e9
                )
        with self.assertRaises(ValueError):
            replay.timings(rows, 7)


class Calibration(unittest.TestCase):
    def setUp(self):
        raw = replay.read(plan.HERE / "fit.json")
        self.groups, self.last = replay.observations(raw, "fit", replay.check_probes())
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        self.scratch = self.folder / "scratch"
        self.scratch.mkdir()

    def test_only_fit_points_enter_the_kit(self):
        points = replay.corpus("fit", self.groups, self.scratch)
        self.assertTrue(
            all(p.single_batch and p.osl == 65 and p.machine == replay.NAME for p in points)
        )
        for changed in (replace(points[0], id="other"), replace(points[0], isl=999)):
            with self.assertRaisesRegex(ValueError, "outside the fit grid"):
                replay.kit([changed])

    def test_independent_ols_and_unseen_length_folds(self):
        report = replay.fit_report(self.groups, self.folder, self.scratch)
        kit = yaml.safe_load((self.folder / "measurements.yaml").read_text(encoding="utf8"))
        self.assertEqual(set(kit), {"machine", "environment", "steps"})
        self.assertEqual(len(kit["steps"]), 9)
        self.assertEqual(len(report["leave_prompt_out"]), 3)
        rows = list(zip(kit["steps"], report["points"], strict=True))
        for fold in (report, *report["leave_prompt_out"]):
            train = [s for s, r in rows if r["prompt"] != fold.get("prompt")]
            self.assertEqual(len(train), 6 if "prompt" in fold else 9)
            line = linear_regression(
                [s["batch"] for s in train],
                [s["seconds"] - s["predicted_device_seconds"] for s in train],
            )
            self.assertAlmostEqual(fold["c0_s"], line.intercept, places=12)
            self.assertAlmostEqual(fold["c1_s"], line.slope, places=12)
            self.assertEqual(fold["skipped"], [])
            expected = []
            for row in fold["points"]:
                if "prompt" in fold:
                    self.assertEqual(row["prompt"], fold["prompt"])
                step = next(s for s, r in rows if r["id"] == row["id"])
                fitted = (
                    step["predicted_device_seconds"] + line.intercept + line.slope * step["batch"]
                )
                expected.append(abs(fitted / step["seconds"] - 1))
                self.assertAlmostEqual(row["fitted_s"], fitted, places=12)
            self.assertAlmostEqual(fold["median_abs"], median(expected), places=12)
            self.assertAlmostEqual(fold["max_abs"], max(expected), places=12)

    def test_seven_refits_omit_the_same_process_from_train_and_test(self):
        # Exercise the sensitivity path entirely within the fit grid.
        raw = replay.read(plan.HERE / "fit.json")["blocks"]
        for omit in range(7):
            points = replay.corpus("fit", self.groups, self.scratch, omit)
            train = [p for p in points if p.isl != 768]
            test = [p for p in points if p.isl == 768]
            calib = replay.fit(train, self.scratch)
            result = replay.errors(test, self.groups, calib, omit)
            self.assertEqual(replay.summary(result)["count"], 3)
            for p in points:
                kept = [
                    r["elapsed_ns"]
                    for block in raw[:omit] + raw[omit + 1 :]
                    for r in block["measurements"]
                    if (r["batch"], r["prompt"]) == (p.concurrency, p.isl)
                ]
                self.assertEqual(len(kept), 6)
                self.assertAlmostEqual(p.value, median(kept) / 64e9, places=15)

    def test_manifest_uses_original_keys_and_detects_changes(self):
        replay.fit(replay.corpus("fit", self.groups, self.scratch), self.folder)
        old_key = plan.NAME + ".calib.yaml"
        for name in plan.FROZEN:
            if name not in (old_key, "measurements.yaml"):
                (self.folder / name).write_bytes((plan.HERE / name).read_bytes())
        with patch.object(replay, "HERE", self.folder):
            manifest = replay.frozen_files()
            self.assertEqual(manifest[old_key], plan.digest(self.folder / replay.CALIB))
            self.assertEqual(manifest["machine"], plan.digest(replay.MACHINE))
            seal = self.folder / "freeze.json"

            def verify():
                return replay.verify(self.groups, self.last, self.scratch)

            for instant in (self.last, self.last + timedelta(seconds=1)):
                seal.write_text(
                    json.dumps(dict(files=manifest, utc=instant.isoformat())), encoding="utf8"
                )
                if instant == self.last:
                    with self.assertRaisesRegex(ValueError, "freeze must follow"):
                        verify()
                else:
                    self.assertEqual(verify(), instant)
            with (self.folder / replay.CALIB).open("ab") as output:
                output.write(b"\n")
            with self.assertRaisesRegex(ValueError, "frozen bytes"):
                verify()


if __name__ == "__main__":
    unittest.main()
