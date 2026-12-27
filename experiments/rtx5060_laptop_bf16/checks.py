"""CPU-only regression checks on the published data and deliberately damaged copies."""

from __future__ import annotations

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml
from protocol import PROBES, SEEDS, Probe
from replay import HERE, MACHINE, check, derive, load


class ReplayTests(unittest.TestCase):
    def test_held_out_rows_cannot_change_the_profile(self):
        times = load(HERE / "raw").times
        profile = derive(times)
        for p in PROBES:
            if p.kind == "holdout":
                times[p] = [1] * len(SEEDS)
        self.assertEqual(derive(times), profile)

    def test_reject_impossible_efficiency_before_rounding(self):
        times = load(HERE / "raw").times
        # The prefill ratio is 1.00000413, which would round to 1.00000.
        times[Probe("prefill", 1024)] = [3_873_920] * len(SEEDS)
        with self.assertRaisesRegex(ValueError, "invalid efficiency"):
            derive(times)

    def test_reject_invalid_measurements_and_script_changes(self):
        with TemporaryDirectory() as tmp:
            dest = Path(tmp) / "run-0.json"
            raw = json.loads((HERE / "raw" / dest.name).read_text(encoding="utf-8"))
            row = raw["results"][0]
            for field, bad, message in (
                (row["ns"], 0, row["probe"]),
                (row["warm_ns"], True, row["probe"]),
                (row["ns"], -1, row["probe"]),
            ):
                with self.subTest(value=bad):
                    original, field[0] = field[0], bad
                    dest.write_text(json.dumps(raw), encoding="utf-8")
                    with self.assertRaisesRegex(ValueError, message):
                        load(dest.parent)
                    field[0] = original
            raw["scripts"]["capture.py"] = "modified"
            dest.write_text(json.dumps(raw), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "capture source"):
                load(dest.parent)

    def test_confirmation_is_later_on_the_same_setup(self):
        pilot = load(HERE / "pilot")
        confirm = load(HERE / "raw")
        confirm.check_after(pilot)
        with self.assertRaisesRegex(ValueError, "overlap"):
            pilot.check_after(confirm)
        with self.assertRaisesRegex(ValueError, "driver"):
            confirm.check_after(pilot._replace(driver="other"))
        with self.assertRaisesRegex(ValueError, "environment"):
            confirm.check_after(pilot._replace(host={**pilot.host, "torch": "other"}))

    def test_machine_matches_only_the_confirmation(self):
        doc = yaml.safe_load(MACHINE.read_text(encoding="utf-8"))
        confirm = load(HERE / "raw")
        profile = derive(confirm.times)
        check(doc, confirm.capacity, profile)
        pilot = load(HERE / "pilot")
        with self.assertRaisesRegex(ValueError, "read rate"):
            check(doc, pilot.capacity, derive(pilot.times))
        doc["device"]["compute"]["efficiency"]["attention"] = 1.0
        with self.assertRaisesRegex(ValueError, "efficiency"):
            check(doc, confirm.capacity, profile)


if __name__ == "__main__":
    unittest.main()
