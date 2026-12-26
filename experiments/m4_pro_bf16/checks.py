"""Small CPU-only sensitivity and integrity tests. Use the committed samples."""

from __future__ import annotations

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from replay import HERE, profile, reduce_capture
from suite import RESTARTS, cases


class ProfileTests(unittest.TestCase):
    def test_controls_have_no_effect(self) -> None:
        _, times = reduce_capture(HERE)
        base = profile(times)
        for c in cases():
            if c.group == "control":
                times[c.name] = [1.0] * RESTARTS
        self.assertEqual(base, profile(times))

    def test_outlier_restart_does_not_set_peak(self) -> None:
        times = {c.name: [100.0, 100.0, 100.0] for c in cases()}
        values = profile(times)
        for t in times.values():
            t[0] = 1.0
        self.assertEqual(values, profile(times))

    def test_reject_invalid_sample(self) -> None:
        raw = json.loads((HERE / "raw-0.json").read_text(encoding="utf-8"))
        raw["timings"][0]["samples_ns"][0] = 0
        with TemporaryDirectory() as tmp:
            (Path(tmp) / "raw-0.json").write_text(json.dumps(raw), encoding="utf-8")
            with self.assertRaises(AssertionError):
                reduce_capture(Path(tmp))


if __name__ == "__main__":
    unittest.main()
