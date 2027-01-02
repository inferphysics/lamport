"""Exercise the study's failure cases on in-memory copies of the actual observations."""

from __future__ import annotations

import io
import subprocess
import unittest
from collections import deque
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
from unittest.mock import Mock, patch

import export_tsv
import monitor
import phases
import replay
from client import MATRIX, validate


class EvidenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        length, common = replay.pilot()
        cls.launch = replay.verify_inputs(length)
        cls.runs = {k: replay.check(k, cls.launch, length, common) for k in MATRIX}

    launch: dict[str, Any]
    runs: dict[int, dict[str, Any]]

    def test_changed_machine_input_fails_replay(self) -> None:
        length, _ = replay.pilot()
        with TemporaryDirectory() as folder:
            altered = Path(folder) / "machine.txt"
            altered.write_bytes(replay.MACHINE_INPUT.read_bytes() + b"\n")
            with (
                patch.object(replay, "MACHINE_INPUT", altered),
                self.assertRaisesRegex(ValueError, "machine differs"),
            ):
                replay.verify_inputs(length)

    def test_roles_are_independent_of_order(self) -> None:
        for seed in MATRIX:
            doc = replay.read("ab.json" if seed == 320301 else f"pairs/{seed}.json")
            validate(doc, self.launch, seed)
            first, second = doc["baseline"], doc["plan"]
            swapped = {**doc, "baseline": second, "plan": first}
            missing = {**doc, "plan": {**second, "records": second["records"][:-1]}}
            for bad in (swapped, missing, {**doc, "baseline": second}):
                with self.subTest(seed=seed), self.assertRaises(ValueError):
                    validate(bad, self.launch, seed)

    def test_device_boundary(self) -> None:
        for seed in MATRIX:
            obs = replay.read(f"observations/{seed}.json")
            for role, rows in replay.group("device", seed).items():
                span = obs[role]["elapsed_ns"]
                inside = [i for i, row in enumerate(rows) if int(row["to_ns"]) <= span]
                with self.subTest(seed=seed, role=role):
                    for i in (0, inside[len(inside) // 2], inside[-1]):
                        changed = rows.copy()
                        changed[i] = {**rows[i], "used_MiB": "0"}
                        with self.assertRaises(ValueError):
                            replay.device(changed, obs[role])
                    if int(rows[-1]["to_ns"]) > span:
                        changed = [*rows[:-1], {**rows[-1], "used_MiB": "0"}]
                        _, quiet, original = replay.device(changed, obs[role])
                        self.assertFalse(original)
                        self.assertEqual(quiet, replay.device(rows, obs[role])[1])
                    with self.assertRaises(ValueError):
                        replay.device(rows[1:], obs[role])

    def test_controls_cannot_supply_a_gain(self) -> None:
        result = replay.summarize(self.runs)
        self.assertEqual(result["stable_throughput_direction"], 0)
        self.assertFalse(result["extra_service_and_control_original"])
        self.assertTrue(result["extra_service_and_control"])
        for seed in (320305, 320311, 320312, 320321, 320322):
            self.assertFalse(replay.observed_extra_service(self.runs[seed]))
        for seed in (*replay.PRIMARY, *replay.CONFIRM):
            for key, value in (("hits", 1), ("running", 15), ("streaming", 15)):
                bad = deepcopy(self.runs)
                bad[seed]["plan"][key] = value
                self.assertFalse(replay.summarize(bad)["extra_service_and_control"])
        for seed in (320321, 320322):
            self.assertFalse(
                replay.summarize({k: v for k, v in self.runs.items() if k != seed})[
                    "extra_service_and_control"
                ]
            )

    def test_poll_alignment(self) -> None:
        for seed, (_, prompt) in MATRIX.items():
            obs = replay.read(f"observations/{seed}.json")
            polls = replay.group("phases", seed)
            for role, anchors in replay.group("server", seed).items():
                duration = obs[role]["elapsed_ns"]
                with self.subTest(seed=seed, role=role):
                    values = polls[role]
                    phases.collect(values, anchors, prompt, duration)
                    with self.assertRaises(ValueError):
                        phases.collect(values[:-1], anchors, prompt, duration)
                    for key, value in (("at_ns", "-1"), (phases.TIMES[0], "nan")):
                        changed = [{**values[0], key: value}, *values[1:]]
                        with self.assertRaises(ValueError):
                            phases.collect(changed, anchors, prompt, duration)
        missing = phases.compare(phases.HERE, 320322)
        self.assertIsNone(missing["baseline"]["mean_seconds"])
        self.assertEqual(missing["paired_ranges_s"], [])


class MonitorTests(unittest.TestCase):
    def test_pressure(self) -> None:
        samples = deque(maxlen=5)
        monitor.pressure(samples, (0.75, 0.0))
        with self.assertRaises(RuntimeError):
            monitor.pressure(samples, (0.0, 0.76))
        samples.clear()
        for _ in range(4):
            monitor.pressure(samples, (0.26, 0.0))
        with self.assertRaises(RuntimeError):
            monitor.pressure(samples, (0.26, 0.0))

    def test_interrupted_or_missing_sample(self) -> None:
        device = "DEVICE 0 NVIDIA GeForce RTX 3090 W 250.0\n"
        reading = "SAMPLE [] 21700 98 65 1665 241.4\n"
        first = reading + "CLOCK 0 10 20 3 0 0\n"
        second = reading + "CLOCK 1 20 30 3 0 0\n"
        complete = device + first + second + "END 0 samples 2\n"
        with TemporaryDirectory() as folder:
            path = Path(folder) / "monitor"
            path.write_text(complete)
            self.assertEqual(len(export_tsv.monitor(path)), 2)
            for bad in (
                complete.replace("END 0", "END 1"),
                complete.replace("250.0", "300.0"),
                complete.replace(first, ""),
                complete.replace(second, ""),
                complete.replace(reading, "", 1),
                complete.replace("20 30", "21 30"),
                complete.replace("241.4", "nan"),
                "YIELD interrupted\n" + complete,
                complete + complete,
            ):
                path.write_text(bad)
                with self.assertRaises(ValueError):
                    export_tsv.monitor(path)

    def test_ownership_and_readings(self) -> None:
        before = dict.fromkeys(("cpu", *(f"cpu{i}" for i in range(8))), (0, 0, 0))
        after = dict.fromkeys(before, (10, 9, 0))
        for owned in (False, True):
            log = io.StringIO()
            client = Mock()
            client.poll.side_effect = [None, 0]
            client.wait.side_effect = [subprocess.TimeoutExpired("test", 0.4), 0]
            gpu = Mock()
            gpu.sample.side_effect = [
                ({121}, (20000, 96, 60, 1550, 249.1)),
                (set(), (1, 0, 42, 210, 40)),
            ]
            args = (gpu, client, log, ["cpu0", "cpu1"], before, 100)
            with (
                patch.object(monitor, "counters", return_value=after),
                patch.object(monitor, "ours", return_value=owned),
                patch.object(monitor.time, "monotonic_ns", return_value=200),
            ):
                if owned:
                    self.assertEqual(monitor.watch(*args), 0)
                    self.assertIn("END 0 samples 1", log.getvalue())
                else:
                    with self.assertRaises(RuntimeError):
                        monitor.watch(*args)
                    self.assertNotIn("END 0", log.getvalue())


if __name__ == "__main__":
    unittest.main()
