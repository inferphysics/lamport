"""Run with python experiments/iris_xe_fp16/checks.py. No device libraries needed."""

import unittest
from copy import deepcopy
from statistics import median

import yaml
from protocol import CASES, MIB, WARMUP
from replay import HERE, PROFILE, capacity, load, machine, profile, times_by_run, validate


class Replay(unittest.TestCase):
    def setUp(self) -> None:
        self.runs = load(HERE)

    def test_exact_machine_and_one_pool(self) -> None:
        expected = yaml.safe_load(PROFILE.read_bytes())
        self.assertEqual(machine(self.runs), expected)
        (tier,) = expected["device"]["tiers"]
        self.assertEqual(tier["capacity_bytes"], capacity(self.runs))
        self.assertEqual(tier["kv_formats"], ["fp16"])
        self.assertEqual(len(expected["device"]["paths"]), 1)
        self.assertEqual(expected["topology"][0]["hop_ns"], 0)

    def test_capacity_respects_both_limits(self) -> None:
        for r in self.runs:
            r["device"]["max_alloc_bytes"] = 512 * MIB
            r["available_mib"] = [1024, 1024]
        self.assertEqual(capacity(self.runs), 512 * MIB)
        self.runs[1]["available_mib"][1] = 384
        self.assertEqual(capacity(self.runs), 384 * MIB)
        self.runs[0]["available_mib"][0] = 64
        with self.assertRaisesRegex(ValueError, "footprint"):
            validate(self.runs)

    def test_check_cases_and_host_times_never_fit(self) -> None:
        before = machine(self.runs)
        for r in self.runs:
            for row in r["results"]:
                row["wall_ns"] = [1] * len(row["wall_ns"])
                if row["case"]["kind"] == "control":
                    row["device_ns"] = [1] * len(row["device_ns"])
        self.assertEqual(before, machine(self.runs))

    def test_aggregate_flops_count_both_attention_products(self) -> None:
        cases = [c for c in CASES if c.kind == "attention"]
        times = times_by_run(self.runs, "device_ns")
        flops = 4 * 8 * (64 * 64 * 512 + 128 * 64 * 1024)
        self.assertEqual(sum(c.work for c in cases), flops)
        ceiling = max(
            c.work / median(times[c.name]) for c in CASES if c.kind not in {"read", "control"}
        )
        eff = flops / sum(median(times[c.name]) for c in cases) / ceiling
        self.assertEqual(profile(self.runs)["efficiency"]["attention"], round(eff, 6))

    def test_warmups_and_one_spike_do_not_move_the_median(self) -> None:
        for r in self.runs:
            row = next(x for x in r["results"] if x["case"]["name"] == "stream-128")
            times = row["device_ns"]
            times[:WARMUP] = [1] * WARMUP
            times[WARMUP:] = [5_000_000] * (len(times) - WARMUP)
            times[-1] = 900_000_000
        self.assertEqual(profile(self.runs)["read_bytes_per_s"], float(f"{128 * MIB / 0.005:.6g}"))

    def test_reject_incomplete_or_inconsistent_captures(self) -> None:
        with self.assertRaisesRegex(ValueError, "run"):
            validate(self.runs[:-1])
        for field, value in (("driver", "changed"), ("global_bytes", 0)):
            runs = deepcopy(self.runs)
            runs[-1]["device"][field] = value
            with self.assertRaisesRegex(ValueError, "mixed"):
                validate(runs)
        for bad in ([], [0] * 18, [1.5] * 18):
            runs = deepcopy(self.runs)
            runs[0]["results"][0]["device_ns"] = bad
            with self.assertRaises(ValueError):
                validate(runs)
        with self.assertRaisesRegex(ValueError, "shape"):
            self.runs[0]["results"].reverse()
            validate(self.runs)

    def test_median_is_per_case_then_across_starts(self) -> None:
        # Two starts with one fast sample each and a slow third start.
        # A pooled median would be 5 ms, while the run medians give 4 ms.
        for i, r in enumerate(self.runs):
            row = next(x for x in r["results"] if x["case"]["name"] == "stream-128")
            t = row["device_ns"]
            t[WARMUP:] = (
                [1_000_000] + [4_000_000] * 7 + [5_000_000] * 7 if i < 2 else [8_000_000] * 15
            )
        expected = float(f"{128 * MIB / 0.004:.6g}")
        self.assertEqual(profile(self.runs)["read_bytes_per_s"], expected)

    def test_protocol_and_kernel_versions_must_match(self) -> None:
        for field in ("kernels_sha256", "protocol_sha256"):
            runs = deepcopy(self.runs)
            for r in runs:
                r["device"][field] = "0" * 64
            with self.assertRaisesRegex(ValueError, "changed"):
                profile(runs)
        self.runs[2]["seed"] = self.runs[0]["seed"]
        with self.assertRaisesRegex(ValueError, "run"):
            profile(self.runs)

    def test_reject_wrong_answers_even_in_controls(self) -> None:
        row = next(x for x in self.runs[1]["results"] if x["case"]["name"] == "check-1")
        row["max_error"] = 0.25
        with self.assertRaisesRegex(ValueError, "numerical"):
            profile(self.runs)


if __name__ == "__main__":
    unittest.main()
