"""Offline checks for the experiment design and analysis. Run directly with Python."""

from __future__ import annotations

import json
import math
import unittest
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import audit
from design import ARMS, CONDITIONS, ORDER, PRIMARY, pair, training
from evidence import read, summary
from server import starts


class DesignTests(unittest.TestCase):
    def test_order_and_seed_balance(self) -> None:
        seeds = [PRIMARY.seed]
        for i in range(3):
            seeds.extend(t.seed for t in training(i))
        for i in range(len(ORDER)):
            _, trials = pair(i)
            seeds.extend(t.seed for t in trials)
            self.assertEqual({t.label for t in trials}, set(CONDITIONS))
        self.assertEqual(len(seeds), len(set(seeds)))
        for first in ARMS:
            orders = [o for i, o in enumerate(ORDER) if pair(i)[0][0] == first]
            for column in zip(*orders, strict=True):
                self.assertEqual(Counter(column), Counter(CONDITIONS.keys()))
            transitions = Counter((o[j], o[j + 1]) for o in orders for j in range(3))
            self.assertEqual(
                transitions, Counter((x, y) for x in CONDITIONS for y in CONDITIONS if x != y)
            )
        runs = starts()
        self.assertEqual(len(runs), 23)
        self.assertEqual(sum(n for _, n in runs.values()), 6192)

    def test_observed_subset(self) -> None:
        self.assertEqual(audit.COMPLETE, 7)
        kept = starts(audit.COMPLETE)
        self.assertEqual(len(kept), 21)
        self.assertEqual(sum(n for _, n in kept.values()), 5544)
        self.assertEqual(set(starts()) - set(kept), {"block-7-plan", "block-7-baseline"})
        retries = read(audit.DATA / "retry.json")
        self.assertEqual(len(retries), 3)
        for i, attempt in enumerate(retries, 1):
            self.assertEqual(attempt["block"], 7)
            self.assertEqual(attempt["excluded_attempt"], i)
            self.assertEqual(attempt["failure_condition"], "D")
            self.assertEqual(attempt["arm"], "baseline")
            self.assertEqual(attempt["client_summary_at_abort"]["errors"], 1)
            self.assertEqual(attempt["http_200_including_warmup"], 324)

    def test_statistics_roundoff_is_bounded(self) -> None:
        base = {"name": "run", "count": 1, "metrics": [1.0, 2.0]}

        def same(n: int) -> bool:
            actual = {**base, "metrics": [1.0 + n * math.ulp(1.0), 2.0]}
            return audit.same_statistics(actual, base, ulps=8)

        self.assertTrue(same(8))
        self.assertFalse(same(9))
        for edit in [
            {"count": True},
            {"name": "other"},
            {"metrics": [1.0]},
            {"metrics": [1.0, math.inf]},
        ]:
            self.assertFalse(audit.same_statistics({**base, **edit}, base, ulps=8))

    def test_stream_diagnostic(self) -> None:
        first = read(audit.DATA / "stream-probe.json")
        second = read(audit.DATA / "decode-probe.json")
        decoder = second["keep_special"].pop("decoder")
        self.assertEqual(first, second)
        detail = read(audit.DATA / "retry.json")[-1]["detail"]
        self.assertEqual(first["timed_index_zero_based"], detail["timed_index_zero_based"])
        self.assertEqual(first["seed"], pair(7)[1][-1].seed)
        self.assertEqual(first["stock"], {"generated": 128, "has_text": False, "ok": False})
        for key in ["same_body", "token_ids", "keep_special"]:
            request = first[key]
            self.assertEqual(request["http_status"], 200)
            self.assertTrue(request["done"])
            self.assertFalse(request["stream_error"])
            self.assertEqual(request["nonempty_chunks"], 0)
            self.assertEqual(request["usage"], 128)
            if key != "same_body":
                self.assertEqual(request["token_count"], 128)
                self.assertEqual(request["unique_ids"], 1)
                self.assertEqual(request["special_count"], 0)
        self.assertEqual(decoder["batch_characters"], 512)
        self.assertEqual(decoder["batch_replacement_characters"], 512)
        self.assertEqual(decoder["empty_context_stream_characters"], 0)
        self.assertEqual(decoder["prompt_context_stream_characters"], 0)

    def test_reject_broken_records(self) -> None:
        t = training(0)[0]
        row = read(audit.DATA / "train-0.json")["data"][0]
        summary(row, t)
        with self.assertRaises(AssertionError):
            summary(row, t._replace(seed=t.seed + 1))
        m = row["server"]
        for k in (
            "prompt_tokens_total",
            "generation_tokens_total",
            "request_decode_time_seconds_count",
        ):
            with self.subTest(k=k), patch.dict(m, {k: m[k] - 1}), self.assertRaises(AssertionError):
                summary(row, t)
        row["times"][-1][-1] -= 1
        with self.assertRaises(AssertionError):
            summary(row, t)

    def test_reject_swapped_launch(self) -> None:
        launches = {a: read(audit.DATA / f"{a}.vllm.json") for a in ARMS}
        with TemporaryDirectory() as folder:
            root = Path(folder)
            result = read(audit.DATA / "reverse.json")
            (root / "ab.json").write_text(json.dumps(result), encoding="utf-8")
            with self.assertRaises(AssertionError):
                audit.official(root, launches, reverse=False)

    def test_bootstrap_samples_whole_pairs(self) -> None:
        # The product across all conditions is deliberately correlated within a pair.
        # For each restart, (D / B) / (C / A) is exactly two.
        blocks = []
        for i in range(len(ORDER)):
            v = i + 1.0
            ratios = {"A": v, "B": 2 * v, "C": v * v, "D": 4 * v * v}
            blocks.append(
                {
                    a: {
                        k: {m: (1.0 if a == "baseline" else r) for m in audit.METRICS}
                        for k, r in ratios.items()
                    }
                    for a in ARMS
                }
            )
        stat = audit.analyse(blocks)
        self.assertEqual(stat["interaction"]["pairs"], [2.0] * len(ORDER))
        self.assertEqual(stat["interaction"]["ci95"], [2.0, 2.0])
        for k in CONDITIONS:
            lo, hi = stat[k]["ratios"]["output_tok_s"]["ci95"]
            self.assertLess(lo, hi)
        ratios = stat["A"]["ratios"]["output_tok_s"]
        for m in audit.METRICS:
            self.assertEqual(stat["A"]["ratios"][m], ratios)


if __name__ == "__main__":
    unittest.main()
