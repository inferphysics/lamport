"""Synthetic C-API fixture. No library, accelerator or model is needed."""

import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import capture as cap
from check_capture import MODEL_SHA256, check_native, check_trace


class Fake:
    """Read the actual ctypes input pointers and enforce contiguous, private streams."""

    def __init__(self, fail_at=None):
        self.fail_at = fail_at
        self.stamps = []
        self.calls = []
        self.synced = True
        self.closed = False
        self.logits = [1.25, -2.5]

    def llama_context_default_params(self):
        return cap.ContextParams(
            n_ctx=512, n_batch=2048, n_ubatch=512, n_seq_max=1, type_k=1, type_v=1
        )

    def llama_init_from_model(self, model, params):
        self.params = params
        self.positions = [-1] * params.n_seq_max
        return 1

    def llama_get_memory(self, ctx):
        return 1

    def llama_memory_clear(self, mem, data):
        assert data and self.synced
        self.positions = [-1] * self.params.n_seq_max

    def llama_memory_seq_pos_min(self, mem, seq):
        return min(self.positions[seq], 0)

    def llama_memory_seq_pos_max(self, mem, seq):
        return self.positions[seq]

    def __getattr__(self, name):
        if name == "llama_n_ctx_seq":
            return lambda ctx: self.params.n_ctx // self.params.n_seq_max
        if name.startswith("llama_n_"):
            return lambda ctx: getattr(self.params, name[6:])
        raise AttributeError(name)

    def llama_decode(self, ctx, batch):
        assert self.synced
        if self.fail_at == len(self.calls):
            return 1
        self.synced = False
        nseq = self.params.n_seq_max
        span, rest = divmod(batch.n_tokens, nseq)
        assert not rest and 0 < batch.n_tokens <= self.params.n_ubatch
        requested = []
        for i in range(batch.n_tokens):
            seq = batch.seq_id[i][0]
            assert seq == i // span and batch.n_seq_id[i] == 1
            assert batch.pos[i] == self.positions[seq] + 1
            assert batch.token[i] in (0, 1)
            self.positions[seq] = batch.pos[i]
            if batch.logits[i]:
                requested.append(seq)
        self.calls.append((span, self.positions.copy(), requested))
        return 0

    def llama_synchronize(self, ctx):
        self.synced = True

    def clock(self):
        assert self.synced
        self.stamps.append(len(self.calls))
        return len(self.calls) * 900

    def llama_get_logits_ith(self, ctx, i):
        assert self.synced
        assert self.calls[-1][2][i] == i
        return self.logits

    def llama_free(self, ctx):
        self.closed = True


PLAN = cap.parse_plan(
    {
        "cells": [{"batch": 3, "context": 172}],
        "repeats": 1,
        "warmup": 2,
        "steps": 3,
        "capacity": 2304,
    }
)
CELL = next(cap.schedule(PLAN))


def evaluate(api):
    with patch.object(cap.time, "perf_counter_ns", api.clock):
        return cap.run_block(api, 1, PLAN, CELL, [0, 1], kv="bf16")


class TestCapture(unittest.TestCase):
    def test_timing_and_geometry(self):
        api = Fake()
        row = evaluate(api)
        self.assertEqual(api.stamps, [4, 7])
        self.assertEqual(
            api.calls,
            [
                (1, [0] * 3, [0, 1, 2]),
                (1, [1] * 3, [0, 1, 2]),
                (170, [169] * 3, []),
                (2, [171] * 3, [0, 1, 2]),
                *((1, [pos] * 3, [0, 1, 2]) for pos in (172, 173, 174)),
            ],
        )
        self.assertEqual(row["elapsed_ns"], 2700)
        self.assertEqual((api.params.type_k, api.params.type_v), (30, 30))
        self.assertFalse(api.params.kv_unified)
        self.assertTrue(api.closed)

    def test_failed_calls_are_fatal(self):
        for i in range(7):
            api = Fake(fail_at=i)
            with (
                self.subTest(i=i),
                self.assertRaisesRegex((RuntimeError, ValueError), "returned 1"),
            ):
                evaluate(api)
            self.assertTrue(api.closed)

    def test_logit_check(self):
        api = Fake()
        api.logits[1] = float("nan")
        with self.assertRaisesRegex(ValueError, "nonfinite"):
            evaluate(api)
        self.assertTrue(api.closed)

    def test_schedule(self):
        cells = [{"batch": b, "context": 511} for b in range(1, 6)]
        plan = cap.parse_plan({"cells": cells})
        self.assertEqual(plan["capacity"], 768)
        order = list(cap.schedule(plan))
        self.assertEqual(order, list(cap.schedule(plan)))
        for repeat in range(5):
            self.assertEqual(
                sorted(c["batch"] for c in order if c["repeat"] == repeat), [1, 2, 3, 4, 5]
            )
        self.assertNotEqual([c["batch"] for c in order[:5]], [c["batch"] for c in order[5:10]])

    def test_bad_plans(self):
        for changes in (
            {"cells": []},
            {"cells": PLAN["cells"] * 2},
            {"steps": 0},
            {"repeats": True},
            {"capacity": 1},
            {"warmup": -1},
            {"cells": [{"batch": 0, "context": 3}]},
        ):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                cap.parse_plan({**PLAN, **changes})

    def test_trace(self):
        meta = {
            "kind": "metadata",
            "plan": PLAN,
            "library_abi_revision": cap.REVISION,
            "timer": "perf_counter_ns",
            "sync_each_step": True,
            "kv": "bf16",
            "flash_attn_requested": True,
            "gpu_layers_requested": 99,
            "kv_unified": False,
            "gpu": {"name": "CUDA0", "description": "NVIDIA GeForce RTX 4090"},
            "model_sha256": MODEL_SHA256,
            "model_info": {
                "general.architecture": "qwen3",
                "general.file_type": "32",
                "n_layer": 28,
                "n_head_kv": 8,
                "n_embd": 1024,
                "n_params": 596049920,
                "vocab_size": 151936,
                "normal_token_pool_size": 11264,
            },
        }
        row = evaluate(Fake())
        check_trace(meta, [row], PLAN)
        for rows in (
            [],
            [row, row],
            [{**row, "elapsed_ns": 0}],
            [{**row, "n_ctx": 10}],
            [{**row, "repeat": 1}],
            [{**row, "kv_last_pos": 175}],
        ):
            with self.assertRaises(ValueError):
                check_trace(meta, rows, PLAN)

    def test_native(self):
        row = evaluate(Fake())
        layers = "\n".join(f"layer {i} assigned to device CUDA0, is_swa = 0" for i in range(29))
        log = (
            layers
            + """
load: using device CUDA0 (NVIDIA GeForce RTX 4090)
load: - type  f32: 113 tensors
load: - type bf16: 197 tensors
done_getting_tensors: tensor 'token_embd.weight' (bf16) (and 0 others) \
cannot be used with preferred buffer type CUDA_Host, using CPU instead
load: CPU_Mapped model buffer size = 296.75 MiB
load: CUDA0 model buffer size = 1137.00 MiB
load: offloaded 29/29 layers to GPU
Beginning {'repeat': 0, 'batch': 3, 'context': 172}
ctx: n_ctx = 6912
ctx: n_ctx_seq = 2304
ctx: n_seq_max = 3
ctx: n_batch = 2048
ctx: n_ubatch = 512
ctx: causal_attn = 1
ctx: n_outputs_max = 3
ctx: n_outputs_max_per_seq = 1
ctx: flash_attn = enabled
ctx: kv_unified = false
cache: CUDA0 KV buffer size = 756.00 MiB
cache: size = 756.00 MiB (2304 cells, 28 layers, 3/3 seqs), \
K (bf16): 378.00 MiB, V (bf16): 378.00 MiB
"""
        )
        check_native(log, [row], "bf16")
        for corrupt in (
            ("CUDA0", "CPU"),
            ("bf16", "f16"),
            ("29/29", "28/29"),
            ("6912", "12288"),
            ("layer 15 ", "layer 24 "),
            ("2048", "512"),
            ("378.00", "377.00"),
            ("3/3", "2/3"),
            ("'repeat': 0", "'repeat': 1"),
            ("0 others", "1 others"),
        ):
            with self.assertRaises(ValueError):
                check_native(log.replace(*corrupt), [row], "bf16")


if __name__ == "__main__":
    unittest.main()
