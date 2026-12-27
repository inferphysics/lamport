"""Single-GPU BF16 decode with static KV and real greedy feedback. Local files only."""

from __future__ import annotations

import argparse
import ctypes
import gc
import hashlib
import json
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import torch
import transformers
from plan import (
    CARD,
    CHECKS,
    GRID,
    HERE,
    MODEL,
    NAME,
    REV,
    ROOT,
    STEPS,
    WEIGHTS,
    digest,
    fingerprints,
    freeze_files,
    kv_bytes,
    order,
    seed,
)
from transformers import Qwen3ForCausalLM, StaticCache


def utc():
    return datetime.now(timezone.utc).isoformat()


def power():
    if sys.platform != "win32":
        raise RuntimeError("This laptop AC guard requires Windows.")
    status = (ctypes.c_ubyte * 12)()
    if not ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(status)) or status[0] != 1:
        raise RuntimeError("External power required")
    return "AC"


def telemetry():
    names = ["temperature.gpu", "power.draw", "clocks.current.graphics", "clocks.current.memory"]
    row = (
        subprocess.check_output(
            [
                "nvidia-smi",
                "-i",
                "0",
                "--query-gpu=driver_version," + ",".join(names),
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=12,
        )
        .strip()
        .split(",")
    )
    if len(row) != 5:
        raise RuntimeError("Unexpected GPU readings")
    return {
        "ac": power(),
        "driver": row[0].strip(),
        **dict(zip(names, map(float, row[1:]), strict=True)),
    }


def ready():
    for _ in range(30):
        state = telemetry()
        if state["temperature.gpu"] <= 68:
            return state
        time.sleep(4)
    raise RuntimeError("GPU not cool enough to start the next case")


def load(path):
    config = json.loads((path / "config.json").read_text(encoding="utf8"))
    reference = json.loads((ROOT / "models" / MODEL / "config.json").read_text(encoding="utf8"))
    if config != reference or digest(path / "model.safetensors") != WEIGHTS:
        raise ValueError("Expected the exact Qwen3-0.6B-Base checkpoint")
    if torch.cuda.device_count() != 1 or torch.cuda.get_device_name(0) != CARD:
        raise RuntimeError("Expected a single visible RTX 5060 Laptop GPU")
    model, info = Qwen3ForCausalLM.from_pretrained(
        path,
        local_files_only=True,
        use_safetensors=True,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        output_loading_info=True,
    )
    if any(
        info.get(key)
        for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")
    ):
        raise ValueError("Weights did not load exactly")
    model.eval().cuda()
    if sum(p.numel() for p in model.parameters()) != 596_049_920:
        raise ValueError("Wrong parameter count")
    if not all(p.is_cuda and p.dtype == torch.bfloat16 for p in model.parameters()):
        raise ValueError("Weights not resident in BF16")
    return model


def ids_for(batch, prompt, process):
    # Uniform regular token IDs, no tokenizer, external prompts or stop conditions.
    generator = torch.Generator().manual_seed(seed(batch, prompt, process))
    return torch.randint(0, 151_000, (batch, prompt), generator=generator).cuda()


def token_digest(tensor):
    return hashlib.sha256(tensor.cpu().contiguous().numpy().astype("<i8").tobytes()).hexdigest()


class Decoder:
    def __init__(self, model, ids):
        batch, self.n = ids.shape
        self.model = model
        self.cache = StaticCache(config=model.config, max_cache_len=self.n + STEPS)
        self.cols = torch.arange(self.n + STEPS, device="cuda")
        self.pos = torch.tensor([[self.n]], device="cuda")
        self.tape = torch.zeros((STEPS, batch), device="cuda", dtype=torch.long)
        # Keep activations and the logits tensor bounded at large batches.
        for start in range(0, self.n, 64):
            tokens = ids[:, start : start + 64]
            positions = self.cols[start : start + tokens.size(1)].view(1, -1)
            output = self.forward(tokens, positions)
        self.first = output.argmax(-1)
        self.token = self.first.clone()
        self.bytes = sum(
            x.numel() * x.element_size()
            for layer in self.cache.layers
            for x in (layer.keys, layer.values)
        )
        if self.bytes != kv_bytes(batch, self.n):
            raise RuntimeError("Unexpected KV allocation")
        self.verify_length(self.n)

    def forward(self, tokens, positions):
        # The next slot and all earlier slots are visible. Future slots are masked.
        visible = self.cols <= positions[:, None, :, None]
        return self.model(
            input_ids=tokens,
            cache=self.cache,
            use_cache=True,
            position_ids=positions,
            attention_mask={"full_attention": visible},
            logits_to_keep=1,
        ).logits

    def advance(self):
        result = self.forward(self.token, self.pos)
        self.token.copy_(result.argmax(-1))
        self.tape.index_copy_(0, self.pos.view(1) - self.n, self.token.T)
        self.pos.add_(1)

    def verify_length(self, expected):
        if any(int(layer.get_seq_length()) != expected for layer in self.cache.layers):
            raise RuntimeError("Unexpected cache position")

    def rewind(self):
        self.pos.fill_(self.n)
        self.token.copy_(self.first)
        self.tape.fill_(-1)
        for layer in self.cache.layers:
            layer.cumulative_length.fill_(self.n)

    def graph(self):
        for _ in range(4):
            self.advance()
        self.rewind()
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            self.advance()
        self.rewind()
        return graph

    def verify(self):
        self.verify_length(self.n + STEPS)
        if int(self.pos) != self.n + STEPS or not torch.equal(self.token[:, 0], self.tape[-1]):
            raise RuntimeError("Token feedback or position did not advance")
        if int(self.tape.min()) < 0 or int(self.tape.max()) >= self.model.config.vocab_size:
            raise RuntimeError("Incomplete output tape")
        return token_digest(torch.cat((self.first.T, self.tape), dim=0))


def check(model, batch, prompt):
    ids = ids_for(batch, prompt, 0)
    d = Decoder(model, ids)
    eager_start = d.first.clone()
    for _ in range(STEPS):
        d.advance()
    reference = d.verify()
    # Replay after contaminating future slots: a missing causal mask changes the result.
    d.rewind()
    graph = d.graph()
    for layer in d.cache.layers:
        layer.keys[:, :, prompt:].fill_(11)
        layer.values[:, :, prompt:].fill_(-7)
    for _ in range(STEPS):
        graph.replay()
    if d.verify() != reference:
        raise RuntimeError("Graph and eager greedy trajectories differ")
    # Independent first-token path through the stock causal mask without a cache.
    raw = model(input_ids=ids, use_cache=False, logits_to_keep=1).logits
    agreement = int((raw.argmax(-1) == eager_start).sum())
    return dict(batch=batch, prompt=prompt, first_agree=agreement, greedy_sha256=reference)


def case(model, batch, prompt, process):
    gc.collect()
    torch.cuda.empty_cache()
    before = ready()
    torch.cuda.reset_peak_memory_stats()
    free = torch.cuda.mem_get_info()[0]
    if free < kv_bytes(batch, prompt) + 384 * 2**20:
        raise RuntimeError("Insufficient memory for the next shape")
    ids = ids_for(batch, prompt, process)
    d = Decoder(model, ids)
    graph = d.graph()
    # A complete untimed trajectory checks feedback and warms the very same kernels.
    for _ in range(STEPS):
        graph.replay()
    warm = d.verify()
    d.rewind()
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    start.record()
    end.record()
    torch.cuda.synchronize()
    t0 = time.perf_counter_ns()
    start.record()
    for _ in range(STEPS):
        graph.replay()
    end.record()
    torch.cuda.synchronize()
    elapsed = time.perf_counter_ns() - t0
    device_ms = start.elapsed_time(end)
    peak = torch.cuda.max_memory_allocated()
    after = telemetry()
    actual = d.verify()
    if actual != warm:
        raise RuntimeError("Different tokens between warm and timed decode")
    return dict(
        batch=batch,
        prompt=prompt,
        seed=seed(batch, prompt, process),
        elapsed_ns=elapsed,
        cuda_ms=device_ms,
        kv_bytes=d.bytes,
        free_bytes=free,
        peak_bytes=peak,
        input_sha256=token_digest(ids),
        greedy_sha256=actual,
        before=before,
        after=after,
        end=utc(),
    )


def save(path, result):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(result, sort_keys=True, indent=2) + "\n", encoding="utf8")
    temp.replace(path)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("checkpoint", type=Path)
    cli.add_argument("split", choices=["check", *GRID])
    cli.add_argument("process", type=int)
    cli.add_argument("out", type=Path)
    args = cli.parse_args()
    if args.out.exists() or args.out.with_suffix(".tmp").exists():
        cli.error("Use a new file for every process")
    if args.split in ("heldout", "boundary"):
        seal = json.loads((HERE / "freeze.json").read_text(encoding="utf8"))
        if seal["files"] != freeze_files() or utc() <= seal["utc"]:
            cli.error("Fit files changed or the clock precedes the freeze")
    checking = args.split == "check"
    points = CHECKS if checking else order(args.split, args.process)
    block = dict(
        process=args.process,
        split=args.split,
        machine=NAME,
        model=MODEL,
        revision=REV,
        weights=WEIGHTS,
        scripts=fingerprints(),
        seal=digest(HERE / "freeze.json") if args.split in ("heldout", "boundary") else None,
        started=utc(),
        python=platform.python_version(),
        torch=str(torch.__version__),
        transformers=transformers.__version__,
        cuda=torch.version.cuda,
        measurements=[],
    )
    torch.set_num_threads(1)
    ready()
    model = load(args.checkpoint)
    block["parameters"] = sum(p.numel() for p in model.parameters())
    block["gpu"] = torch.cuda.get_device_name(0)
    torch.cuda.synchronize()
    stream = torch.cuda.Stream()
    with torch.inference_mode(), torch.cuda.stream(stream):
        for b, n in points:
            row = check(model, b, n) if checking else case(model, b, n, args.process)
            block["measurements"].append(row)
            save(args.out, block)
            print(args.split, args.process, b, n, "ok", flush=True)
    torch.cuda.synchronize()


if __name__ == "__main__":
    main()
