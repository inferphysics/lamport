"""Capture one split with MLX-LM. No downloads, tokenizer, prompt files or network."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
from time import perf_counter_ns

from design import FIELDS, STEPS, plan

SHA256 = "cd2a512003e2f9f3cd3c32a9c3573f820bb28c940f73c57b1ddaa983d9223eba"


def load_model(weights):
    import mlx.core as mx
    from mlx_lm.models.qwen3 import Model, ModelArgs

    if not mx.metal.is_available() or mx.default_device() != mx.gpu:
        raise RuntimeError("MLX on a Metal GPU required")
    sha = hashlib.sha256()
    with weights.open("rb") as f:
        for chunk in iter(lambda: f.read(2**20), b""):
            sha.update(chunk)
    if sha.hexdigest() != SHA256:
        raise ValueError("expected Qwen3-0.6B-Base, revision da87bfb6")
    config = Path(__file__).resolve().parents[2] / "models/qwen3-0.6b-base/config.json"
    model = Model(ModelArgs.from_dict(json.loads(config.read_text(encoding="utf-8"))))
    tensors = model.sanitize(mx.load(str(weights)))
    model.load_weights([(k, v.astype(mx.float16)) for k, v in tensors.items()], strict=True)
    model.eval()
    mx.eval(model.parameters())
    return model


def measure(model, batch, length):
    import mlx.core as mx
    from mlx_lm.models.cache import KVCache

    # Independent integer prompts. Compute only the last position's logits at prefill.
    prompt = (mx.arange(batch * length, dtype=mx.uint32) * 271 + 17) % 150000
    cache = [KVCache() for _ in model.layers]
    hidden = model.model(prompt.reshape(batch, length), cache=cache)
    first = model.model.embed_tokens.as_linear(hidden[:, -1:, :])
    token = mx.argmax(first, axis=-1)
    mx.eval(token, [layer.keys_and_values() for layer in cache])
    if any(layer.offset != length for layer in cache):
        raise RuntimeError("incomplete prefill")
    start = perf_counter_ns()
    for _ in range(STEPS):
        logits = model(token, cache=cache)
        token = mx.argmax(logits, axis=-1)
        mx.eval(token)
    elapsed = perf_counter_ns() - start
    if not mx.all(mx.isfinite(logits)).item() or token.shape != (batch, 1):
        raise RuntimeError("invalid decode")
    for layer in cache:
        if layer.offset != length + STEPS or any(
            v.dtype != mx.float16 for v in layer.keys_and_values()
        ):
            raise RuntimeError("invalid KV length or precision")
    return elapsed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path)
    parser.add_argument("split", choices=("smoke", "fit", "heldout"))
    opts = parser.parse_args()
    model = load_model(opts.weights)
    for batch in range(2, 9):
        measure(model, batch, 32)
    if opts.split == "smoke":
        print("32-token prefill and synchronous decode passed")
        return
    with Path(f"{opts.split}.csv").open("x", newline="", encoding="ascii") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(FIELDS)
        for block, batch, length in plan(opts.split):
            writer.writerow([block, batch, length, STEPS, measure(model, batch, length)])
            out.flush()


if __name__ == "__main__":
    main()
