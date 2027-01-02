"""Single-chip EC2 Inf2 check. Run from a Lamport checkout, with no weights or AWS account.

The data and the two different AWS bandwidth labels are documented in README.md.
"""

from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path
from statistics import fmean
from tempfile import TemporaryDirectory

from lamport import _core, machine

PROFILE = Path(__file__).resolve().parents[2] / "machines" / "inf2-xlarge.yaml"
# Llama 2 7B dimensions only. No checkpoint is fetched.
SHAPE = {
    "model_type": "llama",
    "num_hidden_layers": 32,
    "hidden_size": 4096,
    "intermediate_size": 11008,
    "num_attention_heads": 32,
    "num_key_value_heads": 32,
    "vocab_size": 32000,
    "max_position_embeddings": 4096,
    "tie_word_embeddings": False,
}
# Hugging Face's Llama2 7B-B (batch one) tables give seconds rounded to tenths.
# Index encoding by prompt length and completion by *new* tokens.
ENCODING = {256: 0.3, 512: 0.4, 768: 0.5}
COMPLETION = {256: 15.9, 512: 31.7, 768: 47.3}
TOTAL = 1024
PLAN = json.dumps(
    {
        "weight_format": "bf16",
        "kv_format": "bf16",
        "act_format": "bf16",
        "default_placement": {"hbm": 1.0},
        "placement": {"kv": {"hbm": 1.0}},
        "tp": 1,
        "dp": 1,
    }
)


def decode(cm: _core.CostModel, length: int, batch: int = 1) -> dict:
    """The two NeuronCores are *inside* one modelled device."""
    return json.loads(cm.step(PLAN, json.dumps({"contexts": [length] * batch})))


def compare(config: Path) -> None:
    base = machine.load(PROFILE).data
    # The NKI guide uses decimal GB/s and quotes 92 TFLOP/s per TensorE.
    # Keep that alternative separate from the published whole-chip specification.
    nki = deepcopy(base)
    nki["device"]["paths"][0]["read_bytes_per_s"] = 820e9
    nki["device"]["compute"]["peak_flops_per_s"] = dict.fromkeys(("bf16", "fp16"), 2 * 92e12)
    models = (
        _core.CostModel(str(config), str(PROFILE)),
        _core.CostModel.from_machine_json(str(config), json.dumps(nki)),
    )
    print("Batch 1, mean ms per decode token after the first")
    print("input output steps   observed   profile       NKI    error")
    # The three decode windows overlap. Run each prior KV length once.
    windows = []
    for model in models:
        window = {}
        for length in range(min(ENCODING), TOTAL - 1):
            row = decode(model, length)
            if not row["feasible"]:
                raise ValueError(f"unexpected fit failure at context {length}")
            window[length] = row["tpot"]
        windows.append(window)
    for prompt, first_s in ENCODING.items():
        new = TOTAL - prompt
        steps = new - 1  # prefill produces the first output
        observed = 1000 * (COMPLETION[new] - first_s) / steps
        prior = range(prompt, prompt + steps)
        primary, alternative = (1000 * fmean(w[t] for t in prior) for w in windows)
        print(
            f"{prompt:5d} {new:6d} {steps:5d} {observed:10.2f} {primary:9.2f}"
            f" {alternative:9.2f} {primary / observed - 1:+8.1%}"
        )

    # Independent dense count from dimensions. Two embeddings, four attention
    # matrices, three MLP matrices, two layer norms and the final norm.
    width = 4096
    params = 2 * 32000 * width + 32 * (4 * width**2 + 3 * width * 11008 + 2 * width) + width
    _, summary = _core.model_spec(str(config))
    if json.loads(summary)["total_params"] != params:
        raise ValueError("Llama 2 7B parameter count disagrees with the dimensions")
    print(f"Parameters {params:,}. Last decode at each sequence length")
    for length in (1023, 2047, 4095):
        kv = 2 * 32 * length * 2 * width
        limit = 0.9 * 32 * 2**30
        last = int((limit - 2 * params) // kv)
        for batch in (last, last + 1):
            row = decode(models[0], length, batch)
            if row["feasible"] != (batch == last):
                raise ValueError(f"unexpected fit for {batch} histories of {length} tokens")
            used = row["capacity_used"]["hbm"]
            print(
                f"context {length}, batch {batch}, fits {row['feasible']},"
                f" payload {2 * params + kv * batch:,} B, planner {used:,.0f} B,"
                f" planner margin {(limit - used) / 2**20:+.2f} MiB"
            )


if __name__ == "__main__":
    with TemporaryDirectory() as folder:
        shape = Path(folder) / "config.json"
        shape.write_text(json.dumps(SHAPE), encoding="utf-8")
        compare(shape)
