"""Match a pinned model's learned tensors to its checkpoint without loading weights."""

from __future__ import annotations

import hashlib
import json
import math
import urllib.request
from pathlib import Path
from typing import Any

from lamport import model

HERE = Path(__file__).resolve().parent
MODELS = HERE.parents[1] / "models"


def expected_shapes(c: dict[str, Any]) -> dict[str, tuple[int, ...]]:
    """The files store Conv1D weights in (input, output) order."""
    h = c["n_embd"]
    f = c.get("n_inner") or 4 * h
    tensors = {
        "wte.weight": (c["vocab_size"], h),
        "wpe.weight": (c["n_positions"], h),
        "ln_f.weight": (h,),
        "ln_f.bias": (h,),
    }
    for i in range(c["n_layer"]):
        prefix = f"h.{i}."
        for norm in ("ln_1", "ln_2"):
            tensors[prefix + norm + ".weight"] = (h,)
            tensors[prefix + norm + ".bias"] = (h,)
        for name, shape in (
            ("attn.c_attn", (h, 3 * h)),
            ("attn.c_proj", (h, h)),
            ("mlp.c_fc", (h, f)),
            ("mlp.c_proj", (f, h)),
        ):
            tensors[prefix + name + ".weight"] = shape
            tensors[prefix + name + ".bias"] = (shape[1],)
    return tensors


def unique(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    if len(dict(pairs)) != len(pairs):
        raise ValueError("duplicate JSON key")
    return dict(pairs)


def inventory(c: dict[str, Any], header: bytes, size: int) -> tuple[int, int]:
    """Require every name, shape, dtype, offset and byte including saved causal masks."""
    if int.from_bytes(header[:8], "little") != len(header) - 8:
        raise ValueError("invalid header length")
    table = json.loads(header[8:], object_pairs_hook=unique)
    table.pop("__metadata__", None)
    wanted = expected_shapes(c)
    p = c["n_positions"]
    masks = {f"h.{i}.attn.bias": (1, 1, p, p) for i in range(c["n_layer"])}
    prefix = "transformer." if "transformer.wte.weight" in table else ""
    cursor = buffers = 0
    for name, t in sorted(table.items(), key=lambda item: item[1]["data_offsets"]):
        key = name.removeprefix(prefix)
        if not name.startswith(prefix) or t["dtype"] != "F32":
            raise ValueError(f"{name}: wrong prefix or dtype")
        saved = key in masks
        shape = (masks if saved else wanted).pop(key, None)
        if shape is None or tuple(t["shape"]) != shape:
            raise ValueError(f"{name}: unexpected tensor or shape")
        span = 4 * math.prod(shape)
        if t["data_offsets"] != [cursor, cursor + span]:
            raise ValueError(f"{name}: unexpected byte range")
        cursor += span
        if saved:
            buffers += span
    if wanted or masks or len(header) + cursor != size:
        raise ValueError("incomplete checkpoint")
    return (cursor - buffers) // 4, buffers


def fetch(pin: dict[str, Any]) -> bytes:
    url = f"https://huggingface.co/{pin['model']}/resolve/{pin['revision']}/model.safetensors"
    length = pin["header_bytes"]
    span = f"0-{length - 1}"
    req = urllib.request.Request(url, headers={"Range": "bytes=" + span})
    with urllib.request.urlopen(req, timeout=45) as response:
        target = f"bytes {span}/{pin['file_bytes']}"
        if response.status != 206 or response.headers["Content-Range"] != target:
            raise ValueError(f"expected {target}")
        header = response.read(length + 1)
    if len(header) != length or hashlib.sha256(header).hexdigest() != pin["header_sha256"]:
        raise ValueError("checkpoint header changed")
    return header


def check(pin: dict[str, Any]) -> None:
    name = pin["model"].split("/")[-1]
    config = MODELS / name / "config.json"
    raw = config.read_bytes()
    if hashlib.sha256(raw).hexdigest() != pin["config_sha256"]:
        raise ValueError(f"{name}: config changed")
    params, buffers = inventory(json.loads(raw), fetch(pin), pin["file_bytes"])
    actual = model.from_hf_config(config).summary["total_params"]
    if params != actual:
        raise ValueError(f"{name}: {params} learned elements vs {actual} in the planner")
    print(
        name, params, "parameters,", buffers, "causal mask bytes,", pin["file_bytes"], "file bytes"
    )


if __name__ == "__main__":
    for entry in json.loads((HERE / "pins.json").read_bytes()):
        check(entry)
