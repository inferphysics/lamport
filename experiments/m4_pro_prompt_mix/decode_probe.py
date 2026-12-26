"""Isolated decoder check. Input IDs stay on the pipe and never appear in the report."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import tokenizers
from tokenizers import Tokenizer
from tokenizers.decoders import DecodeStream


def main() -> None:
    d = json.load(sys.stdin)
    prompt = d["prompt"]
    ids = d["tokens"]
    assert len(prompt) == 1152 and len(ids) == 128
    tokenizer = Tokenizer.from_file(str(Path(d["model"]) / "tokenizer.json"))
    decoded = tokenizer.decode(ids, skip_special_tokens=False)

    def stream(seed: list[int]) -> int:
        decoder = DecodeStream(ids=seed, skip_special_tokens=False)
        return sum(len(decoder.step(tokenizer, i) or "") for i in ids)

    print(
        json.dumps(
            {
                "tokenizers": tokenizers.__version__,
                "batch_characters": len(decoded),
                "batch_replacement_characters": decoded.count("\ufffd"),
                "empty_context_stream_characters": stream([]),
                "prompt_context_stream_characters": stream(prompt),
            }
        )
    )


if __name__ == "__main__":
    main()
