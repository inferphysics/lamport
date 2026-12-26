"""Reproduce the single-client latency sanity check described in models/README.md."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from statistics import median

from lamport import model

ROOT = Path(__file__).resolve().parents[2]
SHA = "9eb35854740f557304a4e3551f1d388adbc549faa7df6b4306366c3a138f4c9c"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("benchmark", type=Path)
    raw = parser.parse_args().benchmark.read_bytes()
    if hashlib.sha256(raw).hexdigest() != SHA:
        raise ValueError("expected the unmodified A10G single-request result at c86ed614")
    result = json.loads(raw)
    rows = result["requests"]
    assert result["run_metadata"]["model"] == "HuggingFaceTB/SmolLM3-3B"
    assert result["scenario_config"]["concurrency"] == 1
    assert len(rows) == 50 and all(r["success"] and r["output_tokens"] > 1 for r in rows)
    # The publisher counts nonempty streamed text chunks. Keep even the 127-chunk response.
    wall = median(r["total_ms"] for r in rows)
    chunks = median(r["output_tokens"] for r in rows)
    assert wall == result["metrics"]["latency"]["median"] == 1881.6656439994404
    assert chunks == 128
    gaps = [(r["total_ms"] - r["ttft_ms"]) / (r["output_tokens"] - 1) for r in rows]
    spec = model.from_hf_config(ROOT / "models" / "smollm3-3b" / "config.json")
    nbytes = 2 * spec.summary["active_matmul_params"]
    # Published A10G peak is decimal GB/s. No fit or hardware profile is used.
    ideal_ms = nbytes / 600e9 * 1000
    observed = median(gaps)
    assert 0 < (chunks - 1) * ideal_ms < wall
    print(
        f"median wall {wall:.6f} ms, {chunks:g} chunks, "
        f"ideal post-first stream {(chunks - 1) * ideal_ms:.6f} ms"
    )
    print(f"{len(gaps)} requests, median post-first gap {observed:.6f} ms")
    print(f"{nbytes} matrix bytes, ideal weight stream {ideal_ms:.6f} ms")
    print(
        f"one token per chunk would require {nbytes / observed / 1e6:.2f} GB/s "
        f"({100 * ideal_ms / observed:.2f}% of the A10G peak)"
    )


if __name__ == "__main__":
    main()
