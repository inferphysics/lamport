"""Session-aware prefix-cache curves from an ``lcp`` block trace (#364).

The FreeInference and Chutes traces (``harvardMadsys/2026_prefixcache``, CC-BY-4.0) record each
request's arrival and completion, its session and its prompt's KV blocks. That is what an
engine's cache depends on: a request looks its prefix up when it starts and frees its blocks
when it completes, and a session's next turn comes only after its last one completes. So the
curve can be measured with every request waiting longer than it did in the trace
(:func:`lamport.prefix.curve_from_sessions`), which is how queueing costs a session its hits.

    uv run --no-sync python experiments/prefix_cache/sessions.py \\
        data/traces/prefixcache/freeinference.lcp.zst --days 0 4 --delays 0.25 0.5 1 2 4 8 \\
        --out experiments/prefix_cache/freeinference_days0-4.json

Needs Python 3.14 (``compression.zstd``) and about 2 GB of memory for the whole trace. The
``lcp`` format is PrefixSim's (github.com/cacheMon/PrefixSim, ``doc/lcp_format.md``): an 8 KiB
header, then per request a 68-byte record and 16 bytes per block (id, next-access delta).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import struct
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from lamport import prefix

MAGIC = 0x6C63700000000001
REC = struct.Struct("<qqqqqIIIiiii")  # start, complete, chat, parent, next, session, user,
# blocks, input, output, turn, type


Request = dict[str, Any]


def read(path: Path, block_tokens: int,
         days: tuple[float, float] | None) -> tuple[list[Request], dict[str, Any]]:  # fmt: skip
    """The trace's requests with their blocks regrouped to ``block_tokens``-token blocks (a
    block named by the last id in it, as :func:`lamport.prefix.reblock` does), keeping those
    that start within ``days`` of the first completion."""
    from compression import zstd  # Python 3.14

    with zstd.open(path, "rb") as f:
        head = f.read(8192)
        magic, version = struct.unpack_from("<QQ", head, 0)
        if magic != MAGIC or version != 1:
            raise ValueError(f"{path} is not an lcp v1 trace")
        stat = struct.unpack_from("<11q", head, 16)
        n_req, t0, bsz = stat[1], stat[7], stat[9]
        if block_tokens % bsz:
            raise ValueError(f"{block_tokens}-token blocks aren't whole {bsz}-token trace blocks")
        g = block_tokens // bsz
        lo, hi = (None, None) if days is None else (t0 + days[0] * 86400e6, t0 + days[1] * 86400e6)
        out = []
        for _ in range(n_req):
            st, ct, _c, _p, _n, sess, _u, nb, inl, outl, _t, _ty = REC.unpack(f.read(REC.size))
            ids = np.frombuffer(f.read(16 * nb), np.uint64)[0::2]
            if lo is not None and not lo <= st < hi:
                continue
            blocks = ids[g - 1 :: g].tolist()
            if nb % g:
                blocks.append(int(ids[-1]))
            out.append({"start_s": st / 1e6, "complete_s": ct / 1e6,
                        "session": sess or -len(out) - 1,  # no session: a session of its own
                        "input_length": inl, "output_length": outl,
                        "hash_ids": blocks})  # fmt: skip
    return out, {"requests": n_req, "trace_block_tokens": bsz}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("trace", type=Path)
    ap.add_argument("--days", type=float, nargs=2, metavar=("FROM", "TO"))
    ap.add_argument("--delays", type=float, nargs="*", default=[])
    ap.add_argument("--block-tokens", type=int, default=512)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if sys.version_info < (3, 14):
        raise SystemExit("needs Python 3.14 for compression.zstd")
    t = time.time()
    sha = hashlib.sha256(args.trace.read_bytes()).hexdigest()
    reqs, meta = read(args.trace, args.block_tokens, args.days)
    print(f"read {len(reqs)} of {meta['requests']} requests in {time.time() - t:.0f} s", flush=True)
    window = "" if args.days is None else f", days {args.days[0]:g}-{args.days[1]:g}"
    curve = prefix.curve_from_sessions(
        reqs, delays_s=args.delays, block_tokens=args.block_tokens,
        hash_tokens=args.block_tokens,
        source=f"{args.trace.name} (sha256 {sha[:16]}){window}: LRU of freed blocks",
    )  # fmt: skip
    print(f"fitted in {time.time() - t:.0f} s", flush=True)
    args.out.write_text(json.dumps(curve, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
