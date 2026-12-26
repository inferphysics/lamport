"""Post-hoc, single-request diagnostic for a missing text chunk. Never used for scoring."""

from __future__ import annotations

import argparse
import http.client
import json
import random
import subprocess
import time
from pathlib import Path
from typing import Any

from capture import running
from design import MODEL, pair
from lamport import bench, serve


def request(
    port: int,
    prompt: list[int],
    length: int,
    *,
    token_ids: bool = False,
    keep_special: bool = False,
    decoder: str | None = None,
) -> dict[str, Any]:
    body: dict[str, Any] = {
        "model": MODEL,
        "prompt": prompt,
        "max_tokens": length,
        "min_tokens": length,
        "ignore_eos": True,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if token_ids:
        body["return_token_ids"] = True
    if keep_special:
        body["skip_special_tokens"] = False
    headers = {"Content-Type": "application/json", "Accept": "text/event-stream"}
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=600)
    ids = []
    usage = None
    chunks = 0
    characters = 0
    done = False
    error = False
    try:
        conn.request("POST", "/v1/completions", body=json.dumps(body), headers=headers)
        resp = conn.getresponse()
        if resp.status != 200:
            raise RuntimeError(f"status {resp.status}")
        for raw in resp:
            line = raw.strip()
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                done = True
                break
            ev = json.loads(data)
            if ev.get("error"):
                error = True
            if ev.get("usage"):
                usage = ev["usage"].get("completion_tokens")
            for ch in ev.get("choices") or []:
                ids.extend(ch.get("token_ids") or [])
                value = ch.get("text") or ""
                if value:
                    chunks += 1
                    characters += len(value)
    finally:
        conn.close()
    special = {
        t["id"]
        for t in json.loads((Path(MODEL) / "tokenizer.json").read_text(encoding="utf-8"))[
            "added_tokens"
        ]
        if t["special"]
    }
    metrics: dict[str, Any] = {
        "http_status": resp.status,
        "done": done,
        "stream_error": error,
        "usage": usage,
        "nonempty_chunks": chunks,
        "characters": characters,
        "token_count": len(ids),
        "unique_ids": len(set(ids)),
        "special_count": sum(i in special for i in ids),
    }

    if decoder is not None:
        report = subprocess.run(
            [decoder, str(Path(__file__).with_name("decode_probe.py"))],
            input=json.dumps({"model": MODEL, "prompt": prompt, "tokens": ids}),
            text=True,
            capture_output=True,
            check=True,
            timeout=30,
        )
        metrics["decoder"] = json.loads(report.stdout)
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--decoder-python")
    args = parser.parse_args()
    log = "decode-probe.log" if args.decoder_python else "stream-probe.log"
    attempts = json.loads((Path(__file__).parent / "retry.json").read_text(encoding="utf-8"))
    index = attempts[-1]["detail"]["timed_index_zero_based"]
    t = pair(7)[1][-1]
    assert t.label == "D" and t.seed == 4031 and 0 <= index < t.count
    rng = random.Random(t.seed ^ 0x5EED)
    for _ in range(t.clients + index + 1):
        prompt = [rng.randrange(*bench.TOKEN_IDS) for _ in range(t.prompt)]
    with running(serve.load("baseline.vllm.json"), Path(log)) as port:
        stock = bench._one(
            f"http://127.0.0.1:{port}",
            MODEL,
            bench.Request(t.prompt, t.output),
            prompt,
            t0=time.perf_counter(),
            timeout=600.0,
            api_key=None,
        )
        d = {
            "seed": t.seed,
            "timed_index_zero_based": index,
            "stock": {
                "has_text": stock.first_s is not None,
                "generated": stock.generated,
                "ok": stock.ok,
            },
            "same_body": request(port, prompt, t.output),
            "token_ids": request(port, prompt, t.output, token_ids=True),
            "keep_special": request(
                port,
                prompt,
                t.output,
                token_ids=True,
                keep_special=True,
                decoder=args.decoder_python,
            ),
        }
    print(json.dumps(d, indent=2))


if __name__ == "__main__":
    main()
