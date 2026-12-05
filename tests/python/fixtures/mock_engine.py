"""A stand-in for ``vllm serve`` in the ``lamport bench`` tests: an OpenAI-compatible
``/v1/completions`` that streams ``max_tokens`` chunks, ``MOCK_TPOT_MS`` apart, after
``MOCK_TTFT_MS``, plus ``/health``. Run as ``python mock_engine.py serve MODEL ... --port P``."""

from __future__ import annotations

import json
import os
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    tpot_s = 0.002
    ttft_s = 0.005

    def log_message(self, *args: object) -> None:
        pass

    def do_GET(self) -> None:
        self.close_connection = True
        code = 200 if self.path == "/health" else 404
        self.send_response(code)
        self.send_header("Content-Length", "0")
        self.end_headers()

    def _chunk(self, data: bytes) -> None:
        self.wfile.write(f"{len(data):x}\r\n".encode() + data + b"\r\n")
        self.wfile.flush()

    def do_POST(self) -> None:
        self.close_connection = True
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path != "/v1/completions" or not isinstance(body.get("prompt"), list):
            self.send_response(400)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        n = int(body["max_tokens"])
        short = int(os.environ.get("MOCK_SHORT", "0"))
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Transfer-Encoding", "chunked")
        self.send_header("Connection", "close")
        self.end_headers()
        time.sleep(self.ttft_s)
        sent = max(1, n - short)
        for i in range(sent):
            if i:
                time.sleep(self.tpot_s)
            event = {"choices": [{"index": 0, "text": " x"}]}
            self._chunk(f"data: {json.dumps(event)}\n\n".encode())
        usage = {"choices": [], "usage": {"completion_tokens": sent}}
        self._chunk(f"data: {json.dumps(usage)}\n\n".encode())
        self._chunk(b"data: [DONE]\n\n")
        self._chunk(b"")


def server(port: int = 0) -> ThreadingHTTPServer:
    Handler.tpot_s = float(os.environ.get("MOCK_TPOT_MS", "2")) / 1e3
    Handler.ttft_s = float(os.environ.get("MOCK_TTFT_MS", "5")) / 1e3
    s = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    s.daemon_threads = True
    return s


if __name__ == "__main__":
    server(int(sys.argv[sys.argv.index("--port") + 1])).serve_forever()
