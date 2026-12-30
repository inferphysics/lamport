"""Download the headroom traces at pinned revisions and verify their SHA-256 (MANIFEST.md)."""

from __future__ import annotations

import hashlib
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEST = ROOT / "data" / "traces"
AZURE = "https://raw.githubusercontent.com/Azure/AzurePublicDataset/77ed9f007086c68a9780a2091a1259523fef508d/data/"
MOON = "https://raw.githubusercontent.com/kvcache-ai/Mooncake/2e4f2c8fbf63d78d2f9594e59e4504b3d5f488af/FAST25-release/"
BURSTGPT = (
    "https://raw.githubusercontent.com/HPMLL/BurstGPT/d895a53bb7b8ec137d0d2fe203b335835a78c10a/"
)
BURSTGPT_V2 = "https://github.com/HPMLL/BurstGPT/releases/download/v2.0/"
FILES = {
    "AzureLLMInferenceTrace_conv.csv": (
        AZURE + "AzureLLMInferenceTrace_conv.csv",
        "2f1e5b666d4e3055fdbba98598ce2ec307767b9064e03e2fa46676dbcc7d0bf8",
    ),
    "AzureLLMInferenceTrace_code.csv": (
        AZURE + "AzureLLMInferenceTrace_code.csv",
        "54e9a6d2a4bd06ba1e060304b900abbc74cbea53de96506e60fe5bb4f2277fb6",
    ),
    "mooncake_mooncake_trace.jsonl": (
        MOON + "arxiv-trace/mooncake_trace.jsonl",
        "b434f1816a707f4bac697235588184ebc374c9907cb981bb65fb0643471fe711",
    ),
    "mooncake_conversation_trace.jsonl": (
        MOON + "traces/conversation_trace.jsonl",
        "b8cbb061a85206d729d91cdc2981f43c9e0d99209dce588d3af5f7934408b9df",
    ),
    "mooncake_toolagent_trace.jsonl": (
        MOON + "traces/toolagent_trace.jsonl",
        "48a2db1a13d3bc05e6330140c64f604ba366df20d3c9e128b5c35a01c1fa5f71",
    ),
    "BurstGPT_1.csv": (
        BURSTGPT + "data/BurstGPT_1.csv",
        "46fc9480ef0b748ecb2b51d512ff08c196b031782cbe6f78e28044d768e86d5a",
    ),
    "BurstGPT_2.csv": (
        BURSTGPT_V2 + "BurstGPT_2.csv",
        "44bf5942b03fca42c01a226a545ad3a750ec62688faecd67b6831c56a8928bf7",
    ),
}


def main() -> int:
    DEST.mkdir(parents=True, exist_ok=True)
    bad = 0
    for name, (url, sha) in FILES.items():
        path = DEST / name
        if not path.exists():
            req = urllib.request.Request(url, headers={"User-Agent": "lamport-headroom"})
            with urllib.request.urlopen(req, timeout=300) as r:  # BurstGPT_1.csv is ~51 MB
                path.write_bytes(r.read())
        got = hashlib.sha256(path.read_bytes()).hexdigest()
        ok = got == sha
        bad += not ok
        print(f"{'ok ' if ok else 'BAD'} {name}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
