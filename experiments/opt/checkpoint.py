"""Optional online OPT cross-check. Run python -m experiments.opt.checkpoint at repo root."""

import hashlib
import json
import urllib.request
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

from lamport import model

from experiments.gptj.checkpoint import TAIL, Directory

ROOT = Path(__file__).resolve().parents[2]
REVISIONS = {
    "opt-350m": "08ab08cc4b72ff5593870b5d527cf4230323703c",
    "opt-13b": "e515202d1e7750da62d245fbccb2723b9c1790f5",
    "opt-30b": "ceea0a90ac0f6fae7c2c34bcb40477438c152546",
}


def small_checkpoint(url: str) -> int:
    """Count the storage records independently of PyTorch's pickled metadata."""
    size = 662_513_657
    span = f"{size - TAIL}-{size - 1}"
    headers = {"Range": f"bytes={span}", "Accept-Encoding": "identity"}
    req = urllib.request.Request(url + "pytorch_model.bin", headers=headers)
    with urllib.request.urlopen(req, timeout=45) as response:
        if (
            response.status != 206
            or response.headers.get("Content-Range") != f"bytes {span}/{size}"
        ):
            raise ValueError("expected just the pinned ZIP directory")
        data = response.read(TAIL + 1)
    digest = "87e9d48a91ebb3a6e8f0c6936445d3fa9f7aa4124849750f83210369eb6158d7"
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError("unexpected OPT-350M ZIP directory")
    with ZipFile(Directory(data, size)) as archive:
        sizes = [f.file_size for f in archive.infolist() if f.filename.startswith("archive/data/")]
    # FP16 storages. The two projections have distinct storage despite tied word vectors.
    h, word, n = 1024, 512, 24
    expected = Counter(
        {
            2 * 50_272 * word: 1,
            2 * 2050 * h: 1,
            2 * h * word: 2,
            2 * h * h: 4 * n,
            2 * 4 * h * h: 2 * n,
            2 * 4 * h: n,
            2 * h: 9 * n,  # QKV, out and fc2 biases, two affine LayerNorms
        }
    )
    if Counter(sizes) != expected:
        raise ValueError("unexpected OPT-350M storage sizes")
    return sum(sizes)


def check(name: str, revision: str) -> None:
    url = f"https://huggingface.co/facebook/{name}/resolve/{revision}/"
    path = ROOT / "models" / name / "config.json"
    with urllib.request.urlopen(url + "config.json", timeout=45) as response:
        if response.read(8192) != path.read_bytes():
            raise ValueError(f"{name}: config differs from pinned revision")
    if name == "opt-350m":
        stored = small_checkpoint(url)
    else:
        with urllib.request.urlopen(url + "pytorch_model.bin.index.json", timeout=45) as response:
            index = json.loads(response.read(1 << 20))
        stored = index["metadata"]["total_size"]
    elements = model.from_hf_config(path).summary["total_params"]
    if 2 * elements != stored:
        raise ValueError(f"{name}: predicted {2 * elements} bytes, checkpoint contains {stored}")
    print(f"{name} {revision} {stored:,} bytes, {elements:,} parameters")


if __name__ == "__main__":
    for model_name, sha in REVISIONS.items():
        check(model_name, sha)
