"""Optional network check for GPT-J 6B. Read ZIP directories, never load pickle or tensors."""

import hashlib
import io
import urllib.request
from collections import Counter
from zipfile import ZipFile

ARCHIVES = (
    (
        "b71ae8bc86cac13154e03e92b5855203086b722e",
        12_106_053_103,
        2,
        "55f71d5783e144c95a13a451d6432ee7edbdc5c64166a8f0d1b12ac0f29e57b2",
    ),
    (
        "47e169305d2e8376be1d31e765533382721b2cc1",
        24_207_819_307,
        4,
        "b93d4bc075bac65910eac52618480f9b772d09edd55b30661824fb8ed16fe31f",
    ),
)
TAIL = 65_536


class Directory(io.BytesIO):
    """Expose only the tail, preserving the original offsets for ZIP64 records."""

    def __init__(self, data: bytes, size: int):
        super().__init__(data)
        self.start = size - len(data)

    def tell(self) -> int:
        return super().tell() + self.start

    def seek(self, offset: int, whence: int = 0) -> int:
        super().seek(offset - self.start if whence == 0 else offset, whence)
        return self.tell()


def check(revision: str, size: int, width: int, digest: str) -> None:
    url = f"https://huggingface.co/EleutherAI/gpt-j-6b/resolve/{revision}/pytorch_model.bin"
    span = f"{size - TAIL}-{size - 1}"
    headers = {"Range": f"bytes={span}", "Accept-Encoding": "identity"}
    with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=45) as r:
        if r.status != 206 or r.headers.get("Content-Range") != f"bytes {span}/{size}":
            raise ValueError("expected a partial response for the pinned archive")
        data = r.read(TAIL + 1)
    if len(data) != TAIL or hashlib.sha256(data).hexdigest() != digest:
        raise ValueError("unexpected ZIP directory")
    with ZipFile(Directory(data, size)) as z:
        sizes = [f.file_size for f in z.infolist() if f.filename.startswith("archive/data/")]
    # Two shared buffer storages (causal mask and masked_bias). See models/README.md.
    sizes.remove(2048**2)
    sizes.remove(width)
    h, v, n = 4096, 50_400, 28
    expected = Counter(
        {
            width * v * h: 2,
            width * v: 1,  # input embedding, output matrix and bias
            width * h * h: 4 * n,  # Q, K, V, O
            width * 4 * h * h: 2 * n,
            width * 4 * h: n,  # both MLP matrices and up bias
            width * h: 3 * n + 2,  # down bias and all affine LayerNorm vectors
        }
    )
    if Counter(sizes) != expected or sum(sizes) != width * 6_050_882_784:
        raise ValueError("unexpected parameter storages")
    print(revision, len(sizes), "storages,", sum(sizes), "bytes,", sum(sizes) // width, "elements")


if __name__ == "__main__":
    for entry in ARCHIVES:
        check(*entry)
