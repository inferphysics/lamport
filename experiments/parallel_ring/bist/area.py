"""Independently count cells in Yosys JSON against the three pinned Liberty files."""

import hashlib
import json
import re
from collections import Counter
from decimal import Decimal
from pathlib import Path

# Hash the unpacked files. This narrow parser only supports this revision.
LIBS = {
    "SIMPLE": "fa92e6ab1481810602811b1eea54bc016a341f11fb5188d7512c026599adf038",
    "INVBUF": "a4ceb32e418e1aac8667e28fbd8e9e46baf520180be4db075598a4d7c681a56e",
    "SEQ": "57a0b403485b99ebd676942af4673ac086b86c7c75fbdc3e5c0038501dd22ba3",
}


def areas() -> dict[str, Decimal]:
    cells: dict[str, Decimal] = {}
    for name, sha in LIBS.items():
        data = Path(f"lib/{name}.lib").read_bytes()
        if hashlib.sha256(data).hexdigest() != sha:
            raise ValueError(f"Expected unpacked {name}.lib at {sha}")
        for cell, area in re.findall(
            r"^  cell \((\w+)\) \{\s*area : ([0-9.]+)", data.decode(), re.M
        ):
            if cell in cells:
                raise ValueError(cell)
            cells[cell] = Decimal(area)
    return cells


def count(module: str, cells: dict[str, Decimal]) -> Decimal:
    top = json.loads(Path(f"{module}.json").read_bytes())["modules"][module]
    names = Counter(c["type"] for c in top["cells"].values())
    names.pop("$scopeinfo", None)  # Yosys hierarchy metadata
    if not names or names.keys() - cells.keys():
        raise ValueError(f"{module} incomplete or unmapped: {names.keys() - cells.keys()}")
    area = sum((cells[name] * n for name, n in names.items()), Decimal(0))
    print(f"{module}: {names.total()} cells, {area:.6f} um^2")
    return area


if __name__ == "__main__":
    lib = areas()
    total = count("ring_timer", lib) + 8 * count("ring_lane", lib)
    gross = total * Decimal("1.10") / Decimal("0.40")
    print(f"One timer and 8 lanes: {total:.6f} um^2, with placement allowance {gross:.6f} um^2")
    if gross > 160000:
        raise ValueError("Over the 0.16 mm^2 allocation")
