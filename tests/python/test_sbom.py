"""The release SBOM (tools/sbom.py): what the wheel ships, nothing it doesn't, no local paths."""

from __future__ import annotations

import importlib.util
import json
import re
import shutil
from pathlib import Path
from types import ModuleType

import pytest

ROOT = Path(__file__).resolve().parents[2]

pytestmark = pytest.mark.skipif(shutil.which("cargo") is None, reason="needs cargo")


def _tool() -> ModuleType:
    spec = importlib.util.spec_from_file_location("sbom", ROOT / "tools" / "sbom.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_sbom_lists_the_shipped_rust_closure(tmp_path: Path) -> None:
    out = tmp_path / "l.cdx.json"
    assert _tool().main(["--target", "x86_64-unknown-linux-gnu", "-o", str(out)]) == 0
    text = out.read_text(encoding="utf-8")
    doc = json.loads(text)
    assert doc["bomFormat"] == "CycloneDX" and doc["specVersion"] == "1.5"
    version = re.search(r'^version = "([^"]+)"', (ROOT / "Cargo.toml").read_text(), re.M)
    assert version and doc["metadata"]["component"]["version"] == version.group(1)
    names = {c["name"] for c in doc["components"]}
    assert {"lamport-py", "lamport-core", "pyo3", "highs", "highs-sys"} <= names
    assert not names & {"proptest", "criterion"}  # dev-only crates aren't shipped
    for c in doc["components"]:
        assert c["purl"] == f"pkg:cargo/{c['name']}@{c['version']}"
        expr = c["licenses"][0]["expression"]
        assert "/" not in expr, expr  # SPDX expressions, not "MIT/Apache-2.0"
    refs = {c["bom-ref"] for c in doc["components"]} | {doc["metadata"]["component"]["bom-ref"]}
    for d in doc["dependencies"]:
        assert d["ref"] in refs and set(d["dependsOn"]) <= refs
    assert str(ROOT.as_posix()) not in text and str(ROOT) not in text  # no local paths
