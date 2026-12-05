"""Model specs: the Rust core and the reference agree exactly on every pinned config."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from lamport import model
from lamport.reference import model as ref_model

ROOT = Path(__file__).resolve().parents[2]
CONFIGS = sorted((ROOT / "models").glob("*/config.json"))


@pytest.mark.parametrize("path", CONFIGS, ids=lambda p: p.parent.name)
def test_rust_and_reference_agree(path: Path) -> None:
    rust = model.from_hf_config(path)
    ref = ref_model.summary(json.loads(path.read_text(encoding="utf-8")))
    assert rust.summary == ref
    assert rust.name == path.parent.name


def test_unsupported_model_type(tmp_path: Path) -> None:
    d = tmp_path / "gpt2"
    d.mkdir()
    (d / "config.json").write_text('{"model_type": "gpt2"}', encoding="utf-8")
    with pytest.raises(ValueError, match="unsupported model_type"):
        model.from_hf_config(d / "config.json")
