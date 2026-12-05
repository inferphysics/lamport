"""Model specs from Hugging Face configs (built by the Rust core)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from lamport import _core


@dataclass(frozen=True)
class Model:
    """A model spec plus its summary (parameter counts, KV elements per token)."""

    spec: dict[str, Any]
    summary: dict[str, Any]

    @property
    def name(self) -> str:
        return str(self.spec["name"])


def from_hf_config(path: str | Path) -> Model:
    """Build a spec from a ``config.json``. The model name is the parent directory's name."""
    spec, summary = _core.model_spec(str(path))
    return Model(spec=json.loads(spec), summary=json.loads(summary))
