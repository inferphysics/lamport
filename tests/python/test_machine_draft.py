"""Draft machine files generated from the machine-v1 schema (``lamport schema --draft``)."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pytest
import yaml
from lamport import machine, machine_draft
from lamport.cli import main

ROOT = Path(__file__).resolve().parents[2]
MACHINES = sorted((ROOT / "machines").glob("*.yaml"))
SCHEMA = machine.schema()
DEFS: dict[str, Any] = SCHEMA["$defs"]
MAP_KEY = machine_draft.MAP_KEY

# An object the walk visited: where it is, its schema definition, and its keys.
Seen = list[tuple[str, str | None, dict[str, Any]]]


class _StrictLoader(yaml.SafeLoader):
    """A safe loader that refuses duplicate keys, as the Rust parser does."""


def _no_duplicates(loader: _StrictLoader, node: yaml.MappingNode, deep: bool = False) -> Any:
    keys = [loader.construct_object(k, deep=deep) for k, _ in node.value]
    dup = {k for k in keys if keys.count(k) > 1}
    if dup:
        raise ValueError(f"duplicate keys {sorted(dup)} at line {node.start_mark.line + 1}")
    return loader.construct_mapping(node, deep=deep)


_StrictLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _no_duplicates)


def _load(text: str) -> Any:
    return yaml.load(text, Loader=_StrictLoader)  # a SafeLoader subclass


def _body(text: str) -> list[str]:
    """The draft without its header (which ends at the first blank line)."""
    lines = text.splitlines()
    return lines[lines.index("") + 1 :]


def _uncommented(text: str) -> str:
    """The draft with every optional field uncommented: the first '# ' on each line goes."""
    return "\n".join(re.sub(r"^(\s*)# ", r"\1", line) for line in _body(text)) + "\n"


def _resolve(node: dict[str, Any]) -> tuple[dict[str, Any], str | None]:
    """Follow ``$ref`` and nullable ``anyOf``, as the draft does."""
    name = None
    while True:
        if "$ref" in node:
            name = node["$ref"].rsplit("/", 1)[-1]
            node = DEFS[name]
            continue
        alts = [a for a in node.get("anyOf", []) if a.get("type") != "null"]
        if len(alts) == 1 and len(alts) < len(node["anyOf"]):
            node = alts[0]
            continue
        return node, name


def _walk(doc: Any, node: dict[str, Any], at: str, seen: Seen) -> None:
    """Check ``doc`` against the schema at ``node``: every key is a property there, maps hold
    their example entry, lists their example item. Records every object visited."""
    target, name = _resolve(node)
    if doc is None:
        return
    if target.get("properties"):
        assert isinstance(doc, dict), f"{at}: expected a block, got {doc!r}"
        seen.append((at, name, doc))
        for key, value in doc.items():
            assert key in target["properties"], f"{at}: {key} is not in the schema"
            _walk(value, target["properties"][key], f"{at}.{key}", seen)
    elif isinstance(target.get("additionalProperties"), dict):
        assert isinstance(doc, dict) and set(doc) == {MAP_KEY}, f"{at}: map entry missing"
        _walk(doc[MAP_KEY], target["additionalProperties"], f"{at}.{MAP_KEY}", seen)
    elif isinstance(doc, list):
        assert len(doc) == 1, f"{at}: a list shows one example item"
        _walk(doc[0], target.get("items", {}), f"{at}[]", seen)
    else:
        assert FILLED.get(at) == doc, f"{at}: a draft has no figures, got {doc!r}"


def _has_source_block(name: str | None) -> bool:
    """Whether a definition's ``source`` is a ``Source`` block (ref and confidence)."""
    if name is None or name == SCHEMA["title"]:
        return False
    prop = DEFS[name].get("properties", {}).get("source")
    return prop is not None and _resolve(prop)[1] == "Source"


def _matches(shipped: Any, draft: Any, at: str) -> None:
    """Every key of a shipped file is in the draft at the same nesting."""
    if isinstance(shipped, dict):
        assert isinstance(draft, dict), f"{at}: the draft has no block here"
        if set(draft) == {MAP_KEY}:  # a map: every entry has the example entry's shape
            for k, v in shipped.items():
                _matches(v, draft[MAP_KEY], f"{at}.{k}")
            return
        for k, v in shipped.items():
            assert k in draft, f"{at}: {k} is missing from the draft"
            _matches(v, draft[k], f"{at}.{k}")
    elif isinstance(shipped, list) and isinstance(draft, list):
        for i, item in enumerate(shipped):
            _matches(item, draft[0], f"{at}[{i}]")


DRAFT = machine_draft.draft("acme-x1")
FULL = _load(_uncommented(DRAFT))
# The only values a draft fills in: the schema tag and the name it was asked for.
FILLED = {"machine.schema": "machine-v1", "machine.name": "acme-x1"}


def test_draft_parses_with_required_fields_empty() -> None:
    doc = _load(DRAFT)
    assert doc["schema"] == "machine-v1" and doc["name"] == "acme-x1"
    assert set(SCHEMA["required"]) <= set(doc)
    assert doc["cost_kind"] is None and doc["device_count"] is None
    path, tier, level = doc["device"]["paths"][0], doc["device"]["tiers"][0], doc["topology"][0]
    assert set(path) == {"id", "read_bytes_per_s", "source"}
    assert set(tier) == {"name", "kind", "path", "capacity_bytes", "uses", "source"}
    assert set(level) == {"level", "devices", "bytes_per_s", "hop_ns", "source"}
    for key in ("description", "vendor_totals", "shared_nodes", "power", "capabilities"):
        assert key not in doc  # optional blocks are commented out
    _walk(doc, SCHEMA, "machine", [])


def test_draft_with_every_optional_field_uncommented_parses() -> None:
    seen: Seen = []
    _walk(FULL, SCHEMA, "machine", seen)
    assert set(FULL) == set(SCHEMA["properties"])  # nothing left commented at the top level


def test_draft_names_every_schema_field() -> None:
    seen: Seen = []
    _walk(FULL, SCHEMA, "machine", seen)
    for at, name, obj in seen:
        target = DEFS[name] if name else SCHEMA
        assert set(obj) == set(target["properties"]), f"{at}: fields missing"
    shown = {name for _, name, _ in seen}
    with_properties = {n for n, d in DEFS.items() if d.get("properties")}
    assert with_properties <= shown  # every object definition is drafted somewhere


@pytest.mark.parametrize("text", [DRAFT, _uncommented(DRAFT)], ids=["as-written", "uncommented"])
def test_every_block_with_figures_has_its_source(text: str) -> None:
    seen: Seen = []
    _walk(_load(text) if text is DRAFT else FULL, SCHEMA, "machine", seen)
    checked = 0
    for at, name, obj in seen:
        if _has_source_block(name):
            assert set(obj.get("source") or {}) == {"ref", "confidence"}, f"{at}: no source"
            checked += 1
    assert checked >= (4 if text is DRAFT else 8)


def test_source_confidence_lists_the_schema_values() -> None:
    values = [c["const"] for c in DEFS["Confidence"]["oneOf"]]
    starts = ("confidence:", "# confidence:")
    lines = [ln for ln in DRAFT.splitlines() if ln.strip().startswith(starts)]
    assert lines and all("one of: " + " | ".join(values) in ln for ln in lines)
    assert {"measured", "vendor_doc", "paper", "assumed"} <= set(values)


@pytest.mark.parametrize("path", MACHINES, ids=lambda p: p.stem)
def test_shipped_machine_keys_appear_in_the_draft(path: Path) -> None:
    with open(path, encoding="utf-8") as f:
        _matches(yaml.safe_load(f), FULL, path.stem)


def test_maps_device_sets_and_optional_blocks_render() -> None:
    text = DRAFT
    assert "    peak_flops_per_s:  # Dense peak per number format" in text
    assert f"      # {MAP_KEY}:  # flops/s, plain number" in text
    assert f"#   tiers:  # Per tier name. map: one entry per key, as {MAP_KEY} below" in text
    assert f"#     {MAP_KEY}:\n#       capacity_bytes:" in text
    assert "#   devices:  # Devices behind it. all or list of integers" in text
    assert "# power:  # Electrical power, for requests/s per kW and joules per token\n" in text
    assert "#   source:  # Source of these figures (required" in text


def test_comments_are_first_sentences_in_ascii() -> None:
    DRAFT.encode("ascii")
    # Second sentences are dropped; abbreviations don't end a sentence.
    assert "A group spanning" not in DRAFT and "Without it, energy" not in DRAFT
    assert "Zero for a bare accelerator" not in DRAFT
    assert "(e.g. NVMe behind PCIe)" in DRAFT
    assert "devices x per-device figures" in DRAFT  # the multiplication sign, in ASCII


def test_filled_draft_passes_check(tmp_path: Path) -> None:
    def src() -> dict[str, str]:  # a fresh dict each time: shared ones dump as YAML anchors
        return {"ref": "test figures", "confidence": "assumed"}

    doc = _load(DRAFT)
    doc |= {"cost_kind": "layerwise", "device_count": 2}
    doc["device"]["paths"][0] = {"id": "hbm", "read_bytes_per_s": "2TB/s", "source": src()}
    doc["device"]["tiers"][0] = {"name": "hbm", "kind": "hbm", "path": "hbm",
                                 "capacity_bytes": "64GB", "uses": ["weights", "kv"],
                                 "source": src()}  # fmt: skip
    doc["device"]["compute"] = {
        "peak_flops_per_s": {"bf16": 500e12},
        "efficiency": {"decode": 0.7, "prefill": 0.75, "attention": 0.6},
        "source": src(),
    }
    doc["topology"][0] = {"level": "node", "devices": 2, "bytes_per_s": "100GB/s",
                          "hop_ns": 1000, "source": src()}  # fmt: skip
    path = tmp_path / "acme-x1.yaml"
    path.write_text(yaml.safe_dump(doc, sort_keys=False), encoding="utf-8")
    result = machine.check(path)
    assert result.ok, [str(i) for i in result.issues]
    assert result.weakest_confidence == "assumed"


def test_unfilled_draft_fails_check(tmp_path: Path) -> None:
    path = tmp_path / "acme-x1.yaml"
    path.write_text(DRAFT, encoding="utf-8")
    with pytest.raises(ValueError, match=r"cost_kind|expected one of"):
        machine.check(path)


def test_draft_without_a_name_leaves_it_empty() -> None:
    text = machine_draft.draft()
    assert _load(text)["name"] is None
    assert text.startswith("# Draft machine file, generated") and "lamport check FILE" in text


@pytest.mark.parametrize("bad", ["Acme", "acme_x1", "-acme", "a/b", "acme.yaml", ""])
def test_bad_names_refused(bad: str) -> None:
    with pytest.raises(ValueError, match="invalid machine name"):
        machine_draft.draft(bad)


def test_cli_schema_draft(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["schema", "--draft", "--name", "acme-x1"]) == 0
    out = capsys.readouterr().out
    assert out == DRAFT
    assert main(["schema", "--draft"]) == 0
    assert "name:  # Unique name" in capsys.readouterr().out
    assert main(["schema"]) == 0
    assert capsys.readouterr().out.lstrip().startswith("{")  # the JSON Schema, unchanged
    assert main(["schema", "--name", "acme-x1"]) == 2
    assert "--name goes with --draft" in capsys.readouterr().err
    assert main(["schema", "--draft", "--name", "Acme"]) == 2
    assert "invalid machine name" in capsys.readouterr().err
