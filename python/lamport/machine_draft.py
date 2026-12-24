"""Draft machine files generated from the machine-v1 JSON Schema.

Written by ``lamport schema --draft [--name NAME]`` (to stdout) and by ``lamport vendor init``
without ``--from`` (into the private workspace). The draft is a YAML skeleton with every field
of the schema and no figures:

- required fields are keys with empty values, to be filled in;
- optional fields are commented out, to be uncommented when needed. Uncommenting a block
  uncomments everything in it at the right indentation;
- every block that carries figures has its ``source`` (``ref`` and ``confidence``), present
  whenever the block is: a draft that drops sources invites unsourced files;
- lists of objects (paths, tiers, topology levels, ...) get one example item;
- maps (``additionalProperties``) get one commented example entry under the key ``MAP_KEY``.
  The schema doesn't name a map's keys, so the map's description says what they are;
- each key has a comment: the first sentence of its description, then the allowed values,
  unit or kind, and the default where the schema gives one. Comments are ASCII.

The fields come from ``machine.schema()``, the schema the Rust core generates, so a new field
shows up in the draft without changes here. ``_ORDER`` only sets the order keys are written in
(``docs/design/machine-file.md`` section 2); keys it doesn't list follow, required first.

A draft fails ``lamport check`` until its figures and sources are filled in.
"""

from __future__ import annotations

import re
from typing import Any

from lamport import machine

# Same rule as vendor workspace names: lower case, digits and hyphens.
_NAME = re.compile(r"^[a-z0-9][a-z0-9-]{0,62}$")

# Key of the example entry of a map.
MAP_KEY = "<name>"

# Preferred key order per schema definition. Keys not in the schema are ignored.
_ORDER: dict[str, list[str]] = {
    "Machine": [
        "schema", "name", "description", "cost_kind", "device_count", "vendor_totals",
        "device", "topology", "shared_nodes", "shared_stores", "capabilities",
        "vendor_rules", "power", "source",
    ],
    "Device": ["paths", "tiers", "compute", "weights_bound_to_compute", "multi_model",
               "reconfig_ns"],
    "AccessPath": ["id", "read_bytes_per_s", "write_bytes_per_s", "duplex", "latency_ns",
                   "via", "source"],
    "Tier": ["name", "kind", "path", "capacity_bytes", "read_bytes_per_s",
             "write_bytes_per_s", "page_bytes", "min_move_bytes", "kv_page_tokens",
             "kv_formats", "uses", "source"],
    "Compute": ["peak_flops_per_s", "efficiency", "source"],
    "Efficiency": ["decode", "prefill", "attention"],
    "TopologyLevel": ["level", "devices", "bytes_per_s", "link_bytes_per_s", "hop_ns",
                      "shared", "source"],
    "SharedNode": ["id", "bytes_per_s", "devices", "source"],
    "SharedStore": ["id", "capacity_bytes", "read_bytes_per_s", "write_bytes_per_s",
                    "latency_ns", "via", "source"],
    "VendorTotals": ["per", "tiers", "peak_flops_per_s", "source"],
    "Capabilities": ["hal_level", "decode_from_host", "shape_buckets", "move_windows"],
    "Power": ["device_idle_w", "device_max_w", "host_w", "source"],
    "MultiModel": ["hot_tier", "store_tier", "source"],
    "Source": ["ref", "confidence"],
    "VendorRule": ["rule", "source"],
}  # fmt: skip

# Unit hints for the quantity definitions (machine-file.md section 1).
_UNIT_HINTS = {
    "Bytes": "bytes, e.g. 80GB or 64MiB",
    "BytesPerS": "bytes/s, e.g. 3.35TB/s",
    "Nanos": "ns, e.g. 600 or 1.5us",
    "FlopsPerS": "flops/s, plain number, e.g. 989.5e12",
}

# Hints for plain JSON types, checked in this order; and their plurals, for lists.
_TYPE_HINTS = {"boolean": "true | false", "integer": "integer"}
_LIST_OF = {"integer": "integers", "number": "numbers", "string": "strings"}

# Abbreviations whose full stop doesn't end a sentence.
_ABBREVIATIONS = ("e.g.", "i.e.", "etc.", "vs.", "cf.")

_HEADER = """\
# Draft machine file{named}, generated from the machine-v1 schema by '{by}'.
#
# - Fill in every uncommented field. Uncomment the optional blocks you need.
# - Figures are per device (the unit of topology[0]); per-card totals go in vendor_totals.
# - Give every figure a source: fill in ref and confidence on each block.
# - Units: the key names the base unit; values are plain numbers or exact suffixes (GB, GiB,
#   TB/s, ns, us). Lists show one example item, and maps one example entry ({map_key}):
#   repeat them as needed.
# - Format: docs/design/machine-file.md. Examples: machines/*.yaml in the Lamport repository.
# - Validate with: lamport check {path}
"""

# A rendered line: (indent, text, comment column or None).
_Line = tuple[int, str, "int | None"]


def _types(node: dict[str, Any]) -> list[str]:
    """The JSON types of a node (``type`` may be a string or a list, e.g. array or null)."""
    t = node.get("type")
    return t if isinstance(t, list) else [t] if t else []


def _first_sentence(text: str) -> str:
    """The first sentence of a description, without its full stop."""
    text = " ".join(text.split())
    for m in re.finditer(r"\.(?=\s|$)", text):
        head = text[: m.end()]
        if not head.lower().endswith(_ABBREVIATIONS):
            return head[:-1]
    return text


def _ascii(text: str) -> str:
    """Replace the non-ASCII characters the schema uses; anything else becomes '?'."""
    for old, new in (("\u00d7", "x"), ("\u00a7", "s"), ("\u2013", "-"), ("\u2014", "-"),
                     ("\u2019", "'"), ("\u2264", "<="), ("\u2265", ">=")):  # fmt: skip
        text = text.replace(old, new)
    return text.encode("ascii", "replace").decode("ascii")


class _Drafter:
    def __init__(self, schema: dict[str, Any]) -> None:
        self.defs: dict[str, Any] = schema.get("$defs", {})
        self.root: str = schema.get("title", "Machine")

    def resolve(self, node: dict[str, Any]) -> tuple[dict[str, Any], str | None]:
        """Follow ``$ref`` and nullable ``anyOf``; return the target and its definition name."""
        name = None
        while True:
            if "$ref" in node:
                name = node["$ref"].rsplit("/", 1)[-1]
                node = self.defs[name]
                continue
            alts = node.get("anyOf")
            if alts:
                real = [a for a in alts if a.get("type") != "null"]
                if len(real) == 1 and len(real) < len(alts):
                    node = real[0]
                    continue
            return node, name

    def consts(self, node: dict[str, Any]) -> list[str] | None:
        """The values of an enumeration (``oneOf`` of constants), else None."""
        alts = node.get("oneOf")
        if alts and all("const" in a for a in alts):
            return [str(a["const"]) for a in alts]
        if "enum" in node:
            return [str(v) for v in node["enum"]]
        return None

    def list_hint(self, target: dict[str, Any]) -> str:
        """What a list holds: allowed values, a unit, a type, or just 'list'."""
        item, item_name = self.resolve(target.get("items", {}))
        values = self.consts(item)
        if values:
            return "list of: " + " | ".join(values)
        if item_name in _UNIT_HINTS:
            return "list of " + _UNIT_HINTS[item_name]
        plural = next((p for t, p in _LIST_OF.items() if t in _types(item)), None)
        return f"list of {plural}" if plural else "list"

    def alt_hint(self, alts: list[dict[str, Any]]) -> str:
        """The alternatives of an ``anyOf`` (e.g. DeviceSet: ``all`` or a list of indices)."""
        parts = []
        for a in alts:
            target, name = self.resolve(a)
            values = self.consts(target)
            parts.append(" | ".join(values) if values else self.kind_hint(target, name) or "value")
        return " or ".join(parts)

    def kind_hint(self, target: dict[str, Any], name: str | None) -> str | None:
        """What kind of value goes here: allowed values, unit, list, map, ..."""
        values = self.consts(target)
        types = _types(target)
        hint = None
        if values and len(values) > 1:
            hint = "one of: " + " | ".join(values)
        elif name in _UNIT_HINTS:
            hint = _UNIT_HINTS[name]
        elif "array" in types:
            hint = self.list_hint(target)
        elif isinstance(target.get("additionalProperties"), dict):
            hint = f"map: one entry per key, as {MAP_KEY} below"
        elif "anyOf" in target:
            hint = self.alt_hint(target["anyOf"])
        else:
            hint = next((h for t, h in _TYPE_HINTS.items() if t in types), None)
        return hint

    def hint(self, prop: dict[str, Any], target: dict[str, Any], name: str | None) -> str:
        parts = []
        desc = prop.get("description") or target.get("description")
        if desc:
            parts.append(_first_sentence(desc))
        kind = self.kind_hint(target, name)
        if kind:
            parts.append(kind)
        default = prop.get("default")
        if isinstance(default, bool):
            parts.append(f"default: {str(default).lower()}")
        elif isinstance(default, (int, float, str)):
            parts.append(f"default: {default}")
        return _ascii(". ".join(parts))

    def obj(self, def_name: str | None, node: dict[str, Any], indent: int) -> list[_Line]:
        props: dict[str, Any] = node.get("properties", {})
        required = set(node.get("required", []))
        if def_name != self.root and "source" in props:
            # Every block with figures keeps its source, present whenever the block is. The
            # machine's own source is a default for unsourced figures and stays optional.
            required.add("source")
        preferred = [k for k in _ORDER.get(def_name or "", []) if k in props]
        rest = [k for k in props if k not in preferred]
        keys = preferred + sorted(rest, key=lambda k: k not in required)
        lines: list[_Line] = []
        for key in keys:
            sub = self.value(key, props[key], indent)
            if key not in required:
                sub = [(i, t, indent if c is None else min(c, indent)) for i, t, c in sub]
            lines.extend(sub)
        return lines

    def map_entry(self, entry: dict[str, Any], indent: int) -> list[_Line]:
        """One example entry of a map, under ``MAP_KEY``, commented out."""
        item, item_name = self.resolve(entry)
        if item.get("properties"):
            lines = [(indent, f"{MAP_KEY}:", None), *self.obj(item_name, item, indent + 2)]
        else:
            kind = _ascii(self.kind_hint(item, item_name) or "")
            lines = [(indent, f"{MAP_KEY}:" + (f"  # {kind}" if kind else ""), None)]
        return [(i, t, indent if c is None else min(c, indent)) for i, t, c in lines]

    def value(self, key: str, prop: dict[str, Any], indent: int) -> list[_Line]:
        target, name = self.resolve(prop)
        hint = self.hint(prop, target, name)
        head: _Line = (indent, f"{key}:" + (f"  # {hint}" if hint else ""), None)
        values = self.consts(target)
        if values and len(values) == 1:
            return [(indent, f"{key}: {values[0]}" + (f"  # {hint}" if hint else ""), None)]
        if target.get("properties"):
            return [head, *self.obj(name, target, indent + 2)]
        entry = target.get("additionalProperties")
        if isinstance(entry, dict):
            return [head, *self.map_entry(entry, indent + 2)]
        if "array" in _types(target):
            item, item_name = self.resolve(target.get("items", {}))
            if item.get("properties"):
                body = self.obj(item_name, item, indent + 2)
                if body and body[0][2] is None:
                    body[0] = (indent, "- " + body[0][1], None)
                else:
                    body.insert(0, (indent, "-", None))
                return [head, *body]
        return [head]


def _render(lines: list[_Line]) -> str:
    out = []
    for indent, text, col in lines:
        if col is None:
            out.append(" " * indent + text)
        else:
            out.append(" " * col + "# " + " " * (indent - col) + text)
    return "\n".join(out) + "\n"


def check_name(name: str) -> str:
    """``name`` if it is a valid machine name (lower case letters, digits and hyphens)."""
    if not _NAME.match(name):
        raise ValueError(
            f"invalid machine name {name!r}: use lower case letters, digits and hyphens, "
            "starting with a letter or digit (e.g. acme-x1)"
        )
    return name


def draft(
    name: str | None = None,
    path: str | None = None,
    schema: dict[str, Any] | None = None,
    by: str = "lamport schema --draft",
) -> str:
    """The text of a draft machine file. ``name`` fills in ``name:`` (left empty without it),
    ``path`` is the file named in the header's ``lamport check`` line, and ``by`` the command
    named in its first line."""
    if name is not None:
        check_name(name)
    schema = machine.schema() if schema is None else schema
    d = _Drafter(schema)
    lines = d.obj(d.root, schema, 0)
    if name is not None:  # the name must match the file name
        lines = [
            (i, re.sub(r"^name:", f"name: {name}", t, count=1), c) if i == 0 and c is None
            else (i, t, c)
            for i, t, c in lines
        ]  # fmt: skip
    shown = path or (f"machines/{name}.yaml" if name else "FILE")
    named = f" '{name}'" if name else ""
    header = _HEADER.format(named=named, by=by, path=shown, map_key=MAP_KEY)
    return header + "\n" + _render(lines)
