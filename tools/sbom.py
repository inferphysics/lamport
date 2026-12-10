"""CycloneDX 1.5 SBOM for the Lamport wheel, from ``cargo metadata`` (no extra tools).

The wheel ships the Rust extension (``crates/lamport-py`` and everything it links) and the pure
Python package, which has no runtime dependencies (``pyproject.toml``: ``dependencies = []``).
So the components are the crates reachable from ``lamport-py`` through normal (non-dev,
non-build) dependencies, optionally for one target platform. HiGHS, the MILP solver, is C++
built from source by the ``highs-sys`` crate and is listed under that crate.

Usage: python tools/sbom.py [--target TRIPLE] -o lamport.cdx.json
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
ROOT_CRATE = "lamport-py"


def metadata(target: str | None) -> dict[str, Any]:
    cmd = ["cargo", "metadata", "--format-version", "1", "--locked"]
    if target:
        cmd += ["--filter-platform", target]
    out = subprocess.run(cmd, cwd=ROOT, capture_output=True, check=True).stdout.decode("utf-8")
    data: dict[str, Any] = json.loads(out)
    return data


def runtime_closure(meta: dict[str, Any]) -> tuple[str, dict[str, list[str]]]:
    """The root package id and, for every package it ships, its normal dependencies."""
    root = next(p["id"] for p in meta["packages"] if p["name"] == ROOT_CRATE)
    nodes = {n["id"]: n for n in meta["resolve"]["nodes"]}
    graph: dict[str, list[str]] = {}
    todo = [root]
    while todo:
        pid = todo.pop()
        if pid in graph:
            continue
        deps = [d["pkg"] for d in nodes[pid]["deps"]
                if any(k["kind"] is None for k in d["dep_kinds"])]  # fmt: skip
        graph[pid] = sorted(set(deps))
        todo.extend(deps)
    return root, graph


def purl(p: dict[str, Any]) -> str:
    return f"pkg:cargo/{p['name']}@{p['version']}"


def component(p: dict[str, Any], kind: str = "library") -> dict[str, Any]:
    c: dict[str, Any] = {"type": kind, "bom-ref": purl(p), "name": p["name"],
                         "version": p["version"], "purl": purl(p)}  # fmt: skip
    if p.get("license"):
        # Old crates write "MIT/Apache-2.0"; SPDX expressions use OR.
        c["licenses"] = [{"expression": p["license"].replace("/", " OR ")}]
    if (p.get("source") or "").startswith("registry+"):
        c["externalReferences"] = [
            {"type": "distribution", "url": f"https://crates.io/crates/{p['name']}/{p['version']}"}
        ]
    return c


def sbom(target: str | None) -> dict[str, Any]:
    meta = metadata(target)
    pkgs = {p["id"]: p for p in meta["packages"]}
    root, graph = runtime_closure(meta)
    version = pkgs[root]["version"]
    app = {
        "type": "application",
        "bom-ref": f"pkg:pypi/lamport@{version}",
        "name": "lamport",
        "version": version,
        "purl": f"pkg:pypi/lamport@{version}",
        "licenses": [{"expression": "Apache-2.0"}],
        "externalReferences": [{"type": "vcs", "url": "https://github.com/inferphysics/lamport"}],
    }
    comps = [component(pkgs[pid]) for pid in sorted(graph, key=lambda i: pkgs[i]["name"])]
    deps = [{"ref": app["bom-ref"], "dependsOn": [purl(pkgs[root])]}]
    deps += [{"ref": purl(pkgs[pid]), "dependsOn": [purl(pkgs[d]) for d in graph[pid]]}
             for pid in sorted(graph, key=lambda i: pkgs[i]["name"])]  # fmt: skip
    return {
        "bomFormat": "CycloneDX",
        "specVersion": "1.5",
        "serialNumber": f"urn:uuid:{uuid.uuid4()}",
        "version": 1,
        "metadata": {
            "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "component": app,
            "properties": [
                {
                    "name": "lamport:scope",
                    "value": "runtime (normal) Rust dependencies of "
                    "lamport-py; the Python package has no runtime dependencies",
                },
                {"name": "lamport:target", "value": target or "all platforms"},
            ],
        },
        "components": comps,
        "dependencies": deps,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--target", help="target triple to filter platform-specific dependencies")
    ap.add_argument("-o", "--output", required=True)
    args = ap.parse_args(argv)
    doc = sbom(args.target)
    Path(args.output).write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {args.output}: {len(doc['components'])} components", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
