"""The ``lamport`` command line."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence

from lamport import __version__, machine


def _check(args: argparse.Namespace) -> int:
    status = 0
    for path in args.files:
        try:
            result = machine.check(path)
        except (OSError, ValueError) as e:
            print(f"{path}: {e}", file=sys.stderr)
            status = 1
            continue
        verdict = "ok" if result.ok else "FAILED"
        conf = result.weakest_confidence or "none"
        print(f"{path}: {verdict} (sha256 {result.machine.sha256[:12]}, weakest source: {conf})")
        for issue in result.issues:
            print(f"  {issue}")
        if not result.ok:
            status = 1
    return status


def _schema(args: argparse.Namespace) -> int:
    print(json.dumps(machine.schema(), indent=2))
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point."""
    parser = argparse.ArgumentParser(prog="lamport", description=__doc__)
    parser.add_argument("--version", action="version", version=f"lamport {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("check", help="validate machine files")
    p.add_argument("files", nargs="+")
    p.set_defaults(func=_check)

    p = sub.add_parser("schema", help="print the machine file JSON Schema")
    p.set_defaults(func=_schema)

    args = parser.parse_args(argv)
    code: int = args.func(args)
    return code


if __name__ == "__main__":
    sys.exit(main())
