"""Private vendor workspaces (``lamport vendor init``, ``docs/vendor-guide.md`` section 0).

A vendor's machine file, prices, calibration measurements and results are confidential and may
be export-controlled. They live in a directory of their own, marked by a ``.lamport-private``
file, never in a clone of the public Lamport repository. This module:

- creates the workspace layout, refusing to create it inside the public repository;
- finds the workspace a path belongs to, so the CLI can warn when a command reads private inputs
  and writes its output outside the workspace (a likely leak);
- lists files that must not be committed to the public repository (used by the pre-commit hook
  ``tools/hooks/pre-commit`` and a repository test).
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from pathlib import Path

MARKER = ".lamport-private"
PUBLIC_REMOTE = re.compile(r"github\.com[:/]inferphysics/lamport(\.git)?\s*$", re.MULTILINE)
_NAME = re.compile(r"^[a-z0-9][a-z0-9-]{0,62}$")

_MARKER_TEXT = """\
This directory is a private Lamport workspace. It holds confidential machine descriptions,
prices, calibration measurements and results. Do not copy any of it into the public Lamport
repository, an issue, a pull request or any other public place.
"""

_README = """\
# {name}: private Lamport workspace

Confidential. Keep this directory in a private repository (or none), never in the public Lamport
repository. Lamport never uploads anything; the risk is copying these files somewhere public.

| Directory | Holds |
|---|---|
| `machines/` | `{name}.yaml`: the machine description (`lamport check machines/{name}.yaml`) |
| `prices/` | `{name}.yaml`: per-device prices for inverse sizing (`lamport size --prices`) |
| `calibration/` | the measurement kit, filled-in measurements and fitted calibrations |
| `results/` | plans, sizing runs and exports |

Start with `docs/vendor-guide.md` in the Lamport repository. Lamport warns when a command reads
files from this workspace and writes its output outside it.
"""

_PRICES = """\
# Per-device prices for inverse sizing (lamport size --prices). Replace every figure with your
# own; these are placeholders. Keys are machine parameter paths; see docs/design/sizing.md.
schema: prices-v1
description: "{name} cost model"
currency: relative
per_device:
  price: 1
  source: {{ref: "placeholder", confidence: assumed}}
prices: {{}}
"""


def private_root(path: str | Path) -> Path | None:
    """The private workspace ``path`` belongs to (the nearest ancestor holding the marker)."""
    p = Path(path).resolve()
    for d in (p, *p.parents):
        if (d / MARKER).is_file():
            return d
    return None


def _git_root(path: Path) -> Path | None:
    for d in (path, *path.parents):
        if (d / ".git").exists():
            return d
    return None


def public_repo_root(path: str | Path) -> Path | None:
    """The enclosing clone of the public Lamport repository, if ``path`` is inside one (its git
    config names ``github.com/inferphysics/lamport`` as a remote)."""
    p = Path(path).resolve()
    root = _git_root(p if p.exists() else next(d for d in p.parents if d.exists()))
    if root is None:
        return None
    git = root / ".git"
    config = git / "config" if git.is_dir() else None
    if config is None or not config.is_file():
        return None
    return (
        root if PUBLIC_REMOTE.search(config.read_text(encoding="utf-8", errors="replace")) else None
    )


def init(
    directory: str | Path, name: str, machine_template: str | Path | None = None
) -> list[Path]:
    """Create a private workspace for vendor ``name`` in ``directory``; returns the files written.

    The machine file is a renamed copy of ``machine_template`` when one is given, and otherwise a
    draft generated from the machine schema, with every field and no figures
    (``machine_draft.draft``). Files that already exist are left as they are.

    Refuses a directory inside the public Lamport repository, and a directory that exists and
    isn't empty (unless it is already this kind of workspace, which is left as it is)."""
    if not _NAME.match(name):
        raise ValueError("name: lowercase letters, digits and '-', at most 63 characters")
    root = Path(directory).resolve()
    public = public_repo_root(root)
    if public is not None:
        raise ValueError(
            f"{root} is inside the public Lamport repository ({public}); create the private "
            "workspace somewhere else"
        )
    if root.exists() and any(root.iterdir()) and not (root / MARKER).is_file():
        raise ValueError(f"{root} exists and isn't empty")
    written: list[Path] = []

    def write(rel: str, text: str) -> None:
        f = root / rel
        if f.exists():
            return
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(text, encoding="utf-8")
        written.append(f)

    write(MARKER, _MARKER_TEXT)
    write("README.md", _README.format(name=name))
    write(f"prices/{name}.yaml", _PRICES.format(name=name))
    for d in ("calibration", "results"):
        (root / d).mkdir(parents=True, exist_ok=True)
    if machine_template is not None:
        target = root / "machines" / f"{name}.yaml"
        if not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            text = Path(machine_template).read_text(encoding="utf-8")
            text, n = re.subn(r"^name:\s*.*$", f"name: {name}", text, count=1, flags=re.MULTILINE)
            if n != 1:
                raise ValueError(f"{machine_template}: no top-level 'name:' line")
            target.write_text(text, encoding="utf-8")
            written.append(target)
    else:
        # Imported here: machine_draft loads the Rust core for the schema, which the rest of
        # this module (leak warnings, the pre-commit hook's checks) doesn't need.
        from lamport import machine_draft  # noqa: PLC0415

        text = machine_draft.draft(name, f"machines/{name}.yaml", by="lamport vendor init")
        write(f"machines/{name}.yaml", text)
    return written


def leak_warnings(inputs: Iterable[str | Path | None],
                  outputs: Iterable[str | Path | None]) -> list[str]:  # fmt: skip
    """Warnings for outputs written outside the private workspace of any private input."""
    roots = {r for i in inputs if i is not None and (r := private_root(i)) is not None}
    if not roots:
        return []
    out = []
    for o in outputs:
        if o is None:
            continue
        here = private_root(Path(o).parent if not Path(o).exists() else o)
        if here not in roots:
            out.append(
                f"{o} is written outside the private workspace {sorted(roots)[0]}, but it is "
                "derived from files in it; keep it private"
            )
    return out


def tracked_private(paths: Iterable[str], repo: str | Path) -> list[str]:
    """Of the repository-relative ``paths``, those that are a marker or lie in a marked
    directory (in the working tree of ``repo``)."""
    base = Path(repo).resolve()
    bad = []
    for rel in paths:
        p = base / rel
        if p.name == MARKER or any(
            (d / MARKER).is_file() for d in p.parents if base in (d, *d.parents)
        ):
            bad.append(rel)
    return bad
