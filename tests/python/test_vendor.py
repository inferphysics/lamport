"""Private vendor workspaces: layout, refusal inside the public repository, leak warnings, and
the public-repository guards (tracked files, pre-commit hook)."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest
from lamport import vendor
from lamport.cli import main

ROOT = Path(__file__).resolve().parents[2]
TEMPLATE = ROOT / "machines" / "fractile-like.yaml"
MODEL = ROOT / "models" / "llama-3.1-8b"


def _fake_public_clone(path: Path) -> Path:
    (path / ".git").mkdir(parents=True)
    (path / ".git" / "config").write_text(
        '[remote "origin"]\n\turl = https://github.com/inferphysics/lamport.git\n', encoding="utf-8"
    )
    return path


def test_init_creates_the_layout(tmp_path: Path) -> None:
    ws = tmp_path / "acme"
    written = vendor.init(ws, "acme-x1", TEMPLATE)
    rel = {f.relative_to(ws).as_posix() for f in written}
    assert rel == {".lamport-private", "README.md", "prices/acme-x1.yaml", "machines/acme-x1.yaml"}
    assert (ws / "calibration").is_dir() and (ws / "results").is_dir()
    assert "name: acme-x1" in (ws / "machines" / "acme-x1.yaml").read_text(encoding="utf-8")
    assert main(["check", str(ws / "machines" / "acme-x1.yaml")]) == 0
    assert vendor.private_root(ws / "results" / "x.json") == ws.resolve()
    assert vendor.init(ws, "acme-x1", TEMPLATE) == []  # idempotent: nothing overwritten


def test_init_without_template_writes_a_schema_draft(tmp_path: Path) -> None:
    ws = tmp_path / "acme"
    written = vendor.init(ws, "acme-x1")
    rel = {f.relative_to(ws).as_posix() for f in written}
    assert rel == {".lamport-private", "README.md", "prices/acme-x1.yaml", "machines/acme-x1.yaml"}
    draft = ws / "machines" / "acme-x1.yaml"
    text = draft.read_text(encoding="utf-8")
    assert text.startswith("# Draft machine file 'acme-x1'")
    assert "by 'lamport vendor init'" in text.splitlines()[0]
    assert "name: acme-x1" in text and "lamport check machines/acme-x1.yaml" in text
    # No figures: the draft fails the check until it is filled in.
    assert main(["check", str(draft)]) == 1
    draft.write_text("edited\n", encoding="utf-8")
    assert vendor.init(ws, "acme-x1") == []  # idempotent: the vendor's edits are kept
    assert draft.read_text(encoding="utf-8") == "edited\n"


def test_init_refuses_unsafe_places(tmp_path: Path) -> None:
    clone = _fake_public_clone(tmp_path / "lamport")
    with pytest.raises(ValueError, match="public Lamport repository"):
        vendor.init(clone / "vendors" / "acme", "acme")
    busy = tmp_path / "busy"
    busy.mkdir()
    (busy / "file").write_text("x", encoding="utf-8")
    with pytest.raises(ValueError, match="isn't empty"):
        vendor.init(busy, "acme")
    with pytest.raises(ValueError, match="lowercase"):
        vendor.init(tmp_path / "x", "ACME X1")
    other = tmp_path / "other"
    (other / ".git").mkdir(parents=True)
    (other / ".git" / "config").write_text(
        '[remote "origin"]\n\turl = git@github.com:acme/private.git\n', encoding="utf-8"
    )
    assert vendor.init(other / "ws", "acme")  # a vendor's own repository is fine


def test_this_checkout_is_recognised_when_it_is_the_public_repo() -> None:
    config = ROOT / ".git" / "config"
    if not config.is_file() or "inferphysics/lamport" not in config.read_text(encoding="utf-8"):
        pytest.skip("not a clone of the public repository")
    assert vendor.public_repo_root(ROOT / "machines") == ROOT


def test_cli_init_and_leak_warning(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    ws = tmp_path / "acme"
    assert main(["vendor", "init", str(ws), "--name", "acme-x1", "--from", str(TEMPLATE)]) == 0
    assert "private workspace" in capsys.readouterr().out
    machine = ws / "machines" / "acme-x1.yaml"
    base = ["plan", "--model", str(MODEL), "--machine", str(machine), "--concurrency", "4",
            "--context", "1024"]  # fmt: skip
    assert main([*base, "-o", str(ws / "results" / "p.json")]) == 0
    assert "warning" not in capsys.readouterr().err
    outside = tmp_path / "public" / "p.json"
    outside.parent.mkdir()
    assert main([*base, "-o", str(outside)]) == 0
    err = capsys.readouterr().err
    assert "outside the private workspace" in err and str(outside) in err
    clone = _fake_public_clone(tmp_path / "lamport")
    assert main(["vendor", "init", str(clone / "acme"), "--name", "acme"]) == 2
    assert "public Lamport repository" in capsys.readouterr().err


def test_no_private_files_are_tracked() -> None:
    if shutil.which("git") is None or not (ROOT / ".git").exists():
        pytest.skip("needs a git checkout")
    files = subprocess.run(["git", "ls-files", "-z"], cwd=ROOT, capture_output=True, check=True)
    tracked = [f for f in files.stdout.decode("utf-8").split("\0") if f]
    assert tracked and vendor.tracked_private(tracked, ROOT) == []


@pytest.mark.skipif(shutil.which("git") is None, reason="needs git")
def test_pre_commit_hook_blocks_private_files(tmp_path: Path) -> None:
    """Installed as a real hook, so git runs it with its own shell, as on a developer's clone."""
    repo = tmp_path / "repo"
    repo.mkdir()

    def git(*a: str) -> subprocess.CompletedProcess[bytes]:
        ident = ["-c", "user.name=t", "-c", "user.email=t@example.invalid"]
        return subprocess.run(["git", *ident, *a], cwd=repo, capture_output=True, check=False)

    assert git("init", "-q").returncode == 0
    hooks = repo / ".git" / "hooks"
    hooks.mkdir(parents=True, exist_ok=True)
    shutil.copy(ROOT / "tools" / "hooks" / "pre-commit", hooks / "pre-commit")
    (hooks / "pre-commit").chmod(0o755)
    (repo / "public.txt").write_text("ok", encoding="utf-8")
    git("add", "public.txt")
    ok = git("commit", "-q", "-m", "public")
    assert ok.returncode == 0, ok.stderr
    vendor.init(repo / "vendors" / "acme", "acme", TEMPLATE)
    git("add", "vendors")
    bad = git("commit", "-q", "-m", "private")
    assert bad.returncode != 0
    assert b"vendors/acme/machines/acme.yaml" in bad.stderr
    assert b"private vendor workspace" in bad.stderr
