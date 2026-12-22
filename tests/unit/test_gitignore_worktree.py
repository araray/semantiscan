"""Exercise literal Git candidates and scoped discovery in real worktrees."""

import os
import shutil
import subprocess
from pathlib import Path
from unittest.mock import patch

import pytest

from semantiscan.indexing.gitignore import GitIgnoreFilter


def _git(root: Path, *args: str) -> None:
    subprocess.run(
        ["git", "-C", str(root), "-c", "user.name=Fixture", "-c", "user.email=fixture@example.invalid",
         "-c", "core.hooksPath=/dev/null", *args],
        check=True, capture_output=True,
    )


@pytest.fixture
def repository(tmp_path, monkeypatch):
    if shutil.which("git") is None:
        pytest.skip("Git CLI unavailable")
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    root = tmp_path / "origin"
    root.mkdir()
    _git(root, "init", "-q")
    (root / "seed.py").write_text("value = 1\n", encoding="utf-8")
    (root / ".gitignore").write_text("generated/\nhidden.py\n", encoding="utf-8")
    _git(root, "add", ".")
    _git(root, "commit", "-qm", "Seed discovery fixture")
    return root


def test_git_round_trips_literal_names_and_skips_deleted_candidates(repository):
    names = ["leading edge.py", "  leading.py", "駒.py"]
    if os.name != "nt":
        names += ["with\ttab.py", "two\nlines.py", "trailing.py "]
    for name in names:
        (repository / name).touch()
    _git(repository, "add", "--", *names)
    (repository / "seed.py").unlink()

    discovered = GitIgnoreFilter(repository).discover_files()
    assert discovered == sorted(repository / name for name in [".gitignore", *names])


def test_nested_linked_worktree_obeys_the_parent_ignore_rules(repository, tmp_path):
    linked = tmp_path / "linked"
    _git(repository, "worktree", "add", "--detach", "-q", str(linked), "HEAD")
    scoped = linked / "pkg"
    scoped.mkdir()
    (scoped / "fresh.py").touch()
    (scoped / "hidden.py").touch()

    scan = GitIgnoreFilter(scoped)
    assert scan.is_git_repo
    assert scan.discover_files(allowed_extensions={".py"}) == [scoped / "fresh.py"]
    assert not scan.is_excluded(Path("fresh.py"))
    assert scan.is_excluded(Path("hidden.py"))
    assert scan.is_excluded(linked / "seed.py")


def test_git_candidates_obey_cli_exclusions_without_a_recursive_walk(repository):
    (repository / "generated").mkdir()
    (repository / "generated" / "parser.py").touch()
    (repository / "local_scratch.py").touch()

    with patch.object(Path, "rglob", side_effect=AssertionError("Git already provided the candidates")):
        scan = GitIgnoreFilter(repository)
        assert scan.discover_files(allowed_extensions={".py"}, extra_exclude_patterns=["*_scratch.py"]) == [
            repository / "seed.py",
        ]
