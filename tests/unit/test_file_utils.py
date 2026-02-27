# tests/unit/test_file_utils.py
"""
Unit tests for ``semantiscan.utils.file_utils``.

Covers:
- ``_matches_any_glob``: glob pattern matching helper
- ``discover_files``: recursive file discovery with exclusions, hidden-file
  filtering, binary detection, and optional .gitignore support

References:
    - SEMANTISCAN_AUDIT_REPORT.md, IP-AUDIT-0006
"""

from __future__ import annotations

import os
import textwrap
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from semantiscan.utils.file_utils import (
    GITIGNORE_PARSER_AVAILABLE,
    _matches_any_glob,
    discover_files,
)

# =========================================================================
# _matches_any_glob
# =========================================================================


class TestMatchesAnyGlob:
    """Tests for the ``_matches_any_glob`` helper function."""

    def test_empty_patterns_returns_false(self):
        """No patterns → always False."""
        assert _matches_any_glob("anything", []) is False

    def test_none_like_falsy_returns_false(self):
        """Falsy pattern list → False."""
        assert _matches_any_glob("anything", []) is False

    def test_exact_match(self):
        """Exact name match works."""
        assert _matches_any_glob("__pycache__", ["__pycache__"]) is True

    def test_glob_star(self):
        """Wildcard ``*`` matches."""
        assert _matches_any_glob("setup.py", ["*.py"]) is True
        assert _matches_any_glob("setup.py", ["*.txt"]) is False

    def test_glob_question_mark(self):
        """Single-char wildcard ``?`` works."""
        assert _matches_any_glob("a1", ["a?"]) is True
        assert _matches_any_glob("abc", ["a?"]) is False

    def test_multiple_patterns(self):
        """Match succeeds if *any* pattern matches."""
        patterns = ["*.pyc", "*.pyo", "__pycache__"]
        assert _matches_any_glob("foo.pyc", patterns) is True
        assert _matches_any_glob("__pycache__", patterns) is True
        assert _matches_any_glob("foo.py", patterns) is False

    def test_no_match_returns_false(self):
        """Non-matching name returns False."""
        assert _matches_any_glob("README.md", ["*.py", "*.txt"]) is False

    def test_case_sensitivity(self):
        """fnmatch is case-sensitive on Unix."""
        # On Unix, fnmatch is case-sensitive
        if os.name != "nt":
            assert _matches_any_glob("Makefile", ["makefile"]) is False


# =========================================================================
# discover_files — directory exclusion
# =========================================================================


class TestDiscoverFilesDirectoryExclusion:
    """Test directory-level filtering in ``discover_files``."""

    def test_excludes_default_dirs(self, tmp_path: Path):
        """Default excluded dirs (__pycache__, node_modules, .git, etc.) are skipped."""
        (tmp_path / "__pycache__").mkdir()
        (tmp_path / "__pycache__" / "cached.pyc").write_text("cache")
        (tmp_path / "node_modules").mkdir()
        (tmp_path / "node_modules" / "pkg.js").write_text("js")
        (tmp_path / "src").mkdir()
        (tmp_path / "src" / "main.py").write_text("code")

        results = list(discover_files(str(tmp_path), use_gitignore=False))
        names = [Path(r).name for r in results]

        assert "main.py" in names
        assert "cached.pyc" not in names
        assert "pkg.js" not in names

    def test_custom_excluded_dirs(self, tmp_path: Path):
        """Custom excluded_dirs list replaces the defaults."""
        (tmp_path / "keep").mkdir()
        (tmp_path / "keep" / "a.txt").write_text("a")
        (tmp_path / "skip_me").mkdir()
        (tmp_path / "skip_me" / "b.txt").write_text("b")

        results = list(
            discover_files(
                str(tmp_path),
                excluded_dirs=["skip_me"],
                use_gitignore=False,
            )
        )
        names = [Path(r).name for r in results]

        assert "a.txt" in names
        assert "b.txt" not in names

    def test_hidden_dirs_excluded(self, tmp_path: Path):
        """Directories starting with ``.`` are excluded."""
        (tmp_path / ".hidden_dir").mkdir()
        (tmp_path / ".hidden_dir" / "secret.txt").write_text("secret")
        (tmp_path / "visible").mkdir()
        (tmp_path / "visible" / "public.txt").write_text("public")

        results = list(
            discover_files(
                str(tmp_path),
                excluded_dirs=[],
                use_gitignore=False,
            )
        )
        names = [Path(r).name for r in results]

        assert "public.txt" in names
        assert "secret.txt" not in names

    def test_glob_pattern_dir_exclusion(self, tmp_path: Path):
        """Glob patterns work for directory exclusion (e.g., ``build*``)."""
        (tmp_path / "build_out").mkdir()
        (tmp_path / "build_out" / "artifact.bin").write_bytes(b"text content")
        (tmp_path / "src").mkdir()
        (tmp_path / "src" / "code.py").write_text("code")

        results = list(
            discover_files(
                str(tmp_path),
                excluded_dirs=["build*"],
                use_gitignore=False,
            )
        )
        names = [Path(r).name for r in results]

        assert "code.py" in names
        assert "artifact.bin" not in names


# =========================================================================
# discover_files — file exclusion and filtering
# =========================================================================


class TestDiscoverFilesFileExclusion:
    """Test file-level filtering in ``discover_files``."""

    def test_excludes_file_patterns(self, tmp_path: Path):
        """Explicit file exclusion patterns work."""
        (tmp_path / "keep.py").write_text("keep")
        (tmp_path / "skip.log").write_text("skip")

        results = list(
            discover_files(
                str(tmp_path),
                excluded_dirs=[],
                excluded_files=["*.log"],
                use_gitignore=False,
            )
        )
        names = [Path(r).name for r in results]

        assert "keep.py" in names
        assert "skip.log" not in names

    def test_hidden_files_excluded(self, tmp_path: Path):
        """Files starting with ``.`` are excluded."""
        (tmp_path / ".hidden").write_text("hidden")
        (tmp_path / "visible.txt").write_text("visible")

        results = list(
            discover_files(
                str(tmp_path),
                excluded_dirs=[],
                use_gitignore=False,
            )
        )
        names = [Path(r).name for r in results]

        assert "visible.txt" in names
        assert ".hidden" not in names

    def test_binary_files_skipped(self, tmp_path: Path):
        """Files containing null bytes in the first 1024 bytes are skipped."""
        (tmp_path / "text.py").write_text("hello world")
        (tmp_path / "binary.dat").write_bytes(b"some\x00binary\x00data")

        results = list(
            discover_files(
                str(tmp_path),
                excluded_dirs=[],
                use_gitignore=False,
            )
        )
        names = [Path(r).name for r in results]

        assert "text.py" in names
        assert "binary.dat" not in names

    def test_yields_absolute_paths(self, tmp_path: Path):
        """discover_files yields absolute path strings."""
        (tmp_path / "file.txt").write_text("content")

        results = list(discover_files(str(tmp_path), excluded_dirs=[], use_gitignore=False))

        assert len(results) == 1
        assert os.path.isabs(results[0])

    def test_non_directory_returns_empty(self, tmp_path: Path):
        """Passing a file (not dir) as start_path yields nothing."""
        f = tmp_path / "file.txt"
        f.write_text("x")

        results = list(discover_files(str(f), use_gitignore=False))
        assert results == []


# =========================================================================
# discover_files — gitignore integration
# =========================================================================


class TestDiscoverFilesGitignore:
    """Test .gitignore integration in ``discover_files``."""

    @pytest.mark.skipif(
        not GITIGNORE_PARSER_AVAILABLE,
        reason="gitignore-parser not installed",
    )
    def test_gitignore_excludes_files(self, tmp_path: Path):
        """Files matching .gitignore patterns are excluded."""
        (tmp_path / ".gitignore").write_text("*.log\nbuild/\n")
        (tmp_path / "app.py").write_text("code")
        (tmp_path / "debug.log").write_text("log")
        (tmp_path / "build").mkdir()
        (tmp_path / "build" / "out.js").write_text("js")

        results = list(discover_files(str(tmp_path), excluded_dirs=[], use_gitignore=True))
        names = [Path(r).name for r in results]

        assert "app.py" in names
        assert "debug.log" not in names
        assert "out.js" not in names

    def test_gitignore_disabled(self, tmp_path: Path):
        """When use_gitignore=False, .gitignore is ignored."""
        (tmp_path / ".gitignore").write_text("*.log\n")
        (tmp_path / "keep.log").write_text("log")

        results = list(discover_files(str(tmp_path), excluded_dirs=[], use_gitignore=False))
        names = [Path(r).name for r in results]

        assert "keep.log" in names

    def test_no_gitignore_file_still_works(self, tmp_path: Path):
        """No .gitignore present — discovery proceeds normally."""
        (tmp_path / "file.txt").write_text("x")

        results = list(discover_files(str(tmp_path), excluded_dirs=[], use_gitignore=True))
        names = [Path(r).name for r in results]

        assert "file.txt" in names


# =========================================================================
# discover_files — edge cases
# =========================================================================


class TestDiscoverFilesEdgeCases:
    """Edge cases for ``discover_files``."""

    def test_empty_directory(self, tmp_path: Path):
        """Empty directory yields nothing."""
        results = list(discover_files(str(tmp_path), excluded_dirs=[], use_gitignore=False))
        assert results == []

    def test_deeply_nested(self, tmp_path: Path):
        """Files in nested directories are discovered."""
        deep = tmp_path / "a" / "b" / "c"
        deep.mkdir(parents=True)
        (deep / "deep.txt").write_text("deep")

        results = list(discover_files(str(tmp_path), excluded_dirs=[], use_gitignore=False))
        names = [Path(r).name for r in results]
        assert "deep.txt" in names

    def test_unreadable_file_skipped(self, tmp_path: Path):
        """Unreadable files are skipped with a warning, not crashing."""
        f = tmp_path / "noperm.txt"
        f.write_text("content")
        # Make unreadable (only effective on non-root Unix)
        if os.name != "nt" and os.getuid() != 0:
            f.chmod(0o000)
            try:
                results = list(discover_files(str(tmp_path), excluded_dirs=[], use_gitignore=False))
                # Should not crash; file simply skipped
                names = [Path(r).name for r in results]
                assert "noperm.txt" not in names
            finally:
                f.chmod(0o644)

    def test_symlink_to_nonexistent_skipped(self, tmp_path: Path):
        """Symlinks to nonexistent targets are skipped."""
        link = tmp_path / "broken_link"
        link.symlink_to(tmp_path / "nonexistent_target")

        results = list(discover_files(str(tmp_path), excluded_dirs=[], use_gitignore=False))
        names = [Path(r).name for r in results]
        assert "broken_link" not in names
