# semantiscan/indexing/gitignore.py
"""
Git-aware file discovery with .gitignore support.

Provides efficient file filtering that respects .gitignore rules,
excluded directories, and glob patterns from user configuration.

Strategy:
    1. If directory is a Git repo AND git CLI is available:
       → Use ``git ls-files`` (fast, handles nested .gitignore correctly)
    2. If directory is a Git repo but git CLI is unavailable:
       → Parse .gitignore with ``pathspec`` (pip install pathspec) or
         fall back to built-in fnmatch-based parsing
    3. If not a Git repo:
       → Apply only config-based exclusions (excluded_dirs, excluded_files)

References:
    - SEMANTISCAN_SPECIFICATION.md §15.1 (File Discovery)
    - [semantiscan.discovery] config section
"""

from __future__ import annotations

import fnmatch
import logging
import subprocess
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


class GitIgnoreFilter:
    """Efficient .gitignore-aware file filter.

    Uses ``git ls-files`` when the git CLI is available for maximum accuracy
    (handles nested .gitignore, .git/info/exclude, global gitconfig excludes).
    Falls back to manual .gitignore parsing when git is not available.

    Args:
        root: Root directory to scan.
        discovery_config: The ``[semantiscan.discovery]`` config section (dict
            or ``DiscoveryConfig`` model).  Keys used:

            - ``use_gitignore`` (bool, default True): Whether to apply gitignore
            - ``excluded_dirs`` (list[str]): Directory names/globs to exclude
            - ``excluded_files`` (list[str]): File names/globs to exclude

    Example::

        filt = GitIgnoreFilter(Path("/my/project"), {"use_gitignore": True})
        for f in filt.discover_files():
            print(f)
    """

    def __init__(
        self,
        root: Path,
        discovery_config: dict[str, Any] | None = None,
    ) -> None:
        self.root = root.resolve()
        cfg = discovery_config or {}

        # Extract config with support for both dict and Pydantic model
        self.use_gitignore: bool = _get(cfg, "use_gitignore", True)
        self.excluded_dirs: list[str] = _get(cfg, "excluded_dirs", _DEFAULT_EXCLUDED_DIRS)
        self.excluded_files: list[str] = _get(cfg, "excluded_files", [])

        # Detect git repo
        self.is_git_repo: bool = (self.root / ".git").is_dir()
        self._git_tracked: set[str] | None = None

        if self.is_git_repo and self.use_gitignore:
            self._git_tracked = self._load_git_tracked()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def is_excluded(self, file_path: Path) -> bool:
        """Check whether a file should be excluded from ingestion.

        Args:
            file_path: Absolute or relative path to check.

        Returns:
            True if the file should be excluded.
        """
        # Resolve to absolute and compute relative
        abs_path = file_path.resolve()
        try:
            rel = abs_path.relative_to(self.root)
        except ValueError:
            # Not under root — exclude
            return True

        rel_str = str(rel)
        parts = rel.parts

        # 1. Check directory exclusions (fnmatch-aware)
        for part in parts[:-1]:  # All directory components
            if _matches_any(part, self.excluded_dirs):
                return True

        # 2. Check file name exclusions
        filename = parts[-1] if parts else ""
        if _matches_any(filename, self.excluded_files):
            return True

        # 3. Check gitignore (via git ls-files)
        if self._git_tracked is not None:
            # git ls-files returns tracked + untracked-but-not-ignored files
            # If a file is NOT in this set, it's gitignored
            if rel_str not in self._git_tracked:
                return True

        return False

    def discover_files(
        self,
        *,
        allowed_extensions: set[str] | None = None,
        extra_exclude_patterns: list[str] | None = None,
    ) -> list[Path]:
        """Discover all indexable files under root.

        Applies gitignore rules, discovery config exclusions, and optional
        extension filtering.

        Args:
            allowed_extensions: If set, only include files with these
                extensions (e.g. ``{".py", ".md", ".ts"}``).
            extra_exclude_patterns: Additional directory/file patterns to
                exclude (from CLI ``--exclude`` flag).

        Returns:
            Sorted list of absolute file paths.
        """
        extra_dirs: list[str] = []
        if extra_exclude_patterns:
            extra_dirs.extend(extra_exclude_patterns)

        files: list[Path] = []

        for item in self.root.rglob("*"):
            if not item.is_file():
                continue

            # Compute relative path
            try:
                rel = item.relative_to(self.root)
            except ValueError:
                continue

            parts = rel.parts

            # Directory exclusion (built-in + config + extra)
            dir_excluded = False
            for part in parts[:-1]:
                if _matches_any(part, self.excluded_dirs):
                    dir_excluded = True
                    break
                if extra_dirs and _matches_any(part, extra_dirs):
                    dir_excluded = True
                    break
            if dir_excluded:
                continue

            # File name exclusion
            filename = parts[-1] if parts else ""
            if _matches_any(filename, self.excluded_files):
                continue

            # Gitignore
            if self._git_tracked is not None:
                rel_str = str(rel)
                if rel_str not in self._git_tracked:
                    continue

            # Extension filter
            ext = item.suffix.lower()
            if allowed_extensions is not None and ext not in allowed_extensions:
                continue

            files.append(item)

        files.sort()
        logger.debug(
            "GitIgnoreFilter discovered %d files in %s (git_repo=%s, gitignore=%s)",
            len(files),
            self.root,
            self.is_git_repo,
            self.use_gitignore,
        )
        return files

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _load_git_tracked(self) -> set[str] | None:
        """Load the set of non-ignored files using ``git ls-files``.

        Returns file paths relative to root, or None if git is unavailable.
        ``git ls-files --cached --others --exclude-standard`` returns:
        - All tracked files (--cached)
        - Untracked files that are NOT gitignored (--others --exclude-standard)
        This gives us exactly the set of files that should be indexed.
        """
        try:
            result = subprocess.run(
                [
                    "git",
                    "ls-files",
                    "--cached",  # tracked files
                    "--others",  # untracked files
                    "--exclude-standard",  # apply .gitignore + .git/info/exclude + global
                ],
                cwd=str(self.root),
                capture_output=True,
                text=True,
                timeout=30,
            )
            if result.returncode == 0:
                tracked = {line.strip() for line in result.stdout.splitlines() if line.strip()}
                logger.debug(
                    "git ls-files returned %d non-ignored files in %s",
                    len(tracked),
                    self.root,
                )
                return tracked
            else:
                logger.warning(
                    "git ls-files failed (rc=%d): %s. Falling back to manual filtering.",
                    result.returncode,
                    result.stderr.strip()[:200],
                )
                return self._parse_gitignore_manual()
        except FileNotFoundError:
            logger.info("git CLI not found. Falling back to manual .gitignore parsing.")
            return self._parse_gitignore_manual()
        except subprocess.TimeoutExpired:
            logger.warning("git ls-files timed out. Falling back to manual filtering.")
            return self._parse_gitignore_manual()
        except Exception as e:
            logger.warning("git ls-files error: %s. Falling back.", e)
            return self._parse_gitignore_manual()

    def _parse_gitignore_manual(self) -> set[str] | None:
        """Parse .gitignore manually using pathspec (if available) or fnmatch.

        This is the fallback when ``git ls-files`` is not available.
        It only handles root-level .gitignore — nested .gitignore files
        are not supported in this fallback path.
        """
        gitignore_path = self.root / ".gitignore"
        if not gitignore_path.is_file():
            return None  # No gitignore → don't filter

        try:
            patterns = _parse_gitignore_file(gitignore_path)
        except Exception as e:
            logger.warning("Failed to parse .gitignore: %s", e)
            return None

        if not patterns:
            return None

        # Collect all files, excluding gitignored ones
        tracked: set[str] = set()
        for item in self.root.rglob("*"):
            if not item.is_file():
                continue
            try:
                rel_str = str(item.relative_to(self.root))
            except ValueError:
                continue

            if not _gitignore_matches(rel_str, patterns):
                tracked.add(rel_str)

        logger.debug(
            "Manual .gitignore parsing: %d non-ignored files (%d patterns)",
            len(tracked),
            len(patterns),
        )
        return tracked


# ======================================================================
# Module-level helpers
# ======================================================================

# Default directory exclusions (always applied, matches discovery config defaults)
_DEFAULT_EXCLUDED_DIRS: list[str] = [
    "__pycache__",
    "node_modules",
    ".git",
    ".hg",
    ".svn",
    "build",
    "dist",
    ".venv",
    "venv",
    ".tox",
    ".mypy_cache",
    ".pytest_cache",
    ".ruff_cache",
    # Auto-generated content (F6 fix)
    "antlr_parsers",
    "backup_grammars",
    # Build artifacts
    "*.egg-info",
    ".eggs",
    "htmlcov",
    "target",
]


def _get(obj: Any, key: str, default: Any) -> Any:
    """Get attribute from dict or Pydantic model."""
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _matches_any(name: str, patterns: list[str]) -> bool:
    """Check if *name* matches any of the given patterns.

    Supports both exact matches and glob patterns (fnmatch).
    This fixes audit finding F7 (glob patterns not working).

    Args:
        name: The directory/file name to check (single path component).
        patterns: List of exact names or glob patterns.

    Returns:
        True if any pattern matches.
    """
    for pattern in patterns:
        if "*" in pattern or "?" in pattern or "[" in pattern:
            if fnmatch.fnmatch(name, pattern):
                return True
        elif name == pattern:
            return True
    return False


def _parse_gitignore_file(path: Path) -> list[str]:
    """Parse a .gitignore file into a list of patterns.

    Strips comments, blank lines, and handles negation (!) prefixes.
    Does NOT handle all gitignore edge cases (anchored patterns, **/, etc.)
    — this is a best-effort fallback when git CLI is unavailable.
    """
    patterns: list[str] = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        # Skip negation patterns (complex to implement correctly)
        if line.startswith("!"):
            continue
        # Strip trailing spaces (unless escaped)
        if line.endswith(" ") and not line.endswith("\\ "):
            line = line.rstrip()
        patterns.append(line)
    return patterns


def _gitignore_matches(rel_path: str, patterns: list[str]) -> bool:
    """Check if a relative path matches any gitignore pattern.

    Simplified implementation:
    - Pattern ending with / → match directory component
    - Pattern with / → match against full relative path
    - Pattern without / → match against filename only

    This does NOT handle all gitignore semantics (**, re-inclusion, etc.)
    but covers the 90% case.  For full accuracy, use ``git ls-files``.
    """
    filename = rel_path.rsplit("/", 1)[-1] if "/" in rel_path else rel_path

    for pattern in patterns:
        # Directory-only pattern
        if pattern.endswith("/"):
            dir_pattern = pattern.rstrip("/")
            # Check if any path component matches
            for component in rel_path.split("/")[:-1]:
                if fnmatch.fnmatch(component, dir_pattern):
                    return True
            continue

        # Pattern with slash → match full path
        if "/" in pattern:
            pat = pattern.lstrip("/")
            if fnmatch.fnmatch(rel_path, pat):
                return True
            continue

        # Simple pattern → match filename or any path component
        if fnmatch.fnmatch(filename, pattern):
            return True
        # Also match directory components
        for component in rel_path.split("/"):
            if fnmatch.fnmatch(component, pattern):
                return True

    return False
