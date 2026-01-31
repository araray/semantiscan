# semantiscan/core/git/blame.py
"""
Git blame provider for line-level attribution.

Provides functionality to get blame information for files,
tracking which commit introduced each line of code.

Phase 8 Implementation - UNIFIED_IMPLEMENTATION_PLAN.md Section 10
"""

import asyncio
import logging
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from .context import BlameLine

logger = logging.getLogger(__name__)


class GitBlameError(Exception):
    """Exception raised for git blame operations."""

    pass


class GitBlameProvider:
    """
    Provides git blame information for files.

    Supports both synchronous and asynchronous blame operations,
    with caching for repeated queries on the same file.

    Usage:
        provider = GitBlameProvider(repo_path)

        # Get blame for entire file
        blame_lines = await provider.get_file_blame("src/main.py")

        # Get blame for specific line range
        blame_lines = await provider.get_blame_for_range(
            "src/main.py", start_line=10, end_line=20
        )
    """

    def __init__(
        self,
        repo_path: Path,
        ref: str = "HEAD",
        cache_enabled: bool = True,
    ):
        """
        Initialize the blame provider.

        Args:
            repo_path: Path to the Git repository root.
            ref: Git reference to use for blame (default: HEAD).
            cache_enabled: Whether to cache blame results.
        """
        self.repo_path = Path(repo_path)
        self.ref = ref
        self.cache_enabled = cache_enabled
        self._cache: Dict[str, List[BlameLine]] = {}

    def clear_cache(self) -> None:
        """Clear the blame cache."""
        self._cache.clear()
        logger.debug("Blame cache cleared")

    def _get_cache_key(self, file_path: str, ref: str) -> str:
        """Generate cache key for a file and ref."""
        return f"{ref}:{file_path}"

    async def get_file_blame(
        self,
        file_path: str,
        ref: Optional[str] = None,
    ) -> List[BlameLine]:
        """
        Get blame information for an entire file.

        Args:
            file_path: Relative path to the file within the repository.
            ref: Git reference (optional, defaults to instance ref).

        Returns:
            List of BlameLine objects, one per line.

        Raises:
            GitBlameError: If blame operation fails.
        """
        ref = ref or self.ref
        cache_key = self._get_cache_key(file_path, ref)

        # Check cache
        if self.cache_enabled and cache_key in self._cache:
            logger.debug(f"Cache hit for blame: {file_path}@{ref}")
            return self._cache[cache_key]

        # Run blame command asynchronously
        blame_lines = await self._run_blame_async(file_path, ref)

        # Cache result
        if self.cache_enabled:
            self._cache[cache_key] = blame_lines

        return blame_lines

    async def get_blame_for_range(
        self,
        file_path: str,
        start_line: int,
        end_line: int,
        ref: Optional[str] = None,
    ) -> List[BlameLine]:
        """
        Get blame information for a specific line range.

        Args:
            file_path: Relative path to the file.
            start_line: Start line number (1-indexed).
            end_line: End line number (1-indexed, inclusive).
            ref: Git reference (optional).

        Returns:
            List of BlameLine objects for the specified range.
        """
        ref = ref or self.ref

        # Get full blame and filter
        all_blame = await self.get_file_blame(file_path, ref)

        # Filter to requested range
        return [bl for bl in all_blame if start_line <= bl.line_number <= end_line]

    async def _run_blame_async(
        self,
        file_path: str,
        ref: str,
    ) -> List[BlameLine]:
        """
        Run git blame command asynchronously.

        Uses git blame porcelain format for reliable parsing.
        """
        cmd = [
            "git",
            "blame",
            "-p",  # Porcelain format for machine-readable output
            "--line-porcelain",  # Output porcelain format for each line
            ref,
            "--",
            file_path,
        ]

        logger.debug(f"Running blame: {' '.join(cmd)}")

        try:
            proc = await asyncio.create_subprocess_exec(
                *cmd,
                cwd=self.repo_path,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )

            stdout, stderr = await proc.communicate()

            if proc.returncode != 0:
                error_msg = stderr.decode("utf-8", errors="replace").strip()
                raise GitBlameError(f"git blame failed for {file_path}: {error_msg}")

            output = stdout.decode("utf-8", errors="replace")
            return self._parse_porcelain_blame(output)

        except FileNotFoundError:
            raise GitBlameError("git command not found")
        except Exception as e:
            if isinstance(e, GitBlameError):
                raise
            raise GitBlameError(f"Unexpected error running blame: {e}") from e

    def _parse_porcelain_blame(self, output: str) -> List[BlameLine]:
        """
        Parse git blame porcelain format output.

        Porcelain format structure:
        <sha> <orig_line> <final_line> [<num_lines>]
        author <name>
        author-mail <email>
        author-time <timestamp>
        author-tz <timezone>
        committer <name>
        committer-mail <email>
        committer-time <timestamp>
        committer-tz <timezone>
        summary <message>
        [previous <sha> <filename>]
        [filename <name>]
        \t<line content>
        """
        blame_lines: List[BlameLine] = []
        lines = output.split("\n")

        i = 0
        while i < len(lines):
            line = lines[i]

            # Skip empty lines
            if not line.strip():
                i += 1
                continue

            # Look for blame header line (sha + line numbers)
            header_match = re.match(r"^([0-9a-f]{40})\s+(\d+)\s+(\d+)", line)

            if not header_match:
                i += 1
                continue

            commit_sha = header_match.group(1)
            original_line = int(header_match.group(2))
            final_line = int(header_match.group(3))

            # Parse metadata fields
            author = "Unknown"
            author_email = ""
            author_time = 0
            line_content = ""

            i += 1
            while i < len(lines):
                metadata_line = lines[i]

                if metadata_line.startswith("\t"):
                    # Line content (starts with tab)
                    line_content = metadata_line[1:]  # Remove leading tab
                    i += 1
                    break
                elif metadata_line.startswith("author "):
                    author = metadata_line[7:]
                elif metadata_line.startswith("author-mail "):
                    # Remove angle brackets
                    author_email = metadata_line[12:].strip("<>")
                elif metadata_line.startswith("author-time "):
                    try:
                        author_time = int(metadata_line[12:])
                    except ValueError:
                        author_time = 0
                elif metadata_line.startswith("filename "):
                    pass  # We already know the filename
                elif metadata_line.startswith("summary "):
                    pass  # Skip summary, we have it in commit
                elif metadata_line.startswith("previous "):
                    pass  # Skip previous commit info
                elif metadata_line.startswith("boundary"):
                    pass  # Skip boundary marker

                i += 1

            # Create BlameLine
            author_date = (
                datetime.fromtimestamp(author_time, tz=timezone.utc)
                if author_time
                else datetime.now(tz=timezone.utc)
            )

            blame_line = BlameLine(
                line_number=final_line,
                commit_sha=commit_sha[:8],
                author=author,
                author_email=author_email,
                author_date=author_date,
                line_content=line_content,
                original_line_number=original_line if original_line != final_line else None,
            )

            blame_lines.append(blame_line)

        # Sort by line number
        blame_lines.sort(key=lambda bl: bl.line_number)

        logger.debug(f"Parsed {len(blame_lines)} blame lines")
        return blame_lines

    def get_file_blame_sync(
        self,
        file_path: str,
        ref: Optional[str] = None,
    ) -> List[BlameLine]:
        """
        Synchronous version of get_file_blame.

        For use in non-async contexts.
        """
        import subprocess

        ref = ref or self.ref
        cache_key = self._get_cache_key(file_path, ref)

        if self.cache_enabled and cache_key in self._cache:
            return self._cache[cache_key]

        cmd = [
            "git",
            "blame",
            "-p",
            "--line-porcelain",
            ref,
            "--",
            file_path,
        ]

        try:
            result = subprocess.run(
                cmd,
                cwd=self.repo_path,
                capture_output=True,
                text=True,
                check=True,
            )

            blame_lines = self._parse_porcelain_blame(result.stdout)

            if self.cache_enabled:
                self._cache[cache_key] = blame_lines

            return blame_lines

        except subprocess.CalledProcessError as e:
            raise GitBlameError(f"git blame failed: {e.stderr}")
        except FileNotFoundError:
            raise GitBlameError("git command not found")

    def get_blame_summary(
        self,
        blame_lines: List[BlameLine],
    ) -> Dict[str, any]:
        """
        Generate summary statistics from blame lines.

        Args:
            blame_lines: List of BlameLine objects.

        Returns:
            Dictionary with blame statistics.
        """
        if not blame_lines:
            return {
                "total_lines": 0,
                "unique_authors": [],
                "unique_commits": [],
                "author_line_counts": {},
                "oldest_line": None,
                "newest_line": None,
            }

        authors = {}
        commits = set()
        oldest_line = blame_lines[0]
        newest_line = blame_lines[0]

        for bl in blame_lines:
            # Count lines per author
            if bl.author not in authors:
                authors[bl.author] = 0
            authors[bl.author] += 1

            # Track unique commits
            commits.add(bl.commit_sha)

            # Track oldest/newest
            if bl.author_date < oldest_line.author_date:
                oldest_line = bl
            if bl.author_date > newest_line.author_date:
                newest_line = bl

        return {
            "total_lines": len(blame_lines),
            "unique_authors": list(authors.keys()),
            "unique_commits": list(commits),
            "author_line_counts": authors,
            "oldest_line": oldest_line.to_dict(),
            "newest_line": newest_line.to_dict(),
        }


async def get_blame_for_chunk(
    repo_path: Path,
    file_path: str,
    start_line: int,
    end_line: int,
    ref: str = "HEAD",
) -> Optional[List[BlameLine]]:
    """
    Convenience function to get blame for a chunk.

    Args:
        repo_path: Path to Git repository.
        file_path: Relative path to file.
        start_line: Start line (1-indexed).
        end_line: End line (1-indexed).
        ref: Git reference.

    Returns:
        List of BlameLine objects, or None if blame fails.
    """
    try:
        provider = GitBlameProvider(repo_path, ref=ref)
        return await provider.get_blame_for_range(file_path, start_line, end_line, ref)
    except GitBlameError as e:
        logger.warning(f"Failed to get blame for {file_path}: {e}")
        return None
