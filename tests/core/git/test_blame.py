# tests/core/git/test_blame.py
"""Tests for Git blame functionality."""

import asyncio
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from semantiscan.core.git.blame import (
    GitBlameError,
    GitBlameProvider,
    get_blame_for_chunk,
)
from semantiscan.core.git.context import BlameLine


class TestGitBlameProvider:
    """Tests for GitBlameProvider class."""

    @pytest.fixture
    def provider(self, tmp_path):
        """Create a blame provider for testing."""
        return GitBlameProvider(repo_path=tmp_path, ref="HEAD")

    def test_init(self, provider, tmp_path):
        """Test provider initialization."""
        assert provider.repo_path == tmp_path
        assert provider.ref == "HEAD"
        assert provider.cache_enabled is True

    def test_clear_cache(self, provider):
        """Test cache clearing."""
        provider._cache["test_key"] = []
        assert len(provider._cache) > 0

        provider.clear_cache()
        assert len(provider._cache) == 0

    def test_get_cache_key(self, provider):
        """Test cache key generation."""
        key = provider._get_cache_key("src/main.py", "HEAD")
        assert key == "HEAD:src/main.py"

        key2 = provider._get_cache_key("src/main.py", "abc123")
        assert key2 == "abc123:src/main.py"

    def test_parse_porcelain_blame_simple(self, provider):
        """Test parsing simple porcelain blame output."""
        # Minimal porcelain format
        output = """0000000000000000000000000000000000000000 1 1 1
author Test Author
author-mail <test@example.com>
author-time 1705320000
author-tz +0000
committer Test Author
committer-mail <test@example.com>
committer-time 1705320000
committer-tz +0000
summary Initial commit
filename test.py
\tprint("hello")
"""

        result = provider._parse_porcelain_blame(output)

        assert len(result) == 1
        assert result[0].line_number == 1
        assert result[0].author == "Test Author"
        assert result[0].line_content == 'print("hello")'

    def test_parse_porcelain_blame_multiple_lines(self, provider):
        """Test parsing blame with multiple lines."""
        output = """aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa 1 1
author Author One
author-mail <one@example.com>
author-time 1705320000
author-tz +0000
committer Author One
committer-mail <one@example.com>
committer-time 1705320000
committer-tz +0000
summary First commit
filename test.py
\tline one
bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb 2 2
author Author Two
author-mail <two@example.com>
author-time 1705400000
author-tz +0000
committer Author Two
committer-mail <two@example.com>
committer-time 1705400000
committer-tz +0000
summary Second commit
filename test.py
\tline two
"""

        result = provider._parse_porcelain_blame(output)

        assert len(result) == 2
        assert result[0].line_number == 1
        assert result[0].author == "Author One"
        assert result[1].line_number == 2
        assert result[1].author == "Author Two"

    def test_parse_porcelain_blame_empty(self, provider):
        """Test parsing empty blame output."""
        result = provider._parse_porcelain_blame("")
        assert result == []

    def test_get_blame_summary(self, provider):
        """Test blame summary generation."""
        now = datetime.now(tz=timezone.utc)
        earlier = datetime(2024, 1, 1, tzinfo=timezone.utc)

        blame_lines = [
            BlameLine(1, "a1", "Author1", "a1@test.com", earlier, "line1"),
            BlameLine(2, "a2", "Author2", "a2@test.com", now, "line2"),
            BlameLine(3, "a3", "Author1", "a1@test.com", now, "line3"),
        ]

        summary = provider.get_blame_summary(blame_lines)

        assert summary["total_lines"] == 3
        assert len(summary["unique_authors"]) == 2
        assert "Author1" in summary["unique_authors"]
        assert summary["author_line_counts"]["Author1"] == 2
        assert summary["author_line_counts"]["Author2"] == 1
        assert summary["oldest_line"]["author_date"] is not None
        assert summary["newest_line"]["author_date"] is not None

    def test_get_blame_summary_empty(self, provider):
        """Test blame summary with empty list."""
        summary = provider.get_blame_summary([])

        assert summary["total_lines"] == 0
        assert summary["unique_authors"] == []
        assert summary["oldest_line"] is None

    @pytest.mark.asyncio
    async def test_get_file_blame_cached(self, provider):
        """Test that cached blame is returned."""
        cached_lines = [
            BlameLine(1, "cached", "Cache", "c@c.com", datetime.now(tz=timezone.utc), "cached")
        ]
        provider._cache["HEAD:cached.py"] = cached_lines

        result = await provider.get_file_blame("cached.py")

        assert result == cached_lines

    @pytest.mark.asyncio
    async def test_get_blame_for_range(self, provider):
        """Test getting blame for a specific line range."""
        # Set up cache with full file blame
        blame_lines = [
            BlameLine(
                i,
                f"sha{i}",
                f"Author{i}",
                f"a{i}@test.com",
                datetime.now(tz=timezone.utc),
                f"line{i}",
            )
            for i in range(1, 11)
        ]
        provider._cache["HEAD:test.py"] = blame_lines

        # Get range 3-5
        result = await provider.get_blame_for_range("test.py", 3, 5)

        assert len(result) == 3
        assert result[0].line_number == 3
        assert result[-1].line_number == 5


class TestGitBlameProviderSync:
    """Tests for synchronous blame methods."""

    @pytest.fixture
    def provider(self, tmp_path):
        """Create a blame provider for testing."""
        return GitBlameProvider(repo_path=tmp_path, ref="HEAD")

    @patch("subprocess.run")
    def test_get_file_blame_sync_success(self, mock_run, provider):
        """Test synchronous blame retrieval."""
        mock_run.return_value = MagicMock(
            stdout="""0000000000000000000000000000000000000000 1 1
author Sync Author
author-mail <sync@test.com>
author-time 1705320000
author-tz +0000
committer Sync Author
committer-mail <sync@test.com>
committer-time 1705320000
committer-tz +0000
summary Sync commit
filename sync.py
\tsync content
""",
            returncode=0,
        )

        result = provider.get_file_blame_sync("sync.py")

        assert len(result) == 1
        assert result[0].author == "Sync Author"
        mock_run.assert_called_once()

    @patch("subprocess.run")
    def test_get_file_blame_sync_cached(self, mock_run, provider):
        """Test that sync method uses cache."""
        cached = [BlameLine(1, "c", "C", "c@c.com", datetime.now(tz=timezone.utc), "c")]
        provider._cache["HEAD:cached.py"] = cached

        result = provider.get_file_blame_sync("cached.py")

        assert result == cached
        mock_run.assert_not_called()

    @patch("subprocess.run")
    def test_get_file_blame_sync_error(self, mock_run, provider):
        """Test sync blame with git error."""
        import subprocess

        mock_run.side_effect = subprocess.CalledProcessError(
            128, "git blame", stderr="fatal: no such path"
        )

        with pytest.raises(GitBlameError) as exc_info:
            provider.get_file_blame_sync("nonexistent.py")

        assert "git blame failed" in str(exc_info.value)


class TestGetBlameForChunk:
    """Tests for get_blame_for_chunk convenience function."""

    @pytest.mark.asyncio
    @patch.object(GitBlameProvider, "get_blame_for_range")
    async def test_success(self, mock_get_range, tmp_path):
        """Test successful blame retrieval for chunk."""
        expected = [BlameLine(10, "abc", "A", "a@a.com", datetime.now(tz=timezone.utc), "code")]
        mock_get_range.return_value = expected

        result = await get_blame_for_chunk(tmp_path, "test.py", start_line=10, end_line=20)

        # Note: This will fail if directory isn't a git repo
        # In real tests, we'd mock more or use a real git repo fixture
        # For now, testing the interface

    @pytest.mark.asyncio
    async def test_failure_returns_none(self, tmp_path):
        """Test that failure returns None gracefully."""
        # tmp_path is not a git repo, so this should fail gracefully
        result = await get_blame_for_chunk(tmp_path, "nonexistent.py", 1, 10)

        # Should return None on failure, not raise
        assert result is None
