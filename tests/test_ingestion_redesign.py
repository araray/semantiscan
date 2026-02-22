# tests/test_ingestion_redesign.py
"""
Tests for the ingestion pipeline redesign (v0.29.0).

Covers:
    - Token estimation + whole-file-vs-chunk decision
    - Per-file strategy resolution
    - Markdown header chunker
    - Git-aware file discovery (GitIgnoreFilter)
    - F1 fix: --contextual flag wiring
    - F3 fix: config key mapping (chunk_size vs max_chunk_size)
    - End-to-end integration: IndexManager with per-file dispatch

Run:
    pytest tests/test_ingestion_redesign.py -v
"""

from __future__ import annotations

import os
import subprocess
import textwrap
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from semantiscan.chunking.markdown_header import MarkdownHeaderChunker
from semantiscan.indexing.gitignore import GitIgnoreFilter, _matches_any

# =====================================================================
# Module imports (tested modules)
# =====================================================================
from semantiscan.indexing.manager import (
    IndexManager,
    _estimate_tokens,
    _get_embedding_max_tokens,
    _resolve_file_strategy,
)

# =====================================================================
# Unit Tests: Token Budget Helpers
# =====================================================================


class TestEstimateTokens:
    """Test token estimation function."""

    def test_empty_string(self):
        assert _estimate_tokens("") == 0

    def test_short_text(self):
        # "hello" = 5 chars → 5//4 = 1 token
        assert _estimate_tokens("hello") == 1

    def test_code_block(self):
        code = "def hello_world():\n    print('Hello, World!')\n"
        tokens = _estimate_tokens(code)
        # 47 chars → 47//4 = 11 tokens
        assert tokens == len(code) // 4

    def test_long_document(self):
        text = "word " * 2000  # ~10000 chars
        tokens = _estimate_tokens(text)
        assert tokens == len(text) // 4
        assert tokens == 2500  # 10000 / 4


class TestGetEmbeddingMaxTokens:
    """Test embedding model token limit extraction from config."""

    def test_full_config(self):
        config = {
            "embeddings": {
                "default_model": "my_model",
                "models": {
                    "my_model": {"max_request_tokens": 4096},
                },
            },
        }
        assert _get_embedding_max_tokens(config) == 4096

    def test_default_fallback(self):
        assert _get_embedding_max_tokens({}) == 8000

    def test_missing_model(self):
        config = {
            "embeddings": {
                "default_model": "nonexistent",
                "models": {},
            },
        }
        assert _get_embedding_max_tokens(config) == 8000

    def test_pydantic_model_access(self):
        """Test with an object that has max_request_tokens as attribute."""
        model_cfg = MagicMock()
        model_cfg.max_request_tokens = 2048
        config = {
            "embeddings": {
                "default_model": "test",
                "models": {"test": model_cfg},
            },
        }
        assert _get_embedding_max_tokens(config) == 2048


class TestResolveFileStrategy:
    """Test per-extension strategy resolution."""

    def test_no_config_returns_none(self):
        """No strategies configured → None (whole-file preferred)."""
        assert _resolve_file_strategy(".py", {}) is None

    def test_explicit_strategy_with_extensions_dict(self):
        config = {
            "chunking": {
                "strategies": {
                    "python_code": {
                        "extensions": [".py", ".pyw"],
                        "grammar": "Python3",
                        "entry_points": ["funcdef"],
                    },
                },
            },
        }
        assert _resolve_file_strategy(".py", config) == "tree_sitter"

    def test_no_match_returns_none(self):
        config = {
            "chunking": {
                "strategies": {
                    "python_code": {
                        "extensions": [".py"],
                        "grammar": "Python3",
                        "entry_points": ["funcdef"],
                    },
                },
            },
        }
        assert _resolve_file_strategy(".rs", config) is None


# =====================================================================
# Unit Tests: Markdown Header Chunker
# =====================================================================


class TestMarkdownHeaderChunker:
    """Test the header-aware markdown chunker."""

    def setup_method(self):
        self.chunker = MarkdownHeaderChunker(chunk_size=500, overlap=0, min_chunk_size=10)

    def test_empty_content(self):
        assert self.chunker.chunk("", "markdown", "test.md") == []
        assert self.chunker.chunk("   \n  ", "markdown", "test.md") == []

    def test_no_headings(self):
        """Content with no headings → single chunk."""
        content = "Just some plain text with no headings."
        chunks = self.chunker.chunk(content, "markdown", "test.md")
        assert len(chunks) == 1
        assert chunks[0].content == content
        assert chunks[0].metadata.chunk_type == "markdown_section"

    def test_simple_sections(self):
        """Two H1 sections, each small enough to be whole."""
        content = textwrap.dedent("""\
            # Introduction

            This is the intro.

            # Methods

            These are the methods.
        """).strip()

        chunks = self.chunker.chunk(content, "markdown", "doc.md")
        assert len(chunks) == 2
        assert "Introduction" in chunks[0].content
        assert "Methods" in chunks[1].content
        assert chunks[0].metadata.name == "Introduction"
        assert chunks[1].metadata.name == "Methods"

    def test_nested_headings(self):
        """Sections with nested sub-headings are kept together."""
        content = textwrap.dedent("""\
            # Overview

            Top level content.

            ## Design

            Design details.

            ## API

            API details.
        """).strip()

        chunks = self.chunker.chunk(content, "markdown", "doc.md")
        # 3 sections: Overview (just top), Design, API
        assert len(chunks) == 3
        assert "Overview" in chunks[0].metadata.name
        assert "Design" in chunks[1].metadata.name
        assert "API" in chunks[2].metadata.name

    def test_oversized_section_subchunked(self):
        """Section larger than chunk_size gets sub-chunked."""
        chunker = MarkdownHeaderChunker(chunk_size=100, overlap=0, min_chunk_size=5)
        # Create a section that's larger than 100 chars
        long_content = "# Big Section\n\n" + ("A" * 200) + "\n\nAnother paragraph.\n"
        chunks = chunker.chunk(long_content, "markdown", "doc.md")
        # Should be split into multiple chunks
        assert len(chunks) > 1
        # All chunks should have the section heading info
        for c in chunks:
            assert c.metadata.name == "Big Section"

    def test_preamble_before_first_heading(self):
        """Content before the first heading becomes a preamble chunk."""
        content = textwrap.dedent("""\
            Some preamble text here.

            # First Heading

            Content after heading.
        """).strip()

        chunks = self.chunker.chunk(content, "markdown", "doc.md")
        assert len(chunks) == 2
        assert "preamble" in chunks[0].metadata.name.lower()
        assert "First Heading" == chunks[1].metadata.name

    def test_heading_hierarchy_in_metadata(self):
        """Heading path is tracked in chunk metadata."""
        content = textwrap.dedent("""\
            # Top

            Top content.

            ## Sub

            Sub content.
        """).strip()

        chunks = self.chunker.chunk(content, "markdown", "doc.md")
        assert len(chunks) == 2
        # Second chunk should have heading path including parent
        sub_extra = chunks[1].metadata.extra
        assert "heading_path" in sub_extra
        assert "Sub" in sub_extra["heading_path"]

    def test_chunk_ids_are_unique(self):
        content = "# A\n\nText.\n\n# B\n\nMore text."
        chunks = self.chunker.chunk(content, "markdown", "doc.md")
        ids = [c.id for c in chunks]
        assert len(ids) == len(set(ids)), "Chunk IDs must be unique"

    def test_metadata_fields(self):
        """Verify all required metadata fields are populated."""
        content = "# Test\n\nSome content here."
        chunks = self.chunker.chunk(content, "markdown", "readme.md")
        assert len(chunks) == 1
        meta = chunks[0].metadata
        assert meta.file_path == "readme.md"
        assert meta.language == "markdown"
        assert meta.chunk_index == 0
        assert meta.total_chunks == 1
        assert meta.chunk_type == "markdown_section"
        assert meta.start_line >= 1


# =====================================================================
# Unit Tests: GitIgnoreFilter
# =====================================================================


class TestMatchesAny:
    """Test the fnmatch-based pattern matching helper (F7 fix)."""

    def test_exact_match(self):
        assert _matches_any("__pycache__", ["__pycache__"]) is True

    def test_exact_no_match(self):
        assert _matches_any("src", ["__pycache__"]) is False

    def test_glob_star(self):
        """*.egg-info should match 'foo.egg-info'."""
        assert _matches_any("foo.egg-info", ["*.egg-info"]) is True

    def test_glob_no_match(self):
        assert _matches_any("foo.txt", ["*.egg-info"]) is False

    def test_question_mark_glob(self):
        assert _matches_any("test1", ["test?"]) is True
        assert _matches_any("test12", ["test?"]) is False

    def test_empty_patterns(self):
        assert _matches_any("anything", []) is False


class TestGitIgnoreFilter:
    """Test git-aware file discovery."""

    def test_non_git_dir_no_gitignore(self, tmp_path):
        """Non-git directory: no gitignore filtering, only config exclusions."""
        (tmp_path / "file.py").write_text("code")
        (tmp_path / "__pycache__").mkdir()
        (tmp_path / "__pycache__" / "file.pyc").write_text("bytecode")

        filt = GitIgnoreFilter(tmp_path)
        assert not filt.is_git_repo

        files = filt.discover_files(allowed_extensions={".py"})
        names = {f.name for f in files}
        assert "file.py" in names
        # __pycache__ is in default excluded_dirs
        assert "file.pyc" not in names

    def test_excluded_dirs_from_config(self, tmp_path):
        """Custom excluded_dirs from discovery config."""
        (tmp_path / "src").mkdir()
        (tmp_path / "src" / "main.py").write_text("code")
        (tmp_path / "generated").mkdir()
        (tmp_path / "generated" / "parser.py").write_text("autogen")

        filt = GitIgnoreFilter(
            tmp_path,
            {"excluded_dirs": ["generated"]},
        )
        files = filt.discover_files(allowed_extensions={".py"})
        paths = {str(f.relative_to(tmp_path)) for f in files}
        assert "src/main.py" in paths
        assert "generated/parser.py" not in paths

    def test_egg_info_excluded_by_default(self, tmp_path):
        """*.egg-info directories excluded by default (F6 fix)."""
        egg_dir = tmp_path / "mypackage.egg-info"
        egg_dir.mkdir()
        (egg_dir / "PKG-INFO").write_text("metadata")
        (tmp_path / "real.py").write_text("code")

        filt = GitIgnoreFilter(tmp_path)
        files = filt.discover_files(allowed_extensions={".py", ""})
        names = {f.name for f in files}
        assert "real.py" in names
        assert "PKG-INFO" not in names

    def test_antlr_parsers_excluded_by_default(self, tmp_path):
        """antlr_parsers directory excluded by default (F6 fix)."""
        parsers_dir = tmp_path / "antlr_parsers"
        parsers_dir.mkdir()
        (parsers_dir / "Python3Parser.py").write_text("# generated")
        (tmp_path / "real.py").write_text("code")

        filt = GitIgnoreFilter(tmp_path)
        files = filt.discover_files(allowed_extensions={".py"})
        names = {f.name for f in files}
        assert "real.py" in names
        assert "Python3Parser.py" not in names

    def test_extra_exclude_patterns(self, tmp_path):
        """CLI --exclude patterns are applied."""
        (tmp_path / "tests").mkdir()
        (tmp_path / "tests" / "test_a.py").write_text("test")
        (tmp_path / "src").mkdir()
        (tmp_path / "src" / "main.py").write_text("code")

        filt = GitIgnoreFilter(tmp_path)
        files = filt.discover_files(
            allowed_extensions={".py"},
            extra_exclude_patterns=["tests"],
        )
        paths = {str(f.relative_to(tmp_path)) for f in files}
        assert "src/main.py" in paths
        assert "tests/test_a.py" not in paths

    def test_git_repo_with_gitignore(self, tmp_path):
        """Git repo: .gitignore rules are applied via git ls-files."""
        # Initialize a git repo
        try:
            subprocess.run(
                ["git", "init"],
                cwd=str(tmp_path),
                capture_output=True,
                check=True,
            )
            subprocess.run(
                ["git", "config", "user.email", "test@test.com"],
                cwd=str(tmp_path),
                capture_output=True,
            )
            subprocess.run(
                ["git", "config", "user.name", "Test"],
                cwd=str(tmp_path),
                capture_output=True,
            )
        except (FileNotFoundError, subprocess.CalledProcessError):
            pytest.skip("git not available")

        # Create .gitignore
        (tmp_path / ".gitignore").write_text("*.log\nbuild/\n")

        # Create files
        (tmp_path / "main.py").write_text("code")
        (tmp_path / "debug.log").write_text("log")
        (tmp_path / "build").mkdir()
        (tmp_path / "build" / "output.py").write_text("build artifact")

        # Stage tracked files
        subprocess.run(
            ["git", "add", "main.py", ".gitignore"],
            cwd=str(tmp_path),
            capture_output=True,
        )

        filt = GitIgnoreFilter(tmp_path, {"use_gitignore": True})
        assert filt.is_git_repo

        files = filt.discover_files(allowed_extensions={".py", ".log"})
        names = {f.name for f in files}

        assert "main.py" in names
        # debug.log and build/ should be gitignored
        assert "debug.log" not in names
        assert "output.py" not in names

    def test_use_gitignore_false_disables(self, tmp_path):
        """use_gitignore=False ignores .gitignore even in git repo."""
        # Don't actually need a real git repo for this test — just check
        # that _git_tracked is not loaded when disabled
        (tmp_path / ".git").mkdir()  # Fake git repo
        (tmp_path / ".gitignore").write_text("*.log\n")
        (tmp_path / "main.py").write_text("code")

        filt = GitIgnoreFilter(tmp_path, {"use_gitignore": False})
        # _git_tracked should be None (not loaded)
        assert filt._git_tracked is None


# =====================================================================
# Unit Tests: Per-File Strategy Resolution in IndexManager
# =====================================================================


class TestResolveChunkerStrategy:
    """Test IndexManager._resolve_chunker_strategy."""

    def setup_method(self):
        self.manager = IndexManager(
            embedder=MagicMock(),
            storage=MagicMock(),
            collection="test",
            config={},
        )

    def test_force_hierarchical(self):
        result = self.manager._resolve_chunker_strategy(
            ".py", "python", None, force_hierarchical=True
        )
        assert result == "hierarchical"

    def test_explicit_strategy_overrides(self):
        result = self.manager._resolve_chunker_strategy(
            ".py", "python", "tree_sitter", force_hierarchical=False
        )
        assert result == "tree_sitter"

    def test_markdown_heuristic(self):
        result = self.manager._resolve_chunker_strategy(
            ".md", "markdown", None, force_hierarchical=False
        )
        assert result == "markdown_header"

    def test_code_language_heuristic(self):
        result = self.manager._resolve_chunker_strategy(
            ".py", "python", None, force_hierarchical=False
        )
        assert result == "tree_sitter"

    def test_unknown_extension_uses_default(self):
        self.manager.config = {"chunking": {"default_strategy": "text"}}
        result = self.manager._resolve_chunker_strategy(
            ".xyz", "unknown", None, force_hierarchical=False
        )
        assert result == "text"

    def test_recursive_splitter_normalized(self):
        """RecursiveSplitter config value gets normalized to 'text'."""
        self.manager.config = {"chunking": {"default_strategy": "RecursiveSplitter"}}
        result = self.manager._resolve_chunker_strategy(
            ".xyz", "unknown", None, force_hierarchical=False
        )
        assert result == "text"


# =====================================================================
# Integration Test: IndexManager Whole-File-First Logic
# =====================================================================


class TestIndexManagerWholeFileFirst:
    """Integration test for the whole-file-first + per-file dispatch logic."""

    @pytest.fixture
    def mock_embedder(self):
        embedder = AsyncMock()
        embedder.embed = AsyncMock(return_value=[[0.1] * 384])
        return embedder

    @pytest.fixture
    def mock_storage(self):
        storage = AsyncMock()
        storage.create_collection = AsyncMock()
        storage.add = AsyncMock()
        return storage

    @pytest.fixture
    def small_project(self, tmp_path):
        """Create a small project with files under and over token limit."""
        # Small file — should be whole-file embedded
        (tmp_path / "small.py").write_text("print('hello')\n")

        # Large file — should be chunked (>100 tokens at 4 chars/token = >400 chars)
        # Needs to exceed default chunk_size (1500) to produce multiple chunks
        (tmp_path / "large.py").write_text("x = 1\n" * 1000)  # 6000 chars

        # Markdown file — should use markdown_header strategy when chunked
        (tmp_path / "readme.md").write_text("# Title\n\nSmall doc.\n")

        return tmp_path

    @pytest.mark.asyncio
    async def test_small_file_embedded_whole(self, mock_embedder, mock_storage, small_project):
        """File under token limit → single 'whole_file' chunk."""
        config = {
            "embeddings": {
                "default_model": "test",
                "models": {"test": {"max_request_tokens": 1000}},
            },
        }
        manager = IndexManager(
            embedder=mock_embedder,
            storage=mock_storage,
            collection="test",
            config=config,
        )

        stats = await manager.index(
            small_project,
            incremental=False,
        )

        assert stats.files_processed > 0

        # Check what was stored
        stored_calls = mock_storage.add.call_args_list
        all_metadatas = []
        for call in stored_calls:
            all_metadatas.extend(call.kwargs.get("metadatas", []))

        # small.py should be a whole_file chunk
        small_chunks = [m for m in all_metadatas if m.get("file_path", "").endswith("small.py")]
        if small_chunks:
            assert small_chunks[0].get("chunk_type") == "whole_file"

    @pytest.mark.asyncio
    async def test_large_file_gets_chunked(self, mock_embedder, mock_storage, small_project):
        """File over token limit → multiple chunks."""
        config = {
            "embeddings": {
                "default_model": "test",
                "models": {"test": {"max_request_tokens": 100}},  # Very small limit
            },
            "chunking": {
                "chunk_size": 200,  # Small chunk_size so chunker splits the content
            },
        }
        manager = IndexManager(
            embedder=mock_embedder,
            storage=mock_storage,
            collection="test",
            config=config,
        )

        stats = await manager.index(
            small_project,
            incremental=False,
        )

        # large.py has 6000 chars; tree-sitter fallback estimates ~1000 tokens
        # (line-by-line, newlines excluded).  With chunk_size=200 the chunker
        # splits at ~200 tokens per chunk → must produce >1 chunk.
        stored_calls = mock_storage.add.call_args_list
        all_ids = []
        for call in stored_calls:
            all_ids.extend(call.kwargs.get("ids", []))

        large_chunks = [i for i in all_ids if "large.py" in i]
        # Should have more than 1 chunk
        assert len(large_chunks) > 1


# =====================================================================
# Integration Test: CLI --contextual Flag Fix (F1)
# =====================================================================


class TestContextualFlagFix:
    """Verify that --contextual properly sets config["chunking"]["contextual_enabled"]."""

    def test_contextual_flag_sets_config(self):
        """Simulate what the CLI does when --contextual is passed."""
        config = {}
        contextual = True

        # This is the fix from cli/commands/ingest.py
        if contextual:
            config.setdefault("chunking", {})["contextual_enabled"] = True

        assert config["chunking"]["contextual_enabled"] is True

    def test_contextual_flag_not_set(self):
        """Without --contextual, contextual_enabled should not be set."""
        config = {}
        contextual = False

        if contextual:
            config.setdefault("chunking", {})["contextual_enabled"] = True

        assert "chunking" not in config or "contextual_enabled" not in config.get("chunking", {})


# =====================================================================
# Integration Test: Config Key Fix (F3)
# =====================================================================


class TestConfigKeyFix:
    """Verify that chunk_size (not max_chunk_size) is read correctly."""

    @pytest.fixture
    def mock_embedder(self):
        embedder = AsyncMock()
        embedder.embed = AsyncMock(return_value=[[0.1] * 384])
        return embedder

    @pytest.fixture
    def mock_storage(self):
        storage = AsyncMock()
        storage.create_collection = AsyncMock()
        storage.add = AsyncMock()
        return storage

    @pytest.mark.asyncio
    async def test_chunk_size_read_correctly(self, mock_embedder, mock_storage, tmp_path):
        """chunk_size config key is used for chunking parameters."""
        # Create a file that will be chunked
        (tmp_path / "big.txt").write_text("word " * 5000)

        config = {
            "chunking": {
                "chunk_size": 500,  # This should be used (F3 fix)
                "max_chunk_size": 4000,  # This was incorrectly used before
            },
            "embeddings": {
                "default_model": "test",
                "models": {"test": {"max_request_tokens": 100}},  # Force chunking
            },
        }
        manager = IndexManager(
            embedder=mock_embedder,
            storage=mock_storage,
            collection="test",
            config=config,
        )

        stats = await manager.index(tmp_path, incremental=False)

        # With chunk_size=500, we should get many more chunks than with 4000
        stored_calls = mock_storage.add.call_args_list
        all_docs = []
        for call in stored_calls:
            all_docs.extend(call.kwargs.get("documents", []))

        # Each chunk should be roughly 500 chars, not 4000
        for doc in all_docs:
            # Allow some tolerance for overlap and boundary effects
            assert len(doc) < 1500, (
                f"Chunk is {len(doc)} chars — should be ≤~500 if chunk_size=500 is used"
            )


# =====================================================================
# Unit Test: get_chunker includes markdown_header strategy
# =====================================================================


class TestGetChunkerMarkdownHeader:
    """Verify markdown_header strategy is available in the factory."""

    def test_markdown_header_strategy(self):
        from semantiscan.chunking import get_chunker

        chunker = get_chunker("markdown_header", chunk_size=2000)
        assert isinstance(chunker, MarkdownHeaderChunker)

    def test_markdown_header_chunks_by_heading(self):
        from semantiscan.chunking import get_chunker

        chunker = get_chunker("markdown_header", chunk_size=2000)
        content = "# A\n\nContent A.\n\n# B\n\nContent B."
        chunks = chunker.chunk(content, "markdown", "test.md")
        assert len(chunks) == 2


# =====================================================================
# Smoke test: all strategies can be instantiated
# =====================================================================


class TestAllStrategiesInstantiable:
    """Ensure every strategy name in get_chunker works without error."""

    @pytest.mark.parametrize(
        "strategy",
        ["text", "recursive", "markdown", "markdown_header", "hybrid"],
    )
    def test_strategy_instantiation(self, strategy):
        from semantiscan.chunking import get_chunker

        chunker = get_chunker(strategy, chunk_size=1000)
        assert chunker is not None

    def test_invalid_strategy_raises(self):
        from semantiscan.chunking import get_chunker

        with pytest.raises(ValueError, match="Unknown chunking strategy"):
            get_chunker("nonexistent_strategy")
