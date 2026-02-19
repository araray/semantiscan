# tests/unit/test_chunking/test_language_detection.py
"""Unit tests for detect_language and get_chunker factory.

Tests cover:
- Extension → language mapping (built-in defaults)
- Unknown extensions return None
- get_chunker creates correct chunker types
- configure_language_map override
- markdown strategy uses heading separators
"""

from pathlib import Path

import pytest

from semantiscan.chunking import (
    _get_language_map,
    configure_language_map,
    detect_language,
    get_chunker,
)
from semantiscan.chunking.text import TextChunker

# =========================================================================
# Language Detection
# =========================================================================


class TestDetectLanguage:
    """detect_language maps file extensions to language names."""

    @pytest.mark.parametrize(
        "filename, expected",
        [
            ("main.py", "python"),
            ("app.js", "javascript"),
            ("lib.ts", "typescript"),
            ("server.go", "go"),
            ("Cargo.toml", "toml"),
            ("style.css", "css"),
            ("query.sql", "sql"),
            ("lib.rs", "rust"),
            ("Main.java", "java"),
            ("README.md", "markdown"),
        ],
    )
    def test_known_extensions(self, filename, expected):
        assert detect_language(Path(filename)) == expected

    def test_unknown_extension_returns_none(self):
        assert detect_language(Path("data.xyz")) is None

    def test_no_extension_returns_none(self):
        assert detect_language(Path("Makefile")) is None

    def test_accepts_string_path(self):
        assert detect_language("script.py") == "python"

    def test_case_insensitive(self):
        # Path.suffix preserves case; our code lowercases
        assert detect_language(Path("FILE.PY")) == "python"


class TestConfigureLanguageMap:
    """configure_language_map overrides built-in defaults."""

    def test_override_replaces_map(self):
        # Save original
        original = _get_language_map().copy()

        try:
            configure_language_map(
                {
                    "custom_lang": {"extensions": [".custom", ".cst"]},
                }
            )

            assert detect_language(Path("file.custom")) == "custom_lang"
            assert detect_language(Path("file.cst")) == "custom_lang"
            # Original entries should be gone after override
            assert detect_language(Path("file.py")) is None
        finally:
            # Restore original map
            import semantiscan.chunking as mod

            mod._LANGUAGE_MAP = original


# =========================================================================
# Chunker Factory
# =========================================================================


class TestGetChunker:
    """get_chunker factory creates correct chunker types."""

    def test_text_strategy(self):
        chunker = get_chunker("text")
        assert isinstance(chunker, TextChunker)

    def test_text_strategy_params(self):
        chunker = get_chunker("text", chunk_size=500, overlap=20, min_chunk_size=10)
        assert isinstance(chunker, TextChunker)
        assert chunker.chunk_size == 500
        assert chunker.overlap == 20
        assert chunker.min_chunk_size == 10

    def test_markdown_strategy(self):
        chunker = get_chunker("markdown")
        assert isinstance(chunker, TextChunker)
        # Markdown separators should include heading markers
        assert any("##" in sep for sep in chunker.separators)

    def test_tree_sitter_returns_adapter(self):
        # tree_sitter is now wired via _TreeSitterAdapter
        # Skip if tree-sitter-languages is not installed (falls back to TextChunker)
        try:
            from semantiscan.core.chunking.strategies.treesitter import TSL_AVAILABLE

            if not TSL_AVAILABLE:
                pytest.skip("tree-sitter-languages not installed")
        except ImportError:
            pytest.skip("tree-sitter chunker module not available")

        chunker = get_chunker("tree_sitter")
        # The adapter duck-types ChunkerProtocol; it should NOT be a
        # plain TextChunker anymore.
        assert not isinstance(chunker, TextChunker)
        assert hasattr(chunker, "chunk")

    def test_hybrid_strategy(self):
        chunker = get_chunker("hybrid")
        assert isinstance(chunker, TextChunker)

    def test_unknown_strategy_raises(self):
        with pytest.raises(ValueError, match="Unknown chunking strategy"):
            get_chunker("nonexistent")
