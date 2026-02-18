# tests/fixes/test_chunking_strategy_fix.py
"""
Tests verifying the 'recursive' strategy is accepted by get_chunker().
Validates fix for: 'Unknown chunking strategy: recursive'
"""

import os
import sys

import pytest

# Add the parent dir so we can import semantiscan
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from semantiscan.chunking import get_chunker
from semantiscan.chunking.text import TextChunker


class TestRecursiveStrategyFix:
    """Verify 'recursive' is a recognized strategy alias for TextChunker."""

    def test_recursive_strategy_returns_text_chunker(self):
        """'recursive' should produce a TextChunker instance."""
        chunker = get_chunker("recursive")
        assert isinstance(chunker, TextChunker)

    def test_text_strategy_still_works(self):
        """'text' should still produce a TextChunker instance (regression)."""
        chunker = get_chunker("text")
        assert isinstance(chunker, TextChunker)

    def test_recursive_and_text_produce_equivalent_chunkers(self):
        """Both strategies should produce chunkers with the same defaults."""
        recursive = get_chunker("recursive", chunk_size=1000, overlap=100)
        text = get_chunker("text", chunk_size=1000, overlap=100)
        assert type(recursive) is type(text)
        assert recursive.chunk_size == text.chunk_size
        assert recursive.overlap == text.overlap

    def test_recursive_with_custom_params(self):
        """Custom params should propagate correctly for recursive strategy."""
        chunker = get_chunker("recursive", chunk_size=2000, min_chunk_size=100, overlap=200)
        assert chunker.chunk_size == 2000
        assert chunker.min_chunk_size == 100
        assert chunker.overlap == 200

    def test_recursive_can_chunk_content(self):
        """Smoke test: recursive chunker can process content."""
        chunker = get_chunker("recursive", chunk_size=50, overlap=10, min_chunk_size=5)
        content = "Line one of code.\nLine two of code.\n\nAnother paragraph here.\nAnd more."
        result = chunker.chunk(content, "python", "test.py")
        assert len(result) > 0
        # All chunk content should be non-empty
        for chunk in result:
            assert chunk.content.strip()

    def test_invalid_strategy_still_raises(self):
        """Unknown strategies should still raise ValueError."""
        with pytest.raises(ValueError, match="Unknown chunking strategy"):
            get_chunker("nonexistent_strategy")

    def test_error_message_includes_recursive(self):
        """The error message for invalid strategies should list 'recursive'."""
        with pytest.raises(ValueError, match="recursive"):
            get_chunker("bad_strategy")

    def test_markdown_strategy_still_works(self):
        """Other strategies should be unaffected (regression)."""
        chunker = get_chunker("markdown")
        assert isinstance(chunker, TextChunker)

    def test_hybrid_strategy_still_works(self):
        """Hybrid strategy should be unaffected (regression)."""
        chunker = get_chunker("hybrid")
        assert isinstance(chunker, TextChunker)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
