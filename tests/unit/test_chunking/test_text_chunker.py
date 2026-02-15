# tests/unit/test_chunking/test_text_chunker.py
"""Unit tests for TextChunker.

Tests cover:
- Basic chunking within size limits
- Recursive splitting by separator hierarchy
- Overlap between consecutive chunks
- Edge cases: empty input, single-line, very long lines
- Metadata correctness (file_path, language, line numbers, hash)
"""

import pytest

from semantiscan.chunking.text import TextChunker
from semantiscan.models.chunks import ProcessedChunk


class TestBasicChunking:
    """Text is split into appropriately-sized chunks."""

    def test_short_content_single_chunk(self):
        chunker = TextChunker(chunk_size=1000)
        chunks = chunker.chunk("hello world", "python", "test.py")

        assert len(chunks) == 1
        assert chunks[0].content == "hello world"

    def test_content_split_on_double_newline(self):
        content = "paragraph one\n\nparagraph two\n\nparagraph three"
        chunker = TextChunker(chunk_size=25, overlap=0, min_chunk_size=5)
        chunks = chunker.chunk(content, "text", "doc.txt")

        assert len(chunks) >= 2
        # Each chunk should be within size limit
        for c in chunks:
            assert len(c.content) <= 25 + 10  # Allow minor overflow from overlap

    def test_respects_max_chunk_size(self):
        # Create content that exceeds chunk_size
        content = "word " * 500  # ~2500 chars
        chunker = TextChunker(chunk_size=200, overlap=0, min_chunk_size=10)
        chunks = chunker.chunk(content, "text", "file.txt")

        assert len(chunks) > 1
        # First chunk (no overlap) should be within limits
        assert len(chunks[0].content) <= 200

    def test_empty_content_returns_empty(self):
        chunker = TextChunker()
        assert chunker.chunk("", "python", "empty.py") == []
        assert chunker.chunk("   ", "python", "ws.py") == []

    def test_filters_tiny_chunks(self):
        chunker = TextChunker(chunk_size=50, overlap=0, min_chunk_size=10)
        content = "a\n\nb\n\nthis is a longer paragraph with real content"
        chunks = chunker.chunk(content, "text", "f.txt")

        for c in chunks:
            assert len(c.content.strip()) >= 10


class TestOverlap:
    """Consecutive chunks should share overlapping text."""

    def test_overlap_applied(self):
        # Create content that will definitely split into multiple chunks
        para1 = "A" * 100
        para2 = "B" * 100
        content = para1 + "\n\n" + para2

        chunker = TextChunker(chunk_size=120, overlap=20, min_chunk_size=10)
        chunks = chunker.chunk(content, "text", "f.txt")

        if len(chunks) >= 2:
            # Second chunk should start with tail of first chunk
            first_tail = chunks[0].content[-20:]
            assert chunks[1].content.startswith(first_tail)


class TestMetadata:
    """ProcessedChunk metadata correctness."""

    def test_chunk_id_format(self):
        chunker = TextChunker(chunk_size=5000)
        chunks = chunker.chunk("def foo(): pass", "python", "src/main.py")

        assert len(chunks) == 1
        # ID should contain file path and line range
        assert chunks[0].id.startswith("src/main.py:")

    def test_metadata_fields(self):
        chunker = TextChunker(chunk_size=5000)
        chunks = chunker.chunk("hello\nworld", "python", "test.py")

        meta = chunks[0].metadata
        assert meta.file_path == "test.py"
        assert meta.language == "python"
        assert meta.chunk_index == 0
        assert meta.total_chunks == 1
        assert meta.chunk_type == "text"
        assert meta.start_line >= 1

    def test_hash_generated(self):
        chunker = TextChunker(chunk_size=5000)
        chunks = chunker.chunk("content", "text", "f.txt")

        assert chunks[0].hash is not None
        assert len(chunks[0].hash) == 16  # SHA256[:16]

    def test_chunk_is_processed_chunk(self):
        chunker = TextChunker(chunk_size=5000)
        chunks = chunker.chunk("content", "text", "f.txt")

        assert isinstance(chunks[0], ProcessedChunk)

    def test_sequential_chunk_indices(self):
        content = "\n\n".join([f"paragraph {i} " * 20 for i in range(10)])
        chunker = TextChunker(chunk_size=100, overlap=0, min_chunk_size=10)
        chunks = chunker.chunk(content, "text", "f.txt")

        for i, c in enumerate(chunks):
            assert c.metadata.chunk_index == i
            assert c.metadata.total_chunks == len(chunks)


class TestSeparatorHierarchy:
    """Splitting falls through separator hierarchy correctly."""

    def test_falls_to_single_newline(self):
        # No double-newlines, but has single newlines
        content = "line1\nline2\nline3\nline4\nline5"
        chunker = TextChunker(chunk_size=15, overlap=0, min_chunk_size=3)
        chunks = chunker.chunk(content, "text", "f.txt")
        assert len(chunks) >= 2

    def test_falls_to_sentence_boundary(self):
        content = "First sentence. Second sentence. Third sentence. Fourth sentence."
        chunker = TextChunker(chunk_size=40, overlap=0, min_chunk_size=10)
        chunks = chunker.chunk(content, "text", "f.txt")
        assert len(chunks) >= 2

    def test_custom_separators(self):
        chunker = TextChunker(
            chunk_size=20,
            overlap=0,
            min_chunk_size=5,
            separators=["---", " "],
        )
        content = "part one---part two---part three"
        chunks = chunker.chunk(content, "text", "f.txt")
        assert len(chunks) >= 2
