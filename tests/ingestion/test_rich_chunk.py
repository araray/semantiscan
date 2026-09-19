# tests/ingestion/test_rich_chunk.py
"""
Unit tests for ContentType and RichChunk extensions (§17.2).

Verifies that RichChunk properly extends ProcessedChunk, serialization
works correctly, and all new fields have sensible defaults.

Test target: ~15 tests.
"""

from __future__ import annotations

import pytest

from semantiscan.models.chunks import (
    ChunkMetadata,
    ContentType,
    ProcessedChunk,
    RichChunk,
)


class TestContentType:
    """Tests for ContentType enum."""

    def test_all_values(self):
        expected = {
            "text", "code", "image", "formula", "table",
            "chart", "diagram", "chemical", "page", "section",
        }
        actual = {ct.value for ct in ContentType}
        assert expected == actual

    def test_str_enum(self):
        assert ContentType.TEXT == "text"
        assert ContentType.FORMULA == "formula"

    def test_from_string(self):
        assert ContentType("image") == ContentType.IMAGE


class TestRichChunk:
    """Tests for RichChunk dataclass."""

    @pytest.fixture
    def metadata(self) -> ChunkMetadata:
        return ChunkMetadata(file_path="/test.pdf", language="pdf")

    def test_inherits_processed_chunk(self, metadata: ChunkMetadata):
        rc = RichChunk(id="rc1", content="Hello world", metadata=metadata)
        assert isinstance(rc, ProcessedChunk)

    def test_defaults(self, metadata: ChunkMetadata):
        rc = RichChunk(id="rc1", content="Hello", metadata=metadata)
        assert rc.content_type == ContentType.TEXT
        assert rc.binary_ref is None
        assert rc.language is None
        assert rc.parent_section is None
        assert rc.alt_text is None
        assert rc.figure_index is None
        assert rc.page_start is None
        assert rc.page_end is None
        assert rc.provenance == {}

    def test_rich_fields(self, metadata: ChunkMetadata):
        rc = RichChunk(
            id="rc_img",
            content="Figure 1: Architecture diagram",
            metadata=metadata,
            content_type=ContentType.IMAGE,
            binary_ref="blob://abc123.png",
            language="en",
            parent_section="Ch 3 > Architecture",
            alt_text="System architecture showing three layers",
            figure_index=1,
            page_start=42,
            page_end=42,
            provenance={"block_id": "fig1", "page": 42},
        )
        assert rc.content_type == ContentType.IMAGE
        assert rc.binary_ref == "blob://abc123.png"
        assert rc.figure_index == 1
        assert rc.page_start == 42

    def test_hash_computed(self, metadata: ChunkMetadata):
        """Hash is auto-computed from content (inherited from ProcessedChunk)."""
        rc = RichChunk(id="rc1", content="Test content", metadata=metadata)
        assert rc.hash is not None
        assert len(rc.hash) == 16  # first 16 chars of SHA-256

    def test_token_estimate(self, metadata: ChunkMetadata):
        """token_estimate delegates to llmcore's shared token counter.

        The exact number depends on the active tokenizer (tiktoken collapses
        long runs of the same character), so assert against the primitive
        rather than a hard-coded chars-per-token heuristic.
        """
        from llmcore.tokens import count_tokens

        rc = RichChunk(id="rc1", content="x" * 400, metadata=metadata)
        assert rc.token_estimate == count_tokens("x" * 400)
        assert 0 < rc.token_estimate <= 400

    def test_to_storage_dict_text(self, metadata: ChunkMetadata):
        """Text chunk: storage dict should not include rich metadata."""
        rc = RichChunk(id="rc1", content="Plain text", metadata=metadata)
        d = rc.to_storage_dict()
        assert d["id"] == "rc1"
        assert d["document"] == "Plain text"
        # No content_type key because it's the default TEXT
        assert "content_type" not in d["metadata"]

    def test_to_storage_dict_image(self, metadata: ChunkMetadata):
        """Image chunk: storage dict should include rich metadata."""
        rc = RichChunk(
            id="rc_img", content="Caption text", metadata=metadata,
            content_type=ContentType.IMAGE,
            binary_ref="blob://abc.png",
            language="en",
            parent_section="Section 3",
            page_start=10,
        )
        d = rc.to_storage_dict()
        assert d["metadata"]["content_type"] == "image"
        assert d["metadata"]["binary_ref"] == "blob://abc.png"
        assert d["metadata"]["language"] == "en"
        assert d["metadata"]["parent_section"] == "Section 3"
        assert d["metadata"]["page_start"] == 10

    def test_to_storage_dict_preserves_base_metadata(self, metadata: ChunkMetadata):
        """RichChunk.to_storage_dict preserves base ChunkMetadata."""
        rc = RichChunk(id="rc1", content="Test", metadata=metadata)
        d = rc.to_storage_dict()
        assert d["metadata"]["file_path"] == "/test.pdf"

    def test_embedding_field(self, metadata: ChunkMetadata):
        rc = RichChunk(
            id="rc1", content="Test", metadata=metadata,
            embedding=[0.1, 0.2, 0.3],
        )
        assert rc.embedding == [0.1, 0.2, 0.3]
