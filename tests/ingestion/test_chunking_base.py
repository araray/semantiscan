# tests/ingestion/test_chunking_base.py
"""
Tests for semantiscan.ingestion.chunking.base — foundation utilities.

Covers:
    - Token estimation (with/without tiktoken)
    - Sentence splitting (English, CJK, edge cases)
    - Stable chunk ID generation (§10.4)
    - Heading path builder
    - ChunkBudget constraints
    - create_rich_chunk factory
    - merge_small_chunks post-processor
    - sub_chunk_text splitter
"""

from __future__ import annotations

import pytest

from semantiscan.ingestion.chunking.base import (
    ChunkBudget,
    build_heading_path,
    create_rich_chunk,
    estimate_tokens,
    make_chunk_id,
    merge_small_chunks,
    split_sentences,
    sub_chunk_text,
)
from semantiscan.ingestion.models import (
    Block,
    BlockType,
    DocumentFormat,
    DocumentIR,
    SourceLocation,
)
from semantiscan.models.chunks import ContentType, RichChunk


# ── Helpers ──────────────────────────────────────────────────────────────────


def _make_doc_ir(blocks: list[Block] | None = None, content_hash: str = "abcdef123456") -> DocumentIR:
    """Create a minimal DocumentIR for testing."""
    return DocumentIR(
        doc_id="test-doc-001",
        source_path="/test/doc.pdf",
        format=DocumentFormat.PDF,
        content_hash=content_hash,
        blocks=blocks or [],
    )


def _make_block(
    block_type: BlockType = BlockType.PARAGRAPH,
    text: str = "Test text.",
    level: int = 0,
    block_id: str = "b1",
) -> Block:
    return Block(block_id=block_id, block_type=block_type, text=text, level=level)


# =============================================================================
# TOKEN ESTIMATION
# =============================================================================


class TestEstimateTokens:
    """Tests for estimate_tokens()."""

    def test_empty_string(self):
        assert estimate_tokens("") == 0

    def test_short_text(self):
        result = estimate_tokens("hello")
        assert result >= 1

    def test_long_text(self):
        text = "word " * 100  # ~500 chars → ~125 tokens
        result = estimate_tokens(text)
        assert result >= 50  # At least some tokens

    def test_returns_int(self):
        assert isinstance(estimate_tokens("test text here"), int)

    def test_proportional(self):
        short = estimate_tokens("hello world")
        long = estimate_tokens("hello world " * 10)
        assert long > short


# =============================================================================
# SENTENCE SPLITTING
# =============================================================================


class TestSplitSentences:
    """Tests for split_sentences()."""

    def test_empty_string(self):
        assert split_sentences("") == []

    def test_whitespace_only(self):
        assert split_sentences("   ") == []

    def test_single_sentence(self):
        result = split_sentences("Hello world.")
        assert len(result) == 1
        assert result[0] == "Hello world."

    def test_two_sentences(self):
        result = split_sentences("First sentence. Second sentence.")
        assert len(result) == 2
        assert "First" in result[0]
        assert "Second" in result[1]

    def test_exclamation(self):
        result = split_sentences("Wow! That is great.")
        assert len(result) == 2

    def test_question(self):
        result = split_sentences("Is it done? Yes it is.")
        assert len(result) == 2

    def test_preserves_abbreviation(self):
        # "U.S." should not be split
        result = split_sentences("The U.S. economy is strong. It grew.")
        # Should not split at "U." or "S."
        assert any("U.S." in s for s in result)

    def test_decimal_not_split(self):
        result = split_sentences("The value is 3.14 approximately. That is pi.")
        assert len(result) == 2
        assert "3.14" in result[0]

    def test_no_trailing_space(self):
        result = split_sentences("Hello. World.")
        for s in result:
            assert s == s.strip()

    def test_cjk_punctuation(self):
        result = split_sentences("这是第一句。这是第二句。")
        # CJK sentence splitting via 。
        assert len(result) >= 1  # At minimum preserved


# =============================================================================
# STABLE CHUNK ID
# =============================================================================


class TestMakeChunkId:
    """Tests for make_chunk_id() — §10.4."""

    def test_format(self):
        cid = make_chunk_id("abcdef123456", "hello world", "text", 0)
        parts = cid.split(":")
        assert len(parts) == 4
        assert parts[0] == "abcdef123456"  # doc fingerprint (12 chars)
        assert parts[2] == "text"
        assert parts[3] == "0"

    def test_deterministic(self):
        a = make_chunk_id("abc123", "same text", "text", 1)
        b = make_chunk_id("abc123", "same text", "text", 1)
        assert a == b

    def test_different_text_different_id(self):
        a = make_chunk_id("abc123", "text A", "text", 0)
        b = make_chunk_id("abc123", "text B", "text", 0)
        assert a != b

    def test_different_ordinal(self):
        a = make_chunk_id("abc123", "same", "text", 0)
        b = make_chunk_id("abc123", "same", "text", 1)
        assert a != b

    def test_truncates_fingerprint(self):
        cid = make_chunk_id("a" * 100, "test", "text", 0)
        fp = cid.split(":")[0]
        assert len(fp) == 12


# =============================================================================
# HEADING PATH BUILDER
# =============================================================================


class TestBuildHeadingPath:
    """Tests for build_heading_path()."""

    def test_no_headings(self):
        blocks = [
            _make_block(BlockType.PARAGRAPH, "para 1", block_id="p1"),
            _make_block(BlockType.PARAGRAPH, "para 2", block_id="p2"),
        ]
        assert build_heading_path(blocks, 1) is None

    def test_single_heading(self):
        blocks = [
            _make_block(BlockType.HEADING, "Chapter 1", level=1, block_id="h1"),
            _make_block(BlockType.PARAGRAPH, "content", block_id="p1"),
        ]
        result = build_heading_path(blocks, 1)
        assert result == "Chapter 1"

    def test_nested_headings(self):
        blocks = [
            _make_block(BlockType.HEADING, "Part A", level=1, block_id="h1"),
            _make_block(BlockType.HEADING, "Section 1", level=2, block_id="h2"),
            _make_block(BlockType.PARAGRAPH, "content", block_id="p1"),
        ]
        result = build_heading_path(blocks, 2)
        assert "Part A" in result
        assert "Section 1" in result
        assert " > " in result

    def test_out_of_bounds(self):
        blocks = [_make_block(block_id="b1")]
        assert build_heading_path(blocks, -1) is None
        assert build_heading_path(blocks, 10) is None

    def test_empty_blocks(self):
        assert build_heading_path([], 0) is None


# =============================================================================
# CHUNK BUDGET
# =============================================================================


class TestChunkBudget:
    """Tests for ChunkBudget."""

    def test_defaults(self):
        b = ChunkBudget()
        assert b.max_tokens == 512
        assert b.min_tokens == 50
        assert b.overlap_tokens == 50
        assert BlockType.EQUATION in b.inviolable_types

    def test_exceeds_short_text(self):
        b = ChunkBudget(max_tokens=10)
        assert not b.exceeds("hello")

    def test_exceeds_long_text(self):
        b = ChunkBudget(max_tokens=10)
        assert b.exceeds("word " * 100)

    def test_below_minimum(self):
        b = ChunkBudget(min_tokens=50)
        assert b.below_minimum("hi")

    def test_not_below_minimum(self):
        b = ChunkBudget(min_tokens=5)
        assert not b.below_minimum("A moderately long sentence to test.")

    def test_inviolable_equation(self):
        b = ChunkBudget()
        assert b.is_inviolable(BlockType.EQUATION)
        assert b.is_inviolable(BlockType.TABLE)
        assert b.is_inviolable(BlockType.CODE)

    def test_not_inviolable_paragraph(self):
        b = ChunkBudget()
        assert not b.is_inviolable(BlockType.PARAGRAPH)
        assert not b.is_inviolable(BlockType.HEADING)


# =============================================================================
# CREATE RICH CHUNK
# =============================================================================


class TestCreateRichChunk:
    """Tests for create_rich_chunk() factory."""

    def test_basic_creation(self):
        doc = _make_doc_ir()
        chunk = create_rich_chunk(
            text="Hello world",
            doc_ir=doc,
            ordinal=0,
            strategy_name="test",
        )
        assert isinstance(chunk, RichChunk)
        assert chunk.content == "Hello world"
        assert chunk.content_type == ContentType.TEXT
        assert "test-doc-001" in chunk.provenance.get("doc_id", "")

    def test_stable_id(self):
        doc = _make_doc_ir()
        a = create_rich_chunk(text="same", doc_ir=doc, ordinal=0, strategy_name="t")
        b = create_rich_chunk(text="same", doc_ir=doc, ordinal=0, strategy_name="t")
        assert a.id == b.id

    def test_language_fallback(self):
        doc = _make_doc_ir()
        doc.language_primary = "en"
        chunk = create_rich_chunk(text="test", doc_ir=doc, ordinal=0, strategy_name="t")
        assert chunk.language == "en"

    def test_explicit_language(self):
        doc = _make_doc_ir()
        doc.language_primary = "en"
        chunk = create_rich_chunk(
            text="test", doc_ir=doc, ordinal=0,
            language="de", strategy_name="t",
        )
        assert chunk.language == "de"

    def test_parent_section(self):
        doc = _make_doc_ir()
        chunk = create_rich_chunk(
            text="test", doc_ir=doc, ordinal=0,
            parent_section="Ch1 > S2", strategy_name="t",
        )
        assert chunk.parent_section == "Ch1 > S2"

    def test_provenance_fields(self):
        doc = _make_doc_ir()
        chunk = create_rich_chunk(
            text="test", doc_ir=doc, ordinal=0,
            block_ids=["b1", "b2"],
            strategy_name="hierarchical_latex",
        )
        assert chunk.provenance["block_ids"] == ["b1", "b2"]
        assert chunk.provenance["chunking_strategy"] == "hierarchical_latex"


# =============================================================================
# MERGE SMALL CHUNKS
# =============================================================================


class TestMergeSmallChunks:
    """Tests for merge_small_chunks()."""

    def test_no_merge_needed(self):
        doc = _make_doc_ir()
        budget = ChunkBudget(min_tokens=5)
        chunks = [
            create_rich_chunk(text="A decent chunk of text here.", doc_ir=doc, ordinal=0, strategy_name="t"),
            create_rich_chunk(text="Another decent chunk here too.", doc_ir=doc, ordinal=1, strategy_name="t"),
        ]
        result = merge_small_chunks(chunks, budget)
        assert len(result) == 2

    def test_merge_tiny_chunk(self):
        doc = _make_doc_ir()
        budget = ChunkBudget(min_tokens=100)
        chunks = [
            create_rich_chunk(text="Hi", doc_ir=doc, ordinal=0, strategy_name="t"),
            create_rich_chunk(text="A proper chunk.", doc_ir=doc, ordinal=1, strategy_name="t"),
        ]
        result = merge_small_chunks(chunks, budget)
        assert len(result) == 1
        assert "Hi" in result[0].content
        assert "proper" in result[0].content

    def test_empty_list(self):
        assert merge_small_chunks([], ChunkBudget()) == []

    def test_single_chunk(self):
        doc = _make_doc_ir()
        chunks = [create_rich_chunk(text="Only one.", doc_ir=doc, ordinal=0, strategy_name="t")]
        result = merge_small_chunks(chunks, ChunkBudget(min_tokens=100))
        assert len(result) == 1


# =============================================================================
# SUB-CHUNK TEXT
# =============================================================================


class TestSubChunkText:
    """Tests for sub_chunk_text()."""

    def test_within_budget(self):
        budget = ChunkBudget(max_tokens=1000)
        result = sub_chunk_text("Short text.", budget)
        assert result == ["Short text."]

    def test_empty(self):
        assert sub_chunk_text("", ChunkBudget()) == []

    def test_splits_paragraphs(self):
        budget = ChunkBudget(max_tokens=8)
        text = "Paragraph one with many words here.\n\nParagraph two with many words here.\n\nParagraph three with words."
        result = sub_chunk_text(text, budget)
        assert len(result) >= 2

    def test_splits_sentences_fallback(self):
        budget = ChunkBudget(max_tokens=10)
        text = "First sentence here. Second sentence here. Third sentence here."
        result = sub_chunk_text(text, budget)
        assert len(result) >= 2

    def test_unsplittable(self):
        budget = ChunkBudget(max_tokens=2)
        text = "Onesingleverylongwordthatcannotbesplit"
        result = sub_chunk_text(text, budget)
        # Should emit as-is since it can't split further
        assert len(result) == 1
        assert result[0] == text
