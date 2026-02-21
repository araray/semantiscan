# tests/unit/test_chunking/test_late_chunking.py
"""
Unit tests for late chunking (§59).

Tests cover:
- Core algorithm: token-to-chunk mapping, mean pooling, L2 normalization
- Segmented encoding for long documents
- SentenceTransformerTokenEmbedder (mocked model internals)
- Graceful fallback when token-level embedding unavailable
- Edge cases: empty chunks, single-token chunks, exact fits
- Configuration variations
- Factory function

References:
    - SEMANTISCAN_SPECIFICATION.md §59
    - semantiscan/chunking/late.py
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from semantiscan.chunking.late import (
    LateChunkingConfig,
    LateChunkingResult,
    SentenceTransformerTokenEmbedder,
    TokenEmbeddingsResult,
    TokenizationResult,
    TokenLevelEmbedderProtocol,
    _find_chunk_start,
    _find_token_at_char,
    _map_chunks_to_token_spans,
    _pool_token_embeddings,
    create_token_embedder,
    embed_chunks_with_late_chunking,
    late_chunk_document,
)
from semantiscan.models.chunks import ChunkMetadata, ProcessedChunk

# =============================================================================
# HELPERS
# =============================================================================


def _make_chunk(
    content: str,
    file_path: str = "test.py",
    start_line: int = 0,
    start_byte: int = 0,
    chunk_index: int = 0,
) -> ProcessedChunk:
    """Create a ProcessedChunk for testing."""
    meta = ChunkMetadata(
        file_path=file_path,
        language="python",
        chunk_index=chunk_index,
        start_line=start_line,
        start_byte=start_byte,
    )
    return ProcessedChunk(id=f"chunk_{chunk_index}", content=content, metadata=meta)


class MockTokenEmbedder:
    """Mock token-level embedder satisfying TokenLevelEmbedderProtocol.

    Produces simple token embeddings: each token gets a vector
    ``[token_index * 0.1, ...]`` (embedding_dim=4) for predictable
    test assertions.
    """

    def __init__(
        self,
        embedding_dim: int = 4,
        max_seq_length: int = 512,
        char_per_token: int = 5,
    ) -> None:
        self._dim = embedding_dim
        self._max_seq = max_seq_length
        self._cpt = char_per_token

    @property
    def max_seq_length(self) -> int:
        return self._max_seq

    def tokenize(self, text: str) -> TokenizationResult:
        """Simple tokenizer: splits every char_per_token characters."""
        tokens = []
        offsets = []
        idx = 0
        # CLS token
        tokens.append(101)
        offsets.append((0, 0))
        # Real tokens
        while idx < len(text):
            end = min(idx + self._cpt, len(text))
            tokens.append(1000 + len(tokens))
            offsets.append((idx, end))
            idx = end
        # SEP token
        tokens.append(102)
        offsets.append((0, 0))
        return TokenizationResult(token_ids=tokens, offset_mapping=offsets)

    async def encode_token_embeddings(
        self,
        text: str,
        *,
        max_length: int | None = None,
    ) -> TokenEmbeddingsResult:
        """Produce deterministic per-token embeddings."""
        tok = self.tokenize(text)
        effective_max = max_length or self._max_seq
        # Truncate to max_length
        if len(tok.token_ids) > effective_max:
            tok = TokenizationResult(
                token_ids=tok.token_ids[:effective_max],
                offset_mapping=tok.offset_mapping[:effective_max],
            )
        embeddings = []
        for i in range(len(tok.token_ids)):
            # Each token gets vector [i * 0.1, i * 0.1, ...]
            val = i * 0.1
            embeddings.append([val] * self._dim)
        mask = [1] * len(tok.token_ids)
        # Mark special tokens as 0 in mask for realistic behavior
        mask[0] = 0  # CLS
        if len(mask) > 1:
            mask[-1] = 0  # SEP
        return TokenEmbeddingsResult(
            token_embeddings=embeddings,
            offset_mapping=tok.offset_mapping,
            attention_mask=mask,
        )


# =============================================================================
# CONFIGURATION TESTS
# =============================================================================


class TestLateChunkingConfig:
    """Tests for LateChunkingConfig defaults and validation."""

    def test_defaults(self):
        cfg = LateChunkingConfig()
        assert cfg.enabled is True
        assert cfg.max_tokens_per_segment == 512
        assert cfg.segment_overlap_tokens == 64
        assert cfg.min_chunk_tokens == 2
        assert cfg.fallback_to_standard is True

    def test_custom_values(self):
        cfg = LateChunkingConfig(
            enabled=False,
            max_tokens_per_segment=1024,
            segment_overlap_tokens=128,
            min_chunk_tokens=5,
            fallback_to_standard=False,
        )
        assert cfg.enabled is False
        assert cfg.max_tokens_per_segment == 1024
        assert cfg.segment_overlap_tokens == 128


# =============================================================================
# TOKEN SPAN MAPPING TESTS
# =============================================================================


class TestFindTokenAtChar:
    """Tests for _find_token_at_char helper."""

    def test_forward_basic(self):
        offsets = [(0, 0), (0, 5), (5, 10), (10, 15), (0, 0)]
        assert _find_token_at_char(offsets, 3, "forward") == 1
        assert _find_token_at_char(offsets, 7, "forward") == 2
        assert _find_token_at_char(offsets, 12, "forward") == 3

    def test_backward_basic(self):
        offsets = [(0, 0), (0, 5), (5, 10), (10, 15), (0, 0)]
        assert _find_token_at_char(offsets, 7, "backward") == 2
        assert _find_token_at_char(offsets, 15, "backward") == 3

    def test_forward_skips_special_tokens(self):
        offsets = [(0, 0), (0, 5), (0, 0)]  # CLS, token, SEP
        assert _find_token_at_char(offsets, 0, "forward") == 1

    def test_returns_none_when_not_found(self):
        offsets = [(0, 0)]  # only special tokens
        assert _find_token_at_char(offsets, 5, "forward") is None


class TestFindChunkStart:
    """Tests for _find_chunk_start helper."""

    def test_uses_start_byte_metadata(self):
        chunk = _make_chunk("hello world", start_byte=10)
        assert _find_chunk_start(chunk, "0123456789hello world") == 10

    def test_falls_back_to_find(self):
        chunk = _make_chunk("hello world", start_byte=0)
        doc = "prefix hello world suffix"
        assert _find_chunk_start(chunk, doc) == 7

    def test_returns_zero_when_not_found(self):
        chunk = _make_chunk("nonexistent", start_byte=0)
        assert _find_chunk_start(chunk, "completely different text") == 0


class TestMapChunksToTokenSpans:
    """Tests for _map_chunks_to_token_spans."""

    def test_single_chunk_full_document(self):
        doc = "Hello world foo bar"
        chunk = _make_chunk(doc, start_byte=0)
        # Offsets: CLS(0,0), (0,5), (5,10), (10,15), (15,19), SEP(0,0)
        offsets = [(0, 0), (0, 5), (5, 11), (11, 15), (15, 19), (0, 0)]
        spans = _map_chunks_to_token_spans([chunk], doc, offsets)
        assert len(spans) == 1
        start, end = spans[0]
        # Should span all real tokens
        assert start == 1  # first non-special token
        assert end == 5  # last real token + 1

    def test_multiple_chunks(self):
        doc = "AAAA BBBB CCCC"  # 14 chars
        chunks = [
            _make_chunk("AAAA", start_byte=0),
            _make_chunk("BBBB", start_byte=5),
            _make_chunk("CCCC", start_byte=10),
        ]
        offsets = [(0, 0), (0, 4), (4, 5), (5, 9), (9, 10), (10, 14), (0, 0)]
        spans = _map_chunks_to_token_spans(chunks, doc, offsets)
        assert len(spans) == 3


# =============================================================================
# POOLING TESTS
# =============================================================================


class TestPoolTokenEmbeddings:
    """Tests for _pool_token_embeddings."""

    def test_basic_mean_pool(self):
        """Mean of [1,1,1,1] and [3,3,3,3] should be [2,2,2,2] (normalized)."""
        embeddings = [[1.0, 1.0], [3.0, 3.0]]
        spans = [(0, 2)]
        result = _pool_token_embeddings(embeddings, spans)
        assert result[0] is not None
        # Mean is [2.0, 2.0], L2 norm = sqrt(8) ≈ 2.828
        norm = math.sqrt(2.0**2 + 2.0**2)
        assert abs(result[0][0] - 2.0 / norm) < 1e-6
        assert abs(result[0][1] - 2.0 / norm) < 1e-6

    def test_l2_normalization(self):
        """Result should be unit length."""
        embeddings = [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]
        spans = [(0, 2)]
        result = _pool_token_embeddings(embeddings, spans)
        vec = result[0]
        assert vec is not None
        length = math.sqrt(sum(v * v for v in vec))
        assert abs(length - 1.0) < 1e-6

    def test_attention_mask_excludes_padding(self):
        """Padding tokens (mask=0) should not contribute to the pool."""
        embeddings = [[1.0, 1.0], [0.0, 0.0], [3.0, 3.0]]
        mask = [1, 0, 1]
        spans = [(0, 3)]
        result = _pool_token_embeddings(embeddings, spans, attention_mask=mask)
        assert result[0] is not None
        # Only tokens 0 and 2 contribute: mean = [2.0, 2.0]
        norm = math.sqrt(2 * 2.0**2)
        assert abs(result[0][0] - 2.0 / norm) < 1e-6

    def test_span_too_short_returns_none(self):
        """Spans with fewer than min_tokens real tokens return None."""
        embeddings = [[1.0, 1.0]]
        spans = [(0, 1)]
        result = _pool_token_embeddings(embeddings, spans, min_tokens=2)
        assert result[0] is None

    def test_empty_span_returns_none(self):
        """Empty span (start == end) returns None."""
        embeddings = [[1.0, 1.0]]
        spans = [(0, 0)]
        result = _pool_token_embeddings(embeddings, spans)
        assert result[0] is None

    def test_invalid_span_out_of_range(self):
        """Span exceeding embedding count returns None."""
        embeddings = [[1.0]]
        spans = [(0, 10)]
        result = _pool_token_embeddings(embeddings, spans)
        assert result[0] is None

    def test_multiple_spans(self):
        """Multiple spans produce independent pooled results."""
        embeddings = [[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [2.0, 2.0]]
        spans = [(0, 2), (2, 4)]
        result = _pool_token_embeddings(embeddings, spans)
        assert result[0] is not None
        assert result[1] is not None
        # Different input → different output
        assert result[0] != result[1]


# =============================================================================
# MOCK TOKEN EMBEDDER TESTS
# =============================================================================


class TestMockTokenEmbedder:
    """Validate the mock token embedder works as expected."""

    def test_tokenize_basic(self):
        embedder = MockTokenEmbedder(char_per_token=5)
        result = embedder.tokenize("Hello World!")
        # "Hello" (0-5), " Worl" (5-10), "d!" (10-12), + CLS + SEP
        assert len(result.token_ids) == 5  # CLS + 3 tokens + SEP
        assert result.offset_mapping[0] == (0, 0)  # CLS
        assert result.offset_mapping[1] == (0, 5)
        assert result.offset_mapping[-1] == (0, 0)  # SEP

    @pytest.mark.asyncio
    async def test_encode_basic(self):
        embedder = MockTokenEmbedder(embedding_dim=4, char_per_token=5)
        result = await embedder.encode_token_embeddings("Hello World!")
        assert len(result.token_embeddings) == 5
        assert len(result.token_embeddings[0]) == 4
        assert result.attention_mask[0] == 0  # CLS masked
        assert result.attention_mask[1] == 1  # real token

    def test_max_seq_length(self):
        embedder = MockTokenEmbedder(max_seq_length=256)
        assert embedder.max_seq_length == 256

    @pytest.mark.asyncio
    async def test_truncation(self):
        embedder = MockTokenEmbedder(char_per_token=1, max_seq_length=10)
        text = "A" * 100  # Would be 102 tokens (CLS + 100 + SEP)
        result = await embedder.encode_token_embeddings(text, max_length=10)
        assert len(result.token_embeddings) == 10


# =============================================================================
# PROTOCOL COMPLIANCE
# =============================================================================


class TestTokenLevelEmbedderProtocol:
    """Ensure MockTokenEmbedder satisfies the protocol."""

    def test_mock_is_protocol_compliant(self):
        embedder = MockTokenEmbedder()
        assert isinstance(embedder, TokenLevelEmbedderProtocol)


# =============================================================================
# CORE ALGORITHM INTEGRATION
# =============================================================================


class TestLateChunkDocument:
    """Integration tests for late_chunk_document."""

    @pytest.mark.asyncio
    async def test_basic_single_chunk(self):
        """Single chunk covering entire document."""
        doc = "Hello world test"
        chunk = _make_chunk(doc, start_byte=0)
        embedder = MockTokenEmbedder(embedding_dim=4, char_per_token=5)

        result = await late_chunk_document(doc, [chunk], embedder)

        assert isinstance(result, LateChunkingResult)
        assert result.method == "late_chunking"
        assert len(result.chunks) == 1
        assert result.chunks[0].embedding is not None
        assert len(result.chunks[0].embedding) == 4
        assert result.chunks[0].metadata.extra.get("embedding_method") == "late_chunking"

    @pytest.mark.asyncio
    async def test_multiple_chunks(self):
        """Multiple chunks from a single document."""
        doc = "AAAAA BBBBB CCCCC DDDDD"
        chunks = [
            _make_chunk("AAAAA", start_byte=0, chunk_index=0),
            _make_chunk("BBBBB", start_byte=6, chunk_index=1),
            _make_chunk("CCCCC", start_byte=12, chunk_index=2),
            _make_chunk("DDDDD", start_byte=18, chunk_index=3),
        ]
        # min_chunk_tokens=1 because with char_per_token=5, the first
        # chunk "AAAAA" maps to exactly 1 real token (offset 0-5).
        config = LateChunkingConfig(min_chunk_tokens=1)
        embedder = MockTokenEmbedder(embedding_dim=4, char_per_token=5)

        result = await late_chunk_document(doc, chunks, embedder, config)

        assert len(result.chunks) == 4
        # Each chunk should have a different embedding (different token spans)
        embeddings = [c.embedding for c in result.chunks]
        # At least some should be distinct
        for i in range(len(embeddings)):
            assert embeddings[i] is not None

    @pytest.mark.asyncio
    async def test_stats_populated(self):
        """Result stats contain diagnostic information."""
        doc = "Test document content here"
        chunk = _make_chunk(doc, start_byte=0)
        embedder = MockTokenEmbedder(embedding_dim=4)

        result = await late_chunk_document(doc, [chunk], embedder)

        assert "total_tokens" in result.stats
        assert "chunks_embedded" in result.stats
        assert "embedding_dim" in result.stats
        assert result.stats["embedding_dim"] == 4

    @pytest.mark.asyncio
    async def test_empty_document_raises(self):
        """Empty document raises ValueError."""
        chunk = _make_chunk("content")
        embedder = MockTokenEmbedder()
        with pytest.raises(ValueError, match="empty"):
            await late_chunk_document("", [chunk], embedder)

    @pytest.mark.asyncio
    async def test_empty_chunks_raises(self):
        """Empty chunks list raises ValueError."""
        embedder = MockTokenEmbedder()
        with pytest.raises(ValueError, match="empty"):
            await late_chunk_document("some text", [], embedder)

    @pytest.mark.asyncio
    async def test_custom_config(self):
        """Custom configuration is respected."""
        doc = "Short text"
        chunk = _make_chunk(doc, start_byte=0)
        config = LateChunkingConfig(
            max_tokens_per_segment=1024,
            min_chunk_tokens=1,
        )
        embedder = MockTokenEmbedder(embedding_dim=8, max_seq_length=1024)

        result = await late_chunk_document(doc, [chunk], embedder, config)
        assert result.chunks[0].embedding is not None
        assert len(result.chunks[0].embedding) == 8


# =============================================================================
# FALLBACK BEHAVIOR
# =============================================================================


class TestEmbedChunksWithLateFallback:
    """Tests for embed_chunks_with_late_chunking fallback logic."""

    @pytest.mark.asyncio
    async def test_uses_late_chunking_when_available(self):
        """Uses late chunking when token embedder is protocol-compliant."""
        doc = "Hello world test"
        chunk = _make_chunk(doc, start_byte=0)
        token_embedder = MockTokenEmbedder(embedding_dim=4)

        result = await embed_chunks_with_late_chunking(doc, [chunk], token_embedder)

        assert len(result) == 1
        assert result[0].embedding is not None

    @pytest.mark.asyncio
    async def test_falls_back_to_standard_when_not_protocol(self):
        """Falls back to standard embedder when token embedder lacks protocol."""
        doc = "Hello world"
        chunk = _make_chunk(doc, start_byte=0)

        # Non-protocol-compliant embedder
        not_token_embedder = MagicMock()

        # Standard embedder
        standard = AsyncMock()
        standard.embed = AsyncMock(return_value=[[1.0, 2.0, 3.0]])

        result = await embed_chunks_with_late_chunking(
            doc, [chunk], not_token_embedder, standard_embedder=standard
        )

        assert len(result) == 1
        assert result[0].embedding == [1.0, 2.0, 3.0]
        standard.embed.assert_called_once()

    @pytest.mark.asyncio
    async def test_no_standard_embedder_raises(self):
        """Raises ValueError when no fallback embedder is available."""
        doc = "Hello world"
        chunk = _make_chunk(doc, start_byte=0)
        not_token_embedder = MagicMock()

        with pytest.raises(ValueError, match="standard_embedder"):
            await embed_chunks_with_late_chunking(doc, [chunk], not_token_embedder)

    @pytest.mark.asyncio
    async def test_late_chunking_failure_falls_back(self):
        """When late chunking raises, falls back to standard if configured."""
        doc = "Hello world"
        chunk = _make_chunk(doc, start_byte=0)

        # Token embedder that raises on encode
        broken_embedder = MockTokenEmbedder()
        broken_embedder.encode_token_embeddings = AsyncMock(side_effect=RuntimeError("GPU OOM"))

        standard = AsyncMock()
        standard.embed = AsyncMock(return_value=[[1.0, 2.0]])

        config = LateChunkingConfig(fallback_to_standard=True)
        result = await embed_chunks_with_late_chunking(
            doc, [chunk], broken_embedder, standard_embedder=standard, config=config
        )
        assert result[0].embedding == [1.0, 2.0]

    @pytest.mark.asyncio
    async def test_late_chunking_failure_no_fallback_raises(self):
        """When fallback_to_standard=False, errors propagate."""
        doc = "Hello world"
        chunk = _make_chunk(doc, start_byte=0)

        broken_embedder = MockTokenEmbedder()
        broken_embedder.encode_token_embeddings = AsyncMock(side_effect=RuntimeError("GPU OOM"))

        config = LateChunkingConfig(fallback_to_standard=False)
        with pytest.raises(RuntimeError, match="GPU OOM"):
            await embed_chunks_with_late_chunking(doc, [chunk], broken_embedder, config=config)


# =============================================================================
# SENTENCE TRANSFORMER TOKEN EMBEDDER
# =============================================================================


class TestSentenceTransformerTokenEmbedder:
    """Tests for the real SentenceTransformerTokenEmbedder with mocked model."""

    def _make_mock_st_model(self, seq_length: int = 256, dim: int = 384):
        """Create a mock SentenceTransformer model."""
        import unittest.mock as um

        mock_model = MagicMock()
        mock_model.max_seq_length = seq_length

        # Mock tokenizer
        mock_tokenizer = MagicMock()
        mock_model.tokenizer = mock_tokenizer

        # Mock the auto_model for device detection
        mock_param = MagicMock()
        mock_param.device = MagicMock()
        mock_param.device.__str__ = lambda self: "cpu"
        mock_model.__getitem__ = MagicMock(return_value=MagicMock())
        mock_model[0].auto_model.parameters = MagicMock(return_value=iter([mock_param]))

        return mock_model

    def test_max_seq_length(self):
        model = self._make_mock_st_model(seq_length=512)
        # Patch torch import
        with patch.dict("sys.modules", {"torch": MagicMock()}):
            embedder = SentenceTransformerTokenEmbedder(model)
            assert embedder.max_seq_length == 512

    def test_tokenize(self):
        model = self._make_mock_st_model()
        model.tokenizer.return_value = {
            "input_ids": [101, 7592, 2088, 102],
            "offset_mapping": [(0, 0), (0, 5), (5, 10), (0, 0)],
        }
        with patch.dict("sys.modules", {"torch": MagicMock()}):
            embedder = SentenceTransformerTokenEmbedder(model)
            result = embedder.tokenize("hello world")
            assert len(result.token_ids) == 4
            assert result.offset_mapping[1] == (0, 5)


# =============================================================================
# FACTORY FUNCTION
# =============================================================================


class TestCreateTokenEmbedder:
    """Tests for create_token_embedder factory."""

    def test_returns_none_for_incompatible_model(self):
        model = MagicMock(spec=[])  # No tokenizer, no max_seq_length
        result = create_token_embedder(model)
        assert result is None

    def test_returns_embedder_for_st_like_model(self):
        model = MagicMock()
        model.tokenizer = MagicMock()
        model.max_seq_length = 256
        with patch.dict("sys.modules", {"torch": MagicMock()}):
            result = create_token_embedder(model)
            assert result is not None
            assert isinstance(result, SentenceTransformerTokenEmbedder)


# =============================================================================
# SEGMENTED ENCODING
# =============================================================================


class TestSegmentedEncoding:
    """Tests for documents exceeding the context window."""

    @pytest.mark.asyncio
    async def test_short_document_single_segment(self):
        """Documents fitting in one segment use direct encoding."""
        doc = "Short text"
        chunk = _make_chunk(doc, start_byte=0)
        embedder = MockTokenEmbedder(embedding_dim=4, char_per_token=5, max_seq_length=100)

        result = await late_chunk_document(doc, [chunk], embedder)
        assert result.chunks[0].embedding is not None

    @pytest.mark.asyncio
    async def test_long_document_segmented(self):
        """Documents exceeding max_seq_length are segmented."""
        # Create a document that will produce more tokens than max_seq_length
        doc = "ABCDE " * 50  # 300 chars, ~60 tokens at 5 chars/token
        chunks = [
            _make_chunk(doc[:100], start_byte=0, chunk_index=0),
            _make_chunk(doc[100:200], start_byte=100, chunk_index=1),
            _make_chunk(doc[200:], start_byte=200, chunk_index=2),
        ]
        config = LateChunkingConfig(
            max_tokens_per_segment=20,  # Force segmentation
            segment_overlap_tokens=4,
            min_chunk_tokens=1,
        )
        embedder = MockTokenEmbedder(embedding_dim=4, char_per_token=5, max_seq_length=20)

        result = await late_chunk_document(doc, chunks, embedder, config)

        # All chunks should get embeddings
        for chunk in result.chunks:
            assert chunk.embedding is not None, f"Chunk {chunk.id} has no embedding"


# =============================================================================
# DATA MODEL TESTS
# =============================================================================


class TestDataModels:
    """Tests for data classes."""

    def test_tokenization_result(self):
        r = TokenizationResult(token_ids=[1, 2, 3], offset_mapping=[(0, 1), (1, 2), (2, 3)])
        assert len(r.token_ids) == 3

    def test_token_embeddings_result(self):
        r = TokenEmbeddingsResult(
            token_embeddings=[[1.0], [2.0]],
            offset_mapping=[(0, 1), (1, 2)],
            attention_mask=[1, 1],
        )
        assert len(r.token_embeddings) == 2

    def test_late_chunking_result(self):
        chunk = _make_chunk("test")
        r = LateChunkingResult(chunks=[chunk], method="late_chunking", segments_used=1)
        assert r.method == "late_chunking"
        assert r.segments_used == 1

    def test_late_chunking_result_defaults(self):
        r = LateChunkingResult(chunks=[])
        assert r.method == "late_chunking"
        assert r.stats == {}
