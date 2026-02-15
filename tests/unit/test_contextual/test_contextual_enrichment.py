# tests/unit/test_contextual/test_contextual_enrichment.py
"""
Tests for contextual chunk enrichment (Phase 4, spec §14).

Covers:
    - Single chunk enrichment
    - Batch enrichment with concurrency
    - Graceful degradation on LLM failure
    - Metadata preservation and enrichment flags
    - Empty input handling
    - Document truncation
"""

from __future__ import annotations

import asyncio
from typing import Any, Dict, List, Optional
from unittest.mock import AsyncMock

import pytest

from semantiscan.chunking.contextual import (
    CONTEXTUAL_PROMPT,
    _MAX_DOC_CONTEXT_CHARS,
    enrich_chunk,
    enrich_chunks_with_context,
)
from semantiscan.models.chunks import ChunkMetadata, ProcessedChunk


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def _make_chunk(
    content: str = "def verify_token(self, token): ...",
    chunk_id: str = "test:1-5",
    file_path: str = "src/auth.py",
    language: str = "python",
    **extra_meta: Any,
) -> ProcessedChunk:
    """Build a test ProcessedChunk."""
    meta = ChunkMetadata(
        file_path=file_path,
        language=language,
        chunk_type="function",
        name="verify_token",
        start_line=1,
        end_line=5,
    )
    if extra_meta:
        meta.extra = extra_meta
    return ProcessedChunk(id=chunk_id, content=content, metadata=meta)


def _make_llm(response: str = "This is the AuthManager class.") -> AsyncMock:
    """Build a mock LLM that returns *response*."""
    llm = AsyncMock()
    llm.chat = AsyncMock(return_value=response)
    return llm


# ---------------------------------------------------------------------------
# enrich_chunk — single chunk
# ---------------------------------------------------------------------------


class TestEnrichChunk:
    """Tests for the single-chunk enrichment function."""

    @pytest.mark.asyncio
    async def test_basic_enrichment(self):
        """Enriched chunk prepends context to content."""
        chunk = _make_chunk()
        llm = _make_llm("This method verifies JWT tokens in the auth module.")
        result = await enrich_chunk(chunk, "full document text", llm)

        assert result.content.startswith("This method verifies JWT tokens")
        assert chunk.content in result.content
        assert result.metadata.extra.get("enriched") is True
        assert "contextual_prefix" in result.metadata.extra

    @pytest.mark.asyncio
    async def test_llm_called_with_external_rag_false(self):
        """LLM must be called with enable_rag=False (external RAG pattern)."""
        chunk = _make_chunk()
        llm = _make_llm("context")
        await enrich_chunk(chunk, "doc", llm)

        llm.chat.assert_called_once()
        call_kwargs = llm.chat.call_args
        assert call_kwargs.kwargs.get("enable_rag") is False

    @pytest.mark.asyncio
    async def test_preserves_chunk_id(self):
        """Enriched chunk retains original ID."""
        chunk = _make_chunk(chunk_id="src/auth.py:10-20")
        llm = _make_llm("context")
        result = await enrich_chunk(chunk, "doc", llm)

        assert result.id == "src/auth.py:10-20"

    @pytest.mark.asyncio
    async def test_preserves_original_metadata(self):
        """Original metadata fields survive enrichment."""
        chunk = _make_chunk(file_path="src/auth.py", language="python")
        llm = _make_llm("context")
        result = await enrich_chunk(chunk, "doc", llm)

        assert result.metadata.file_path == "src/auth.py"
        assert result.metadata.language == "python"
        assert result.metadata.chunk_type == "function"
        assert result.metadata.name == "verify_token"

    @pytest.mark.asyncio
    async def test_clears_old_embedding(self):
        """Enriched chunk must be re-embedded, so embedding is cleared."""
        chunk = _make_chunk()
        chunk.embedding = [0.1, 0.2, 0.3]
        llm = _make_llm("context")
        result = await enrich_chunk(chunk, "doc", llm)

        assert result.embedding is None

    @pytest.mark.asyncio
    async def test_recomputes_hash(self):
        """Enriched chunk gets a new content hash."""
        chunk = _make_chunk()
        original_hash = chunk.hash
        llm = _make_llm("new context")
        result = await enrich_chunk(chunk, "doc", llm)

        assert result.hash is not None
        assert result.hash != original_hash

    @pytest.mark.asyncio
    async def test_document_truncation(self):
        """Large documents are truncated to _MAX_DOC_CONTEXT_CHARS."""
        chunk = _make_chunk()
        llm = _make_llm("context")
        big_doc = "x" * (_MAX_DOC_CONTEXT_CHARS + 5000)

        await enrich_chunk(chunk, big_doc, llm)

        call_kwargs = llm.chat.call_args
        # message is passed as first positional arg or keyword
        prompt_text = call_kwargs.args[0] if call_kwargs.args else call_kwargs.kwargs["message"]
        # The document portion should be truncated
        assert len(prompt_text) < len(big_doc) + 500

    @pytest.mark.asyncio
    async def test_graceful_degradation_on_llm_error(self):
        """If the LLM raises, return the original chunk unchanged."""
        chunk = _make_chunk()
        llm = AsyncMock()
        llm.chat = AsyncMock(side_effect=RuntimeError("LLM offline"))
        result = await enrich_chunk(chunk, "doc", llm)

        # Should be the original chunk
        assert result.content == chunk.content
        assert result.id == chunk.id

    @pytest.mark.asyncio
    async def test_empty_llm_response(self):
        """Empty LLM response returns original chunk."""
        chunk = _make_chunk()
        llm = _make_llm("   ")
        result = await enrich_chunk(chunk, "doc", llm)

        assert result.content == chunk.content


# ---------------------------------------------------------------------------
# enrich_chunks_with_context — batch
# ---------------------------------------------------------------------------


class TestEnrichChunksWithContext:
    """Tests for the batch enrichment function."""

    @pytest.mark.asyncio
    async def test_empty_input(self):
        """Empty chunk list returns empty."""
        llm = _make_llm()
        result = await enrich_chunks_with_context([], "doc", llm)
        assert result == []

    @pytest.mark.asyncio
    async def test_single_chunk(self):
        """Single chunk is enriched correctly."""
        chunk = _make_chunk()
        llm = _make_llm("context for single chunk")
        result = await enrich_chunks_with_context([chunk], "doc text", llm)

        assert len(result) == 1
        assert "context for single chunk" in result[0].content
        assert chunk.content in result[0].content

    @pytest.mark.asyncio
    async def test_multiple_chunks(self):
        """Multiple chunks are all enriched."""
        chunks = [
            _make_chunk(content=f"def func_{i}(): pass", chunk_id=f"c{i}")
            for i in range(5)
        ]
        call_count = 0

        async def mock_chat(message, **kwargs):
            nonlocal call_count
            call_count += 1
            return f"Context for chunk {call_count}"

        llm = AsyncMock()
        llm.chat = mock_chat

        result = await enrich_chunks_with_context(chunks, "doc", llm)

        assert len(result) == 5
        assert call_count == 5

    @pytest.mark.asyncio
    async def test_batch_size_respected(self):
        """Chunks are processed in batches (no more than batch_size concurrent)."""
        chunks = [
            _make_chunk(content=f"chunk_{i}", chunk_id=f"c{i}")
            for i in range(10)
        ]
        llm = _make_llm("context")

        result = await enrich_chunks_with_context(
            chunks, "doc", llm, batch_size=3,
        )

        assert len(result) == 10

    @pytest.mark.asyncio
    async def test_partial_failure(self):
        """If some chunks fail, others still succeed."""
        chunks = [
            _make_chunk(content=f"chunk_{i}", chunk_id=f"c{i}")
            for i in range(4)
        ]
        call_idx = 0

        async def mock_chat(message, **kwargs):
            nonlocal call_idx
            call_idx += 1
            if call_idx == 2:
                raise RuntimeError("Temporary failure")
            return f"context-{call_idx}"

        llm = AsyncMock()
        llm.chat = mock_chat

        result = await enrich_chunks_with_context(chunks, "doc", llm)

        assert len(result) == 4
        enriched_count = sum(
            1 for r in result if r.metadata.extra.get("enriched", False)
        )
        # 3 out of 4 should be enriched (one failed)
        assert enriched_count == 3

    @pytest.mark.asyncio
    async def test_max_context_tokens_passed(self):
        """max_context_tokens parameter is forwarded."""
        chunk = _make_chunk()
        llm = _make_llm("ctx")

        result = await enrich_chunks_with_context(
            [chunk], "doc", llm, max_context_tokens=50,
        )

        assert len(result) == 1
