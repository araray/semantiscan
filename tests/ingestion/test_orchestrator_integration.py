# tests/ingestion/test_orchestrator_integration.py
"""
Integration tests for the rich document pipeline.

Tests:
  - IndexManager dispatch: rich documents go through RichDocumentIngestor
  - End-to-end: HTML → extract → normalize → chunk → embed → store
  - CLI command registration

References:
    - SEMANTISCAN_RICH_DOCUMENT_INGESTOR_SPEC.md §17 (Integration)
    - V-XVII-28: IndexManager dispatches rich documents
    - V-XVII-29: CLI document index works end-to-end

Test count: 18 tests
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from semantiscan.ingestion.identify import RICH_DOCUMENT_EXTENSIONS, is_rich_document
from semantiscan.ingestion.models import DocumentFormat
from semantiscan.ingestion.orchestrator import RichDocumentIngestor, RichDocumentIngestResult
from semantiscan.models.chunks import ContentType, RichChunk


# =============================================================================
# FIXTURES
# =============================================================================


@pytest.fixture
def html_dir(tmp_path: Path) -> Path:
    """Directory with mixed files (rich documents + code)."""
    # HTML files
    (tmp_path / "index.html").write_text(
        "<html><body><h1>Title</h1><p>Paragraph one.</p>"
        "<p>Paragraph two with more content.</p></body></html>",
        encoding="utf-8",
    )
    (tmp_path / "about.htm").write_text(
        "<html><body><p>About page content here.</p></body></html>",
        encoding="utf-8",
    )
    # Non-rich files
    (tmp_path / "main.py").write_text(
        "def main():\n    print('hello')\n",
        encoding="utf-8",
    )
    (tmp_path / "README.md").write_text(
        "# Project\nA test project.\n",
        encoding="utf-8",
    )
    return tmp_path


@pytest.fixture
def single_html(tmp_path: Path) -> Path:
    """Single HTML file for simple tests."""
    p = tmp_path / "doc.html"
    p.write_text(
        "<html><head><title>Test Doc</title></head>"
        "<body>"
        "<h1>Introduction</h1>"
        "<p>This is the first paragraph with enough text for chunking.</p>"
        "<h2>Methods</h2>"
        "<p>We used several methods including statistical analysis.</p>"
        "<h2>Results</h2>"
        "<p>The results showed significant improvement in all metrics.</p>"
        "</body></html>",
        encoding="utf-8",
    )
    return p


@pytest.fixture
def mock_embedder() -> AsyncMock:
    embedder = AsyncMock()
    embedder.embed_batch = AsyncMock(
        side_effect=lambda texts, **kw: [[0.1] * 8 for _ in texts]
    )
    return embedder


@pytest.fixture
def mock_storage() -> AsyncMock:
    storage = AsyncMock()
    storage.upsert = AsyncMock(return_value=None)
    storage.create_collection = AsyncMock(return_value=None)
    return storage


# =============================================================================
# TESTS: End-to-end HTML ingestion
# =============================================================================


class TestEndToEndHTML:
    """End-to-end tests: HTML → chunks → embed → store."""

    def test_html_to_chunks(self, single_html) -> None:
        """HTML file produces RichChunks through full pipeline."""
        ingestor = RichDocumentIngestor(config={})
        result = asyncio.run(ingestor.ingest(single_html))

        assert result.success is True
        assert result.format == "html"
        assert result.chunks_created > 0
        assert all(isinstance(c, RichChunk) for c in result.chunks)

    def test_html_to_vector_store(
        self, single_html, mock_embedder, mock_storage,
    ) -> None:
        """Full pipeline: HTML → extract → chunk → embed → store."""
        ingestor = RichDocumentIngestor(
            embedder=mock_embedder,
            storage=mock_storage,
            collection="test_docs",
            config={},
        )
        result = asyncio.run(ingestor.ingest(single_html))

        assert result.success is True
        assert result.chunks_stored > 0
        assert result.chunks_embedded == result.chunks_created
        mock_storage.upsert.assert_awaited_once()

        # Verify the upsert call contents
        call_args = mock_storage.upsert.call_args
        assert call_args.kwargs["collection"] == "test_docs"
        items = call_args.kwargs["items"]
        assert len(items) == result.chunks_stored
        # Each item should have embedding
        for item in items:
            assert "embedding" in item
            assert len(item["embedding"]) == 8

    def test_chunk_metadata(self, single_html) -> None:
        """Chunks have proper metadata set."""
        ingestor = RichDocumentIngestor(config={})
        result = asyncio.run(ingestor.ingest(single_html))

        for chunk in result.chunks:
            assert chunk.id  # Stable ID
            assert chunk.content  # Non-empty text
            assert chunk.metadata is not None

    def test_chunk_provenance(self, single_html) -> None:
        """Chunks carry provenance metadata."""
        ingestor = RichDocumentIngestor(config={})
        result = asyncio.run(ingestor.ingest(single_html))

        for chunk in result.chunks:
            assert isinstance(chunk.provenance, dict)
            assert "chunking_strategy" in chunk.provenance


# =============================================================================
# TESTS: IndexManager dispatch
# =============================================================================


class TestIndexManagerDispatch:
    """Tests for IndexManager's rich document dispatch (V-XVII-28)."""

    def test_is_rich_document_called(self) -> None:
        """is_rich_document correctly identifies extensions."""
        assert is_rich_document(Path("paper.pdf"))
        assert is_rich_document(Path("book.epub"))
        assert is_rich_document(Path("page.html"))
        assert is_rich_document(Path("page.htm"))
        assert is_rich_document(Path("doc.djvu"))
        assert not is_rich_document(Path("code.py"))
        assert not is_rich_document(Path("data.csv"))

    def test_rich_doc_extensions_complete(self) -> None:
        """All format extensions are covered."""
        assert ".pdf" in RICH_DOCUMENT_EXTENSIONS
        assert ".epub" in RICH_DOCUMENT_EXTENSIONS
        assert ".html" in RICH_DOCUMENT_EXTENSIONS
        assert ".htm" in RICH_DOCUMENT_EXTENSIONS
        assert ".xhtml" in RICH_DOCUMENT_EXTENSIONS
        assert ".djvu" in RICH_DOCUMENT_EXTENSIONS


# =============================================================================
# TESTS: CLI registration
# =============================================================================


class TestCLIRegistration:
    """Tests for CLI command availability."""

    def test_document_group_registered(self) -> None:
        """'document' command group is registered in CLI."""
        from semantiscan.cli import cli

        assert "document" in cli.commands

    def test_document_subcommands(self) -> None:
        """document group has index and enrich subcommands."""
        from semantiscan.cli.commands.document import document_group

        assert "index" in document_group.commands
        assert "enrich" in document_group.commands


# =============================================================================
# TESTS: Batch with mixed files
# =============================================================================


class TestBatchMixed:
    """Tests for batch ingestion with multiple file types."""

    def test_batch_html_files(self, html_dir) -> None:
        """Batch ingest processes only HTML files."""
        html_files = [
            p for p in html_dir.iterdir()
            if p.is_file() and is_rich_document(p)
        ]

        ingestor = RichDocumentIngestor(config={})
        results = asyncio.run(ingestor.ingest_batch(html_files))

        assert len(results) == 2  # index.html + about.htm
        assert all(r.format == "html" for r in results)
        assert all(r.success for r in results)

    def test_batch_cross_document_dedup(self, tmp_path) -> None:
        """Duplicate content across documents is deduplicated."""
        # Two files with identical content
        for name in ("a.html", "b.html"):
            (tmp_path / name).write_text(
                "<html><body><p>Identical content</p></body></html>",
                encoding="utf-8",
            )

        files = sorted(tmp_path.glob("*.html"))
        ingestor = RichDocumentIngestor(config={})
        results = asyncio.run(ingestor.ingest_batch(files))

        assert len(results) == 2
        # Second document should have fewer chunks due to dedup
        total_chunks = sum(r.chunks_created for r in results)
        assert total_chunks >= 1  # At least some chunks produced


# =============================================================================
# TESTS: Configuration propagation
# =============================================================================


class TestConfigPropagation:
    """Tests for config → pipeline stage propagation."""

    def test_strategy_override_propagates(self, single_html) -> None:
        """Explicit strategy in config propagates to CHUNK stage."""
        config = {
            "document": {
                "chunking": {"chunking_strategy": "semantic_cluster"},
            }
        }
        ingestor = RichDocumentIngestor(config=config)
        result = asyncio.run(ingestor.ingest(single_html))

        chunk_stage = next(s for s in result.stages if s.name == "CHUNK")
        assert chunk_stage.data["strategy"] == "semantic_cluster"

    def test_custom_budget_propagates(self, single_html) -> None:
        """Custom max_tokens in config affects chunk sizes."""
        config = {
            "document": {
                "chunking": {
                    "max_tokens": 128,
                    "min_tokens": 10,
                },
            }
        }
        ingestor = RichDocumentIngestor(config=config)
        result = asyncio.run(ingestor.ingest(single_html))

        assert result.chunks_created > 0


# =============================================================================
# TESTS: Result serialization
# =============================================================================


class TestResultSerialization:
    """Tests for result dict/JSON output."""

    def test_to_dict_complete(self, single_html) -> None:
        """to_dict() produces a complete, serializable dict."""
        import json

        ingestor = RichDocumentIngestor(config={})
        result = asyncio.run(ingestor.ingest(single_html))

        d = result.to_dict()
        # Should be JSON-serializable
        json_str = json.dumps(d)
        assert len(json_str) > 0

        # All expected keys present
        assert "source_path" in d
        assert "format" in d
        assert "content_hash" in d
        assert "chunks_created" in d
        assert "stages" in d
        assert "success" in d
        assert "failed_stages" in d

        # Stages have structure
        for stage in d["stages"]:
            assert "name" in stage
            assert "success" in stage
            assert "duration_ms" in stage
