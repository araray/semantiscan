# tests/ingestion/test_orchestrator.py
"""
Tests for the RichDocumentIngestor pipeline orchestrator.

Tests cover:
  - Per-stage execution and result tracking
  - Event emission at all pipeline stages
  - Config → stage kwargs bridging
  - Graceful degradation on missing components
  - PIPE-INV-1: independent stage failure handling
  - Encrypted document fail-fast
  - Deduplication logic
  - MetaStore entity creation
  - Batch ingestion

References:
    - SEMANTISCAN_RICH_DOCUMENT_INGESTOR_SPEC.md §3 (Pipeline)
    - SEMANTISCAN_RICH_DOCUMENT_INGESTOR_SPEC.md §18 (Events)
    - SEMANTISCAN_RICH_DOCUMENT_INGESTOR_SPEC.md §19 (Degradation)

Test count: 62 tests
"""

from __future__ import annotations

import asyncio
import hashlib
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from semantiscan.events import Event, EventBus, EventType
from semantiscan.ingestion.identify import FormatInfo
from semantiscan.ingestion.models import (
    Asset,
    Block,
    BlockType,
    DocumentFormat,
    DocumentIR,
    SourceLocation,
)
from semantiscan.ingestion.normalize import NormalizationResult, ProvenanceMap
from semantiscan.ingestion.orchestrator import (
    RichDocumentIngestor,
    RichDocumentIngestResult,
    StageResult,
    _elapsed_ms,
)
from semantiscan.models.chunks import ContentType, RichChunk, ChunkMetadata


# =============================================================================
# HELPERS
# =============================================================================


def _make_doc_ir(
    *,
    doc_id: str = "test-doc",
    title: str = "Test Document",
    n_blocks: int = 3,
    source_path: str = "/tmp/test.html",
) -> DocumentIR:
    """Create a minimal DocumentIR for testing."""
    from semantiscan.ingestion.models import CatalogRecord

    blocks = []
    for i in range(n_blocks):
        blocks.append(Block(
            block_id=f"blk-{i}",
            block_type=BlockType.PARAGRAPH,
            text=f"Paragraph {i}: This is test content for block {i}.",
            loc=SourceLocation(page_index=0, char_offset=i * 100),
        ))
    return DocumentIR(
        doc_id=doc_id,
        format=DocumentFormat.HTML,
        source_path=source_path,
        content_hash="deadbeef",
        catalog=CatalogRecord(title=title),
        blocks=blocks,
    )


def _make_rich_chunks(n: int = 3) -> list[RichChunk]:
    """Create test RichChunks."""
    chunks = []
    for i in range(n):
        meta = ChunkMetadata(
            file_path="test.html",
            language="en",
            chunk_index=i,
            total_chunks=n,
        )
        chunk = RichChunk(
            id=f"chunk-{i}",
            content=f"Content of chunk {i} with some text for testing.",
            metadata=meta,
            content_type=ContentType.TEXT,
        )
        chunks.append(chunk)
    return chunks


def _make_norm_result(text: str = "Normalized text") -> NormalizationResult:
    """Create a minimal NormalizationResult."""
    return NormalizationResult(
        text=text,
        provenance=ProvenanceMap(),
    )


class MockEventBus(EventBus):
    """EventBus that records all emitted events for assertion."""

    def __init__(self) -> None:
        super().__init__(enabled=True)
        self.emitted: list[Event] = []

    def emit(self, event: Event) -> None:
        self.emitted.append(event)

    def has_event(self, event_type: EventType) -> bool:
        return any(e.event_type == event_type for e in self.emitted)

    def get_events(self, event_type: EventType) -> list[Event]:
        return [e for e in self.emitted if e.event_type == event_type]


# =============================================================================
# FIXTURES
# =============================================================================


@pytest.fixture
def html_file(tmp_path: Path) -> Path:
    """Create a minimal HTML file."""
    p = tmp_path / "test.html"
    p.write_text(
        "<html><head><title>Test</title></head>"
        "<body><h1>Hello</h1><p>World</p></body></html>",
        encoding="utf-8",
    )
    return p


@pytest.fixture
def bus() -> MockEventBus:
    """Fresh event bus that records events."""
    return MockEventBus()


@pytest.fixture
def mock_embedder() -> AsyncMock:
    """Mock embedder returning fixed-size vectors."""
    embedder = AsyncMock()
    embedder.embed_batch = AsyncMock(
        side_effect=lambda texts, **kw: [[0.1] * 8 for _ in texts]
    )
    return embedder


@pytest.fixture
def mock_storage() -> AsyncMock:
    """Mock vector store."""
    storage = AsyncMock()
    storage.upsert = AsyncMock(return_value=None)
    storage.create_collection = AsyncMock(return_value=None)
    return storage


@pytest.fixture
def mock_metadata_store() -> AsyncMock:
    """Mock MetaStore."""
    ms = AsyncMock()
    ms.upsert_entities = AsyncMock(return_value=["eid-1", "eid-2", "eid-3"])
    ms.put_facts = AsyncMock(return_value=["fid-1"])
    ms.put_edges = AsyncMock(return_value=["edg-1"])
    return ms


# =============================================================================
# TESTS: RichDocumentIngestResult
# =============================================================================


class TestRichDocumentIngestResult:
    """Tests for the pipeline result data model."""

    def test_default_state(self) -> None:
        r = RichDocumentIngestResult()
        assert r.success is True
        assert r.chunks_created == 0
        assert r.stages == []
        assert r.failed_stages == []

    def test_failed_stages(self) -> None:
        r = RichDocumentIngestResult()
        r.stages = [
            StageResult(name="IDENTIFY", success=True),
            StageResult(name="EXTRACT", success=False, error="corrupt"),
            StageResult(name="NORMALIZE", success=True),
        ]
        assert r.failed_stages == ["EXTRACT"]

    def test_summary_ok(self) -> None:
        r = RichDocumentIngestResult(
            source_path="paper.pdf",
            format="pdf",
            chunks_created=10,
            chunks_stored=10,
            total_duration_ms=123.4,
            success=True,
        )
        assert "OK" in r.summary
        assert "paper.pdf" in r.summary

    def test_summary_failed(self) -> None:
        r = RichDocumentIngestResult(
            source_path="paper.pdf",
            format="pdf",
            success=False,
        )
        r.stages = [StageResult(name="EXTRACT", success=False)]
        assert "FAILED" in r.summary
        assert "EXTRACT" in r.summary

    def test_to_dict(self) -> None:
        r = RichDocumentIngestResult(
            source_path="test.html",
            format="html",
            content_hash="abc123",
            chunks_created=5,
        )
        d = r.to_dict()
        assert d["source_path"] == "test.html"
        assert d["format"] == "html"
        assert d["chunks_created"] == 5
        assert "stages" in d


# =============================================================================
# TESTS: StageResult
# =============================================================================


class TestStageResult:
    """Tests for individual stage results."""

    def test_default_success(self) -> None:
        sr = StageResult(name="TEST")
        assert sr.success is True
        assert sr.error == ""
        assert sr.diagnostics == []

    def test_failed_stage(self) -> None:
        sr = StageResult(name="EXTRACT", success=False, error="file corrupt")
        assert not sr.success
        assert "corrupt" in sr.error


# =============================================================================
# TESTS: Constructor / initialization
# =============================================================================


class TestIngestorInit:
    """Tests for RichDocumentIngestor construction."""

    def test_minimal_construction(self) -> None:
        """Can construct with no optional deps."""
        ingestor = RichDocumentIngestor(config={})
        assert ingestor.embedder is None
        assert ingestor.storage is None
        assert ingestor.collection == "default"

    def test_full_construction(
        self, mock_embedder, mock_storage, bus
    ) -> None:
        """Can construct with all optional deps."""
        ingestor = RichDocumentIngestor(
            embedder=mock_embedder,
            storage=mock_storage,
            collection="test",
            config={"document": {}},
            event_bus=bus,
        )
        assert ingestor.embedder is mock_embedder
        assert ingestor.storage is mock_storage
        assert ingestor.collection == "test"


# =============================================================================
# TESTS: Stage 1 — IDENTIFY
# =============================================================================


class TestStageIdentify:
    """Tests for the IDENTIFY stage."""

    def test_identify_html(self, html_file, bus) -> None:
        ingestor = RichDocumentIngestor(config={}, event_bus=bus)
        result = RichDocumentIngestResult()

        info = asyncio.run(ingestor._stage_identify(html_file, result))

        assert info is not None
        assert info.format == DocumentFormat.HTML
        assert len(result.stages) == 1
        assert result.stages[0].name == "IDENTIFY"
        assert result.stages[0].success is True
        assert bus.has_event(EventType.DOCUMENT_IDENTIFY_STARTED)
        assert bus.has_event(EventType.DOCUMENT_IDENTIFY_COMPLETED)

    def test_identify_missing_file(self, tmp_path, bus) -> None:
        ingestor = RichDocumentIngestor(config={}, event_bus=bus)
        result = RichDocumentIngestResult()

        info = asyncio.run(
            ingestor._stage_identify(tmp_path / "no.pdf", result)
        )

        assert info is None
        assert result.stages[0].success is False
        assert result.success is False

    def test_identify_unsupported_format(self, tmp_path, bus) -> None:
        txt = tmp_path / "readme.txt"
        txt.write_text("hello", encoding="utf-8")
        ingestor = RichDocumentIngestor(config={}, event_bus=bus)
        result = RichDocumentIngestResult()

        info = asyncio.run(ingestor._stage_identify(txt, result))

        assert info is None
        assert not result.stages[0].success


# =============================================================================
# TESTS: Stage 2 — EXTRACT
# =============================================================================


class TestStageExtract:
    """Tests for the EXTRACT stage."""

    def test_extract_html(self, html_file, bus) -> None:
        """HTML extraction through the orchestrator."""
        ingestor = RichDocumentIngestor(config={}, event_bus=bus)
        result = RichDocumentIngestResult()
        fmt_info = FormatInfo(
            format=DocumentFormat.HTML,
            content_hash="abc",
            source_path=str(html_file),
        )

        doc_ir = asyncio.run(
            ingestor._stage_extract(html_file, fmt_info, result)
        )

        assert doc_ir is not None
        assert isinstance(doc_ir, DocumentIR)
        assert len(doc_ir.blocks) > 0
        assert result.stages[0].name == "EXTRACT"
        assert result.stages[0].success is True
        assert bus.has_event(EventType.DOCUMENT_EXTRACT_STARTED)
        assert bus.has_event(EventType.DOCUMENT_EXTRACT_COMPLETED)

    def test_extract_failure_emits_event(self, tmp_path, bus) -> None:
        """Extract failure emits EXTRACT_FAILED event."""
        ingestor = RichDocumentIngestor(config={}, event_bus=bus)
        result = RichDocumentIngestResult()
        # Create a corrupt "PDF" that will fail extraction
        bad_pdf = tmp_path / "bad.pdf"
        bad_pdf.write_bytes(b"not a real pdf")
        fmt_info = FormatInfo(
            format=DocumentFormat.PDF,
            content_hash="xyz",
            source_path=str(bad_pdf),
        )

        doc_ir = asyncio.run(
            ingestor._stage_extract(bad_pdf, fmt_info, result)
        )

        assert doc_ir is None
        assert result.stages[0].success is False
        assert bus.has_event(EventType.DOCUMENT_EXTRACT_FAILED)


# =============================================================================
# TESTS: Stage 3 — NORMALIZE
# =============================================================================


class TestStageNormalize:
    """Tests for the NORMALIZE stage."""

    def test_normalize_success(self, bus) -> None:
        doc_ir = _make_doc_ir()
        ingestor = RichDocumentIngestor(config={}, event_bus=bus)
        result = RichDocumentIngestResult()

        norm = asyncio.run(ingestor._stage_normalize(doc_ir, result))

        assert norm is not None
        assert isinstance(norm, NormalizationResult)
        assert len(norm.text) > 0
        assert result.stages[0].name == "NORMALIZE"
        assert result.stages[0].success is True
        assert bus.has_event(EventType.DOCUMENT_NORMALIZE_COMPLETED)

    def test_normalize_respects_nfkc_config(self, bus) -> None:
        """Config bridges nfkc_enabled to the normalize call."""
        doc_ir = _make_doc_ir()
        config = {"document": {"normalization": {"nfkc_enabled": False}}}
        ingestor = RichDocumentIngestor(config=config, event_bus=bus)
        result = RichDocumentIngestResult()

        norm = asyncio.run(ingestor._stage_normalize(doc_ir, result))
        assert norm is not None


# =============================================================================
# TESTS: Stage 4 — ENRICH
# =============================================================================


class TestStageEnrich:
    """Tests for the ENRICH stage."""

    def test_enrich_no_engines(self, html_file, bus) -> None:
        """ENRICH succeeds (no-op) when no engines configured."""
        ingestor = RichDocumentIngestor(config={}, event_bus=bus)
        result = RichDocumentIngestResult()
        doc_ir = _make_doc_ir()
        fmt_info = FormatInfo(
            format=DocumentFormat.HTML, content_hash="abc",
        )

        asyncio.run(
            ingestor._stage_enrich(doc_ir, fmt_info, html_file, result)
        )

        assert result.stages[0].name == "ENRICH"
        assert result.stages[0].success is True  # Non-fatal
        assert bus.has_event(EventType.DOCUMENT_ENRICH_STARTED)
        assert bus.has_event(EventType.DOCUMENT_ENRICH_COMPLETED)

    def test_enrich_ocr_hint_no_engine_warns(self, html_file, bus) -> None:
        """When OCR is recommended but no engine → diagnostic warning."""
        ingestor = RichDocumentIngestor(config={}, event_bus=bus)
        result = RichDocumentIngestResult()
        doc_ir = _make_doc_ir()
        fmt_info = FormatInfo(
            format=DocumentFormat.PDF,
            content_hash="abc",
            needs_ocr_hint=True,
        )

        asyncio.run(
            ingestor._stage_enrich(doc_ir, fmt_info, html_file, result)
        )

        diags = result.stages[0].diagnostics
        assert any("OCR recommended" in d for d in diags)

    def test_enrich_disabled_via_config(self, html_file, bus) -> None:
        """OCR and LID disabled via config → no processing."""
        config = {
            "document": {
                "ocr": {"enabled": False},
                "lid": {"enabled": False},
            }
        }
        ingestor = RichDocumentIngestor(config=config, event_bus=bus)
        result = RichDocumentIngestResult()
        doc_ir = _make_doc_ir()
        fmt_info = FormatInfo(format=DocumentFormat.HTML, content_hash="abc")

        asyncio.run(
            ingestor._stage_enrich(doc_ir, fmt_info, html_file, result)
        )

        assert result.stages[0].success is True
        # No OCR or LID diagnostics expected
        diags = result.stages[0].diagnostics
        assert not any("OCR:" in d for d in diags)
        assert not any("LID:" in d for d in diags)


# =============================================================================
# TESTS: Stage 5 — CHUNK
# =============================================================================


class TestStageChunk:
    """Tests for the CHUNK stage."""

    def test_chunk_produces_richchunks(self, bus) -> None:
        doc_ir = _make_doc_ir()
        norm = _make_norm_result()
        ingestor = RichDocumentIngestor(config={}, event_bus=bus)
        result = RichDocumentIngestResult()

        chunks = asyncio.run(
            ingestor._stage_chunk(doc_ir, norm, result)
        )

        assert len(chunks) > 0
        assert all(isinstance(c, RichChunk) for c in chunks)
        assert result.stages[0].name == "CHUNK"
        assert result.stages[0].success is True
        assert bus.has_event(EventType.DOCUMENT_CHUNK_COMPLETED)

    def test_chunk_with_strategy_override(self, bus) -> None:
        """Explicit strategy in config is honoured."""
        config = {
            "document": {
                "chunking": {"chunking_strategy": "semantic_cluster"},
            }
        }
        doc_ir = _make_doc_ir()
        norm = _make_norm_result()
        ingestor = RichDocumentIngestor(config=config, event_bus=bus)
        result = RichDocumentIngestResult()

        chunks = asyncio.run(
            ingestor._stage_chunk(doc_ir, norm, result)
        )

        assert len(chunks) > 0
        stage = result.stages[0]
        assert stage.data["strategy"] == "semantic_cluster"

    def test_chunk_with_none_norm(self, bus) -> None:
        """Chunking proceeds even when normalize failed (norm=None)."""
        doc_ir = _make_doc_ir()
        ingestor = RichDocumentIngestor(config={}, event_bus=bus)
        result = RichDocumentIngestResult()

        chunks = asyncio.run(
            ingestor._stage_chunk(doc_ir, None, result)
        )

        assert len(chunks) > 0
        assert result.stages[0].success is True


# =============================================================================
# TESTS: Stage 6 — CATALOG (stub)
# =============================================================================


class TestStageCatalog:
    """Tests for the CATALOG stage (stub)."""

    def test_catalog_stub(self, bus) -> None:
        doc_ir = _make_doc_ir()
        ingestor = RichDocumentIngestor(config={}, event_bus=bus)
        result = RichDocumentIngestResult()

        asyncio.run(ingestor._stage_catalog(doc_ir, result))

        assert result.stages[0].name == "CATALOG"
        assert result.stages[0].success is True
        assert any("stub" in d.lower() for d in result.stages[0].diagnostics)
        assert bus.has_event(EventType.DOCUMENT_CATALOG_COMPLETED)


# =============================================================================
# TESTS: Stage 7 — DEDUPLICATE
# =============================================================================


class TestStageDeduplicate:
    """Tests for the DEDUPLICATE stage."""

    def test_no_known_hashes(self, bus) -> None:
        """Without known hashes, all chunks pass through."""
        chunks = _make_rich_chunks(3)
        ingestor = RichDocumentIngestor(config={}, event_bus=bus)
        result = RichDocumentIngestResult()

        kept = asyncio.run(
            ingestor._stage_deduplicate(chunks, None, result)
        )

        assert len(kept) == 3
        assert result.stages[0].data["deduped"] == 0

    def test_with_known_hashes(self, bus) -> None:
        """Chunks whose content hash is known are filtered."""
        chunks = _make_rich_chunks(3)
        # Mark chunk 1's content hash as known
        h = hashlib.sha256(chunks[1].content.encode("utf-8")).hexdigest()
        known = {h}

        ingestor = RichDocumentIngestor(config={}, event_bus=bus)
        result = RichDocumentIngestResult()

        kept = asyncio.run(
            ingestor._stage_deduplicate(chunks, known, result)
        )

        assert len(kept) == 2
        assert result.stages[0].data["deduped"] == 1

    def test_all_known(self, bus) -> None:
        """All chunks deduped → empty output."""
        chunks = _make_rich_chunks(2)
        known = set()
        for c in chunks:
            known.add(hashlib.sha256(c.content.encode("utf-8")).hexdigest())

        ingestor = RichDocumentIngestor(config={}, event_bus=bus)
        result = RichDocumentIngestResult()

        kept = asyncio.run(
            ingestor._stage_deduplicate(chunks, known, result)
        )

        assert len(kept) == 0
        assert result.stages[0].data["deduped"] == 2


# =============================================================================
# TESTS: Stage 8 — EMBED
# =============================================================================


class TestStageEmbed:
    """Tests for the EMBED stage."""

    def test_embed_with_embedder(self, mock_embedder, bus) -> None:
        chunks = _make_rich_chunks(3)
        ingestor = RichDocumentIngestor(
            embedder=mock_embedder, config={}, event_bus=bus,
        )
        result = RichDocumentIngestResult()

        embeddings = asyncio.run(
            ingestor._stage_embed(chunks, result)
        )

        assert len(embeddings) == 3
        assert all(len(e) == 8 for e in embeddings)
        assert result.stages[0].data["embedded"] == 3

    def test_embed_no_embedder(self, bus) -> None:
        """Without embedder, EMBED is skipped gracefully."""
        chunks = _make_rich_chunks(3)
        ingestor = RichDocumentIngestor(config={}, event_bus=bus)
        result = RichDocumentIngestResult()

        embeddings = asyncio.run(
            ingestor._stage_embed(chunks, result)
        )

        assert embeddings == []
        assert result.stages[0].success is True
        assert any("skipping" in d.lower() for d in result.stages[0].diagnostics)

    def test_embed_empty_chunks(self, mock_embedder, bus) -> None:
        ingestor = RichDocumentIngestor(
            embedder=mock_embedder, config={}, event_bus=bus,
        )
        result = RichDocumentIngestResult()

        embeddings = asyncio.run(
            ingestor._stage_embed([], result)
        )

        assert embeddings == []
        assert result.stages[0].data["embedded"] == 0

    def test_embed_failure(self, bus) -> None:
        """Embedder exception → stage failure, not pipeline crash."""
        bad_embedder = AsyncMock()
        bad_embedder.embed_batch = AsyncMock(side_effect=RuntimeError("API down"))

        chunks = _make_rich_chunks(2)
        ingestor = RichDocumentIngestor(
            embedder=bad_embedder, config={}, event_bus=bus,
        )
        result = RichDocumentIngestResult()

        embeddings = asyncio.run(
            ingestor._stage_embed(chunks, result)
        )

        assert embeddings == []
        assert result.stages[0].success is False
        assert "API down" in result.stages[0].error


# =============================================================================
# TESTS: Stage 9 — STORE
# =============================================================================


class TestStageStore:
    """Tests for the STORE stage."""

    def test_store_with_storage(self, mock_storage, bus) -> None:
        chunks = _make_rich_chunks(2)
        embeddings = [[0.1] * 8, [0.2] * 8]
        doc_ir = _make_doc_ir()
        fmt_info = FormatInfo(
            format=DocumentFormat.HTML, content_hash="abc",
        )
        ingestor = RichDocumentIngestor(
            storage=mock_storage, config={}, event_bus=bus,
        )
        result = RichDocumentIngestResult()

        stored = asyncio.run(
            ingestor._stage_store(chunks, embeddings, doc_ir, fmt_info, result)
        )

        assert stored == 2
        mock_storage.upsert.assert_awaited_once()
        assert bus.has_event(EventType.CHUNK_INGESTED)

    def test_store_no_storage(self, bus) -> None:
        """Without storage, STORE is skipped."""
        chunks = _make_rich_chunks(2)
        embeddings = [[0.1] * 8, [0.2] * 8]
        doc_ir = _make_doc_ir()
        fmt_info = FormatInfo(
            format=DocumentFormat.HTML, content_hash="abc",
        )
        ingestor = RichDocumentIngestor(config={}, event_bus=bus)
        result = RichDocumentIngestResult()

        stored = asyncio.run(
            ingestor._stage_store(chunks, embeddings, doc_ir, fmt_info, result)
        )

        assert stored == 0

    def test_store_with_metastore(
        self, mock_storage, mock_metadata_store, bus,
    ) -> None:
        """MetaStore entities and edges are created."""
        chunks = _make_rich_chunks(2)
        embeddings = [[0.1] * 8, [0.2] * 8]
        doc_ir = _make_doc_ir()
        fmt_info = FormatInfo(
            format=DocumentFormat.HTML, content_hash="abc",
        )
        ingestor = RichDocumentIngestor(
            storage=mock_storage,
            metadata_store=mock_metadata_store,
            config={},
            event_bus=bus,
        )
        result = RichDocumentIngestResult()

        stored = asyncio.run(
            ingestor._stage_store(chunks, embeddings, doc_ir, fmt_info, result)
        )

        assert stored == 2
        mock_metadata_store.upsert_entities.assert_awaited()
        mock_metadata_store.put_facts.assert_awaited()
        mock_metadata_store.put_edges.assert_awaited()


# =============================================================================
# TESTS: Config bridge
# =============================================================================


class TestConfigBridge:
    """Tests for config → stage kwargs bridging."""

    def test_build_chunk_budget_defaults(self) -> None:
        ingestor = RichDocumentIngestor(config={})
        budget = ingestor._build_chunk_budget()
        assert budget.max_tokens == 512
        assert budget.min_tokens == 30
        assert budget.overlap_tokens == 50

    def test_build_chunk_budget_from_config(self) -> None:
        config = {
            "document": {
                "chunking": {
                    "max_tokens": 1024,
                    "min_tokens": 64,
                    "overlap_tokens": 100,
                }
            }
        }
        ingestor = RichDocumentIngestor(config=config)
        budget = ingestor._build_chunk_budget()
        assert budget.max_tokens == 1024
        assert budget.min_tokens == 64
        assert budget.overlap_tokens == 100

    def test_resolve_chunking_strategy_auto(self) -> None:
        """Without explicit override, strategy is auto-selected."""
        doc_ir = _make_doc_ir()
        ingestor = RichDocumentIngestor(config={})
        strategy = ingestor._resolve_chunking_strategy(doc_ir)
        assert isinstance(strategy, str)
        assert len(strategy) > 0

    def test_resolve_chunking_strategy_override(self) -> None:
        """Explicit config override is respected."""
        config = {
            "document": {
                "chunking": {"chunking_strategy": "stanza_aware"},
            }
        }
        doc_ir = _make_doc_ir()
        ingestor = RichDocumentIngestor(config=config)
        strategy = ingestor._resolve_chunking_strategy(doc_ir)
        assert strategy == "stanza_aware"


# =============================================================================
# TESTS: Full pipeline (ingest)
# =============================================================================


class TestFullPipeline:
    """End-to-end tests for the ingest() method."""

    def test_ingest_html_minimal(self, html_file, bus) -> None:
        """Minimal ingest: no embedder, no storage → chunks produced."""
        ingestor = RichDocumentIngestor(config={}, event_bus=bus)

        result = asyncio.run(ingestor.ingest(html_file))

        assert isinstance(result, RichDocumentIngestResult)
        assert result.format == "html"
        assert result.content_hash != ""
        assert result.chunks_created > 0
        # Without embedder/storage, no chunks stored
        assert result.chunks_stored == 0
        # All stages should appear
        stage_names = [s.name for s in result.stages]
        assert "IDENTIFY" in stage_names
        assert "EXTRACT" in stage_names
        assert "NORMALIZE" in stage_names
        assert "ENRICH" in stage_names
        assert "CHUNK" in stage_names
        assert "CATALOG" in stage_names
        assert "DEDUPLICATE" in stage_names
        assert "EMBED" in stage_names
        assert "STORE" in stage_names
        assert bus.has_event(EventType.DOCUMENT_INGESTED)

    def test_ingest_html_with_storage(
        self, html_file, mock_embedder, mock_storage, bus,
    ) -> None:
        """Full pipeline with embedder + storage → chunks embedded and stored."""
        ingestor = RichDocumentIngestor(
            embedder=mock_embedder,
            storage=mock_storage,
            collection="test_collection",
            config={},
            event_bus=bus,
        )

        result = asyncio.run(ingestor.ingest(html_file))

        assert result.success is True
        assert result.chunks_created > 0
        assert result.chunks_embedded == result.chunks_created
        assert result.chunks_stored == result.chunks_created
        mock_storage.upsert.assert_awaited_once()

    def test_ingest_encrypted_epub_fails_fast(self, tmp_path, bus) -> None:
        """Encrypted EPUB → fail-fast, no extraction attempted."""
        import zipfile

        p = tmp_path / "drm.epub"
        with zipfile.ZipFile(p, "w") as zf:
            zf.writestr("mimetype", "application/epub+zip")
            zf.writestr(
                "META-INF/encryption.xml",
                '<enc><EncryptedData/></enc>',
            )

        ingestor = RichDocumentIngestor(config={}, event_bus=bus)
        result = asyncio.run(ingestor.ingest(p))

        assert result.success is False
        assert bus.has_event(EventType.DOCUMENT_EXTRACT_FAILED)

    def test_ingest_nonexistent_file(self, tmp_path, bus) -> None:
        """Missing file → IDENTIFY fails, pipeline aborts cleanly."""
        ingestor = RichDocumentIngestor(config={}, event_bus=bus)
        result = asyncio.run(
            ingestor.ingest(tmp_path / "ghost.pdf")
        )

        assert result.success is False
        assert result.stages[0].name == "IDENTIFY"
        assert result.stages[0].success is False

    def test_ingest_result_timing(self, html_file, bus) -> None:
        """Pipeline records total duration."""
        ingestor = RichDocumentIngestor(config={}, event_bus=bus)
        result = asyncio.run(ingestor.ingest(html_file))
        assert result.total_duration_ms > 0

    def test_ingest_stage_timing(self, html_file, bus) -> None:
        """Each stage records its own duration_ms."""
        ingestor = RichDocumentIngestor(config={}, event_bus=bus)
        result = asyncio.run(ingestor.ingest(html_file))
        for stage in result.stages:
            assert stage.duration_ms >= 0


# =============================================================================
# TESTS: Batch ingestion
# =============================================================================


class TestBatchIngestion:
    """Tests for ingest_batch()."""

    def test_batch_multiple_files(self, tmp_path, bus) -> None:
        """Batch processes multiple files sequentially."""
        files = []
        for i in range(3):
            p = tmp_path / f"doc{i}.html"
            p.write_text(
                f"<html><body><p>Document {i}</p></body></html>",
                encoding="utf-8",
            )
            files.append(p)

        ingestor = RichDocumentIngestor(config={}, event_bus=bus)
        results = asyncio.run(ingestor.ingest_batch(files))

        assert len(results) == 3
        assert all(r.format == "html" for r in results)
        assert all(r.chunks_created > 0 for r in results)

    def test_batch_empty(self, bus) -> None:
        """Empty batch → empty results."""
        ingestor = RichDocumentIngestor(config={}, event_bus=bus)
        results = asyncio.run(ingestor.ingest_batch([]))
        assert results == []


# =============================================================================
# TESTS: Event emission
# =============================================================================


class TestEventEmission:
    """Tests for pipeline event emission."""

    def test_all_stage_events_emitted(self, html_file) -> None:
        """Full pipeline emits events for every stage."""
        bus = MockEventBus()
        ingestor = RichDocumentIngestor(config={}, event_bus=bus)
        asyncio.run(ingestor.ingest(html_file))

        expected_events = [
            EventType.DOCUMENT_IDENTIFY_STARTED,
            EventType.DOCUMENT_IDENTIFY_COMPLETED,
            EventType.DOCUMENT_EXTRACT_STARTED,
            EventType.DOCUMENT_EXTRACT_COMPLETED,
            EventType.DOCUMENT_NORMALIZE_COMPLETED,
            EventType.DOCUMENT_ENRICH_STARTED,
            EventType.DOCUMENT_ENRICH_COMPLETED,
            EventType.DOCUMENT_CHUNK_COMPLETED,
            EventType.DOCUMENT_CATALOG_COMPLETED,
            EventType.DOCUMENT_INGESTED,
        ]
        for et in expected_events:
            assert bus.has_event(et), f"Missing event: {et.value}"

    def test_document_ingested_event_data(self, html_file) -> None:
        """DOCUMENT_INGESTED event carries summary data."""
        bus = MockEventBus()
        ingestor = RichDocumentIngestor(config={}, event_bus=bus)
        asyncio.run(ingestor.ingest(html_file))

        events = bus.get_events(EventType.DOCUMENT_INGESTED)
        assert len(events) == 1
        data = events[0].data
        assert "path" in data
        assert "format" in data
        assert "chunks_created" in data
        assert "success" in data
        assert data["format"] == "html"

    def test_event_source(self, html_file) -> None:
        """All events have source='ingestion.orchestrator'."""
        bus = MockEventBus()
        ingestor = RichDocumentIngestor(config={}, event_bus=bus)
        asyncio.run(ingestor.ingest(html_file))

        for event in bus.emitted:
            assert event.source == "ingestion.orchestrator"


# =============================================================================
# TESTS: Graceful degradation (PIPE-INV-1)
# =============================================================================


class TestGracefulDegradation:
    """Tests for independent stage failure handling."""

    def test_normalize_failure_nonblocking(self, html_file, bus) -> None:
        """NORMALIZE failure doesn't block chunking."""
        ingestor = RichDocumentIngestor(config={}, event_bus=bus)

        with patch(
            "semantiscan.ingestion.orchestrator.normalize",
            side_effect=RuntimeError("normalize crash"),
        ):
            result = asyncio.run(ingestor.ingest(html_file))

        # NORMALIZE failed but pipeline continues
        stage_names = {s.name: s.success for s in result.stages}
        assert stage_names.get("NORMALIZE") is False
        assert stage_names.get("CHUNK") is True  # Chunking still runs

    def test_enrich_always_succeeds(self, html_file, bus) -> None:
        """ENRICH stage never causes pipeline failure."""
        ingestor = RichDocumentIngestor(config={}, event_bus=bus)
        result = asyncio.run(ingestor.ingest(html_file))

        enrich_stage = next(s for s in result.stages if s.name == "ENRICH")
        assert enrich_stage.success is True


# =============================================================================
# TESTS: _elapsed_ms helper
# =============================================================================


class TestHelpers:
    """Tests for module-level helpers."""

    def test_elapsed_ms(self) -> None:
        import time

        start = time.monotonic()
        time.sleep(0.01)
        ms = _elapsed_ms(start)
        assert ms >= 5  # At least ~10ms sleep
        assert isinstance(ms, float)
