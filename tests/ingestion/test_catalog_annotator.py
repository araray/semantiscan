# tests/ingestion/test_catalog_annotator.py
"""
Tests for semantiscan.ingestion.catalog.catalog_annotator and
orchestrator Stage 6 integration.

Covers:
    - _merge_field logic (fill-only, lists, provenance)
    - _merge_resolved_fields
    - CatalogAnnotator (offline, online, internet disabled)
    - Orchestrator _stage_catalog integration
    - Event emissions (CATALOG_METADATA_EXTRACTED, WEB_ENRICHMENT_*)
    - CatalogAnnotationResult serialization

.. versionadded:: 0.40.0
   Phase 6 — Cataloging & Web Enrichment.
"""

from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from semantiscan.events import EventBus, EventType
from semantiscan.ingestion.catalog.catalog_annotator import (
    CatalogAnnotationResult,
    CatalogAnnotator,
    _merge_field,
    _merge_resolved_fields,
)
from semantiscan.ingestion.catalog.identifier_extractor import (
    IdentifierExtractionResult,
)
from semantiscan.ingestion.catalog.web_resolver import (
    BaseWebResolver,
    ResolvedField,
    ResolutionCache,
    TokenBucketRateLimiter,
    WebResolutionResult,
)
from semantiscan.ingestion.models import (
    Block,
    BlockType,
    CatalogRecord,
    DocumentFormat,
    DocumentIR,
)
from semantiscan.ingestion.orchestrator import (
    RichDocumentIngestor,
    StageResult,
)


# =============================================================================
# HELPERS
# =============================================================================


def _make_doc(
    blocks_text: list[str],
    catalog: CatalogRecord | None = None,
) -> DocumentIR:
    """Create a minimal DocumentIR with paragraph blocks.

    Texts should be long enough that the default 5% scan fraction
    captures identifiers at the start.  Use ``_PAD`` to pad short texts.
    """
    blocks = [
        Block(
            block_id=f"b{i}",
            block_type=BlockType.PARAGRAPH,
            text=text,
        )
        for i, text in enumerate(blocks_text)
    ]
    return DocumentIR(
        doc_id="test-doc",
        source_path="/tmp/test.pdf",
        format=DocumentFormat.PDF,
        content_hash="abc123",
        blocks=blocks,
        catalog=catalog or CatalogRecord(),
    )


# Padding to make test docs long enough for 5% scan fraction (~50 chars head)
_PAD = "x" * 20000


def _make_resolved_field(
    name: str, value, source: str = "crossref", confidence: float = 0.9,
) -> ResolvedField:
    """Create a ResolvedField for testing."""
    return ResolvedField(
        field_name=name,
        value=value,
        source=source,
        retrieved_at="2026-04-01T00:00:00Z",
        evidence="test-evidence",
        confidence=confidence,
    )


class MockResolver(BaseWebResolver):
    """Mock resolver for testing CatalogAnnotator."""

    provider_name = "mock_provider"
    supported_id_types = frozenset({"doi", "isbn13", "isbn10", "arxiv_id", "pmid"})

    def __init__(self, result: WebResolutionResult | None = None, **kwargs):
        super().__init__(**kwargs)
        self._result = result or WebResolutionResult(
            provider="mock_provider",
            identifier_type="doi",
            identifier_value="10.1234/x",
            success=True,
            resolved_fields=[
                _make_resolved_field("title", "Mock Title", "mock_provider"),
                _make_resolved_field("authors", ["Mock Author"], "mock_provider"),
            ],
        )

    async def _resolve_impl(self, id_type, id_value):
        r = WebResolutionResult(
            provider=self._result.provider,
            identifier_type=id_type,
            identifier_value=id_value,
            resolved_fields=list(self._result.resolved_fields),
            success=self._result.success,
            error=self._result.error,
        )
        return r


# =============================================================================
# MERGE FIELD TESTS
# =============================================================================


class TestMergeField:
    """Tests for _merge_field (fill-only semantics)."""

    def test_fill_empty_scalar(self):
        catalog = CatalogRecord()
        prov = {"source": "test", "confidence": 0.9}
        updated = _merge_field(catalog, "title", "New Title", prov)
        assert updated is True
        assert catalog.title == "New Title"
        assert "title" in catalog.provenance

    def test_skip_filled_scalar(self):
        catalog = CatalogRecord(title="Existing Title")
        prov = {"source": "test", "confidence": 0.9}
        updated = _merge_field(catalog, "title", "New Title", prov)
        assert updated is False
        assert catalog.title == "Existing Title"  # Not overwritten

    def test_alternative_recorded_in_provenance(self):
        """Skipped field should record alternative in provenance."""
        catalog = CatalogRecord(title="Existing")
        prov = {"source": "crossref", "confidence": 0.9}
        _merge_field(catalog, "title", "Alt Title", prov)
        alt_key = "title.__alt__crossref"
        assert alt_key in catalog.provenance
        assert catalog.provenance[alt_key]["alternative_value"] == "Alt Title"

    def test_merge_list_new_items(self):
        catalog = CatalogRecord(authors=["Alice"])
        prov = {"source": "test", "confidence": 0.9}
        updated = _merge_field(catalog, "authors", ["Bob", "Alice"], prov)
        assert updated is True
        assert "Bob" in catalog.authors
        assert catalog.authors.count("Alice") == 1  # No duplicate

    def test_merge_list_all_duplicates(self):
        catalog = CatalogRecord(authors=["Alice", "Bob"])
        prov = {"source": "test", "confidence": 0.9}
        updated = _merge_field(catalog, "authors", ["alice", "bob"], prov)
        assert updated is False  # Case-insensitive dedup

    def test_fill_doi_identifier(self):
        catalog = CatalogRecord()
        prov = {"source": "test", "confidence": 0.9}
        updated = _merge_field(catalog, "doi", "10.1/new", prov)
        assert updated is True
        assert catalog.identifiers["doi"] == "10.1/new"

    def test_skip_existing_doi(self):
        catalog = CatalogRecord(identifiers={"doi": "10.1/existing"})
        prov = {"source": "test", "confidence": 0.9}
        updated = _merge_field(catalog, "doi", "10.1/new", prov)
        assert updated is False
        assert catalog.identifiers["doi"] == "10.1/existing"

    def test_container_title_provenance_only(self):
        """container_title is stored in provenance, not a direct field."""
        catalog = CatalogRecord()
        prov = {"source": "crossref", "confidence": 0.9}
        updated = _merge_field(catalog, "container_title", "Nature", prov)
        assert updated is False  # Not a direct field
        assert "container_title" in catalog.provenance

    def test_unknown_field_skipped(self):
        catalog = CatalogRecord()
        prov = {"source": "test", "confidence": 0.9}
        updated = _merge_field(catalog, "nonexistent_field", "value", prov)
        assert updated is False

    def test_fill_none_to_zero(self):
        """page_count=None should be filled."""
        catalog = CatalogRecord()
        prov = {"source": "test", "confidence": 0.9}
        updated = _merge_field(catalog, "page_count", 42, prov)
        assert updated is True
        assert catalog.page_count == 42


# =============================================================================
# MERGE RESOLVED FIELDS
# =============================================================================


class TestMergeResolvedFields:
    """Tests for _merge_resolved_fields."""

    def test_merge_multiple_fields(self):
        catalog = CatalogRecord()
        fields = [
            _make_resolved_field("title", "Test Title"),
            _make_resolved_field("authors", ["A", "B"]),
            _make_resolved_field("publisher", "Publisher"),
        ]
        added, skipped = _merge_resolved_fields(catalog, fields)
        assert added == 3
        assert skipped == 0
        assert catalog.title == "Test Title"
        assert catalog.authors == ["A", "B"]
        assert catalog.publisher == "Publisher"

    def test_partial_merge(self):
        catalog = CatalogRecord(title="Existing")
        fields = [
            _make_resolved_field("title", "New Title"),
            _make_resolved_field("publisher", "New Publisher"),
        ]
        added, skipped = _merge_resolved_fields(catalog, fields)
        assert added == 1  # Only publisher
        assert skipped == 1  # Title skipped

    def test_empty_fields(self):
        catalog = CatalogRecord()
        added, skipped = _merge_resolved_fields(catalog, [])
        assert added == 0
        assert skipped == 0


# =============================================================================
# CATALOG ANNOTATOR — OFFLINE (NO INTERNET)
# =============================================================================


class TestCatalogAnnotatorOffline:
    """Tests for CatalogAnnotator with internet disabled."""

    @pytest.mark.asyncio
    async def test_identifiers_extracted_no_internet(self):
        doc = _make_doc(["DOI: 10.1038/test123\n" + _PAD])
        annotator = CatalogAnnotator(config={
            "allow_internet_access": False,
        })
        result = await annotator.annotate(doc)

        assert result.identifier_result is not None
        assert "doi" in result.identifier_result.identifiers
        assert result.internet_enabled is False
        assert len(result.web_results) == 0
        # Identifier should be in catalog
        assert doc.catalog.identifiers.get("doi") == "10.1038/test123"

    @pytest.mark.asyncio
    async def test_empty_document(self):
        doc = _make_doc([])
        annotator = CatalogAnnotator(config={})
        result = await annotator.annotate(doc)
        assert result.identifier_result is not None
        assert result.identifier_result.identifiers == {}

    @pytest.mark.asyncio
    async def test_existing_identifiers_preserved(self):
        catalog = CatalogRecord(identifiers={"doi": "10.existing/x"})
        doc = _make_doc(["DOI: 10.new/y\n" + _PAD], catalog=catalog)
        annotator = CatalogAnnotator(config={})
        result = await annotator.annotate(doc)
        # Existing identifier preserved (not overwritten by extraction)
        assert doc.catalog.identifiers["doi"] == "10.existing/x"

    @pytest.mark.asyncio
    async def test_allow_internet_default_false(self):
        annotator = CatalogAnnotator(config={})
        assert annotator.allow_internet is False

    @pytest.mark.asyncio
    async def test_multiple_identifier_types(self):
        doc = _make_doc([
            "DOI: 10.1234/test\n"
            "ISBN 9780374533557\n"
            "arXiv:2301.07041\n"
            "PMID: 87654321\n"
            + _PAD,
        ])
        annotator = CatalogAnnotator(config={})
        result = await annotator.annotate(doc, )
        ids = doc.catalog.identifiers
        assert "doi" in ids
        assert "isbn13" in ids
        assert "arxiv_id" in ids
        assert "pmid" in ids


# =============================================================================
# CATALOG ANNOTATOR — ONLINE (WITH MOCK RESOLVERS)
# =============================================================================


class TestCatalogAnnotatorOnline:
    """Tests for CatalogAnnotator with internet enabled and mock resolvers."""

    @pytest.mark.asyncio
    async def test_web_enrichment_fills_catalog(self):
        doc = _make_doc(["DOI: 10.1038/test\n" + _PAD])
        mock_result = WebResolutionResult(
            provider="mock",
            identifier_type="doi",
            identifier_value="10.1038/test",
            success=True,
            resolved_fields=[
                _make_resolved_field("title", "Resolved Title", "mock"),
                _make_resolved_field("authors", ["Author A"], "mock"),
            ],
        )
        mock_resolver = MockResolver(result=mock_result)

        annotator = CatalogAnnotator(
            config={"allow_internet_access": True},
            resolvers={"crossref": mock_resolver},
        )

        # Override the resolution order to use our mock
        with patch.dict(
            "semantiscan.ingestion.catalog.catalog_annotator.DEFAULT_RESOLUTION_ORDER",
            {"doi": ["crossref"]},
        ):
            result = await annotator.annotate(doc)

        assert result.internet_enabled is True
        assert result.fields_added >= 1
        assert doc.catalog.title == "Resolved Title"
        assert "Author A" in doc.catalog.authors

    @pytest.mark.asyncio
    async def test_web_failure_does_not_crash(self):
        doc = _make_doc(["DOI: 10.1234/fail\n" + _PAD])
        fail_result = WebResolutionResult(
            provider="mock",
            identifier_type="doi",
            identifier_value="10.1234/fail",
            success=False,
            error="Server error",
        )
        mock_resolver = MockResolver(result=fail_result)

        annotator = CatalogAnnotator(
            config={"allow_internet_access": True},
            resolvers={"crossref": mock_resolver},
        )
        with patch.dict(
            "semantiscan.ingestion.catalog.catalog_annotator.DEFAULT_RESOLUTION_ORDER",
            {"doi": ["crossref"]},
        ):
            result = await annotator.annotate(doc)

        assert result.internet_enabled is True
        assert len(result.web_results) >= 1
        assert result.web_results[0].success is False

    @pytest.mark.asyncio
    async def test_no_httpx_skips_web(self):
        doc = _make_doc(["DOI: 10.1234/x\n" + _PAD])
        annotator = CatalogAnnotator(
            config={"allow_internet_access": True},
        )
        with patch(
            "semantiscan.ingestion.catalog.catalog_annotator.has_httpx",
            return_value=False,
        ):
            result = await annotator.annotate(doc)

        assert result.internet_enabled is False

    @pytest.mark.asyncio
    async def test_no_resolvers_skips_web(self):
        doc = _make_doc(["DOI: 10.1234/x\n" + _PAD])
        annotator = CatalogAnnotator(
            config={"allow_internet_access": True},
            resolvers={},  # Empty
        )
        result = await annotator.annotate(doc)
        assert result.internet_enabled is True
        assert len(result.web_results) == 0

    @pytest.mark.asyncio
    async def test_fill_only_no_overwrite(self):
        """Resolved metadata should not overwrite existing catalog fields."""
        catalog = CatalogRecord(title="Original Title")
        doc = _make_doc(["DOI: 10.1234/x\n" + _PAD], catalog=catalog)

        mock_result = WebResolutionResult(
            provider="mock",
            identifier_type="doi",
            identifier_value="10.1234/x",
            success=True,
            resolved_fields=[
                _make_resolved_field("title", "Resolved Title", "mock"),
                _make_resolved_field("publisher", "Resolved Publisher", "mock"),
            ],
        )
        mock_resolver = MockResolver(result=mock_result)
        annotator = CatalogAnnotator(
            config={"allow_internet_access": True},
            resolvers={"crossref": mock_resolver},
        )
        with patch.dict(
            "semantiscan.ingestion.catalog.catalog_annotator.DEFAULT_RESOLUTION_ORDER",
            {"doi": ["crossref"]},
        ):
            result = await annotator.annotate(doc)

        # Title preserved, publisher filled
        assert doc.catalog.title == "Original Title"
        assert doc.catalog.publisher == "Resolved Publisher"
        assert result.fields_added >= 1
        assert result.fields_skipped >= 1

    @pytest.mark.asyncio
    async def test_first_success_stops_fallback(self):
        """Once a provider succeeds, fallback providers are skipped."""
        calls = []

        class TrackingResolver(MockResolver):
            async def _resolve_impl(self, id_type, id_value):
                calls.append(self.provider_name)
                return await super()._resolve_impl(id_type, id_value)

        r1 = TrackingResolver()
        r1.provider_name = "primary"
        r2 = TrackingResolver()
        r2.provider_name = "fallback"

        doc = _make_doc(["DOI: 10.1234/x\n" + _PAD])
        annotator = CatalogAnnotator(
            config={"allow_internet_access": True},
            resolvers={"primary": r1, "fallback": r2},
        )
        with patch.dict(
            "semantiscan.ingestion.catalog.catalog_annotator.DEFAULT_RESOLUTION_ORDER",
            {"doi": ["primary", "fallback"]},
        ):
            await annotator.annotate(doc)

        assert calls == ["primary"]  # Fallback not called


# =============================================================================
# CATALOG ANNOTATION RESULT SERIALIZATION
# =============================================================================


class TestCatalogAnnotationResult:
    """Tests for CatalogAnnotationResult."""

    def test_to_dict_empty(self):
        result = CatalogAnnotationResult()
        d = result.to_dict()
        assert d["identifiers_extracted"] == []
        assert d["web_resolutions"] == 0
        assert d["fields_added"] == 0

    def test_to_dict_populated(self):
        result = CatalogAnnotationResult(
            identifier_result=IdentifierExtractionResult(
                identifiers={"doi": "10.1234/x"},
            ),
            web_results=[
                WebResolutionResult(
                    provider="crossref", identifier_type="doi",
                    identifier_value="10.1234/x", success=True,
                ),
            ],
            fields_added=3,
            fields_skipped=1,
            internet_enabled=True,
        )
        d = result.to_dict()
        assert d["identifiers_extracted"] == ["doi"]
        assert d["web_resolutions"] == 1
        assert d["web_successes"] == 1
        assert d["fields_added"] == 3
        assert d["internet_enabled"] is True


# =============================================================================
# ORCHESTRATOR INTEGRATION
# =============================================================================


class TestOrchestratorCatalogStage:
    """Tests for orchestrator _stage_catalog integration."""

    def _make_ingestor(self, config: dict | None = None) -> RichDocumentIngestor:
        """Create an ingestor with minimal config."""
        return RichDocumentIngestor(
            config=config or {"document": {"enrichment": {}}},
        )

    @pytest.mark.asyncio
    async def test_catalog_stage_runs(self):
        """_stage_catalog should execute without error."""
        from semantiscan.ingestion.orchestrator import (
            RichDocumentIngestResult,
        )

        ingestor = self._make_ingestor()
        doc = _make_doc(["DOI: 10.1/test\n" + _PAD])
        result = RichDocumentIngestResult(source_path="/tmp/test.pdf")

        await ingestor._stage_catalog(doc, result)

        assert len(result.stages) == 1
        assert result.stages[0].name == "CATALOG"
        assert result.stages[0].success is True
        assert "stub" not in str(result.stages[0].diagnostics).lower()

    @pytest.mark.asyncio
    async def test_catalog_stage_emits_metadata_event(self):
        from semantiscan.ingestion.orchestrator import (
            RichDocumentIngestResult,
        )

        events = []
        bus = EventBus()
        bus.on(
            EventType.CATALOG_METADATA_EXTRACTED,
            lambda e: events.append(e),
        )
        bus.on(
            EventType.DOCUMENT_CATALOG_COMPLETED,
            lambda e: events.append(e),
        )

        ingestor = RichDocumentIngestor(
            config={"document": {"enrichment": {}}},
            event_bus=bus,
        )
        doc = _make_doc(["DOI: 10.1234/event-test\n" + _PAD])
        result = RichDocumentIngestResult(source_path="/tmp/test.pdf")

        await ingestor._stage_catalog(doc, result)

        event_types = [e.event_type for e in events]
        assert EventType.CATALOG_METADATA_EXTRACTED in event_types
        assert EventType.DOCUMENT_CATALOG_COMPLETED in event_types

    @pytest.mark.asyncio
    async def test_catalog_stage_populates_identifiers(self):
        from semantiscan.ingestion.orchestrator import (
            RichDocumentIngestResult,
        )

        ingestor = self._make_ingestor()
        doc = _make_doc([
            "arXiv:2301.07041\nISBN 9780374533557\n" + _PAD,
        ])
        result = RichDocumentIngestResult(source_path="/tmp/test.pdf")

        await ingestor._stage_catalog(doc, result)

        assert "arxiv_id" in doc.catalog.identifiers
        assert "isbn13" in doc.catalog.identifiers

    @pytest.mark.asyncio
    async def test_catalog_stage_graceful_on_error(self):
        """Catalog stage failure should not crash pipeline."""
        from semantiscan.ingestion.orchestrator import (
            RichDocumentIngestResult,
        )

        ingestor = self._make_ingestor()
        doc = _make_doc(["x" * 100])
        result = RichDocumentIngestResult(source_path="/tmp/test.pdf")

        with patch(
            "semantiscan.ingestion.catalog.catalog_annotator.extract_identifiers",
            side_effect=RuntimeError("test error"),
        ):
            await ingestor._stage_catalog(doc, result)

        assert len(result.stages) == 1
        assert result.stages[0].name == "CATALOG"
        assert result.stages[0].success is False
        assert "test error" in result.stages[0].error

    @pytest.mark.asyncio
    async def test_catalog_stage_web_enrichment_events(self):
        """Web enrichment success/failure should emit events."""
        from semantiscan.ingestion.orchestrator import (
            RichDocumentIngestResult,
        )

        events = []
        bus = EventBus()
        bus.on(EventType.WEB_ENRICHMENT_COMPLETED, lambda e: events.append(e))
        bus.on(EventType.WEB_ENRICHMENT_FAILED, lambda e: events.append(e))

        mock_result = WebResolutionResult(
            provider="mock",
            identifier_type="doi",
            identifier_value="10.1234/x",
            success=True,
            resolved_fields=[
                _make_resolved_field("title", "Title", "mock"),
            ],
        )
        mock_resolver = MockResolver(result=mock_result)

        ingestor = RichDocumentIngestor(
            config={"document": {
                "enrichment": {"allow_internet_access": True},
            }},
            event_bus=bus,
        )

        doc = _make_doc(["DOI: 10.1234/event-web\n" + _PAD])
        result = RichDocumentIngestResult(source_path="/tmp/test.pdf")

        with patch(
            "semantiscan.ingestion.catalog.catalog_annotator.create_resolvers",
            return_value={"crossref": mock_resolver},
        ), patch.dict(
            "semantiscan.ingestion.catalog.catalog_annotator.DEFAULT_RESOLUTION_ORDER",
            {"doi": ["crossref"]},
        ):
            await ingestor._stage_catalog(doc, result)

        event_types = [e.event_type for e in events]
        assert EventType.WEB_ENRICHMENT_COMPLETED in event_types

    @pytest.mark.asyncio
    async def test_catalog_stage_data_in_result(self):
        """StageResult.data should contain annotation summary."""
        from semantiscan.ingestion.orchestrator import (
            RichDocumentIngestResult,
        )

        ingestor = self._make_ingestor()
        doc = _make_doc(["DOI: 10.1234/data-test\n" + _PAD])
        result = RichDocumentIngestResult(source_path="/tmp/test.pdf")

        await ingestor._stage_catalog(doc, result)

        stage = result.stages[0]
        assert "identifiers_extracted" in stage.data
        assert "web_resolutions" in stage.data
        assert "fields_added" in stage.data

    @pytest.mark.asyncio
    async def test_catalog_stage_no_identifiers(self):
        """Empty document should succeed with empty identifiers."""
        from semantiscan.ingestion.orchestrator import (
            RichDocumentIngestResult,
        )

        ingestor = self._make_ingestor()
        doc = _make_doc(["This text has no identifiers"])
        result = RichDocumentIngestResult(source_path="/tmp/test.pdf")

        await ingestor._stage_catalog(doc, result)

        assert result.stages[0].success is True
        assert "No identifiers found" in str(result.stages[0].diagnostics)
