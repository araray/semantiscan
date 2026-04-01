# tests/ingestion/test_multimodal_enricher.py
"""
Tests for the multimodal enricher dispatcher (Phase 5).

Covers:
    - Asset routing by AssetKind
    - Formula enrichment → derived.latex
    - Table enrichment → derived.structured_table / chart_table
    - Chart enrichment → derived.chart_table / description
    - Vision captioning → derived.description
    - Chemistry enrichment → derived.smiles (deferred, stub test)
    - Graceful skip when engine is None
    - Error handling per asset
    - MultimodalEnrichStats tracking
    - Event emission per enricher
    - Asset byte resolution (blob store, filesystem)
    - has_any_engine property
    - Integration with DocumentIR

References:
    - SEMANTISCAN_RICH_DOCUMENT_INGESTOR_SPEC.md §7.6
    - SEMANTISCAN_RICH_DOCUMENT_INGESTOR_SPEC.md §18.1
    - SEMANTISCAN_RICH_DOCUMENT_INGESTOR_SPEC.md §19
"""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any

import pytest

from semantiscan.events import EventBus, EventType
from semantiscan.ingestion.enrichment.multimodal_enricher import (
    MultimodalEnricher,
    MultimodalEnrichStats,
    _CAPTION_KINDS,
    _CHART_KINDS,
    _CHEMISTRY_KINDS,
    _FORMULA_KINDS,
    _TABLE_KINDS,
)
from semantiscan.ingestion.models import (
    Asset,
    AssetDerived,
    AssetKind,
    DocumentFormat,
    DocumentIR,
    SourceLocation,
)
from semantiscan.ingestion.protocols import (
    CaptionResult,
    ChartResult,
    ChemResult,
    FormulaResult,
    TableResult,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_doc_ir_with_asset(
    kind: AssetKind,
    *,
    bytes_ref: str | None = None,
    asset_id: str = "asset_001",
) -> DocumentIR:
    """Create a minimal DocumentIR with one asset."""
    doc = DocumentIR(
        doc_id="test_doc",
        source_path="/tmp/test.pdf",
        format=DocumentFormat.PDF,
        content_hash="abc123",
    )
    asset = Asset(
        asset_id=asset_id,
        kind=kind,
        mime_type="image/png",
        bytes_ref=bytes_ref,
    )
    doc.assets.append(asset)
    return doc


class MockFormulaRecognizer:
    """Mock FormulaRecognizerProtocol."""

    def __init__(self, latex: str = "E=mc^2", confidence: float = 0.9):
        self._latex = latex
        self._confidence = confidence

    async def recognize(self, image: bytes, *, config: Any = None) -> FormulaResult:
        return FormulaResult(latex=self._latex, confidence=self._confidence)


class MockTableExtractor:
    """Mock TableExtractorProtocol."""

    def __init__(
        self,
        rows: list[list[str]] | None = None,
        markdown: str = "| A | B |",
        confidence: float = 0.85,
    ):
        self._rows = rows or [["a", "b"]]
        self._markdown = markdown
        self._confidence = confidence

    async def extract_table(self, image: bytes, *, config: Any = None) -> TableResult:
        return TableResult(
            rows=self._rows,
            markdown=self._markdown,
            confidence=self._confidence,
            headers=["A", "B"],
        )


class MockChartLinearizer:
    """Mock ChartExtractorProtocol."""

    def __init__(
        self,
        table_text: str = "| X | Y |",
        description: str = "A bar chart",
        chart_type: str = "bar",
        confidence: float = 0.8,
    ):
        self._table_text = table_text
        self._description = description
        self._chart_type = chart_type
        self._confidence = confidence

    async def linearize(self, image: bytes, *, config: Any = None) -> ChartResult:
        return ChartResult(
            table_text=self._table_text,
            description=self._description,
            chart_type=self._chart_type,
            confidence=self._confidence,
        )


class MockVisionCaptioner:
    """Mock VisionCaptionerProtocol."""

    def __init__(self, caption: str = "A photo", confidence: float = 0.75):
        self._caption = caption
        self._confidence = confidence

    async def caption(
        self, image: bytes, *, prompt: str | None = None, config: Any = None,
    ) -> CaptionResult:
        return CaptionResult(
            caption=self._caption,
            confidence=self._confidence,
            model="mock",
        )


class MockChemistryExtractor:
    """Mock ChemistryExtractorProtocol."""

    def __init__(self, smiles: str = "CCO", confidence: float = 0.85):
        self._smiles = smiles
        self._confidence = confidence

    async def recognize(self, image: bytes, *, config: Any = None) -> ChemResult:
        return ChemResult(
            smiles=self._smiles,
            iupac_name="ethanol",
            confidence=self._confidence,
        )


class MockBlobStore:
    """Mock BlobStoreProtocol."""

    def __init__(self, data: dict[str, bytes] | None = None):
        self._data = data or {}

    async def get(self, uri: str) -> bytes | None:
        return self._data.get(uri)

    async def put(self, data: bytes, *, content_type: str = "", metadata: Any = None) -> str:
        return "blob://test"

    async def exists(self, uri: str) -> bool:
        return uri in self._data

    async def delete(self, uri: str) -> bool:
        return self._data.pop(uri, None) is not None


# ---------------------------------------------------------------------------
# Kind dispatch sets
# ---------------------------------------------------------------------------


class TestKindDispatchSets:
    """Tests for the asset kind → enricher routing constants."""

    def test_formula_kinds(self):
        assert AssetKind.FORMULA_IMAGE in _FORMULA_KINDS

    def test_table_kinds(self):
        assert AssetKind.TABLE_IMAGE in _TABLE_KINDS

    def test_chart_kinds(self):
        assert AssetKind.CHART in _CHART_KINDS

    def test_chemistry_kinds(self):
        assert AssetKind.CHEMICAL_STRUCTURE in _CHEMISTRY_KINDS

    def test_caption_kinds(self):
        assert AssetKind.IMAGE in _CAPTION_KINDS
        assert AssetKind.DIAGRAM in _CAPTION_KINDS
        assert AssetKind.COVER in _CAPTION_KINDS
        assert AssetKind.VECTOR_DRAWING in _CAPTION_KINDS

    def test_no_overlap(self):
        """Dispatch sets should not overlap."""
        all_sets = [_FORMULA_KINDS, _TABLE_KINDS, _CHART_KINDS,
                    _CHEMISTRY_KINDS, _CAPTION_KINDS]
        combined = set()
        for s in all_sets:
            assert not (combined & s), f"Overlap found: {combined & s}"
            combined |= s


# ---------------------------------------------------------------------------
# has_any_engine
# ---------------------------------------------------------------------------


class TestHasAnyEngine:
    """Tests for the has_any_engine property."""

    def test_no_engines(self):
        enricher = MultimodalEnricher()
        assert enricher.has_any_engine is False

    def test_formula_only(self):
        enricher = MultimodalEnricher(formula_recognizer=MockFormulaRecognizer())
        assert enricher.has_any_engine is True

    def test_captioner_only(self):
        enricher = MultimodalEnricher(vision_captioner=MockVisionCaptioner())
        assert enricher.has_any_engine is True

    def test_all_engines(self):
        enricher = MultimodalEnricher(
            formula_recognizer=MockFormulaRecognizer(),
            table_extractor=MockTableExtractor(),
            chart_linearizer=MockChartLinearizer(),
            vision_captioner=MockVisionCaptioner(),
        )
        assert enricher.has_any_engine is True


# ---------------------------------------------------------------------------
# Formula enrichment
# ---------------------------------------------------------------------------


class TestFormulaEnrichment:
    """Tests for formula asset enrichment."""

    @pytest.mark.asyncio
    async def test_formula_populates_derived_latex(self):
        doc = _make_doc_ir_with_asset(AssetKind.FORMULA_IMAGE, bytes_ref="blob://hash.png")
        blob_store = MockBlobStore({"blob://hash.png": b"fake_formula_img"})

        enricher = MultimodalEnricher(
            formula_recognizer=MockFormulaRecognizer(latex="\\alpha + \\beta"),
            event_bus=EventBus(),
        )
        stats = await enricher.enrich_assets(doc, blob_store=blob_store)

        assert doc.assets[0].derived.latex == "\\alpha + \\beta"
        assert stats.formulas_recognized == 1

    @pytest.mark.asyncio
    async def test_formula_skipped_without_engine(self):
        doc = _make_doc_ir_with_asset(AssetKind.FORMULA_IMAGE, bytes_ref="blob://x.png")
        blob_store = MockBlobStore({"blob://x.png": b"img"})

        enricher = MultimodalEnricher(event_bus=EventBus())
        stats = await enricher.enrich_assets(doc, blob_store=blob_store)

        assert doc.assets[0].derived.latex is None
        assert stats.formulas_recognized == 0

    @pytest.mark.asyncio
    async def test_formula_event_emitted(self):
        doc = _make_doc_ir_with_asset(AssetKind.FORMULA_IMAGE, bytes_ref="blob://x.png")
        blob_store = MockBlobStore({"blob://x.png": b"img"})
        bus = EventBus()
        events = []
        bus.on(EventType.FORMULA_EXTRACTED, lambda e: events.append(e))

        enricher = MultimodalEnricher(
            formula_recognizer=MockFormulaRecognizer(),
            event_bus=bus,
        )
        await enricher.enrich_assets(doc, blob_store=blob_store)

        assert len(events) == 1
        assert events[0].data["asset_id"] == "asset_001"


# ---------------------------------------------------------------------------
# Table enrichment
# ---------------------------------------------------------------------------


class TestTableEnrichment:
    """Tests for table asset enrichment."""

    @pytest.mark.asyncio
    async def test_table_populates_derived(self):
        doc = _make_doc_ir_with_asset(AssetKind.TABLE_IMAGE, bytes_ref="blob://t.png")
        blob_store = MockBlobStore({"blob://t.png": b"table_img"})

        enricher = MultimodalEnricher(
            table_extractor=MockTableExtractor(
                rows=[["1", "2"]], markdown="| 1 | 2 |",
            ),
            event_bus=EventBus(),
        )
        stats = await enricher.enrich_assets(doc, blob_store=blob_store)

        assert doc.assets[0].derived.structured_table == [["1", "2"]]
        assert doc.assets[0].derived.chart_table == "| 1 | 2 |"
        assert stats.tables_extracted == 1

    @pytest.mark.asyncio
    async def test_table_event_emitted(self):
        doc = _make_doc_ir_with_asset(AssetKind.TABLE_IMAGE, bytes_ref="blob://t.png")
        blob_store = MockBlobStore({"blob://t.png": b"img"})
        bus = EventBus()
        events = []
        bus.on(EventType.TABLE_EXTRACTED, lambda e: events.append(e))

        enricher = MultimodalEnricher(
            table_extractor=MockTableExtractor(),
            event_bus=bus,
        )
        await enricher.enrich_assets(doc, blob_store=blob_store)
        assert len(events) == 1


# ---------------------------------------------------------------------------
# Chart enrichment
# ---------------------------------------------------------------------------


class TestChartEnrichment:
    """Tests for chart asset enrichment."""

    @pytest.mark.asyncio
    async def test_chart_populates_derived(self):
        doc = _make_doc_ir_with_asset(AssetKind.CHART, bytes_ref="blob://c.png")
        blob_store = MockBlobStore({"blob://c.png": b"chart_img"})

        enricher = MultimodalEnricher(
            chart_linearizer=MockChartLinearizer(
                table_text="| X | Y |", description="Revenue chart", chart_type="bar",
            ),
            event_bus=EventBus(),
        )
        stats = await enricher.enrich_assets(doc, blob_store=blob_store)

        assert doc.assets[0].derived.chart_table == "| X | Y |"
        assert doc.assets[0].derived.description == "Revenue chart"
        assert doc.assets[0].properties.get("chart_type") == "bar"
        assert stats.charts_linearized == 1

    @pytest.mark.asyncio
    async def test_chart_event_emitted(self):
        doc = _make_doc_ir_with_asset(AssetKind.CHART, bytes_ref="blob://c.png")
        blob_store = MockBlobStore({"blob://c.png": b"img"})
        bus = EventBus()
        events = []
        bus.on(EventType.CHART_LINEARIZED, lambda e: events.append(e))

        enricher = MultimodalEnricher(
            chart_linearizer=MockChartLinearizer(),
            event_bus=bus,
        )
        await enricher.enrich_assets(doc, blob_store=blob_store)
        assert len(events) == 1
        assert events[0].data["chart_type"] == "bar"


# ---------------------------------------------------------------------------
# Vision captioning
# ---------------------------------------------------------------------------


class TestVisionCaptioning:
    """Tests for general image captioning."""

    @pytest.mark.asyncio
    async def test_image_captioned(self):
        doc = _make_doc_ir_with_asset(AssetKind.IMAGE, bytes_ref="blob://i.png")
        blob_store = MockBlobStore({"blob://i.png": b"photo"})

        enricher = MultimodalEnricher(
            vision_captioner=MockVisionCaptioner(caption="A sunset over mountains"),
            event_bus=EventBus(),
        )
        stats = await enricher.enrich_assets(doc, blob_store=blob_store)

        assert doc.assets[0].derived.description == "A sunset over mountains"
        assert stats.images_captioned == 1

    @pytest.mark.asyncio
    async def test_diagram_captioned(self):
        doc = _make_doc_ir_with_asset(AssetKind.DIAGRAM, bytes_ref="blob://d.png")
        blob_store = MockBlobStore({"blob://d.png": b"diagram"})

        enricher = MultimodalEnricher(
            vision_captioner=MockVisionCaptioner(caption="System architecture"),
            event_bus=EventBus(),
        )
        stats = await enricher.enrich_assets(doc, blob_store=blob_store)
        assert stats.images_captioned == 1

    @pytest.mark.asyncio
    async def test_cover_captioned(self):
        doc = _make_doc_ir_with_asset(AssetKind.COVER, bytes_ref="blob://cv.png")
        blob_store = MockBlobStore({"blob://cv.png": b"cover"})

        enricher = MultimodalEnricher(
            vision_captioner=MockVisionCaptioner(caption="Book cover"),
            event_bus=EventBus(),
        )
        stats = await enricher.enrich_assets(doc, blob_store=blob_store)
        assert stats.images_captioned == 1

    @pytest.mark.asyncio
    async def test_caption_event_emitted(self):
        doc = _make_doc_ir_with_asset(AssetKind.IMAGE, bytes_ref="blob://i.png")
        blob_store = MockBlobStore({"blob://i.png": b"img"})
        bus = EventBus()
        events = []
        bus.on(EventType.IMAGE_CAPTIONED, lambda e: events.append(e))

        enricher = MultimodalEnricher(
            vision_captioner=MockVisionCaptioner(),
            event_bus=bus,
        )
        await enricher.enrich_assets(doc, blob_store=blob_store)
        assert len(events) == 1
        assert events[0].data["model"] == "mock"


# ---------------------------------------------------------------------------
# Chemistry enrichment (stub — deferred to Phase 7)
# ---------------------------------------------------------------------------


class TestChemistryEnrichment:
    """Tests for chemistry extraction routing."""

    @pytest.mark.asyncio
    async def test_chemistry_populates_derived(self):
        doc = _make_doc_ir_with_asset(
            AssetKind.CHEMICAL_STRUCTURE, bytes_ref="blob://mol.png",
        )
        blob_store = MockBlobStore({"blob://mol.png": b"molecule"})

        enricher = MultimodalEnricher(
            chemistry_extractor=MockChemistryExtractor(smiles="CCO"),
            event_bus=EventBus(),
        )
        stats = await enricher.enrich_assets(doc, blob_store=blob_store)

        assert doc.assets[0].derived.smiles == "CCO"
        assert doc.assets[0].derived.iupac_name == "ethanol"
        assert stats.chemicals_recognized == 1

    @pytest.mark.asyncio
    async def test_chemistry_skipped_without_engine(self):
        doc = _make_doc_ir_with_asset(
            AssetKind.CHEMICAL_STRUCTURE, bytes_ref="blob://mol.png",
        )
        blob_store = MockBlobStore({"blob://mol.png": b"molecule"})

        enricher = MultimodalEnricher(event_bus=EventBus())
        stats = await enricher.enrich_assets(doc, blob_store=blob_store)
        assert stats.chemicals_recognized == 0


# ---------------------------------------------------------------------------
# Asset byte resolution
# ---------------------------------------------------------------------------


class TestAssetByteResolution:
    """Tests for resolving asset bytes from different sources."""

    @pytest.mark.asyncio
    async def test_blob_store_resolution(self):
        doc = _make_doc_ir_with_asset(AssetKind.IMAGE, bytes_ref="blob://hash.png")
        blob_store = MockBlobStore({"blob://hash.png": b"blob_data"})

        enricher = MultimodalEnricher(
            vision_captioner=MockVisionCaptioner(),
            event_bus=EventBus(),
        )
        stats = await enricher.enrich_assets(doc, blob_store=blob_store)
        assert stats.images_captioned == 1  # Bytes resolved

    @pytest.mark.asyncio
    async def test_local_file_resolution(self):
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as f:
            f.write(b"local_file_data")
            fpath = f.name

        doc = _make_doc_ir_with_asset(AssetKind.IMAGE, bytes_ref=fpath)

        enricher = MultimodalEnricher(
            vision_captioner=MockVisionCaptioner(),
            event_bus=EventBus(),
        )
        stats = await enricher.enrich_assets(doc)
        assert stats.images_captioned == 1

        Path(fpath).unlink(missing_ok=True)

    @pytest.mark.asyncio
    async def test_missing_bytes_ref(self):
        doc = _make_doc_ir_with_asset(AssetKind.IMAGE, bytes_ref=None)

        enricher = MultimodalEnricher(
            vision_captioner=MockVisionCaptioner(),
            event_bus=EventBus(),
        )
        stats = await enricher.enrich_assets(doc)
        assert stats.images_captioned == 0
        assert len(stats.errors) == 1

    @pytest.mark.asyncio
    async def test_unresolvable_blob(self):
        doc = _make_doc_ir_with_asset(AssetKind.IMAGE, bytes_ref="blob://missing.png")
        blob_store = MockBlobStore({})  # Empty store

        enricher = MultimodalEnricher(
            vision_captioner=MockVisionCaptioner(),
            event_bus=EventBus(),
        )
        stats = await enricher.enrich_assets(doc, blob_store=blob_store)
        assert stats.images_captioned == 0
        assert len(stats.errors) == 1


# ---------------------------------------------------------------------------
# Error handling
# ---------------------------------------------------------------------------


class TestErrorHandling:
    """Tests for per-asset error handling."""

    @pytest.mark.asyncio
    async def test_engine_exception_caught(self):
        """Exception in enricher is caught per-asset, not pipeline-wide."""

        class FailingRecognizer:
            async def recognize(self, image, *, config=None):
                raise RuntimeError("Model OOM")

        doc = _make_doc_ir_with_asset(
            AssetKind.FORMULA_IMAGE, bytes_ref="blob://x.png",
        )
        blob_store = MockBlobStore({"blob://x.png": b"img"})

        enricher = MultimodalEnricher(
            formula_recognizer=FailingRecognizer(),
            event_bus=EventBus(),
        )
        stats = await enricher.enrich_assets(doc, blob_store=blob_store)

        assert len(stats.errors) == 1
        assert "Model OOM" in stats.errors[0][1]
        assert stats.formulas_recognized == 0

    @pytest.mark.asyncio
    async def test_partial_failure_continues(self):
        """First asset fails, second succeeds."""
        doc = DocumentIR(
            doc_id="test",
            source_path="/tmp/test.pdf",
            format=DocumentFormat.PDF,
            content_hash="abc123",
        )

        # Asset 1: formula with failing engine
        doc.assets.append(Asset(
            asset_id="fail_asset",
            kind=AssetKind.FORMULA_IMAGE,
            bytes_ref="blob://f1.png",
        ))
        # Asset 2: image with working captioner
        doc.assets.append(Asset(
            asset_id="ok_asset",
            kind=AssetKind.IMAGE,
            bytes_ref="blob://i1.png",
        ))

        class FailingRecognizer:
            async def recognize(self, image, *, config=None):
                raise RuntimeError("fail")

        blob_store = MockBlobStore({
            "blob://f1.png": b"formula",
            "blob://i1.png": b"image",
        })

        enricher = MultimodalEnricher(
            formula_recognizer=FailingRecognizer(),
            vision_captioner=MockVisionCaptioner(caption="Success"),
            event_bus=EventBus(),
        )
        stats = await enricher.enrich_assets(doc, blob_store=blob_store)

        assert len(stats.errors) == 1
        assert stats.images_captioned == 1
        assert doc.assets[1].derived.description == "Success"


# ---------------------------------------------------------------------------
# MultimodalEnrichStats
# ---------------------------------------------------------------------------


class TestMultimodalEnrichStats:
    """Tests for the stats dataclass."""

    def test_defaults(self):
        stats = MultimodalEnrichStats()
        assert stats.assets_processed == 0
        assert stats.formulas_recognized == 0
        assert stats.errors == []

    def test_to_dict(self):
        stats = MultimodalEnrichStats(
            assets_processed=5,
            formulas_recognized=2,
            tables_extracted=1,
            errors=[("a1", "err")],
            duration_ms=123.4,
        )
        d = stats.to_dict()
        assert d["assets_processed"] == 5
        assert d["formulas_recognized"] == 2
        assert d["error_count"] == 1
        assert d["duration_ms"] == 123.4


# ---------------------------------------------------------------------------
# No-assets DocumentIR
# ---------------------------------------------------------------------------


class TestNoAssets:
    """Tests for DocumentIR with no assets."""

    @pytest.mark.asyncio
    async def test_empty_assets_list(self):
        doc = DocumentIR(
            doc_id="empty",
            source_path="/tmp/empty.pdf",
            format=DocumentFormat.PDF,
            content_hash="empty123",
        )
        enricher = MultimodalEnricher(
            vision_captioner=MockVisionCaptioner(),
            event_bus=EventBus(),
        )
        stats = await enricher.enrich_assets(doc)
        assert stats.assets_processed == 0


# ---------------------------------------------------------------------------
# Confidence update
# ---------------------------------------------------------------------------


class TestConfidenceUpdate:
    """Tests for confidence score propagation."""

    @pytest.mark.asyncio
    async def test_confidence_max_preserved(self):
        """Enrichment takes max of existing and new confidence."""
        doc = _make_doc_ir_with_asset(AssetKind.IMAGE, bytes_ref="blob://i.png")
        doc.assets[0].derived.confidence = 0.95  # Pre-existing high confidence

        blob_store = MockBlobStore({"blob://i.png": b"img"})
        enricher = MultimodalEnricher(
            vision_captioner=MockVisionCaptioner(confidence=0.75),
            event_bus=EventBus(),
        )
        await enricher.enrich_assets(doc, blob_store=blob_store)

        assert doc.assets[0].derived.confidence == 0.95  # Not downgraded
