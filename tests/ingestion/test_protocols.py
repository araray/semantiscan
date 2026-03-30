# tests/ingestion/test_protocols.py
"""
Unit tests for ingestion protocols (Appendix B).

Verifies that:
    1. All protocols are ``@runtime_checkable``.
    2. Concrete stubs satisfy ``isinstance()`` checks.
    3. Result dataclasses have correct defaults and fields.
    4. Structural subtyping works (duck-typing via Protocol).

Test target: ~25 tests.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from semantiscan.ingestion.models import DocumentFormat, DocumentIR
from semantiscan.ingestion.protocols import (
    BlobStoreProtocol,
    CaptionResult,
    ChartExtractorProtocol,
    ChartResult,
    ChemistryExtractorProtocol,
    ChemResult,
    DocumentExtractorProtocol,
    FormulaRecognizerProtocol,
    FormulaResult,
    LanguageIdentifierProtocol,
    LanguageResult,
    OcrEngineProtocol,
    OcrResult,
    TableExtractorProtocol,
    TableResult,
    VisionCaptionerProtocol,
)


# =============================================================================
# STUB IMPLEMENTATIONS — for runtime_checkable validation
# =============================================================================


class _StubExtractor:
    async def extract(self, path: Path, *, config: dict[str, Any] | None = None) -> DocumentIR:
        return DocumentIR(doc_id="stub", source_path=str(path), format=DocumentFormat.HTML, content_hash="x" * 64)

    @property
    def supported_formats(self) -> list[DocumentFormat]:
        return [DocumentFormat.HTML]


class _StubOcr:
    async def ocr(self, image: bytes, *, languages: list[str] | None = None, config: dict[str, Any] | None = None) -> OcrResult:
        return OcrResult(text="stub", confidence=1.0)

    @property
    def engine_name(self) -> str:
        return "stub"


class _StubCaptioner:
    async def caption(self, image: bytes, *, prompt: str | None = None, config: dict[str, Any] | None = None) -> CaptionResult:
        return CaptionResult(caption="stub")


class _StubFormulaRecognizer:
    async def recognize(self, image: bytes, *, config: dict[str, Any] | None = None) -> FormulaResult:
        return FormulaResult(latex="x^2")


class _StubTableExtractor:
    async def extract_table(self, image: bytes, *, config: dict[str, Any] | None = None) -> TableResult:
        return TableResult(rows=[["a", "b"]])


class _StubChartExtractor:
    async def linearize(self, image: bytes, *, config: dict[str, Any] | None = None) -> ChartResult:
        return ChartResult(table_text="x,y\n1,2")


class _StubChemistryExtractor:
    async def recognize(self, image: bytes, *, config: dict[str, Any] | None = None) -> ChemResult:
        return ChemResult(smiles="CCO")


class _StubLanguageIdentifier:
    async def identify(self, text: str, *, config: dict[str, Any] | None = None) -> LanguageResult:
        return LanguageResult(language="en", confidence=0.99)


class _StubBlobStore:
    async def put(self, data: bytes, *, content_type: str = "application/octet-stream", metadata: dict[str, str] | None = None) -> str:
        return "blob://abc.bin"

    async def get(self, uri: str) -> bytes | None:
        return None

    async def delete(self, uri: str) -> bool:
        return False

    async def exists(self, uri: str) -> bool:
        return False


# =============================================================================
# RUNTIME CHECKABLE TESTS
# =============================================================================


class TestProtocolRuntimeCheckable:
    """Verify all protocols are runtime_checkable and stubs satisfy them."""

    def test_document_extractor_isinstance(self):
        assert isinstance(_StubExtractor(), DocumentExtractorProtocol)

    def test_ocr_engine_isinstance(self):
        assert isinstance(_StubOcr(), OcrEngineProtocol)

    def test_vision_captioner_isinstance(self):
        assert isinstance(_StubCaptioner(), VisionCaptionerProtocol)

    def test_formula_recognizer_isinstance(self):
        assert isinstance(_StubFormulaRecognizer(), FormulaRecognizerProtocol)

    def test_table_extractor_isinstance(self):
        assert isinstance(_StubTableExtractor(), TableExtractorProtocol)

    def test_chart_extractor_isinstance(self):
        assert isinstance(_StubChartExtractor(), ChartExtractorProtocol)

    def test_chemistry_extractor_isinstance(self):
        assert isinstance(_StubChemistryExtractor(), ChemistryExtractorProtocol)

    def test_language_identifier_isinstance(self):
        assert isinstance(_StubLanguageIdentifier(), LanguageIdentifierProtocol)

    def test_blob_store_isinstance(self):
        assert isinstance(_StubBlobStore(), BlobStoreProtocol)

    def test_non_conforming_object_rejected(self):
        """A plain dict should NOT satisfy any protocol."""
        assert not isinstance({}, DocumentExtractorProtocol)
        assert not isinstance({}, OcrEngineProtocol)
        assert not isinstance({}, BlobStoreProtocol)


# =============================================================================
# RESULT DATACLASS TESTS
# =============================================================================


class TestOcrResult:
    def test_defaults(self):
        r = OcrResult(text="hello")
        assert r.confidence == 0.0
        assert r.language is None
        assert r.word_boxes == []

    def test_full(self):
        r = OcrResult(
            text="hello world",
            confidence=0.92,
            language="en",
            word_boxes=[("hello", 0.0, 0.0, 50.0, 20.0, 0.95)],
        )
        assert len(r.word_boxes) == 1


class TestCaptionResult:
    def test_defaults(self):
        r = CaptionResult(caption="A cat")
        assert r.confidence == 0.0
        assert r.model == ""


class TestFormulaResult:
    def test_defaults(self):
        r = FormulaResult(latex=r"\frac{a}{b}")
        assert r.mathml is None
        assert r.confidence == 0.0


class TestTableResult:
    def test_with_data(self):
        r = TableResult(
            rows=[["A", "B"], ["1", "2"]],
            markdown="| A | B |\n|---|---|\n| 1 | 2 |",
            headers=["A", "B"],
            confidence=0.88,
        )
        assert len(r.rows) == 2
        assert r.headers == ["A", "B"]


class TestChartResult:
    def test_defaults(self):
        r = ChartResult()
        assert r.table_text == ""
        assert r.chart_type == ""


class TestChemResult:
    def test_defaults(self):
        r = ChemResult()
        assert r.smiles == ""
        assert r.inchi == ""


class TestLanguageResult:
    def test_with_alternatives(self):
        r = LanguageResult(
            language="pt",
            confidence=0.85,
            alternatives=[("es", 0.10), ("it", 0.03)],
        )
        assert r.language == "pt"
        assert len(r.alternatives) == 2
