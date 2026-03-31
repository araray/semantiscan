# semantiscan/ingestion/__init__.py
"""
Rich Document Ingestion package for Semantiscan.

Provides a production-grade, multilingual, multimodal document ingestor for
HTML, PDF, EPUB, and DJVU formats.  Extends the existing six-stage ingestion
pipeline with format-specific extraction, normalization, and enrichment.

Package structure::

    ingestion/
    ├── models.py          — DocumentIR data model
    ├── protocols.py       — Extraction/enrichment protocols
    ├── extractors/        — Format-specific extractors (Phase 1)
    ├── enrichment/        — OCR, VLM, formula, table engines (Phase 2/5)
    ├── chunking/          — Domain-adaptive chunkers (Phase 3)
    ├── catalog/           — Metadata extraction & web enrichment (Phase 6)
    └── blob_store/        — Binary asset storage

References:
    - SEMANTISCAN_RICH_DOCUMENT_INGESTOR_SPEC.md (Part XVII)

.. versionadded:: 0.40.0
"""

from .extractors import DjvuExtractor, EpubExtractor, HtmlExtractor, PdfExtractor
from .models import (
    Asset,
    AssetDerived,
    AssetKind,
    Block,
    BlockType,
    CatalogRecord,
    DocumentFormat,
    DocumentIR,
    PageInfo,
    SourceLocation,
    SpineItem,
)
from .normalize import NormalizationResult, ProvenanceMap, ProvenanceSpan, nfkc_normalize, normalize
from .protocols import (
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

__all__ = [
    # Models
    "DocumentFormat",
    "BlockType",
    "AssetKind",
    "SourceLocation",
    "Block",
    "AssetDerived",
    "Asset",
    "PageInfo",
    "SpineItem",
    "CatalogRecord",
    "DocumentIR",
    # Extractors
    "HtmlExtractor",
    "PdfExtractor",
    "EpubExtractor",
    "DjvuExtractor",
    # Normalizer
    "normalize",
    "nfkc_normalize",
    "NormalizationResult",
    "ProvenanceMap",
    "ProvenanceSpan",
    # Protocols
    "DocumentExtractorProtocol",
    "OcrEngineProtocol",
    "VisionCaptionerProtocol",
    "FormulaRecognizerProtocol",
    "TableExtractorProtocol",
    "ChartExtractorProtocol",
    "ChemistryExtractorProtocol",
    "LanguageIdentifierProtocol",
    "BlobStoreProtocol",
    # Result types
    "OcrResult",
    "CaptionResult",
    "FormulaResult",
    "TableResult",
    "ChartResult",
    "ChemResult",
    "LanguageResult",
]
