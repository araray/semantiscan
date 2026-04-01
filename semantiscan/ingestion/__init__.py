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
from .identify import (
    RICH_DOCUMENT_EXTENSIONS,
    FormatInfo,
    compute_content_hash,
    detect_format,
    identify,
    is_rich_document,
)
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
from .chunking import (
    ChunkBudget,
    chunk_document,
    chunk_entity_centric,
    chunk_hierarchical,
    chunk_joint_context,
    chunk_semantic_cluster,
    chunk_stanza_aware,
    select_chunking_strategy,
)
from .orchestrator import (
    RichDocumentIngestor,
    RichDocumentIngestResult,
    StageResult,
)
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
    # Identify (Phase 4)
    "RICH_DOCUMENT_EXTENSIONS",
    "FormatInfo",
    "compute_content_hash",
    "detect_format",
    "identify",
    "is_rich_document",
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
    # Orchestrator (Phase 4)
    "RichDocumentIngestor",
    "RichDocumentIngestResult",
    "StageResult",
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
    # Chunking (Phase 3)
    "ChunkBudget",
    "chunk_document",
    "chunk_hierarchical",
    "chunk_semantic_cluster",
    "chunk_stanza_aware",
    "chunk_entity_centric",
    "chunk_joint_context",
    "select_chunking_strategy",
]
