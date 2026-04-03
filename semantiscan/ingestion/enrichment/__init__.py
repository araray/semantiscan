# semantiscan/ingestion/enrichment/__init__.py
"""
Multimodal enrichment engines — OCR, VLM, formula, table, chart, chemistry.

Phase 2 provides:
    - :mod:`ocr_engines` — Tesseract and EasyOCR adapters
    - :mod:`language_detector` — fastText LID, langdetect, char-range fallback
    - :mod:`ocr_enricher` — OCR + LID enrichment step for DocumentIR

Phase 5 provides:
    - :mod:`formula_recognizer` — pix2tex adapter with VLM fallback
    - :mod:`table_extractor` — pdfplumber adapter with DocumentIR/VLM fallback
    - :mod:`chart_linearizer` — VLM-based chart-to-table linearization
    - :mod:`vision_captioner` — llmcore VLM adapter with placeholder fallback
    - :mod:`multimodal_enricher` — Dispatcher routing assets by kind

Phase 7 adds:
    - :mod:`chemistry_extractor` — DECIMER, OSRA, and VLM adapters
    - :class:`PaddleOcrEngine` — Tier 1 layout-aware OCR engine
    - :mod:`image_embedder` — CLIP/SigLIP image embedding

.. versionadded:: 0.40.0
   Package skeleton (Phase 0).

.. versionchanged:: 0.40.0
   Phase 2: OCR engines, language detection, OCR enrichment.
   Phase 5: Formula, table, chart, vision enrichers + dispatcher.
   Phase 7: Chemistry extractor (DECIMER / OSRA / VLM).
"""

from .language_detector import (
    CharRangeLanguageDetector,
    LangdetectLanguageDetector,
    create_language_detector,
    has_fasttext,
    has_langdetect,
)
from .ocr_engines import (
    EasyOcrEngine,
    PaddleOcrEngine,
    TesseractOcrEngine,
    create_ocr_engine,
    has_easyocr,
    has_paddleocr,
    has_tesseract,
)
from .ocr_enricher import enrich_with_language_detection, enrich_with_ocr

# Phase 5 — Multimodal enrichers
from .chart_linearizer import VlmChartLinearizer, create_chart_linearizer
from .formula_recognizer import (
    Pix2TexFormulaRecognizer,
    VlmFormulaRecognizer,
    create_formula_recognizer,
    has_pix2tex,
)
from .multimodal_enricher import MultimodalEnricher, MultimodalEnrichStats

# Phase 7 — Chemistry extractor
from .chemistry_extractor import (
    DecimerChemistryExtractor,
    OsraChemistryExtractor,
    VlmChemistryExtractor,
    create_chemistry_extractor,
    has_decimer,
    has_osra,
)

# Phase 7 — Image embedder
from .image_embedder import (
    ClipImageEmbedder,
    ImageEmbeddingResult,
    ImageEmbeddingStats,
    create_image_embedder,
    has_sentence_transformers,
)
from .table_extractor import (
    DocumentIrTableExtractor,
    PdfplumberTableExtractor,
    VlmTableExtractor,
    create_table_extractor,
    has_pdfplumber,
    rows_to_markdown,
)
from .vision_captioner import (
    LlmcoreVisionCaptioner,
    PlaceholderVisionCaptioner,
    create_vision_captioner,
    has_llmcore,
)

__all__ = [
    # OCR engines
    "TesseractOcrEngine",
    "EasyOcrEngine",
    "PaddleOcrEngine",
    "create_ocr_engine",
    "has_tesseract",
    "has_easyocr",
    "has_paddleocr",
    # Language detectors
    "CharRangeLanguageDetector",
    "LangdetectLanguageDetector",
    "create_language_detector",
    "has_fasttext",
    "has_langdetect",
    # Enrichment functions
    "enrich_with_ocr",
    "enrich_with_language_detection",
    # Formula recognizer (Phase 5)
    "Pix2TexFormulaRecognizer",
    "VlmFormulaRecognizer",
    "create_formula_recognizer",
    "has_pix2tex",
    # Table extractor (Phase 5)
    "PdfplumberTableExtractor",
    "DocumentIrTableExtractor",
    "VlmTableExtractor",
    "create_table_extractor",
    "has_pdfplumber",
    "rows_to_markdown",
    # Chart linearizer (Phase 5)
    "VlmChartLinearizer",
    "create_chart_linearizer",
    # Vision captioner (Phase 5)
    "LlmcoreVisionCaptioner",
    "PlaceholderVisionCaptioner",
    "create_vision_captioner",
    "has_llmcore",
    # Multimodal dispatcher (Phase 5)
    "MultimodalEnricher",
    "MultimodalEnrichStats",
    # Chemistry extractor (Phase 7)
    "DecimerChemistryExtractor",
    "OsraChemistryExtractor",
    "VlmChemistryExtractor",
    "create_chemistry_extractor",
    "has_decimer",
    "has_osra",
    # Image embedder (Phase 7)
    "ClipImageEmbedder",
    "ImageEmbeddingResult",
    "ImageEmbeddingStats",
    "create_image_embedder",
    "has_sentence_transformers",
]
