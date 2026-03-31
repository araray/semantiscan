# semantiscan/ingestion/enrichment/__init__.py
"""
Multimodal enrichment engines — OCR, VLM, formula, table, chart, chemistry.

Phase 2 provides:
    - :mod:`ocr_engines` — Tesseract and EasyOCR adapters
    - :mod:`language_detector` — fastText LID, langdetect, char-range fallback
    - :mod:`ocr_enricher` — OCR + LID enrichment step for DocumentIR

Phase 5 will add:
    - Formula recognizer (pix2tex)
    - Table extractor (pdfplumber / Camelot)
    - Chart linearizer (DePlot / VLM)
    - Vision captioner (BLIP-2 / Florence via llmcore)
    - Chemistry extractor (DECIMER / ChemVLM)

.. versionadded:: 0.40.0
   Package skeleton (Phase 0).

.. versionchanged:: 0.40.0
   Phase 2: OCR engines, language detection, OCR enrichment.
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
    TesseractOcrEngine,
    create_ocr_engine,
    has_easyocr,
    has_tesseract,
)
from .ocr_enricher import enrich_with_language_detection, enrich_with_ocr

__all__ = [
    # OCR engines
    "TesseractOcrEngine",
    "EasyOcrEngine",
    "create_ocr_engine",
    "has_tesseract",
    "has_easyocr",
    # Language detectors
    "CharRangeLanguageDetector",
    "LangdetectLanguageDetector",
    "create_language_detector",
    "has_fasttext",
    "has_langdetect",
    # Enrichment functions
    "enrich_with_ocr",
    "enrich_with_language_detection",
]
