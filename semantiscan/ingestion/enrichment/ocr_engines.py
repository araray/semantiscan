# semantiscan/ingestion/enrichment/ocr_engines.py
"""
OCR engine adapters — pluggable backends for text extraction from images.

Implements :class:`~semantiscan.ingestion.protocols.OcrEngineProtocol` with
three concrete engines:

- **PaddleOcrEngine** (Tier 1, P2): Wraps ``paddleocr`` — layout-aware,
  100+ languages, CPU-viable with PP-OCRv4.  Highest throughput tier;
  detects text regions + recognizes characters in a two-stage pipeline.
  Optional GPU acceleration for large documents.

- **TesseractOcrEngine** (Tier 3, P0): Wraps ``pytesseract`` — mature,
  widely deployed, 100+ languages via LSTM models.  CPU-only, no GPU
  required.  This is the baseline fallback engine.

- **EasyOcrEngine** (Tier 3, P1): Wraps ``easyocr`` — better multilingual
  support (80+ languages), optional GPU acceleration.  Slightly heavier
  than Tesseract but produces better results on noisy scans.

All engines are **optional dependencies** — import failure is handled
gracefully.  The factory function :func:`create_ocr_engine` selects the
appropriate engine based on configuration and availability.

Engine selection strategy (§6.1):
    1. If PaddleOCR (Tier 1) is configured and available, prefer it.
    2. Tesseract serves as the lightweight baseline for all environments.
    3. EasyOCR as a secondary option for better multilingual coverage.

All engines:
    - Accept raw image bytes (PNG/JPEG/TIFF).
    - Return :class:`~semantiscan.ingestion.protocols.OcrResult` with text,
      confidence, optional word boxes, and detected language.
    - Run OCR in a thread executor to avoid blocking the async event loop.
    - Handle errors gracefully — never crash the pipeline.

References:
    - SEMANTISCAN_RICH_DOCUMENT_INGESTOR_SPEC.md §6.1 (OCR Engines)
    - SEMANTISCAN_RICH_DOCUMENT_INGESTOR_SPEC.md §19 (Graceful Degradation)
    - SEMANTISCAN_RICH_DOCUMENT_INGESTOR_SPEC.md Appendix A (Model Matrix)

.. versionadded:: 0.40.0
"""

from __future__ import annotations

import asyncio
import importlib.util
import io
import logging
import tempfile
from functools import partial
from pathlib import Path
from typing import Any

from semantiscan.ingestion.protocols import OcrResult

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Optional dependency detection
# ---------------------------------------------------------------------------

try:
    import pytesseract
    from PIL import Image as PILImage

    _HAS_TESSERACT = True
except ImportError:
    _HAS_TESSERACT = False

# EasyOCR: detect availability WITHOUT importing the module.
# `import easyocr` triggers `import torchvision` which is heavy (~5s) and
# can crash on torch/torchvision version mismatches.  We use find_spec()
# for instant detection and defer the real import to first use in
# EasyOcrEngine._get_reader().
#
# _easyocr_mod is populated lazily on first use.  Tests can patch it
# directly via @patch("...._easyocr_mod", mock) — if it's non-None the
# lazy import is skipped.
_HAS_EASYOCR = importlib.util.find_spec("easyocr") is not None
_easyocr_mod: Any = None  # populated lazily; patchable by tests

# PaddleOCR: detect availability WITHOUT importing the module.
# `import paddleocr` triggers PaddlePaddle framework init which is
# extremely slow (~10-30s).  We use importlib.util.find_spec() for a
# near-instant availability check and defer the real import to first
# use inside PaddleOcrEngine._get_engine().
_HAS_PADDLEOCR = importlib.util.find_spec("paddleocr") is not None


def has_tesseract() -> bool:
    """Return True if pytesseract and Pillow are importable."""
    return _HAS_TESSERACT


def has_easyocr() -> bool:
    """Return True if easyocr is importable."""
    return _HAS_EASYOCR


def has_paddleocr() -> bool:
    """Return True if paddleocr is importable."""
    return _HAS_PADDLEOCR


# ---------------------------------------------------------------------------
# Language code mapping: BCP47 → Tesseract 3-letter codes
# ---------------------------------------------------------------------------

# Tesseract uses its own 3-letter language codes (e.g., "eng", "deu", "fra").
# This mapping covers common BCP47 → Tesseract conversions.  Missing codes
# are passed through as-is (Tesseract may or may not accept them).
_BCP47_TO_TESSERACT: dict[str, str] = {
    "en": "eng",
    "de": "deu",
    "fr": "fra",
    "es": "spa",
    "pt": "por",
    "it": "ita",
    "nl": "nld",
    "ru": "rus",
    "zh": "chi_sim",
    "zh-Hans": "chi_sim",
    "zh-Hant": "chi_tra",
    "ja": "jpn",
    "ko": "kor",
    "ar": "ara",
    "hi": "hin",
    "pl": "pol",
    "uk": "ukr",
    "cs": "ces",
    "sv": "swe",
    "da": "dan",
    "fi": "fin",
    "no": "nor",
    "tr": "tur",
    "el": "ell",
    "he": "heb",
    "th": "tha",
    "vi": "vie",
    "ro": "ron",
    "hu": "hun",
    "bg": "bul",
    "hr": "hrv",
    "sk": "slk",
    "sl": "slv",
    "lt": "lit",
    "lv": "lav",
    "et": "est",
    "fa": "fas",
}


def _bcp47_to_tesseract(codes: list[str] | None) -> str:
    """Convert BCP47 language codes to Tesseract ``-l`` string.

    Args:
        codes: BCP47 language hints, e.g. ``["en", "de"]``.

    Returns:
        Tesseract language string, e.g. ``"eng+deu"``.
        Falls back to ``"eng"`` if codes is None or empty.
    """
    if not codes:
        return "eng"
    tess_codes = []
    for code in codes:
        mapped = _BCP47_TO_TESSERACT.get(code)
        if mapped:
            tess_codes.append(mapped)
        else:
            # Try base language (strip region subtag)
            base = code.split("-")[0]
            mapped = _BCP47_TO_TESSERACT.get(base, base)
            tess_codes.append(mapped)
    return "+".join(tess_codes) if tess_codes else "eng"


# ---------------------------------------------------------------------------
# Tesseract OCR Engine
# ---------------------------------------------------------------------------


class TesseractOcrEngine:
    """OCR engine backed by Tesseract 5 via pytesseract.

    Implements :class:`OcrEngineProtocol`.

    Tesseract is the P0 baseline OCR engine — available everywhere via
    ``apt install tesseract-ocr`` and pip ``pytesseract``.  No GPU required.

    Configuration options (passed via ``config`` dict):
        - ``tesseract_cmd``: Path to tesseract binary (default: auto-detect).
        - ``psm``: Page segmentation mode (default: 3 = fully automatic).
        - ``oem``: OCR engine mode (default: 3 = LSTM + legacy).
        - ``dpi``: Resolution hint for image (default: 300).
        - ``custom_config``: Raw Tesseract config string.

    Args:
        default_languages: Default language codes (BCP47) when none
            are specified per-call.  Default: ``["en"]``.
        tesseract_cmd: Path to the tesseract binary.  If None,
            pytesseract auto-detects.

    Raises:
        RuntimeError: If pytesseract is not installed.
    """

    def __init__(
        self,
        *,
        default_languages: list[str] | None = None,
        tesseract_cmd: str | None = None,
    ) -> None:
        if not _HAS_TESSERACT:
            raise RuntimeError(
                "pytesseract is required for TesseractOcrEngine. "
                "Install with: pip install pytesseract Pillow"
            )
        self._default_languages = default_languages or ["en"]
        if tesseract_cmd:
            pytesseract.pytesseract.tesseract_cmd = tesseract_cmd

    @property
    def engine_name(self) -> str:
        """Name of the underlying OCR engine."""
        return "tesseract"

    async def ocr(
        self,
        image: bytes,
        *,
        languages: list[str] | None = None,
        config: dict[str, Any] | None = None,
    ) -> OcrResult:
        """Perform OCR on an image using Tesseract.

        Runs Tesseract in a thread executor to avoid blocking the
        async event loop.

        Args:
            image: Raw image bytes (PNG, JPEG, TIFF, etc.).
            languages: BCP47 language hints for OCR.
            config: Engine-specific configuration overrides.

        Returns:
            :class:`OcrResult` with extracted text, confidence, and
            optional word-level bounding boxes.
        """
        cfg = config or {}
        langs = languages or self._default_languages
        tess_lang = _bcp47_to_tesseract(langs)

        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(
            None,
            partial(self._ocr_sync, image, tess_lang, cfg),
        )

    def _ocr_sync(
        self,
        image_bytes: bytes,
        tess_lang: str,
        cfg: dict[str, Any],
    ) -> OcrResult:
        """Synchronous Tesseract OCR — runs in thread executor.

        Args:
            image_bytes: Raw image bytes.
            tess_lang: Tesseract language string (e.g. ``"eng+deu"``).
            cfg: Engine-specific config overrides.

        Returns:
            Populated :class:`OcrResult`.
        """
        try:
            img = PILImage.open(io.BytesIO(image_bytes))
        except Exception as exc:
            logger.warning("Failed to open image for OCR: %s", exc)
            return OcrResult(text="", confidence=0.0)

        # Build Tesseract config string
        psm = cfg.get("psm", 3)
        oem = cfg.get("oem", 3)
        dpi = cfg.get("dpi", 300)
        custom = cfg.get("custom_config", "")
        tess_config = f"--psm {psm} --oem {oem} --dpi {dpi}"
        if custom:
            tess_config += f" {custom}"

        try:
            # Get full data with word-level boxes and confidence
            data = pytesseract.image_to_data(
                img,
                lang=tess_lang,
                config=tess_config,
                output_type=pytesseract.Output.DICT,
            )
        except Exception as exc:
            logger.warning("Tesseract OCR failed: %s", exc)
            return OcrResult(text="", confidence=0.0)

        # Parse word-level data
        word_boxes: list[tuple[str, float, float, float, float, float]] = []
        confidences: list[float] = []
        text_parts: list[str] = []
        prev_block = -1
        prev_par = -1
        prev_line = -1

        n_words = len(data.get("text", []))
        for i in range(n_words):
            word = data["text"][i].strip()
            conf = float(data["conf"][i])

            # Tesseract returns -1 for empty entries
            if conf < 0 or not word:
                continue

            # Detect paragraph / line breaks
            block_num = data["block_num"][i]
            par_num = data["par_num"][i]
            line_num = data["line_num"][i]

            if prev_block >= 0:
                if block_num != prev_block or par_num != prev_par:
                    text_parts.append("\n\n")
                elif line_num != prev_line:
                    text_parts.append("\n")
                else:
                    text_parts.append(" ")

            text_parts.append(word)

            # Normalize confidence to [0, 1]
            norm_conf = conf / 100.0
            confidences.append(norm_conf)

            x = float(data["left"][i])
            y = float(data["top"][i])
            w = float(data["width"][i])
            h = float(data["height"][i])
            word_boxes.append((word, x, y, x + w, y + h, norm_conf))

            prev_block = block_num
            prev_par = par_num
            prev_line = line_num

        full_text = "".join(text_parts).strip()
        avg_conf = (
            sum(confidences) / len(confidences) if confidences else 0.0
        )

        return OcrResult(
            text=full_text,
            confidence=round(avg_conf, 4),
            language=None,  # Tesseract doesn't reliably report detected lang
            word_boxes=word_boxes,
        )


# ---------------------------------------------------------------------------
# EasyOCR Engine
# ---------------------------------------------------------------------------


class EasyOcrEngine:
    """OCR engine backed by EasyOCR.

    Implements :class:`OcrEngineProtocol`.

    EasyOCR is the P1 secondary engine — better multilingual coverage
    (80+ languages), optional GPU acceleration, and good results on
    noisy/degraded scans.

    Configuration options (passed via ``config`` dict):
        - ``gpu``: Whether to use GPU (default: False).
        - ``detail``: Detail level for results (default: 1 = full).
        - ``paragraph``: Merge text into paragraphs (default: False).

    Args:
        default_languages: Default language codes for EasyOCR.
            Uses EasyOCR's own codes (e.g., ``["en"]``, ``["ch_sim"]``).
        gpu: Whether to enable GPU acceleration.

    Raises:
        RuntimeError: If easyocr is not installed.
    """

    def __init__(
        self,
        *,
        default_languages: list[str] | None = None,
        gpu: bool = False,
    ) -> None:
        if not _HAS_EASYOCR:
            raise RuntimeError(
                "easyocr is required for EasyOcrEngine. "
                "Install with: pip install easyocr"
            )
        self._default_languages = default_languages or ["en"]
        self._gpu = gpu
        # Lazy-init: EasyOCR reader is heavy; create on first use.
        self._reader: Any = None
        self._reader_langs: list[str] | None = None

    @property
    def engine_name(self) -> str:
        """Name of the underlying OCR engine."""
        return "easyocr"

    def _get_reader(self, languages: list[str]) -> Any:
        """Get or create an EasyOCR reader for the given languages.

        EasyOCR readers are language-specific; if the requested languages
        differ from the cached reader, a new one is created.

        The actual ``import easyocr`` is deferred to first use because the
        top-level import pulls torch/torchvision which is heavy and can
        crash on version mismatches.  The module reference is cached in
        the global ``_easyocr_mod`` variable (also patchable by tests).

        Args:
            languages: EasyOCR language codes.

        Returns:
            An ``easyocr.Reader`` instance.
        """
        global _easyocr_mod
        sorted_langs = sorted(languages)
        if self._reader is None or self._reader_langs != sorted_langs:
            if _easyocr_mod is None:
                import easyocr  # lazy — pulls torch/torchvision
                _easyocr_mod = easyocr
            self._reader = _easyocr_mod.Reader(
                sorted_langs,
                gpu=self._gpu,
            )
            self._reader_langs = sorted_langs
        return self._reader

    async def ocr(
        self,
        image: bytes,
        *,
        languages: list[str] | None = None,
        config: dict[str, Any] | None = None,
    ) -> OcrResult:
        """Perform OCR on an image using EasyOCR.

        Runs EasyOCR in a thread executor to avoid blocking the
        async event loop.

        Args:
            image: Raw image bytes (PNG, JPEG, TIFF, etc.).
            languages: Language codes for OCR (EasyOCR format).
            config: Engine-specific configuration overrides.

        Returns:
            :class:`OcrResult` with extracted text and confidence.
        """
        cfg = config or {}
        langs = languages or self._default_languages

        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(
            None,
            partial(self._ocr_sync, image, langs, cfg),
        )

    def _ocr_sync(
        self,
        image_bytes: bytes,
        languages: list[str],
        cfg: dict[str, Any],
    ) -> OcrResult:
        """Synchronous EasyOCR — runs in thread executor.

        Args:
            image_bytes: Raw image bytes.
            languages: EasyOCR language codes.
            cfg: Engine-specific config overrides.

        Returns:
            Populated :class:`OcrResult`.
        """
        try:
            reader = self._get_reader(languages)
        except Exception as exc:
            logger.warning("Failed to initialize EasyOCR reader: %s", exc)
            return OcrResult(text="", confidence=0.0)

        detail = cfg.get("detail", 1)
        paragraph = cfg.get("paragraph", False)

        try:
            results = reader.readtext(
                image_bytes,
                detail=detail,
                paragraph=paragraph,
            )
        except Exception as exc:
            logger.warning("EasyOCR failed: %s", exc)
            return OcrResult(text="", confidence=0.0)

        if not results:
            return OcrResult(text="", confidence=0.0)

        # Parse results: each entry is (bbox, text, confidence)
        # bbox is [[x1,y1],[x2,y2],[x3,y3],[x4,y4]] (quadrilateral)
        word_boxes: list[tuple[str, float, float, float, float, float]] = []
        text_parts: list[str] = []
        confidences: list[float] = []

        for entry in results:
            if detail == 1 and len(entry) >= 3:
                bbox_quad, text, conf = entry[0], entry[1], entry[2]
                text_parts.append(text)
                confidences.append(float(conf))

                # Convert quadrilateral bbox to rectangular (x0, y0, x1, y1)
                if bbox_quad and len(bbox_quad) >= 4:
                    xs = [p[0] for p in bbox_quad]
                    ys = [p[1] for p in bbox_quad]
                    x0, y0 = min(xs), min(ys)
                    x1, y1 = max(xs), max(ys)
                    word_boxes.append(
                        (text, float(x0), float(y0), float(x1), float(y1), float(conf))
                    )
            elif detail == 0 and isinstance(entry, str):
                text_parts.append(entry)

        full_text = "\n".join(text_parts).strip()
        avg_conf = (
            sum(confidences) / len(confidences) if confidences else 0.0
        )

        return OcrResult(
            text=full_text,
            confidence=round(avg_conf, 4),
            language=None,
            word_boxes=word_boxes,
        )


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# PaddleOCR Engine (Tier 1)
# ---------------------------------------------------------------------------


# BCP47 → PaddleOCR language code mapping.
# PaddleOCR uses short codes (e.g. "en", "ch", "japan") that differ from
# both BCP47 and Tesseract codes.  This mapping covers common languages;
# unmapped codes are passed through as-is.
_BCP47_TO_PADDLEOCR: dict[str, str] = {
    "en": "en",
    "zh": "ch",
    "zh-Hans": "ch",
    "zh-Hant": "chinese_cht",
    "ja": "japan",
    "ko": "korean",
    "de": "german",
    "fr": "french",
    "es": "es",
    "pt": "pt",
    "it": "it",
    "ru": "ru",
    "ar": "ar",
    "hi": "hi",
    "ta": "ta",
    "te": "te",
    "ka": "ka",
    "uk": "uk",
    "la": "latin",
    "fa": "fa",
    "ur": "ur",
    "mr": "mr",
    "ne": "ne",
    "vi": "vi",
    "th": "th",
    "tr": "tr",
}


def _bcp47_to_paddleocr(codes: list[str] | None) -> str:
    """Convert BCP47 language codes to a PaddleOCR language string.

    PaddleOCR accepts a single ``lang`` parameter per model instance,
    so we use the first recognized code.

    Args:
        codes: BCP47 language hints, e.g. ``["en", "de"]``.

    Returns:
        PaddleOCR language code string.
        Falls back to ``"en"`` if codes is None or empty.
    """
    if not codes:
        return "en"
    for code in codes:
        mapped = _BCP47_TO_PADDLEOCR.get(code)
        if mapped:
            return mapped
        # Try base language (strip region subtag)
        base = code.split("-")[0]
        mapped = _BCP47_TO_PADDLEOCR.get(base)
        if mapped:
            return mapped
    # Fall back to first code as-is (PaddleOCR may accept it)
    return codes[0] if codes else "en"


class PaddleOcrEngine:
    """OCR engine backed by PaddleOCR.

    Implements :class:`OcrEngineProtocol`.

    PaddleOCR is a **Tier 1** OCR engine — layout-aware, 100+ languages,
    CPU-viable with the 0.9B parameter PP-OCRv4 model.  It provides:

    - **Detection + Recognition:** Two-stage pipeline detecting text
      regions then recognizing characters within each region.
    - **Layout analysis (optional):** ``use_angle_cls=True`` enables
      text direction classification; ``type="structure"`` activates
      full layout analysis for tables and reading order.
    - **GPU acceleration:** Set ``use_gpu=True`` for CUDA-enabled
      systems (significant speedup on large documents).

    Configuration options (passed via ``config`` dict):
        - ``use_angle_cls``: Enable text angle classification (default: True).
        - ``use_gpu``: Enable GPU acceleration (default: False).
        - ``det_model_dir``: Custom detection model directory.
        - ``rec_model_dir``: Custom recognition model directory.
        - ``layout``: Enable layout analysis (default: False).

    Args:
        default_languages: Default language codes (BCP47) when none
            are specified per-call.  Default: ``["en"]``.
        use_gpu: Whether to enable GPU acceleration.
        use_angle_cls: Whether to enable text angle classification.

    Raises:
        RuntimeError: If paddleocr is not installed.

    References:
        - SEMANTISCAN_RICH_DOCUMENT_INGESTOR_SPEC.md §6.1 (OCR Engines)
        - https://github.com/PaddlePaddle/PaddleOCR

    .. versionadded:: 0.40.0
    """

    def __init__(
        self,
        *,
        default_languages: list[str] | None = None,
        use_gpu: bool = False,
        use_angle_cls: bool = True,
    ) -> None:
        if not _HAS_PADDLEOCR:
            raise RuntimeError(
                "paddleocr is required for PaddleOcrEngine. "
                "Install with: pip install paddleocr paddlepaddle"
            )
        self._default_languages = default_languages or ["en"]
        self._use_gpu = use_gpu
        self._use_angle_cls = use_angle_cls
        # Lazy-init: PaddleOCR model is heavy; create on first use.
        self._engine: Any = None
        self._engine_lang: str | None = None

    @property
    def engine_name(self) -> str:
        """Name of the underlying OCR engine."""
        return "paddleocr"

    def _get_engine(self, lang: str) -> Any:
        """Get or create a PaddleOCR engine for the given language.

        PaddleOCR engines are language-specific; if the requested language
        differs from the cached engine, a new one is created.

        The actual ``from paddleocr import PaddleOCR`` is deferred to this
        method (first use) because the top-level import triggers heavy
        PaddlePaddle framework initialization (~10-30s).

        Args:
            lang: PaddleOCR language code (e.g. ``"en"``, ``"ch"``).

        Returns:
            A ``PaddleOCR`` instance.
        """
        if self._engine is None or self._engine_lang != lang:
            from paddleocr import PaddleOCR  # lazy — heavy init

            self._engine = PaddleOCR(
                use_angle_cls=self._use_angle_cls,
                lang=lang,
                use_gpu=self._use_gpu,
                show_log=False,
            )
            self._engine_lang = lang
        return self._engine

    async def ocr(
        self,
        image: bytes,
        *,
        languages: list[str] | None = None,
        config: dict[str, Any] | None = None,
    ) -> OcrResult:
        """Perform OCR on an image using PaddleOCR.

        Runs PaddleOCR in a thread executor to avoid blocking the
        async event loop.

        Args:
            image: Raw image bytes (PNG, JPEG, TIFF, etc.).
            languages: BCP47 language hints for OCR.
            config: Engine-specific configuration overrides.

        Returns:
            :class:`OcrResult` with extracted text, confidence, and
            optional word-level bounding boxes.
        """
        cfg = config or {}
        langs = languages or self._default_languages
        paddle_lang = _bcp47_to_paddleocr(langs)

        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(
            None,
            partial(self._ocr_sync, image, paddle_lang, cfg),
        )

    def _ocr_sync(
        self,
        image_bytes: bytes,
        paddle_lang: str,
        cfg: dict[str, Any],
    ) -> OcrResult:
        """Synchronous PaddleOCR — runs in thread executor.

        PaddleOCR returns results as a list of lists, where each inner
        list contains entries of the form::

            [bbox_points, (text, confidence)]

        where ``bbox_points`` is a list of four ``[x, y]`` corner
        coordinates (quadrilateral).

        Args:
            image_bytes: Raw image bytes.
            paddle_lang: PaddleOCR language code.
            cfg: Engine-specific config overrides.

        Returns:
            Populated :class:`OcrResult`.
        """
        try:
            engine = self._get_engine(paddle_lang)
        except Exception as exc:
            logger.warning("Failed to initialize PaddleOCR engine: %s", exc)
            return OcrResult(text="", confidence=0.0)

        # PaddleOCR accepts numpy arrays or file paths.
        # Convert bytes → temp file for reliability across versions.
        try:
            with tempfile.NamedTemporaryFile(suffix=".png", delete=True) as tmp:
                tmp.write(image_bytes)
                tmp.flush()
                results = engine.ocr(tmp.name, cls=self._use_angle_cls)
        except Exception as exc:
            logger.warning("PaddleOCR failed: %s", exc)
            return OcrResult(text="", confidence=0.0)

        if not results:
            return OcrResult(text="", confidence=0.0)

        # PaddleOCR wraps results in an outer list (one element per page
        # when processing multi-page inputs; for single images it's one).
        # Flatten if needed.
        page_results = results[0] if results and isinstance(results[0], list) else results
        if not page_results:
            return OcrResult(text="", confidence=0.0)

        word_boxes: list[tuple[str, float, float, float, float, float]] = []
        text_parts: list[str] = []
        confidences: list[float] = []

        for entry in page_results:
            if not entry or len(entry) < 2:
                continue

            bbox_quad = entry[0]
            text_conf = entry[1]

            if not isinstance(text_conf, (list, tuple)) or len(text_conf) < 2:
                continue

            text = str(text_conf[0])
            conf = float(text_conf[1])

            text_parts.append(text)
            confidences.append(conf)

            # Convert quadrilateral bbox to rectangular (x0, y0, x1, y1)
            if bbox_quad and len(bbox_quad) >= 4:
                try:
                    xs = [float(p[0]) for p in bbox_quad]
                    ys = [float(p[1]) for p in bbox_quad]
                    x0, y0 = min(xs), min(ys)
                    x1, y1 = max(xs), max(ys)
                    word_boxes.append(
                        (text, x0, y0, x1, y1, conf)
                    )
                except (TypeError, ValueError, IndexError):
                    pass

        full_text = "\n".join(text_parts).strip()
        avg_conf = (
            sum(confidences) / len(confidences) if confidences else 0.0
        )

        return OcrResult(
            text=full_text,
            confidence=round(avg_conf, 4),
            language=None,
            word_boxes=word_boxes,
        )


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------


def create_ocr_engine(
    engine_name: str = "tesseract",
    **kwargs: Any,
) -> TesseractOcrEngine | EasyOcrEngine | PaddleOcrEngine:
    """Create an OCR engine by name.

    Factory function for engine instantiation from configuration.

    Args:
        engine_name: One of ``"tesseract"``, ``"easyocr"``, or
            ``"paddleocr"``.
        **kwargs: Passed to the engine constructor.

    Returns:
        An OCR engine implementing :class:`OcrEngineProtocol`.

    Raises:
        ValueError: If ``engine_name`` is not recognized.
        RuntimeError: If the required library is not installed.
    """
    name = engine_name.lower().strip()
    if name == "tesseract":
        return TesseractOcrEngine(**kwargs)
    elif name in ("easyocr", "easy_ocr"):
        return EasyOcrEngine(**kwargs)
    elif name in ("paddleocr", "paddle_ocr", "paddle"):
        return PaddleOcrEngine(**kwargs)
    else:
        raise ValueError(
            f"Unknown OCR engine: {engine_name!r}. "
            f"Supported: 'tesseract', 'easyocr', 'paddleocr'"
        )
