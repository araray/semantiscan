# semantiscan/ingestion/protocols.py
"""
Protocols for the Rich Document Ingestion pipeline.

Defines the contracts between the pipeline orchestrator and its pluggable
backends (format extractors, OCR engines, vision captioners, etc.).
All protocols follow the same ``@runtime_checkable`` pattern used in
``semantiscan.protocols``.

Design principles:
    - Async-first (per spec P6).
    - All protocols are ``@runtime_checkable`` for ``isinstance()`` support.
    - Methods use explicit keyword arguments for clarity.
    - Confidence scores on all inference results.
    - Provenance metadata on all derived outputs.

References:
    - SEMANTISCAN_RICH_DOCUMENT_INGESTOR_SPEC.md §5 (Extractors)
    - SEMANTISCAN_RICH_DOCUMENT_INGESTOR_SPEC.md §6 (OCR & VLM)
    - SEMANTISCAN_RICH_DOCUMENT_INGESTOR_SPEC.md §7 (Multimodal)
    - SEMANTISCAN_RICH_DOCUMENT_INGESTOR_SPEC.md §15.1 (BlobStore)
    - SEMANTISCAN_RICH_DOCUMENT_INGESTOR_SPEC.md Appendix B

.. versionadded:: 0.40.0
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from .models import DocumentFormat, DocumentIR


# =============================================================================
# RESULT DATA CLASSES — structured outputs from enrichment engines
# =============================================================================


@dataclass
class OcrResult:
    """Result from an OCR engine.

    Attributes:
        text: Extracted text.
        confidence: Overall confidence score ``[0.0, 1.0]``.
        language: Detected language (BCP47), if available.
        word_boxes: Optional per-word bounding boxes
            ``[(word, x0, y0, x1, y1, conf), ...]``.
    """

    text: str
    confidence: float = 0.0
    language: str | None = None
    word_boxes: list[tuple[str, float, float, float, float, float]] = field(
        default_factory=list
    )


@dataclass
class CaptionResult:
    """Result from a vision captioner.

    Attributes:
        caption: Generated caption text.
        confidence: Confidence score ``[0.0, 1.0]``.
        model: Model identifier that produced the caption.
    """

    caption: str
    confidence: float = 0.0
    model: str = ""


@dataclass
class FormulaResult:
    """Result from a formula recognizer.

    Attributes:
        latex: LaTeX string representation.
        mathml: MathML string representation (optional).
        confidence: Confidence score ``[0.0, 1.0]``.
    """

    latex: str
    mathml: str | None = None
    confidence: float = 0.0


@dataclass
class TableResult:
    """Result from a table extractor.

    Attributes:
        rows: Table data as rows × columns (list of lists of strings).
        markdown: Markdown table representation.
        confidence: Confidence score ``[0.0, 1.0]``.
        headers: Detected header row, if any.
    """

    rows: list[list[str]] = field(default_factory=list)
    markdown: str = ""
    confidence: float = 0.0
    headers: list[str] = field(default_factory=list)


@dataclass
class ChartResult:
    """Result from a chart linearizer.

    Attributes:
        table_text: Linearized tabular data (Markdown table or CSV).
        chart_type: Detected chart type (bar, line, scatter, pie, ...).
        confidence: Confidence score ``[0.0, 1.0]``.
        description: Natural-language description of the chart.
    """

    table_text: str = ""
    chart_type: str = ""
    confidence: float = 0.0
    description: str = ""


@dataclass
class ChemResult:
    """Result from a chemistry extractor.

    Attributes:
        smiles: SMILES notation for the molecular structure.
        iupac_name: IUPAC systematic name (optional).
        confidence: Confidence score ``[0.0, 1.0]``.
        inchi: InChI string (optional).
    """

    smiles: str = ""
    iupac_name: str = ""
    confidence: float = 0.0
    inchi: str = ""


@dataclass
class LanguageResult:
    """Result from a language identifier.

    Attributes:
        language: BCP47 language tag.
        confidence: Confidence score ``[0.0, 1.0]``.
        alternatives: Runner-up detections ``[(lang, conf), ...]``.
    """

    language: str
    confidence: float = 0.0
    alternatives: list[tuple[str, float]] = field(default_factory=list)


# =============================================================================
# EXTRACTION PROTOCOL — format-specific parsers
# =============================================================================


@runtime_checkable
class DocumentExtractorProtocol(Protocol):
    """Extract a document file into DocumentIR.

    Each format (HTML, PDF, EPUB, DJVU) has a dedicated implementation.
    The extractor is responsible for content extraction, metadata harvest,
    and asset identification — but *not* enrichment (OCR, captioning, etc.),
    which runs as a separate downstream stage.
    """

    async def extract(
        self,
        path: Path,
        *,
        config: dict[str, Any] | None = None,
    ) -> DocumentIR:
        """Parse a document file and produce DocumentIR.

        Args:
            path: Absolute path to the document file.
            config: Optional extraction configuration overrides.

        Returns:
            Populated DocumentIR with blocks, assets, and metadata.

        Raises:
            ExtractionError: If the file cannot be parsed at all.
        """
        ...

    @property
    def supported_formats(self) -> list[DocumentFormat]:
        """Formats this extractor can handle."""
        ...


# =============================================================================
# OCR PROTOCOL
# =============================================================================


@runtime_checkable
class OcrEngineProtocol(Protocol):
    """Extract text from images via Optical Character Recognition.

    Implementations wrap engines like Tesseract, EasyOCR, or PaddleOCR.
    """

    async def ocr(
        self,
        image: bytes,
        *,
        languages: list[str] | None = None,
        config: dict[str, Any] | None = None,
    ) -> OcrResult:
        """Perform OCR on an image.

        Args:
            image: Raw image bytes (PNG, JPEG, TIFF, etc.).
            languages: BCP47 language hints for the OCR engine.
            config: Engine-specific configuration overrides.

        Returns:
            :class:`OcrResult` with extracted text and confidence.
        """
        ...

    @property
    def engine_name(self) -> str:
        """Name of the underlying OCR engine."""
        ...


# =============================================================================
# VISION CAPTIONER PROTOCOL
# =============================================================================


@runtime_checkable
class VisionCaptionerProtocol(Protocol):
    """Generate natural-language descriptions of images.

    Implementations wrap vision-language models (BLIP-2, Florence, etc.)
    or delegate to llmcore for VLM inference.
    """

    async def caption(
        self,
        image: bytes,
        *,
        prompt: str | None = None,
        config: dict[str, Any] | None = None,
    ) -> CaptionResult:
        """Generate a caption for an image.

        Args:
            image: Raw image bytes.
            prompt: Optional prompt to guide captioning.
            config: Model-specific configuration overrides.

        Returns:
            :class:`CaptionResult` with caption text and confidence.
        """
        ...


# =============================================================================
# FORMULA RECOGNIZER PROTOCOL
# =============================================================================


@runtime_checkable
class FormulaRecognizerProtocol(Protocol):
    """Recognize mathematical formulas from images and produce LaTeX.

    Implementations wrap engines like pix2tex, UniMERNet, or VLM-based
    formula extraction.
    """

    async def recognize(
        self,
        image: bytes,
        *,
        config: dict[str, Any] | None = None,
    ) -> FormulaResult:
        """Recognize a formula from an image.

        Args:
            image: Raw image bytes of the formula.
            config: Engine-specific configuration overrides.

        Returns:
            :class:`FormulaResult` with LaTeX and optional MathML.
        """
        ...


# =============================================================================
# TABLE EXTRACTOR PROTOCOL
# =============================================================================


@runtime_checkable
class TableExtractorProtocol(Protocol):
    """Extract structured table data from images or PDF page regions.

    Implementations wrap engines like pdfplumber, Camelot, or Table
    Transformer.
    """

    async def extract_table(
        self,
        image: bytes,
        *,
        config: dict[str, Any] | None = None,
    ) -> TableResult:
        """Extract a table from an image or PDF region.

        Args:
            image: Raw image bytes of the table.
            config: Engine-specific configuration overrides.

        Returns:
            :class:`TableResult` with structured rows and Markdown.
        """
        ...


# =============================================================================
# CHART EXTRACTOR PROTOCOL
# =============================================================================


@runtime_checkable
class ChartExtractorProtocol(Protocol):
    """Linearize charts/plots into tabular text.

    Implementations wrap models like DePlot or VLM-based chart analysis.
    """

    async def linearize(
        self,
        image: bytes,
        *,
        config: dict[str, Any] | None = None,
    ) -> ChartResult:
        """Linearize a chart image into tabular text.

        Args:
            image: Raw image bytes of the chart.
            config: Engine-specific configuration overrides.

        Returns:
            :class:`ChartResult` with linearized table and chart type.
        """
        ...


# =============================================================================
# CHEMISTRY EXTRACTOR PROTOCOL
# =============================================================================


@runtime_checkable
class ChemistryExtractorProtocol(Protocol):
    """Recognize molecular structures from images and produce SMILES.

    Implementations wrap engines like DECIMER, ChemVLM, or OSRA.
    """

    async def recognize(
        self,
        image: bytes,
        *,
        config: dict[str, Any] | None = None,
    ) -> ChemResult:
        """Recognize a chemical structure from an image.

        Args:
            image: Raw image bytes of the molecular diagram.
            config: Engine-specific configuration overrides.

        Returns:
            :class:`ChemResult` with SMILES and optional IUPAC name.
        """
        ...


# =============================================================================
# LANGUAGE IDENTIFIER PROTOCOL
# =============================================================================


@runtime_checkable
class LanguageIdentifierProtocol(Protocol):
    """Detect the language of a text passage.

    Implementations wrap engines like fastText LID, CLD3, or GlotLID.
    """

    async def identify(
        self,
        text: str,
        *,
        config: dict[str, Any] | None = None,
    ) -> LanguageResult:
        """Identify the language of a text passage.

        Args:
            text: Text to identify.
            config: Engine-specific configuration overrides.

        Returns:
            :class:`LanguageResult` with BCP47 tag and confidence.
        """
        ...


# =============================================================================
# BLOB STORE PROTOCOL
# =============================================================================


@runtime_checkable
class BlobStoreProtocol(Protocol):
    """Store and retrieve binary assets (images, page rasters, etc.).

    URIs are content-addressed (SHA-256 hash of bytes), ensuring
    deduplication: identical images across documents are stored once.
    """

    async def put(
        self,
        data: bytes,
        *,
        content_type: str = "application/octet-stream",
        metadata: dict[str, str] | None = None,
    ) -> str:
        """Store binary data.

        Args:
            data: Raw bytes to store.
            content_type: MIME type of the data.
            metadata: Optional key-value metadata.

        Returns:
            Content-addressed blob URI (``blob://<sha256>.<ext>``).
        """
        ...

    async def get(self, uri: str) -> bytes | None:
        """Retrieve binary data by URI.

        Args:
            uri: Blob URI returned by :meth:`put`.

        Returns:
            Raw bytes, or ``None`` if not found.
        """
        ...

    async def delete(self, uri: str) -> bool:
        """Delete a blob.

        Args:
            uri: Blob URI to delete.

        Returns:
            ``True`` if the blob was deleted, ``False`` if not found.
        """
        ...

    async def exists(self, uri: str) -> bool:
        """Check if a blob exists.

        Args:
            uri: Blob URI to check.

        Returns:
            ``True`` if the blob exists.
        """
        ...


# =============================================================================
# IMAGE EMBEDDER PROTOCOL
# =============================================================================


@runtime_checkable
class ImageEmbedderProtocol(Protocol):
    """Compute image embeddings for visual similarity search.

    Image embeddings are stored in a separate vector collection
    (not mixed with text embeddings) and linked to assets via
    MetaStore edges.

    Implementations wrap models like CLIP (ViT-L/14) or SigLIP.
    """

    async def embed_image(self, image: bytes) -> list[float]:
        """Embed a single image.

        Args:
            image: Raw image bytes (PNG, JPEG).

        Returns:
            Embedding vector as a list of floats.
        """
        ...

    async def embed_images(self, images: list[bytes]) -> list[list[float]]:
        """Embed a batch of images.

        Args:
            images: List of raw image bytes.

        Returns:
            List of embedding vectors, one per input image.
        """
        ...
