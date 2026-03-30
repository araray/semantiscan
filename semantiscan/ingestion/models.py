# semantiscan/ingestion/models.py
"""
DocumentIR — Intermediate Representation for Rich Document Ingestion.

This module defines the canonical internal data model that all format-specific
extractors produce and all downstream stages (normalization, enrichment,
chunking) consume.  It is format-agnostic by design: adding a new source
format requires only a new extractor — nothing downstream changes.

Key design decisions:

    - **Dataclass-based:** Aligns with the existing ``ProcessedChunk`` /
      ``ChunkMetadata`` pattern in ``semantiscan.models.chunks``.
    - **Provenance everywhere:** Every :class:`Block` and :class:`Asset`
      carries a :class:`SourceLocation` enabling precise traceability
      back to the original document coordinates.
    - **Serializable:** DocumentIR can be cached (e.g., as JSON) so that
      re-enrichment does not require re-parsing the source file.
    - **Confidence-scored:** Extraction results carry ``confidence`` floats
      to support confidence-driven reprocessing workflows.

References:
    - SEMANTISCAN_RICH_DOCUMENT_INGESTOR_SPEC.md §4 (DocumentIR)
    - SEMANTISCAN_RICH_DOCUMENT_INGESTOR_SPEC.md §12 (CatalogRecord)

.. versionadded:: 0.40.0
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any


# =============================================================================
# ENUMERATIONS
# =============================================================================


class DocumentFormat(str, Enum):
    """Supported source document formats.

    Each value maps to one format-specific extractor implementing
    :class:`~semantiscan.ingestion.protocols.DocumentExtractorProtocol`.
    """

    HTML = "html"
    PDF = "pdf"
    EPUB = "epub"
    DJVU = "djvu"


class BlockType(str, Enum):
    """Types of content blocks in DocumentIR.

    These types drive downstream processing decisions — e.g., the chunking
    strategy selector inspects block-type distributions to choose between
    hierarchical-LaTeX, stanza-aware, or semantic-cluster chunking.
    """

    HEADING = "heading"
    PARAGRAPH = "paragraph"
    LIST_ITEM = "list_item"
    TABLE = "table"
    CODE = "code"
    QUOTE = "quote"
    CAPTION = "caption"
    EQUATION = "equation"
    FOOTNOTE = "footnote"
    REFERENCE = "reference"
    PAGE_HEADER = "page_header"
    PAGE_FOOTER = "page_footer"
    FRONTMATTER = "frontmatter"
    BACKMATTER = "backmatter"
    TOC_ENTRY = "toc_entry"
    ABSTRACT = "abstract"
    STANZA = "stanza"  # poetry-specific
    DIALOGUE = "dialogue"  # narrative-specific
    SIDEBAR = "sidebar"
    UNKNOWN = "unknown"


class AssetKind(str, Enum):
    """Types of extracted binary assets.

    The ``kind`` drives which enrichment engine is dispatched for the asset
    (e.g., ``FORMULA_IMAGE`` → formula recognizer, ``CHART`` → chart
    linearizer, ``CHEMICAL_STRUCTURE`` → chemistry extractor).
    """

    IMAGE = "image"
    CHART = "chart"
    DIAGRAM = "diagram"
    FORMULA_IMAGE = "formula_image"
    COVER = "cover"
    VECTOR_DRAWING = "vector_drawing"
    TABLE_IMAGE = "table_image"
    CHEMICAL_STRUCTURE = "chemical_structure"


# =============================================================================
# SOURCE LOCATION — provenance anchor
# =============================================================================


@dataclass
class SourceLocation:
    """Format-specific location handle for provenance tracking.

    At least one of the location fields should be populated, depending
    on the source format.  Multiple fields may be set when a block is
    derived from cross-format conversion (e.g., EPUB spine item → HTML
    DOM path).

    Attributes:
        page_index: 0-based page number (PDF / DJVU).
        bbox: Bounding box ``(x0, y0, x1, y1)`` in points (PDF / DJVU).
        dom_path: XPath or CSS selector (HTML).
        char_offset: Character offset in source (HTML).
        spine_index: Index in EPUB spine.
        spine_href: Href of EPUB spine item.
        line_start: Starting line in source (generic).
        line_end: Ending line in source (generic).
    """

    # PDF / DJVU
    page_index: int | None = None
    bbox: tuple[float, float, float, float] | None = None

    # HTML
    dom_path: str | None = None
    char_offset: int | None = None

    # EPUB
    spine_index: int | None = None
    spine_href: str | None = None

    # Generic
    line_start: int | None = None
    line_end: int | None = None

    def is_empty(self) -> bool:
        """Return True if no location field is populated."""
        return all(
            getattr(self, f.name) is None
            for f in self.__dataclass_fields__.values()  # type: ignore[attr-defined]
        )


# =============================================================================
# CONTENT BLOCKS — typed content nodes
# =============================================================================


@dataclass
class Block:
    """A typed content node in the document structure.

    Blocks form a tree via the ``children`` list.  Leaf blocks contain
    text; branch blocks (headings, sections) organize children.

    Attributes:
        block_id: Unique identifier within the document.
        block_type: Semantic type of this block.
        text: Textual content.  Empty for branch-only blocks.
        level: Heading level (1–6) or nesting depth.
        children: Child blocks forming the document tree.
        loc: Provenance anchor in the source document.
        confidence: Extraction confidence ``[0.0, 1.0]``.
        language: BCP47 language tag if detected at block level.
        properties: Extensible key-value metadata (e.g., ``is_boilerplate``).
        asset_refs: IDs of linked :class:`Asset` objects.
    """

    block_id: str
    block_type: BlockType
    text: str = ""
    level: int = 0
    children: list[Block] = field(default_factory=list)
    loc: SourceLocation = field(default_factory=SourceLocation)
    confidence: float = 1.0
    language: str | None = None
    properties: dict[str, Any] = field(default_factory=dict)
    asset_refs: list[str] = field(default_factory=list)

    @property
    def is_leaf(self) -> bool:
        """Return True if this block has no children."""
        return len(self.children) == 0

    def walk(self) -> list[Block]:
        """Pre-order traversal of this block and all descendants."""
        result: list[Block] = [self]
        for child in self.children:
            result.extend(child.walk())
        return result

    def leaf_text(self, separator: str = "\n") -> str:
        """Concatenate text from all leaf blocks in subtree."""
        leaves = [b.text for b in self.walk() if b.is_leaf and b.text]
        return separator.join(leaves)


# =============================================================================
# ASSETS — binary artifacts with derived representations
# =============================================================================


@dataclass
class AssetDerived:
    """Derived textual/structural representations of a binary asset.

    Populated incrementally by enrichment engines (OCR, VLM, formula
    recognizer, etc.).  Each field carries a ``confidence`` score
    reflecting the extraction quality.

    Attributes:
        ocr_text: Text extracted via OCR.
        caption: Caption from the source document (e.g., ``<figcaption>``).
        description: VLM-generated description.
        alt_text: HTML ``alt`` attribute.
        latex: LaTeX string for formulas.
        mathml: MathML string for formulas.
        chart_table: Linearized chart data (Markdown table or CSV).
        smiles: SMILES notation for chemical structures.
        iupac_name: IUPAC name for chemical structures.
        structured_table: Table data as rows × columns.
        confidence: Aggregate extraction confidence ``[0.0, 1.0]``.
    """

    ocr_text: str | None = None
    caption: str | None = None
    description: str | None = None
    alt_text: str | None = None
    latex: str | None = None
    mathml: str | None = None
    chart_table: str | None = None
    smiles: str | None = None
    iupac_name: str | None = None
    structured_table: list[list[str]] | None = None
    confidence: float = 0.0


@dataclass
class Asset:
    """An extracted binary artifact with optional derived representations.

    Attributes:
        asset_id: Unique identifier within the document.
        kind: Semantic type driving enrichment dispatch.
        mime_type: MIME type of the binary data.
        bytes_ref: Blob store URI or local path to the binary data.
        size_bytes: Size of the binary data in bytes.
        loc: Provenance anchor in the source document.
        derived: Derived textual representations.
        properties: Extensible key-value metadata.
    """

    asset_id: str
    kind: AssetKind
    mime_type: str = "application/octet-stream"
    bytes_ref: str | None = None
    size_bytes: int = 0
    loc: SourceLocation = field(default_factory=SourceLocation)
    derived: AssetDerived = field(default_factory=AssetDerived)
    properties: dict[str, Any] = field(default_factory=dict)

    @property
    def has_derived_text(self) -> bool:
        """Return True if any derived text representation exists."""
        d = self.derived
        return any([
            d.ocr_text, d.caption, d.description, d.alt_text,
            d.latex, d.chart_table, d.smiles,
        ])

    def best_text(self) -> str:
        """Return the best available textual representation."""
        d = self.derived
        # Priority: caption > description > ocr_text > alt_text > latex > chart_table > smiles
        for candidate in [
            d.caption, d.description, d.ocr_text, d.alt_text,
            d.latex, d.chart_table, d.smiles,
        ]:
            if candidate:
                return candidate
        return ""


# =============================================================================
# PAGE & SPINE METADATA
# =============================================================================


@dataclass
class PageInfo:
    """Page-level metadata for paginated formats (PDF, DJVU).

    Attributes:
        page_index: 0-based page number.
        width: Page width in points.
        height: Page height in points.
        has_text_layer: Whether the page has extractable text.
        ocr_confidence: OCR confidence if OCR was applied.
        block_ids: IDs of blocks on this page.
    """

    page_index: int
    width: float = 0.0
    height: float = 0.0
    has_text_layer: bool = True
    ocr_confidence: float | None = None
    block_ids: list[str] = field(default_factory=list)


@dataclass
class SpineItem:
    """EPUB spine item metadata.

    Attributes:
        spine_index: Index in the EPUB spine (reading order).
        href: Href of the spine item within the EPUB archive.
        media_type: MIME type of the spine item content.
        properties: OPF properties (e.g., ``scripted``, ``svg``).
        block_ids: IDs of blocks extracted from this spine item.
    """

    spine_index: int
    href: str
    media_type: str = "application/xhtml+xml"
    properties: dict[str, Any] = field(default_factory=dict)
    block_ids: list[str] = field(default_factory=list)


# =============================================================================
# CATALOG RECORD — bibliographic metadata
# =============================================================================


@dataclass
class CatalogRecord:
    """Normalized bibliographic metadata for a document.

    Built from multiple sources with explicit provenance per field.
    Stored as MetaStore facts on the document entity.

    The ``provenance`` dict maps ``field_name`` to a dict containing:
    ``{source, retrieved_at, evidence, confidence}``.

    Attributes:
        title: Document title.
        subtitle: Document subtitle.
        authors: List of author names.
        contributors: List of ``{name, role}`` dicts.
        language_primary: Primary language (BCP47).
        languages: All detected languages (BCP47).
        publisher: Publisher name.
        published_date: ISO 8601 date string.
        modified_date: ISO 8601 date string.
        identifiers: Mapping of identifier type to value
            (e.g., ``{"doi": "10.1234/...", "isbn13": "978..."}``)
        subjects: Subject headings / categories.
        keywords: Keywords / tags.
        abstract: Document abstract.
        work_type: Type of work (book, article, thesis, web_page, ...).
        source_url: Canonical URL of the document.
        page_count: Number of pages (paginated formats).
        rights: Rights / license string.
        provenance: Per-field provenance metadata.
    """

    title: str | None = None
    subtitle: str | None = None
    authors: list[str] = field(default_factory=list)
    contributors: list[dict[str, str]] = field(default_factory=list)
    language_primary: str | None = None
    languages: list[str] = field(default_factory=list)
    publisher: str | None = None
    published_date: str | None = None
    modified_date: str | None = None
    identifiers: dict[str, str] = field(default_factory=dict)
    subjects: list[str] = field(default_factory=list)
    keywords: list[str] = field(default_factory=list)
    abstract: str | None = None
    work_type: str | None = None
    source_url: str | None = None
    page_count: int | None = None
    rights: str | None = None
    provenance: dict[str, dict[str, Any]] = field(default_factory=dict)

    def has_identifier(self, id_type: str) -> bool:
        """Check if a specific identifier type is present."""
        return id_type in self.identifiers and bool(self.identifiers[id_type])

    @property
    def has_strong_identifier(self) -> bool:
        """Return True if a high-trust identifier (DOI, ISBN, arXiv) exists."""
        return any(
            self.has_identifier(t) for t in ("doi", "isbn13", "isbn10", "arxiv_id", "pmid")
        )


# =============================================================================
# DOCUMENT IR — top-level container
# =============================================================================


@dataclass
class DocumentIR:
    """Top-level intermediate representation for a single document.

    This is the canonical output of format-specific extractors and the
    input to normalization, enrichment, and chunking stages.

    Attributes:
        doc_id: Stable identifier (hash of content + source path).
        source_path: Filesystem path to the source document.
        format: Source document format.
        content_hash: SHA-256 hex digest of the file bytes.
        language_primary: Primary language (BCP47) when known.
        catalog: Bibliographic metadata.
        blocks: Top-level content blocks forming the document tree.
        assets: Extracted binary artifacts.
        pages: Page metadata (PDF, DJVU).
        spine: Spine items (EPUB).
        extraction_warnings: Non-fatal warnings from extraction.
        extraction_stats: Extraction metrics (timing, counts, etc.).
    """

    doc_id: str
    source_path: str
    format: DocumentFormat
    content_hash: str
    language_primary: str | None = None
    catalog: CatalogRecord = field(default_factory=CatalogRecord)

    blocks: list[Block] = field(default_factory=list)
    assets: list[Asset] = field(default_factory=list)
    pages: list[PageInfo] = field(default_factory=list)
    spine: list[SpineItem] = field(default_factory=list)

    # Extraction diagnostics
    extraction_warnings: list[str] = field(default_factory=list)
    extraction_stats: dict[str, Any] = field(default_factory=dict)

    # ── Convenience accessors ──────────────────────────────────

    @property
    def block_count(self) -> int:
        """Total number of blocks (recursive)."""
        return sum(len(b.walk()) for b in self.blocks)

    @property
    def asset_count(self) -> int:
        """Number of extracted assets."""
        return len(self.assets)

    @property
    def page_count(self) -> int:
        """Number of pages (paginated formats only)."""
        return len(self.pages)

    def all_blocks(self) -> list[Block]:
        """Flat list of all blocks via pre-order traversal."""
        result: list[Block] = []
        for top_block in self.blocks:
            result.extend(top_block.walk())
        return result

    def blocks_by_type(self, block_type: BlockType) -> list[Block]:
        """Return all blocks of a specific type."""
        return [b for b in self.all_blocks() if b.block_type == block_type]

    def asset_by_id(self, asset_id: str) -> Asset | None:
        """Look up an asset by ID."""
        for asset in self.assets:
            if asset.asset_id == asset_id:
                return asset
        return None

    def leaf_text(self, separator: str = "\n") -> str:
        """Concatenate text from all leaf blocks."""
        return separator.join(
            b.text for b in self.all_blocks() if b.is_leaf and b.text
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a plain dict for caching / JSON export."""
        return asdict(self)
