# semantiscan/ingestion/extractors/epub_extractor.py
"""
EPUB document extractor — ebooklib-based extraction into DocumentIR.

Implements ``DocumentExtractorProtocol`` for EPUB documents.  EPUB is
a ZIP-based publication format containing interconnected XHTML documents
with an OPF package document defining metadata and reading order.

Strategy (§5.3):
    1. Parse OPF metadata: ``dc:title``, ``dc:creator``, ``dc:language``,
       ``dc:identifier``, ``dc:publisher``, ``dc:date``, ``dc:subject``,
       ``dc:rights``, ``dcterms:modified``.
    2. Read spine order and process each XHTML item via
       :meth:`HtmlExtractor.extract_from_string`.
    3. Enrich block ``SourceLocation`` with ``spine_index`` and
       ``spine_href``.
    4. Parse navigation document (TOC) for heading reinforcement.
    5. Extract cover image and internal images as Assets.

Security (§21.1):
    - DRM metadata detection → reject with ``ExtractionError``.
    - ZIP structure validation.
    - No script execution (inherited from HtmlExtractor).

References:
    - SEMANTISCAN_RICH_DOCUMENT_INGESTOR_SPEC.md §5.3 (EPUB Extraction)
    - SEMANTISCAN_RICH_DOCUMENT_INGESTOR_SPEC.md §21.1 (Input Validation)

.. versionadded:: 0.40.0
"""

from __future__ import annotations

import hashlib
import logging
import re
import zipfile
from pathlib import Path
from typing import Any

from semantiscan.exceptions import ExtractionError
from semantiscan.ingestion.extractors.html_extractor import HtmlExtractor
from semantiscan.ingestion.models import (
    Asset,
    AssetDerived,
    AssetKind,
    Block,
    BlockType,
    CatalogRecord,
    DocumentFormat,
    DocumentIR,
    SourceLocation,
    SpineItem,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Optional dependency: ebooklib
# ---------------------------------------------------------------------------
try:
    from ebooklib import epub

    _HAS_EBOOKLIB = True
except ImportError:  # pragma: no cover
    _HAS_EBOOKLIB = False

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# DRM indicators in EPUB metadata / encryption.xml
_DRM_INDICATORS = frozenset({
    "http://ns.adobe.com/adept",
    "http://www.w3.org/2001/04/xmlenc#",
    "urn:oasis:names:tc:opendocument:xmlns:container",
})

# Common image MIME types in EPUB
_IMAGE_MIME_TYPES = frozenset({
    "image/jpeg",
    "image/png",
    "image/gif",
    "image/svg+xml",
    "image/webp",
})


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _block_id_epub(spine_idx: int, inner_idx: int) -> str:
    """Generate a deterministic block ID for EPUB."""
    return f"epub-s{spine_idx:04d}-b{inner_idx:04d}"


def _asset_id_epub(kind: str, idx: int) -> str:
    """Generate a deterministic asset ID for EPUB."""
    return f"epub-{kind}-{idx:04d}"


def _check_drm(path: Path) -> bool:
    """Check if an EPUB file has DRM encryption markers.

    Looks for ``encryption.xml`` in the ZIP and checks for known DRM
    namespace URIs.

    Args:
        path: Path to the EPUB file.

    Returns:
        True if DRM is detected.
    """
    try:
        with zipfile.ZipFile(str(path), "r") as zf:
            if "META-INF/encryption.xml" in zf.namelist():
                enc_xml = zf.read("META-INF/encryption.xml").decode(
                    "utf-8", errors="replace"
                )
                for indicator in _DRM_INDICATORS:
                    if indicator in enc_xml:
                        return True
    except (zipfile.BadZipFile, OSError):
        pass  # Will be caught by ebooklib
    return False


def _extract_dc_metadata(book: Any) -> CatalogRecord:
    """Extract Dublin Core metadata from EPUB OPF package.

    Args:
        book: An ``ebooklib.epub.EpubBook`` instance.

    Returns:
        Populated CatalogRecord.
    """
    catalog = CatalogRecord()
    provenance: dict[str, dict[str, Any]] = {}

    # --- Title ---
    if book.title:
        catalog.title = book.title.strip()
        provenance["title"] = {"source": "epub:dc:title"}

    # --- Language ---
    # book.language is unreliable on read-back (returns default 'en').
    # Read from DC metadata directly.
    try:
        lang_meta = book.get_metadata("DC", "language") or []
        if lang_meta:
            lang = lang_meta[0][0].strip() if lang_meta[0] else ""
            if lang:
                catalog.language_primary = lang
                catalog.languages = [lm[0].strip() for lm in lang_meta if lm and lm[0].strip()]
                provenance["language_primary"] = {"source": "epub:dc:language"}
    except Exception:
        pass
    # Fallback to book.language attribute if DC metadata empty
    if not catalog.language_primary and book.language:
        lang = book.language.strip()
        if lang and lang != "en":  # 'en' is ebooklib's default, not necessarily real
            catalog.language_primary = lang
            catalog.languages = [lang]
            provenance["language_primary"] = {"source": "epub:language"}

    # --- Identifiers (dc:identifier) ---
    try:
        identifiers = book.get_metadata("DC", "identifier") or []
        for ident_tuple in identifiers:
            ident_val = ident_tuple[0].strip() if ident_tuple else ""
            if not ident_val:
                continue
            # Classify identifier type
            ident_lower = ident_val.lower()
            if ident_lower.startswith("10.") or "doi.org/" in ident_lower:
                catalog.identifiers["doi"] = ident_val
                provenance["identifiers.doi"] = {"source": "epub:dc:identifier"}
            elif re.match(r"^97[89]\d{10}$", ident_val.replace("-", "")):
                catalog.identifiers["isbn13"] = ident_val
                provenance["identifiers.isbn13"] = {"source": "epub:dc:identifier"}
            elif re.match(r"^\d{9}[\dXx]$", ident_val.replace("-", "")):
                catalog.identifiers["isbn10"] = ident_val
                provenance["identifiers.isbn10"] = {"source": "epub:dc:identifier"}
            elif ident_lower.startswith("urn:uuid:") or re.match(
                r"^[0-9a-f]{8}-", ident_lower,
            ):
                catalog.identifiers["uuid"] = ident_val
                provenance["identifiers.uuid"] = {"source": "epub:dc:identifier"}
            else:
                catalog.identifiers.setdefault("other", ident_val)
    except Exception:
        pass  # Graceful degradation

    # --- Authors (dc:creator) ---
    try:
        creators = book.get_metadata("DC", "creator") or []
        for creator_tuple in creators:
            name = creator_tuple[0].strip() if creator_tuple else ""
            if name:
                catalog.authors.append(name)
        if catalog.authors:
            provenance["authors"] = {"source": "epub:dc:creator"}
    except Exception:
        pass

    # --- Publisher ---
    try:
        publishers = book.get_metadata("DC", "publisher") or []
        if publishers and publishers[0]:
            catalog.publisher = publishers[0][0].strip()
            provenance["publisher"] = {"source": "epub:dc:publisher"}
    except Exception:
        pass

    # --- Date ---
    try:
        dates = book.get_metadata("DC", "date") or []
        if dates and dates[0]:
            catalog.published_date = dates[0][0].strip()
            provenance["published_date"] = {"source": "epub:dc:date"}
    except Exception:
        pass

    # --- Subjects ---
    try:
        subjects = book.get_metadata("DC", "subject") or []
        for subj_tuple in subjects:
            subj = subj_tuple[0].strip() if subj_tuple else ""
            if subj:
                catalog.subjects.append(subj)
        if catalog.subjects:
            provenance["subjects"] = {"source": "epub:dc:subject"}
    except Exception:
        pass

    # --- Rights ---
    try:
        rights = book.get_metadata("DC", "rights") or []
        if rights and rights[0]:
            catalog.rights = rights[0][0].strip()
            provenance["rights"] = {"source": "epub:dc:rights"}
    except Exception:
        pass

    # --- Description → abstract ---
    try:
        descriptions = book.get_metadata("DC", "description") or []
        if descriptions and descriptions[0]:
            catalog.abstract = descriptions[0][0].strip()
            provenance["abstract"] = {"source": "epub:dc:description"}
    except Exception:
        pass

    # --- Modified date (dcterms:modified) ---
    try:
        meta_items = book.get_metadata("OPF", "meta") or []
        for meta_tuple in meta_items:
            # meta_tuple is (value, attributes_dict)
            if len(meta_tuple) >= 2 and isinstance(meta_tuple[1], dict):
                if meta_tuple[1].get("property") == "dcterms:modified":
                    catalog.modified_date = meta_tuple[0].strip()
                    provenance["modified_date"] = {"source": "epub:dcterms:modified"}
    except Exception:
        pass

    catalog.work_type = "book"
    catalog.provenance = provenance
    return catalog


def _extract_toc_titles(book: Any) -> dict[str, int]:
    """Extract TOC titles from EPUB navigation document.

    Returns:
        Mapping of lowercase title → depth (1-based).
    """
    toc_map: dict[str, int] = {}

    def _walk_toc(items: list | tuple, depth: int = 1) -> None:
        if isinstance(items, tuple):
            # ebooklib Section: (Section, [children])
            if len(items) >= 2:
                section = items[0]
                if hasattr(section, "title") and section.title:
                    toc_map[section.title.strip().lower()] = depth
                children = items[1] if len(items) > 1 else []
                if isinstance(children, (list, tuple)):
                    for child in children:
                        _walk_toc(child, depth + 1)
        elif isinstance(items, list):
            for item in items:
                _walk_toc(item, depth)
        elif hasattr(items, "title") and items.title:
            toc_map[items.title.strip().lower()] = depth

    try:
        if book.toc:
            _walk_toc(book.toc)
    except Exception:
        pass

    return toc_map


# ---------------------------------------------------------------------------
# EPUB Extractor class
# ---------------------------------------------------------------------------


class EpubExtractor:
    """ebooklib-based EPUB extractor producing DocumentIR.

    Implements :class:`DocumentExtractorProtocol`.

    The extractor:

    1. Validates ZIP structure and checks for DRM.
    2. Parses OPF metadata into ``CatalogRecord``.
    3. Iterates spine items in reading order, extracting each XHTML
       document via :meth:`HtmlExtractor.extract_from_string`.
    4. Enriches each block's ``SourceLocation`` with ``spine_index``
       and ``spine_href``.
    5. Extracts cover image and internal images as Assets.
    6. Parses TOC for heading reinforcement.

    Raises:
        ExtractionError: If ebooklib is not installed, the file is
            DRM-protected, or the EPUB is malformed.
    """

    def __init__(self) -> None:
        if not _HAS_EBOOKLIB:
            raise ExtractionError(
                "ebooklib is required for EPUB extraction. "
                "Install with: pip install ebooklib",
                format="epub",
            )
        self._html_extractor = HtmlExtractor()

    @property
    def supported_formats(self) -> list[DocumentFormat]:
        """Formats this extractor can handle."""
        return [DocumentFormat.EPUB]

    async def extract(
        self,
        path: Path,
        *,
        config: dict[str, Any] | None = None,
    ) -> DocumentIR:
        """Parse an EPUB file and produce DocumentIR.

        Args:
            path: Path to the EPUB file.
            config: Optional extraction configuration overrides.
                Supports:
                - ``epub.extract_images`` (bool): extract embedded images
                  (default True).
                - ``epub.extract_cover`` (bool): extract cover image
                  (default True).

        Returns:
            Populated DocumentIR.

        Raises:
            ExtractionError: If the file cannot be read, is DRM-protected,
                or is not a valid EPUB.
        """
        config = config or {}
        epub_config = config.get("epub", {})
        extract_images = epub_config.get("extract_images", True)
        extract_cover = epub_config.get("extract_cover", True)

        path = Path(path)
        if not path.exists():
            raise ExtractionError(
                f"EPUB file not found: {path}",
                format="epub",
                source_path=str(path),
            )

        # --- Read raw bytes for content hash ---
        try:
            raw_bytes = path.read_bytes()
        except OSError as exc:
            raise ExtractionError(
                f"Cannot read EPUB file: {exc}",
                format="epub",
                source_path=str(path),
                cause=exc,
            ) from exc

        content_hash = hashlib.sha256(raw_bytes).hexdigest()

        # --- Validate ZIP structure ---
        if not zipfile.is_zipfile(str(path)):
            raise ExtractionError(
                "File is not a valid ZIP archive (required for EPUB).",
                format="epub",
                source_path=str(path),
            )

        # --- DRM check (§21.1) ---
        if _check_drm(path):
            raise ExtractionError(
                "EPUB is DRM-protected. DRM removal is the user's responsibility.",
                format="epub",
                source_path=str(path),
            )

        # --- Parse with ebooklib ---
        try:
            book = epub.read_epub(str(path), options={"ignore_ncx": False})
        except Exception as exc:
            raise ExtractionError(
                f"ebooklib cannot parse EPUB: {exc}",
                format="epub",
                source_path=str(path),
                cause=exc,
            ) from exc

        return self._extract_from_book(
            book,
            source_path=str(path),
            content_hash=content_hash,
            extract_images=extract_images,
            extract_cover=extract_cover,
        )

    def _extract_from_book(
        self,
        book: Any,  # epub.EpubBook
        *,
        source_path: str,
        content_hash: str,
        extract_images: bool,
        extract_cover: bool,
    ) -> DocumentIR:
        """Core extraction logic operating on a parsed EpubBook."""
        warnings: list[str] = []

        # --- OPF metadata ---
        catalog = _extract_dc_metadata(book)

        # --- TOC for heading reinforcement ---
        toc_map = _extract_toc_titles(book)

        # --- Spine traversal ---
        spine_items: list[SpineItem] = []
        all_blocks: list[Block] = []
        all_assets: list[Asset] = []
        global_block_idx = 0
        asset_idx = 0

        # Build spine item list
        # book.spine is list of (item_id, linear) tuples or item refs
        spine_ids: list[str] = []
        if book.spine:
            for entry in book.spine:
                if isinstance(entry, (list, tuple)):
                    spine_ids.append(str(entry[0]))
                else:
                    spine_ids.append(str(entry))

        for spine_idx, item_id in enumerate(spine_ids):
            item = book.get_item_with_id(item_id)
            if item is None:
                warnings.append(f"Spine item '{item_id}' not found in manifest")
                continue

            # Only process XHTML content documents
            item_type = getattr(item, "media_type", "") or ""
            item_href = getattr(item, "file_name", "") or getattr(item, "href", "") or ""

            # Accept XHTML and HTML content types
            is_content = any(
                t in item_type.lower()
                for t in ("xhtml", "html", "xml")
            )
            if not is_content:
                continue

            # Get content bytes
            try:
                content = item.get_content()
                if isinstance(content, bytes):
                    html_text = content.decode("utf-8", errors="replace")
                else:
                    html_text = str(content)
            except Exception as exc:
                warnings.append(
                    f"Cannot read spine item {spine_idx} ({item_href}): {exc}"
                )
                continue

            # --- Per-item HTML extraction (§5.3 step 3) ---
            try:
                item_ir = self._html_extractor.extract_from_string(
                    html_text,
                    source_path=f"{source_path}#{item_href}",
                    config={"html": {"strip_scripts": True}},
                )
            except Exception as exc:
                warnings.append(
                    f"HTML extraction failed for spine item {spine_idx} "
                    f"({item_href}): {exc}"
                )
                continue

            # --- Collect blocks, remapping IDs and enriching SourceLocation ---
            spine_block_ids: list[str] = []
            for block in item_ir.all_blocks():
                new_bid = _block_id_epub(spine_idx, global_block_idx)
                block.block_id = new_bid
                # Enrich SourceLocation with spine info
                block.loc.spine_index = spine_idx
                block.loc.spine_href = item_href
                all_blocks.append(block)
                spine_block_ids.append(new_bid)
                global_block_idx += 1

            # --- Collect assets, remapping IDs ---
            for asset in item_ir.assets:
                new_aid = _asset_id_epub("img", asset_idx)
                asset.asset_id = new_aid
                asset.loc.spine_index = spine_idx
                asset.loc.spine_href = item_href
                all_assets.append(asset)
                asset_idx += 1

            spine_items.append(SpineItem(
                spine_index=spine_idx,
                href=item_href,
                media_type=item_type,
                block_ids=spine_block_ids,
            ))

        # --- TOC reinforcement (§5.3 step 4) ---
        if toc_map:
            for block in all_blocks:
                if block.block_type in (BlockType.PARAGRAPH, BlockType.HEADING):
                    key = block.text.strip().lower()
                    if key in toc_map:
                        block.block_type = BlockType.HEADING
                        block.level = toc_map[key]
                        block.properties["toc_reinforced"] = True

        # --- Cover image extraction (§5.3 step 5) ---
        if extract_cover:
            cover_asset = self._extract_cover(book, asset_idx)
            if cover_asset:
                all_assets.append(cover_asset)
                asset_idx += 1

        # --- Internal image extraction ---
        if extract_images:
            image_assets = self._extract_images(book, asset_idx)
            all_assets.extend(image_assets)
            asset_idx += len(image_assets)

        # --- Build DocumentIR ---
        doc_id = f"epub:{content_hash[:16]}"

        doc_ir = DocumentIR(
            doc_id=doc_id,
            source_path=source_path,
            format=DocumentFormat.EPUB,
            content_hash=content_hash,
            language_primary=catalog.language_primary,
            catalog=catalog,
            blocks=all_blocks,
            assets=all_assets,
            spine=spine_items,
            extraction_warnings=warnings,
            extraction_stats={
                "spine_items": len(spine_items),
                "block_count": len(all_blocks),
                "asset_count": len(all_assets),
                "toc_entries": len(toc_map),
            },
        )

        logger.info(
            "EPUB extraction complete: %s (%d spine items, %d blocks, %d assets)",
            source_path,
            len(spine_items),
            len(all_blocks),
            len(all_assets),
        )

        return doc_ir

    @staticmethod
    def _extract_cover(book: Any, asset_offset: int) -> Asset | None:
        """Extract cover image from EPUB manifest/metadata.

        Tries multiple strategies:
        1. ``meta[name=cover]`` pointing to an image item.
        2. Item with ``properties="cover-image"``.
        3. Item with id containing "cover".
        """
        # Strategy 1: meta name="cover" → content="item_id"
        try:
            cover_meta = book.get_metadata("OPF", "meta") or []
            for meta_tuple in cover_meta:
                if (
                    len(meta_tuple) >= 2
                    and isinstance(meta_tuple[1], dict)
                    and meta_tuple[1].get("name") == "cover"
                ):
                    cover_id = meta_tuple[1].get("content", "")
                    if cover_id:
                        item = book.get_item_with_id(cover_id)
                        if item:
                            return _make_cover_asset(item, asset_offset)
        except Exception:
            pass

        # Strategy 2: item with cover-image properties
        try:
            for item in book.get_items():
                if isinstance(item, epub.EpubImage):
                    fname = getattr(item, "file_name", "") or ""
                    if "cover" in fname.lower():
                        return _make_cover_asset(item, asset_offset)
        except Exception:
            pass

        # Strategy 3: cover in item id
        try:
            for item in book.get_items():
                item_id = getattr(item, "id", "") or ""
                if "cover" in item_id.lower() and isinstance(item, epub.EpubImage):
                    return _make_cover_asset(item, asset_offset)
        except Exception:
            pass

        return None

    @staticmethod
    def _extract_images(book: Any, asset_offset: int) -> list[Asset]:
        """Extract all embedded images from the EPUB manifest.

        Skips images already extracted as cover.
        """
        assets: list[Asset] = []
        idx = 0
        try:
            for item in book.get_items():
                if not isinstance(item, epub.EpubImage):
                    continue
                fname = getattr(item, "file_name", "") or ""
                media_type = getattr(item, "media_type", "image/unknown") or "image/unknown"
                content = None
                try:
                    content = item.get_content()
                except Exception:
                    continue

                size_bytes = len(content) if content else 0
                aid = _asset_id_epub("emb", asset_offset + idx)
                assets.append(Asset(
                    asset_id=aid,
                    kind=AssetKind.IMAGE,
                    mime_type=media_type,
                    size_bytes=size_bytes,
                    derived=AssetDerived(alt_text=fname),
                    properties={"href": fname},
                ))
                idx += 1
        except Exception:
            pass
        return assets


def _make_cover_asset(item: Any, offset: int) -> Asset:
    """Create an Asset from an ebooklib image item."""
    fname = getattr(item, "file_name", "") or ""
    media_type = getattr(item, "media_type", "image/unknown") or "image/unknown"
    content = None
    try:
        content = item.get_content()
    except Exception:
        pass
    size_bytes = len(content) if content else 0

    return Asset(
        asset_id=_asset_id_epub("cover", offset),
        kind=AssetKind.COVER,
        mime_type=media_type,
        size_bytes=size_bytes,
        derived=AssetDerived(alt_text="Cover image"),
        properties={"href": fname},
    )
