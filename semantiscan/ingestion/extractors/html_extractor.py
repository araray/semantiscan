# semantiscan/ingestion/extractors/html_extractor.py
"""
HTML document extractor — BeautifulSoup-based extraction into DocumentIR.

Implements ``DocumentExtractorProtocol`` for HTML/XHTML documents.
Extracts metadata from ``<head>`` (title, meta tags, Open Graph, JSON-LD,
``lang`` attribute) and semantic content from ``<body>`` (headings,
paragraphs, lists, blockquotes, code, tables, figures, MathML, footnotes).

Boilerplate elements (``nav``, ``aside``, ``footer``, cookie banners) are
*not* removed — they are tagged with ``is_boilerplate=True`` in their block
``properties`` so that downstream stages (RetrievalView) can suppress them.

Security:
    - ``<script>`` tags are always stripped.
    - ``<style>`` tags are always stripped.
    - Remote images are NOT fetched by default (config: ``html.fetch_remote_images``).

References:
    - SEMANTISCAN_RICH_DOCUMENT_INGESTOR_SPEC.md §5.1 (HTML Extraction)
    - SEMANTISCAN_RICH_DOCUMENT_INGESTOR_SPEC.md §21.1 (Input Validation)

.. versionadded:: 0.40.0
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
from pathlib import Path
from typing import Any
from urllib.parse import urljoin

from semantiscan.exceptions import ExtractionError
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
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Optional dependency: BeautifulSoup4
# ---------------------------------------------------------------------------
try:
    from bs4 import BeautifulSoup, Comment, Tag

    _HAS_BS4 = True
except ImportError:  # pragma: no cover
    _HAS_BS4 = False

# Preferred parser selection: lxml > html.parser
try:
    import lxml  # noqa: F401

    _DEFAULT_PARSER = "lxml"
except ImportError:
    _DEFAULT_PARSER = "html.parser"


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# HTML semantic tags → BlockType mapping
_HEADING_TAGS = {"h1", "h2", "h3", "h4", "h5", "h6"}
_HEADING_LEVEL = {"h1": 1, "h2": 2, "h3": 3, "h4": 4, "h5": 5, "h6": 6}

_BOILERPLATE_TAGS = {"nav", "aside", "header"}  # <footer> handled separately
_SUPPRESS_TAGS = {"script", "style", "noscript", "template", "svg"}

# Patterns for boilerplate detection in class/id
_BOILERPLATE_PATTERNS = re.compile(
    r"cookie|banner|sidebar|advert|popup|modal|newsletter|share|social",
    re.IGNORECASE,
)


# ---------------------------------------------------------------------------
# Helper: generate deterministic block IDs
# ---------------------------------------------------------------------------

def _block_id(prefix: str, index: int) -> str:
    """Generate a deterministic block ID."""
    return f"html-{prefix}-{index:04d}"


def _asset_id(index: int) -> str:
    """Generate a deterministic asset ID."""
    return f"html-asset-{index:04d}"


# ---------------------------------------------------------------------------
# Metadata extraction helpers
# ---------------------------------------------------------------------------

def _extract_meta_content(soup: Tag, name: str) -> str | None:
    """Extract content from ``<meta name="...">`` or ``<meta property="...">``."""
    tag = soup.find("meta", attrs={"name": name})
    if not tag:
        tag = soup.find("meta", attrs={"property": name})
    if tag and tag.get("content"):
        return tag["content"].strip()
    return None


def _extract_json_ld(soup: Tag) -> dict[str, Any]:
    """Extract first JSON-LD script block as a dict.

    Returns empty dict on parse failure (graceful degradation).
    """
    for script_tag in soup.find_all("script", attrs={"type": "application/ld+json"}):
        try:
            data = json.loads(script_tag.string or "")
            if isinstance(data, list):
                # Some pages wrap in an array; take first
                return data[0] if data else {}
            return data if isinstance(data, dict) else {}
        except (json.JSONDecodeError, TypeError, IndexError):
            continue
    return {}


def _build_catalog(soup: Tag, json_ld: dict[str, Any]) -> CatalogRecord:
    """Build CatalogRecord from ``<head>`` metadata + JSON-LD."""
    catalog = CatalogRecord()
    provenance: dict[str, dict[str, Any]] = {}

    # --- Title ---
    # Priority: JSON-LD > og:title > <title>
    if json_ld.get("name"):
        catalog.title = json_ld["name"]
        provenance["title"] = {"source": "json-ld"}
    elif og_title := _extract_meta_content(soup, "og:title"):
        catalog.title = og_title
        provenance["title"] = {"source": "og:title"}
    else:
        title_tag = soup.find("title")
        if title_tag and title_tag.string:
            catalog.title = title_tag.string.strip()
            provenance["title"] = {"source": "html:title"}

    # --- Description / Abstract ---
    desc = (
        json_ld.get("description")
        or _extract_meta_content(soup, "og:description")
        or _extract_meta_content(soup, "description")
    )
    if desc:
        catalog.abstract = desc
        provenance["abstract"] = {"source": "meta:description"}

    # --- Authors ---
    if json_ld.get("author"):
        authors_raw = json_ld["author"]
        if isinstance(authors_raw, dict):
            authors_raw = [authors_raw]
        if isinstance(authors_raw, list):
            catalog.authors = [
                a.get("name", str(a)) if isinstance(a, dict) else str(a)
                for a in authors_raw
            ]
            provenance["authors"] = {"source": "json-ld"}
    elif author_meta := _extract_meta_content(soup, "author"):
        catalog.authors = [a.strip() for a in author_meta.split(",")]
        provenance["authors"] = {"source": "meta:author"}

    # --- Keywords ---
    if keywords_str := _extract_meta_content(soup, "keywords"):
        catalog.keywords = [k.strip() for k in keywords_str.split(",") if k.strip()]
        provenance["keywords"] = {"source": "meta:keywords"}

    # --- Language ---
    html_tag = soup.find("html")
    if html_tag and html_tag.get("lang"):
        catalog.language_primary = html_tag["lang"].strip()
        provenance["language_primary"] = {"source": "html:lang"}

    # --- Source URL (og:url) ---
    if og_url := _extract_meta_content(soup, "og:url"):
        catalog.source_url = og_url
        provenance["source_url"] = {"source": "og:url"}

    # --- Work type from JSON-LD ---
    ld_type = json_ld.get("@type", "")
    type_map = {
        "ScholarlyArticle": "article",
        "Article": "article",
        "NewsArticle": "article",
        "BlogPosting": "article",
        "Book": "book",
        "WebPage": "web_page",
        "CreativeWork": "creative_work",
    }
    if isinstance(ld_type, str) and ld_type in type_map:
        catalog.work_type = type_map[ld_type]
        provenance["work_type"] = {"source": "json-ld"}

    # --- Publisher ---
    pub = json_ld.get("publisher")
    if isinstance(pub, dict) and pub.get("name"):
        catalog.publisher = pub["name"]
        provenance["publisher"] = {"source": "json-ld"}

    # --- Published date ---
    date_pub = json_ld.get("datePublished") or json_ld.get("dateCreated")
    if date_pub:
        catalog.published_date = str(date_pub)
        provenance["published_date"] = {"source": "json-ld"}

    # --- Identifiers (DOI from JSON-LD) ---
    if doi := json_ld.get("doi"):
        catalog.identifiers["doi"] = str(doi)
        provenance["identifiers.doi"] = {"source": "json-ld"}
    if isbn := json_ld.get("isbn"):
        catalog.identifiers["isbn13"] = str(isbn)
        provenance["identifiers.isbn13"] = {"source": "json-ld"}

    catalog.provenance = provenance
    return catalog


# ---------------------------------------------------------------------------
# Body extraction helpers
# ---------------------------------------------------------------------------

def _is_boilerplate_element(tag: Tag) -> bool:
    """Heuristic: check if a tag is likely boilerplate/chrome."""
    tag_name = tag.name or ""
    if tag_name in _BOILERPLATE_TAGS:
        return True
    # <footer> without <article> ancestor is likely site footer
    if tag_name == "footer":
        if not tag.find_parent("article"):
            return True
    # class/id pattern match
    css_classes = " ".join(tag.get("class", []))
    tag_id = tag.get("id", "")
    combined = f"{css_classes} {tag_id}"
    if _BOILERPLATE_PATTERNS.search(combined):
        return True
    return False


def _get_text_clean(tag: Tag) -> str:
    """Extract text from a tag, collapsing whitespace."""
    return re.sub(r"\s+", " ", tag.get_text(separator=" ")).strip()


def _extract_table_data(table_tag: Tag) -> tuple[str, list[list[str]]]:
    """Extract structured table data from an HTML <table>.

    Returns:
        Tuple of (markdown_text, structured_rows).
    """
    rows: list[list[str]] = []
    for tr in table_tag.find_all("tr"):
        cells = []
        for cell in tr.find_all(["th", "td"]):
            cells.append(_get_text_clean(cell))
        if cells:
            rows.append(cells)

    if not rows:
        return "", []

    # Build Markdown table
    lines: list[str] = []
    header = rows[0]
    lines.append("| " + " | ".join(header) + " |")
    lines.append("| " + " | ".join("---" for _ in header) + " |")
    for row in rows[1:]:
        # Pad/truncate to header width
        padded = row + [""] * (len(header) - len(row))
        lines.append("| " + " | ".join(padded[: len(header)]) + " |")

    return "\n".join(lines), rows


def _extract_body_blocks(
    body: Tag,
    *,
    source_url: str | None = None,
) -> tuple[list[Block], list[Asset]]:
    """Walk the HTML body and produce flat lists of blocks and assets.

    The block hierarchy (nesting under headings) is built in a second
    pass by :func:`_build_hierarchy`.

    Args:
        body: The ``<body>`` BeautifulSoup tag.
        source_url: Base URL for resolving relative image ``src``.

    Returns:
        Tuple of (flat_blocks, assets).
    """
    blocks: list[Block] = []
    assets: list[Asset] = []
    block_idx = 0
    asset_idx = 0

    def _make_loc(tag: Tag) -> SourceLocation:
        """Build a SourceLocation with the tag's DOM path."""
        # Build a simple CSS-like path for provenance
        parts: list[str] = []
        for parent in reversed(list(tag.parents)):
            if parent.name and parent.name != "[document]":
                parts.append(parent.name)
        parts.append(tag.name or "")
        return SourceLocation(dom_path=" > ".join(parts))

    def _process_element(el: Tag, *, is_boilerplate: bool = False) -> None:
        nonlocal block_idx, asset_idx

        tag_name = el.name or ""

        # Skip suppressed tags entirely
        if tag_name in _SUPPRESS_TAGS:
            return

        # Check boilerplate at this level
        bp = is_boilerplate or _is_boilerplate_element(el)

        # --- Headings ---
        if tag_name in _HEADING_TAGS:
            text = _get_text_clean(el)
            if text:
                props: dict[str, Any] = {}
                if bp:
                    props["is_boilerplate"] = True
                blocks.append(Block(
                    block_id=_block_id("h", block_idx),
                    block_type=BlockType.HEADING,
                    text=text,
                    level=_HEADING_LEVEL[tag_name],
                    loc=_make_loc(el),
                    properties=props,
                ))
                block_idx += 1
            return  # Don't recurse into heading children

        # --- Paragraphs ---
        if tag_name == "p":
            text = _get_text_clean(el)
            if text:
                # Collect outbound links
                links = []
                for a_tag in el.find_all("a", href=True):
                    links.append({
                        "text": _get_text_clean(a_tag),
                        "href": a_tag["href"],
                    })
                props = {}
                if bp:
                    props["is_boilerplate"] = True
                if links:
                    props["links"] = links
                blocks.append(Block(
                    block_id=_block_id("p", block_idx),
                    block_type=BlockType.PARAGRAPH,
                    text=text,
                    loc=_make_loc(el),
                    properties=props,
                ))
                block_idx += 1
            return

        # --- List items ---
        if tag_name == "li":
            text = _get_text_clean(el)
            if text:
                # Determine nesting level
                nesting = 0
                for parent in el.parents:
                    if parent.name in ("ul", "ol"):
                        nesting += 1
                props = {}
                if bp:
                    props["is_boilerplate"] = True
                blocks.append(Block(
                    block_id=_block_id("li", block_idx),
                    block_type=BlockType.LIST_ITEM,
                    text=text,
                    level=max(0, nesting - 1),
                    loc=_make_loc(el),
                    properties=props,
                ))
                block_idx += 1
            return

        # --- Blockquotes ---
        if tag_name == "blockquote":
            text = _get_text_clean(el)
            if text:
                props = {}
                if bp:
                    props["is_boilerplate"] = True
                blocks.append(Block(
                    block_id=_block_id("q", block_idx),
                    block_type=BlockType.QUOTE,
                    text=text,
                    loc=_make_loc(el),
                    properties=props,
                ))
                block_idx += 1
            return

        # --- Code blocks ---
        if tag_name == "pre":
            code_el = el.find("code")
            text = code_el.get_text() if code_el else el.get_text()
            if text.strip():
                # Detect language from class (e.g., "language-python")
                lang = None
                if code_el:
                    for cls in code_el.get("class", []):
                        if cls.startswith("language-"):
                            lang = cls[len("language-"):]
                            break
                        if cls.startswith("lang-"):
                            lang = cls[len("lang-"):]
                            break
                props: dict[str, Any] = {}
                if bp:
                    props["is_boilerplate"] = True
                if lang:
                    props["language"] = lang
                blocks.append(Block(
                    block_id=_block_id("code", block_idx),
                    block_type=BlockType.CODE,
                    text=text.strip(),
                    loc=_make_loc(el),
                    properties=props,
                ))
                block_idx += 1
            return

        # --- Tables ---
        if tag_name == "table":
            md_text, structured = _extract_table_data(el)
            if md_text:
                props: dict[str, Any] = {}
                if bp:
                    props["is_boilerplate"] = True
                if structured:
                    props["structured_table"] = structured
                    props["rows"] = len(structured)
                    props["cols"] = max((len(r) for r in structured), default=0)
                blocks.append(Block(
                    block_id=_block_id("table", block_idx),
                    block_type=BlockType.TABLE,
                    text=md_text,
                    loc=_make_loc(el),
                    properties=props,
                ))
                block_idx += 1
            return

        # --- Figures / images ---
        if tag_name == "figure":
            img = el.find("img")
            figcaption = el.find("figcaption")
            caption_text = _get_text_clean(figcaption) if figcaption else ""

            if img:
                aid = _asset_id(asset_idx)
                alt_text = img.get("alt", "")
                src = img.get("src", "")
                if source_url and src:
                    src = urljoin(source_url, src)

                asset = Asset(
                    asset_id=aid,
                    kind=AssetKind.IMAGE,
                    mime_type=_guess_mime(src),
                    loc=_make_loc(el),
                    derived=AssetDerived(
                        alt_text=alt_text or None,
                        caption=caption_text or None,
                    ),
                    properties={"src": src} if src else {},
                )
                assets.append(asset)
                asset_idx += 1

                # Caption block
                if caption_text:
                    blocks.append(Block(
                        block_id=_block_id("cap", block_idx),
                        block_type=BlockType.CAPTION,
                        text=caption_text,
                        loc=_make_loc(el),
                        asset_refs=[aid],
                        properties={"is_boilerplate": True} if bp else {},
                    ))
                    block_idx += 1
            return

        # --- Standalone <img> (not inside <figure>) ---
        if tag_name == "img":
            aid = _asset_id(asset_idx)
            alt_text = el.get("alt", "")
            src = el.get("src", "")
            if source_url and src:
                src = urljoin(source_url, src)

            asset = Asset(
                asset_id=aid,
                kind=AssetKind.IMAGE,
                mime_type=_guess_mime(src),
                loc=_make_loc(el),
                derived=AssetDerived(alt_text=alt_text or None),
                properties={"src": src} if src else {},
            )
            assets.append(asset)
            asset_idx += 1
            return

        # --- MathML ---
        if tag_name == "math":
            # Preserve MathML as-is in block text
            mathml_str = str(el)
            blocks.append(Block(
                block_id=_block_id("eq", block_idx),
                block_type=BlockType.EQUATION,
                text=mathml_str,
                loc=_make_loc(el),
                properties={"format": "mathml"},
            ))
            block_idx += 1
            return

        # --- Footnotes (heuristic: <sup> containing link or .footnote) ---
        if tag_name == "sup":
            text = _get_text_clean(el)
            css_classes = " ".join(el.get("class", []))
            if text and ("footnote" in css_classes.lower() or el.find("a")):
                blocks.append(Block(
                    block_id=_block_id("fn", block_idx),
                    block_type=BlockType.FOOTNOTE,
                    text=text,
                    loc=_make_loc(el),
                ))
                block_idx += 1
                return

        # --- <article> / <section> / <main> / <div>: recurse into children ---
        if tag_name in ("article", "section", "main", "div", "body",
                        "ul", "ol", "dl", "dd", "dt",
                        "details", "summary", "span", "footer"):
            for child in el.children:
                if isinstance(child, Tag):
                    _process_element(child, is_boilerplate=bp)
            return

        # --- Fallback: any unrecognized tag with text ---
        # Only extract if it has substantial direct text content
        if tag_name not in _SUPPRESS_TAGS:
            # Recurse for container-like elements
            has_children = any(isinstance(c, Tag) for c in el.children)
            if has_children:
                for child in el.children:
                    if isinstance(child, Tag):
                        _process_element(child, is_boilerplate=bp)
            else:
                text = _get_text_clean(el)
                if text and len(text) > 3:  # skip trivial fragments
                    props = {}
                    if bp:
                        props["is_boilerplate"] = True
                    blocks.append(Block(
                        block_id=_block_id("misc", block_idx),
                        block_type=BlockType.UNKNOWN,
                        text=text,
                        loc=_make_loc(el),
                        properties=props,
                    ))
                    block_idx += 1

    # Walk top-level body children
    for child in body.children:
        if isinstance(child, Tag):
            _process_element(child)

    return blocks, assets


def _guess_mime(src: str) -> str:
    """Guess MIME type from image URL extension."""
    src_lower = src.lower()
    if src_lower.endswith(".png"):
        return "image/png"
    if src_lower.endswith((".jpg", ".jpeg")):
        return "image/jpeg"
    if src_lower.endswith(".gif"):
        return "image/gif"
    if src_lower.endswith(".webp"):
        return "image/webp"
    if src_lower.endswith(".svg"):
        return "image/svg+xml"
    return "image/unknown"


def _build_hierarchy(flat_blocks: list[Block]) -> list[Block]:
    """Build block tree from heading levels.

    Each heading starts a section; subsequent non-heading blocks
    become children of the nearest preceding heading at or above
    their nesting level.

    Blocks before any heading are returned as top-level roots.
    """
    if not flat_blocks:
        return []

    # Stack of (level, heading_block) — represents the heading nesting
    root_blocks: list[Block] = []
    heading_stack: list[Block] = []

    for block in flat_blocks:
        if block.block_type == BlockType.HEADING:
            # Pop headings at same or deeper level
            while heading_stack and heading_stack[-1].level >= block.level:
                heading_stack.pop()

            if heading_stack:
                # Nest under parent heading
                heading_stack[-1].children.append(block)
            else:
                root_blocks.append(block)

            heading_stack.append(block)
        else:
            if heading_stack:
                heading_stack[-1].children.append(block)
            else:
                root_blocks.append(block)

    return root_blocks


# ---------------------------------------------------------------------------
# HTML Extractor class
# ---------------------------------------------------------------------------

class HtmlExtractor:
    """BeautifulSoup-based HTML extractor producing DocumentIR.

    Implements :class:`DocumentExtractorProtocol`.

    The extractor:

    1. Parses the HTML DOM (``lxml`` parser preferred, ``html.parser`` fallback).
    2. Extracts metadata from ``<head>`` (title, meta, OG, JSON-LD, lang).
    3. Extracts semantic content from ``<body>`` (headings, paragraphs,
       lists, code, tables, figures, MathML, footnotes).
    4. Tags boilerplate (``nav``, ``aside``, cookie banners) without deleting.
    5. Builds a heading-based block hierarchy.
    6. Strips ``<script>`` and ``<style>`` tags for security.

    Args:
        parser: BeautifulSoup parser to use (``"lxml"`` or ``"html.parser"``).
            Defaults to ``lxml`` if available.

    Raises:
        ExtractionError: If BeautifulSoup4 is not installed.
    """

    def __init__(self, parser: str | None = None) -> None:
        if not _HAS_BS4:
            raise ExtractionError(
                "beautifulsoup4 is required for HTML extraction. "
                "Install with: pip install beautifulsoup4",
                format="html",
            )
        self._parser = parser or _DEFAULT_PARSER

    @property
    def supported_formats(self) -> list[DocumentFormat]:
        """Formats this extractor can handle."""
        return [DocumentFormat.HTML]

    async def extract(
        self,
        path: Path,
        *,
        config: dict[str, Any] | None = None,
    ) -> DocumentIR:
        """Parse an HTML file and produce DocumentIR.

        Args:
            path: Path to the HTML file.
            config: Optional extraction configuration overrides.
                Supports ``html.strip_scripts`` (default True),
                ``html.fetch_remote_images`` (default False).

        Returns:
            Populated DocumentIR.

        Raises:
            ExtractionError: If the file cannot be read or parsed.
        """
        config = config or {}
        html_config = config.get("html", {})
        strip_scripts = html_config.get("strip_scripts", True)

        # --- Read file ---
        path = Path(path)
        if not path.exists():
            raise ExtractionError(
                f"HTML file not found: {path}",
                format="html",
                source_path=str(path),
            )

        try:
            raw_bytes = path.read_bytes()
        except OSError as exc:
            raise ExtractionError(
                f"Cannot read HTML file: {exc}",
                format="html",
                source_path=str(path),
                cause=exc,
            ) from exc

        content_hash = hashlib.sha256(raw_bytes).hexdigest()

        # Decode — try UTF-8, fall back to latin-1
        try:
            html_text = raw_bytes.decode("utf-8")
        except UnicodeDecodeError:
            html_text = raw_bytes.decode("latin-1")

        return self.extract_from_string(
            html_text,
            source_path=str(path),
            content_hash=content_hash,
            config=config,
        )

    def extract_from_string(
        self,
        html_text: str,
        *,
        source_path: str = "<string>",
        content_hash: str | None = None,
        config: dict[str, Any] | None = None,
    ) -> DocumentIR:
        """Extract DocumentIR from an HTML string (synchronous helper).

        Useful for EPUB per-item extraction and testing.

        Args:
            html_text: The HTML content as a string.
            source_path: Path label for provenance.
            content_hash: Pre-computed SHA-256 hex digest.
            config: Optional configuration overrides.

        Returns:
            Populated DocumentIR.
        """
        config = config or {}
        html_config = config.get("html", {})
        strip_scripts = html_config.get("strip_scripts", True)

        if content_hash is None:
            content_hash = hashlib.sha256(html_text.encode("utf-8")).hexdigest()

        # --- Parse ---
        soup = BeautifulSoup(html_text, self._parser)

        # --- Extract JSON-LD BEFORE stripping scripts ---
        json_ld = _extract_json_ld(soup)

        # Security: strip <script> and <style>
        if strip_scripts:
            for tag in soup.find_all(["script", "style"]):
                tag.decompose()
        # Always strip comments
        for comment in soup.find_all(string=lambda t: isinstance(t, Comment)):
            comment.extract()
        catalog = _build_catalog(soup, json_ld)

        # --- Source URL for resolving relative image URLs ---
        source_url = catalog.source_url

        # --- Body extraction ---
        body = soup.find("body")
        if body is None:
            # Some HTML fragments lack <body>; use the whole soup
            body = soup

        flat_blocks, assets = _extract_body_blocks(
            body, source_url=source_url,
        )

        # --- Build hierarchy ---
        tree_blocks = _build_hierarchy(flat_blocks)

        # --- Build DocumentIR ---
        doc_id = f"html:{content_hash[:16]}"

        doc_ir = DocumentIR(
            doc_id=doc_id,
            source_path=source_path,
            format=DocumentFormat.HTML,
            content_hash=content_hash,
            language_primary=catalog.language_primary,
            catalog=catalog,
            blocks=tree_blocks,
            assets=assets,
            extraction_stats={
                "block_count": len(flat_blocks),
                "asset_count": len(assets),
                "parser": self._parser,
            },
        )

        logger.info(
            "HTML extraction complete: %s (%d blocks, %d assets)",
            source_path,
            len(flat_blocks),
            len(assets),
        )

        return doc_ir
