# semantiscan/ingestion/catalog/identifier_extractor.py
"""
Regex-based identifier extraction from document text.

Scans the first and last 5 % of the document's block text for standard
academic and bibliographic identifiers (DOI, ISBN, arXiv ID, PMID).
No network calls — purely local extraction.

Spec references:
    - SEMANTISCAN_RICH_DOCUMENT_INGESTOR_SPEC.md §12.1 (Identifier Extraction)
    - SEMANTISCAN_RICH_DOCUMENT_INGESTOR_SPEC.md §12.2 (Metadata Extraction Hierarchy)

.. versionadded:: 0.40.0
   Phase 6 — Cataloging & Web Enrichment.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Any

from ..models import Block, DocumentIR

logger = logging.getLogger(__name__)

# =============================================================================
# RESULT TYPES
# =============================================================================


@dataclass
class IdentifierMatch:
    """A single identifier match found in document text.

    Attributes:
        id_type: Identifier type (``"doi"``, ``"isbn13"``, ``"isbn10"``,
            ``"arxiv_id"``, ``"pmid"``).
        value: Normalized identifier value.
        raw: Raw matched string from the text.
        char_offset: Character offset within the scanned text region.
        region: Whether the match was in ``"head"`` or ``"tail"`` region.
        confidence: Extraction confidence (1.0 for strong regex match,
            lower for ambiguous patterns).
    """

    id_type: str
    value: str
    raw: str
    char_offset: int = 0
    region: str = "head"
    confidence: float = 1.0


@dataclass
class IdentifierExtractionResult:
    """Result of identifier extraction from a document.

    Attributes:
        identifiers: Mapping of ``id_type`` → best value found.
        matches: All individual matches (may have duplicates / variants).
        existing_ids: Identifiers already present in the CatalogRecord
            prior to extraction.
        stats: Extraction statistics.
    """

    identifiers: dict[str, str] = field(default_factory=dict)
    matches: list[IdentifierMatch] = field(default_factory=list)
    existing_ids: dict[str, str] = field(default_factory=dict)
    stats: dict[str, Any] = field(default_factory=dict)

    @property
    def all_identifiers(self) -> dict[str, str]:
        """Merge extracted + existing identifiers (existing takes priority)."""
        merged = dict(self.identifiers)
        merged.update(self.existing_ids)  # Existing wins on conflict
        return merged

    def to_dict(self) -> dict[str, Any]:
        """Serialize for diagnostics / event payloads."""
        return {
            "identifiers": self.identifiers,
            "existing_ids": self.existing_ids,
            "match_count": len(self.matches),
            "stats": self.stats,
        }


# =============================================================================
# REGEX PATTERNS (§12.1)
# =============================================================================

# DOI: 10.NNNN/suffix (where suffix excludes certain delimiters)
_DOI_RE = re.compile(
    r'\b(10[.][0-9]{4,}(?:[.][0-9]+)*/(?:(?!["&\'<>])\S)+)\b'
)

# ISBN-13: starts with 978 or 979, 13 digits (with optional hyphens/spaces)
_ISBN13_RE = re.compile(
    r'\b((?:978|979)[-–\s]?\d[-–\s]?\d{2,7}[-–\s]?\d{1,7}[-–\s]?\d)\b'
)

# ISBN-13 strict: exactly 13 digits starting with 978/979
_ISBN13_STRICT_RE = re.compile(
    r'\b((?:978|979)\d{10})\b'
)

# ISBN-10: 9 digits + check (digit or X)
_ISBN10_RE = re.compile(
    r'\b(\d{9}[\dxX])\b'
)

# ISBN-10 with hyphens: flexible grouping
_ISBN10_FLEX_RE = re.compile(
    r'\b(\d[-–\s]?\d{2,7}[-–\s]?\d{1,7}[-–\s]?\d[-–\s]?[\dxX])\b'
)

# arXiv new format: YYMM.NNNNN (4-5 digit ID, optional version)
_ARXIV_NEW_RE = re.compile(
    r'\b(\d{4}\.\d{4,5}(?:v\d+)?)\b'
)

# arXiv old format: category/YYMMNNN (optional version)
_ARXIV_OLD_CATEGORIES = (
    "astro-ph|cond-mat|gr-qc|hep-ex|hep-lat|hep-ph|hep-th|"
    "math-ph|nlin|nucl-ex|nucl-th|physics|quant-ph|"
    "math|cs|q-bio|q-fin|stat|eess|econ"
)
_ARXIV_OLD_RE = re.compile(
    rf'\b((?:{_ARXIV_OLD_CATEGORIES})/\d{{7}}(?:v\d+)?)\b'
)

# PMID: "PMID" followed by colon/space and digits
_PMID_RE = re.compile(
    r'\bPMID[:\s]+(\d{1,9})\b',
    re.IGNORECASE,
)

# PMID bare: context-dependent (e.g. "PubMed ID: 12345678")
_PMID_CONTEXT_RE = re.compile(
    r'\bPubMed\s+(?:ID|id)[:\s]+(\d{1,9})\b',
)


# =============================================================================
# ISBN VALIDATION
# =============================================================================


def _normalize_isbn(raw: str) -> str:
    """Strip hyphens, en-dashes, and spaces from an ISBN string."""
    return re.sub(r'[-–\s]', '', raw)


def _validate_isbn13(digits: str) -> bool:
    """Validate an ISBN-13 check digit (mod-10 algorithm).

    Args:
        digits: 13-character string of digits.

    Returns:
        True if valid, False otherwise.
    """
    if len(digits) != 13 or not digits.isdigit():
        return False
    total = sum(
        int(d) * (1 if i % 2 == 0 else 3)
        for i, d in enumerate(digits)
    )
    return total % 10 == 0


def _validate_isbn10(digits: str) -> bool:
    """Validate an ISBN-10 check digit (mod-11 algorithm).

    Args:
        digits: 10-character string (last may be ``'X'``).

    Returns:
        True if valid, False otherwise.
    """
    if len(digits) != 10:
        return False
    total = 0
    for i, ch in enumerate(digits[:9]):
        if not ch.isdigit():
            return False
        total += int(ch) * (10 - i)
    last = digits[9].upper()
    total += 10 if last == 'X' else (int(last) if last.isdigit() else -1)
    return total % 11 == 0


# =============================================================================
# DOI CLEANING
# =============================================================================


def _clean_doi(raw: str) -> str:
    """Clean trailing punctuation from a DOI match.

    DOI regexes often capture trailing punctuation from prose
    (periods, commas, parentheses).  This strips common artifacts
    while preserving balanced parentheses (legitimate in DOIs).
    """
    # First: balance parentheses — DOIs can legitimately contain parens.
    cleaned = raw
    while cleaned.endswith(')') and cleaned.count('(') < cleaned.count(')'):
        cleaned = cleaned[:-1]
    # Then strip trailing punctuation that is unlikely part of a DOI
    cleaned = cleaned.rstrip('.,;:!?]}')
    return cleaned


# =============================================================================
# TEXT REGION EXTRACTION
# =============================================================================


def _get_scan_text(doc_ir: DocumentIR, fraction: float = 0.05) -> tuple[str, str]:
    """Extract the head and tail text regions from DocumentIR blocks.

    Concatenates all block text and returns the first and last
    ``fraction`` portions (by character count).

    Args:
        doc_ir: Document intermediate representation.
        fraction: Fraction of total text to scan from each end
            (default 5%).

    Returns:
        Tuple of (head_text, tail_text).
    """
    parts: list[str] = []
    for block in doc_ir.blocks:
        if block.text:
            parts.append(block.text)
    full_text = "\n".join(parts)
    if not full_text:
        return ("", "")

    boundary = max(1, int(len(full_text) * fraction))
    head = full_text[:boundary]
    tail = full_text[-boundary:] if len(full_text) > boundary else ""
    return (head, tail)


# =============================================================================
# EXTRACTION ENGINE
# =============================================================================


def _extract_from_text(
    text: str,
    region: str,
) -> list[IdentifierMatch]:
    """Run all identifier regexes against a text region.

    Args:
        text: Text to scan.
        region: Region label (``"head"`` or ``"tail"``).

    Returns:
        List of :class:`IdentifierMatch` objects.
    """
    matches: list[IdentifierMatch] = []
    if not text:
        return matches

    # --- DOI ---
    for m in _DOI_RE.finditer(text):
        raw = m.group(1)
        cleaned = _clean_doi(raw)
        if len(cleaned) > 6:  # Minimal DOI sanity
            matches.append(IdentifierMatch(
                id_type="doi",
                value=cleaned,
                raw=raw,
                char_offset=m.start(),
                region=region,
                confidence=1.0,
            ))

    # --- ISBN-13 strict (no separators) ---
    for m in _ISBN13_STRICT_RE.finditer(text):
        raw = m.group(1)
        if _validate_isbn13(raw):
            matches.append(IdentifierMatch(
                id_type="isbn13",
                value=raw,
                raw=raw,
                char_offset=m.start(),
                region=region,
                confidence=1.0,
            ))

    # --- ISBN-13 flexible (with separators) ---
    for m in _ISBN13_RE.finditer(text):
        raw = m.group(1)
        normalized = _normalize_isbn(raw)
        if len(normalized) == 13 and _validate_isbn13(normalized):
            # Avoid duplicates with strict pattern
            if not any(
                em.id_type == "isbn13" and em.value == normalized
                for em in matches
            ):
                matches.append(IdentifierMatch(
                    id_type="isbn13",
                    value=normalized,
                    raw=raw,
                    char_offset=m.start(),
                    region=region,
                    confidence=1.0,
                ))

    # --- ISBN-10 strict ---
    for m in _ISBN10_RE.finditer(text):
        raw = m.group(1)
        if _validate_isbn10(raw):
            matches.append(IdentifierMatch(
                id_type="isbn10",
                value=raw.upper(),  # Normalize X
                raw=raw,
                char_offset=m.start(),
                region=region,
                confidence=0.95,  # Slightly lower — ISBN-13 preferred
            ))

    # --- ISBN-10 flexible ---
    for m in _ISBN10_FLEX_RE.finditer(text):
        raw = m.group(1)
        normalized = _normalize_isbn(raw)
        if len(normalized) == 10 and _validate_isbn10(normalized):
            if not any(
                em.id_type == "isbn10" and em.value == normalized.upper()
                for em in matches
            ):
                matches.append(IdentifierMatch(
                    id_type="isbn10",
                    value=normalized.upper(),
                    raw=raw,
                    char_offset=m.start(),
                    region=region,
                    confidence=0.95,
                ))

    # --- arXiv new format ---
    for m in _ARXIV_NEW_RE.finditer(text):
        raw = m.group(1)
        matches.append(IdentifierMatch(
            id_type="arxiv_id",
            value=raw,
            raw=raw,
            char_offset=m.start(),
            region=region,
            confidence=0.90,  # May match date-like patterns
        ))

    # --- arXiv old format ---
    for m in _ARXIV_OLD_RE.finditer(text):
        raw = m.group(1)
        matches.append(IdentifierMatch(
            id_type="arxiv_id",
            value=raw,
            raw=raw,
            char_offset=m.start(),
            region=region,
            confidence=1.0,  # Category prefix makes it unambiguous
        ))

    # --- PMID ---
    for m in _PMID_RE.finditer(text):
        raw_id = m.group(1)
        matches.append(IdentifierMatch(
            id_type="pmid",
            value=raw_id,
            raw=m.group(0),
            char_offset=m.start(),
            region=region,
            confidence=1.0,
        ))

    # --- PMID context ---
    for m in _PMID_CONTEXT_RE.finditer(text):
        raw_id = m.group(1)
        if not any(em.id_type == "pmid" and em.value == raw_id for em in matches):
            matches.append(IdentifierMatch(
                id_type="pmid",
                value=raw_id,
                raw=m.group(0),
                char_offset=m.start(),
                region=region,
                confidence=0.95,
            ))

    return matches


def _best_per_type(matches: list[IdentifierMatch]) -> dict[str, str]:
    """Select the best (highest-confidence) identifier per type.

    For each ``id_type``, picks the match with the highest confidence
    (ties broken by earliest offset, then head > tail).

    Args:
        matches: All identifier matches.

    Returns:
        Mapping of ``id_type`` → best value.
    """
    best: dict[str, IdentifierMatch] = {}
    for m in matches:
        key = m.id_type
        if key not in best:
            best[key] = m
        else:
            existing = best[key]
            # Higher confidence wins; on tie, prefer head over tail
            if (
                m.confidence > existing.confidence
                or (m.confidence == existing.confidence and m.region == "head")
            ):
                best[key] = m
    return {k: v.value for k, v in best.items()}


# =============================================================================
# PUBLIC API
# =============================================================================


def extract_identifiers(
    doc_ir: DocumentIR,
    *,
    scan_fraction: float = 0.05,
) -> IdentifierExtractionResult:
    """Extract bibliographic identifiers from a document.

    Scans the first and last ``scan_fraction`` of the document's block
    text for DOI, ISBN, arXiv ID, and PMID patterns.  Merges with any
    identifiers already present on ``doc_ir.catalog``.

    This is a pure-local operation — no network calls.

    Args:
        doc_ir: The document to scan.
        scan_fraction: Fraction of text to scan from each end (default 5%).

    Returns:
        :class:`IdentifierExtractionResult` with all found identifiers.

    Example::

        result = extract_identifiers(doc_ir)
        doi = result.all_identifiers.get("doi")
    """
    head, tail = _get_scan_text(doc_ir, fraction=scan_fraction)

    head_matches = _extract_from_text(head, "head")
    tail_matches = _extract_from_text(tail, "tail")
    all_matches = head_matches + tail_matches

    extracted = _best_per_type(all_matches)

    # Existing identifiers from extraction phase
    existing = dict(doc_ir.catalog.identifiers) if doc_ir.catalog else {}

    stats = {
        "head_chars": len(head),
        "tail_chars": len(tail),
        "total_matches": len(all_matches),
        "extracted_types": list(extracted.keys()),
        "existing_types": list(existing.keys()),
    }

    logger.debug(
        "Identifier extraction: %d matches, types=%s, existing=%s",
        len(all_matches),
        list(extracted.keys()),
        list(existing.keys()),
    )

    return IdentifierExtractionResult(
        identifiers=extracted,
        matches=all_matches,
        existing_ids=existing,
        stats=stats,
    )
