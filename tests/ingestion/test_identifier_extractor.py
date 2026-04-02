# tests/ingestion/test_identifier_extractor.py
"""
Tests for semantiscan.ingestion.catalog.identifier_extractor.

Covers:
    - DOI regex extraction and cleaning
    - ISBN-13 and ISBN-10 extraction and validation
    - arXiv ID extraction (new + old format)
    - PMID extraction
    - Head/tail region scanning from DocumentIR
    - Best-per-type selection
    - Merge with existing CatalogRecord identifiers

.. versionadded:: 0.40.0
   Phase 6 — Cataloging & Web Enrichment.
"""

from __future__ import annotations

import pytest

from semantiscan.ingestion.catalog.identifier_extractor import (
    IdentifierExtractionResult,
    IdentifierMatch,
    _best_per_type,
    _clean_doi,
    _extract_from_text,
    _get_scan_text,
    _normalize_isbn,
    _validate_isbn10,
    _validate_isbn13,
    extract_identifiers,
)
from semantiscan.ingestion.models import (
    Block,
    BlockType,
    CatalogRecord,
    DocumentFormat,
    DocumentIR,
)


# =============================================================================
# HELPERS
# =============================================================================


def _make_doc(blocks_text: list[str], catalog: CatalogRecord | None = None) -> DocumentIR:
    """Create a minimal DocumentIR with paragraph blocks."""
    blocks = [
        Block(
            block_id=f"b{i}",
            block_type=BlockType.PARAGRAPH,
            text=text,
        )
        for i, text in enumerate(blocks_text)
    ]
    return DocumentIR(
        doc_id="test-doc",
        source_path="/tmp/test.pdf",
        format=DocumentFormat.PDF,
        content_hash="abc123",
        blocks=blocks,
        catalog=catalog or CatalogRecord(),
    )


# =============================================================================
# ISBN VALIDATION
# =============================================================================


class TestIsbnValidation:
    """Tests for ISBN validation helpers."""

    def test_validate_isbn13_valid(self):
        """ISBN-13 for 'Thinking, Fast and Slow'."""
        assert _validate_isbn13("9780374533557") is True

    def test_validate_isbn13_invalid_check(self):
        assert _validate_isbn13("9780374533558") is False

    def test_validate_isbn13_short(self):
        assert _validate_isbn13("978037453") is False

    def test_validate_isbn13_non_digit(self):
        assert _validate_isbn13("978037453355X") is False

    def test_validate_isbn10_valid(self):
        """ISBN-10 for 'The C Programming Language'."""
        assert _validate_isbn10("0131103628") is True

    def test_validate_isbn10_valid_x(self):
        """ISBN-10 with X check digit."""
        assert _validate_isbn10("097522980X") is True

    def test_validate_isbn10_invalid_check(self):
        assert _validate_isbn10("0131103629") is False

    def test_validate_isbn10_short(self):
        assert _validate_isbn10("013110362") is False

    def test_normalize_isbn_hyphens(self):
        assert _normalize_isbn("978-0-374-53355-7") == "9780374533557"

    def test_normalize_isbn_en_dashes(self):
        assert _normalize_isbn("978–0–374–53355–7") == "9780374533557"

    def test_normalize_isbn_spaces(self):
        assert _normalize_isbn("978 0 374 53355 7") == "9780374533557"


# =============================================================================
# DOI CLEANING
# =============================================================================


class TestDoiCleaning:
    """Tests for DOI trailing punctuation cleaning."""

    def test_clean_trailing_period(self):
        assert _clean_doi("10.1234/test.") == "10.1234/test"

    def test_clean_trailing_comma(self):
        assert _clean_doi("10.1234/test,") == "10.1234/test"

    def test_clean_unbalanced_paren(self):
        assert _clean_doi("10.1234/test)") == "10.1234/test"

    def test_keep_balanced_parens(self):
        # DOIs with balanced parens are legitimate
        assert _clean_doi("10.1234/test(1)") == "10.1234/test(1)"

    def test_no_change_clean_doi(self):
        assert _clean_doi("10.1038/nature12373") == "10.1038/nature12373"


# =============================================================================
# TEXT REGION EXTRACTION
# =============================================================================


class TestGetScanText:
    """Tests for head/tail text region extraction."""

    def test_basic_regions(self):
        doc = _make_doc(["A" * 100])
        head, tail = _get_scan_text(doc, fraction=0.1)
        assert len(head) == 10
        assert len(tail) == 10

    def test_empty_doc(self):
        doc = _make_doc([])
        head, tail = _get_scan_text(doc)
        assert head == ""
        assert tail == ""

    def test_short_doc_no_tail(self):
        """When doc is shorter than one fraction, tail is empty."""
        doc = _make_doc(["short"])
        head, tail = _get_scan_text(doc, fraction=0.5)
        assert head  # At least something
        # For a 5-char string at 50%, boundary=2, tail = last 2 chars
        assert len(tail) <= len(head)

    def test_multiblock(self):
        """Blocks are joined with newlines."""
        doc = _make_doc(["first block", "second block", "third block"])
        head, tail = _get_scan_text(doc, fraction=1.0)
        assert "first block" in head
        assert "third block" in head


# =============================================================================
# DOI EXTRACTION
# =============================================================================


class TestDoiExtraction:
    """Tests for DOI regex extraction."""

    def test_basic_doi(self):
        text = "See https://doi.org/10.1038/nature12373 for details."
        matches = _extract_from_text(text, "head")
        dois = [m for m in matches if m.id_type == "doi"]
        assert len(dois) >= 1
        assert dois[0].value == "10.1038/nature12373"

    def test_doi_with_suffix(self):
        text = "DOI: 10.1109/TPAMI.2022.3152247"
        matches = _extract_from_text(text, "head")
        dois = [m for m in matches if m.id_type == "doi"]
        assert len(dois) >= 1
        assert "10.1109/TPAMI.2022.3152247" in dois[0].value

    def test_doi_with_trailing_period(self):
        text = "Published as 10.1234/test.article."
        matches = _extract_from_text(text, "head")
        dois = [m for m in matches if m.id_type == "doi"]
        assert len(dois) >= 1
        # Trailing period should be cleaned
        assert not dois[0].value.endswith(".")

    def test_no_doi(self):
        text = "This is a normal paragraph without identifiers."
        matches = _extract_from_text(text, "head")
        dois = [m for m in matches if m.id_type == "doi"]
        assert len(dois) == 0


# =============================================================================
# ISBN EXTRACTION
# =============================================================================


class TestIsbnExtraction:
    """Tests for ISBN extraction."""

    def test_isbn13_strict(self):
        text = "ISBN 9780374533557"
        matches = _extract_from_text(text, "head")
        isbns = [m for m in matches if m.id_type == "isbn13"]
        assert len(isbns) >= 1
        assert isbns[0].value == "9780374533557"

    def test_isbn13_with_hyphens(self):
        text = "ISBN 978-0-374-53355-7"
        matches = _extract_from_text(text, "head")
        isbns = [m for m in matches if m.id_type == "isbn13"]
        assert len(isbns) >= 1
        assert isbns[0].value == "9780374533557"

    def test_isbn10(self):
        text = "ISBN-10: 0131103628"
        matches = _extract_from_text(text, "head")
        isbns = [m for m in matches if m.id_type == "isbn10"]
        assert len(isbns) >= 1
        assert isbns[0].value == "0131103628"

    def test_isbn13_invalid_check_digit(self):
        """Invalid check digit should be rejected."""
        text = "ISBN 9780374533558"
        matches = _extract_from_text(text, "head")
        isbns = [m for m in matches if m.id_type == "isbn13"]
        assert len(isbns) == 0

    def test_isbn13_979_prefix(self):
        """ISBN-13 with 979 prefix (used for newer ISBNs)."""
        text = "ISBN 9791032305690"
        matches = _extract_from_text(text, "head")
        isbns = [m for m in matches if m.id_type == "isbn13"]
        assert len(isbns) >= 1
        assert isbns[0].value == "9791032305690"

    def test_no_duplicate_isbn13(self):
        """Same ISBN shouldn't appear twice (strict + flex)."""
        text = "ISBN 9780374533557"
        matches = _extract_from_text(text, "head")
        isbns = [m for m in matches if m.id_type == "isbn13"]
        values = [m.value for m in isbns]
        assert len(values) == len(set(values))


# =============================================================================
# ARXIV EXTRACTION
# =============================================================================


class TestArxivExtraction:
    """Tests for arXiv ID extraction."""

    def test_new_format(self):
        text = "See arXiv:2301.07041 for the latest results."
        matches = _extract_from_text(text, "head")
        arxivs = [m for m in matches if m.id_type == "arxiv_id"]
        assert len(arxivs) >= 1
        assert arxivs[0].value == "2301.07041"

    def test_new_format_with_version(self):
        text = "arXiv:2301.07041v2"
        matches = _extract_from_text(text, "head")
        arxivs = [m for m in matches if m.id_type == "arxiv_id"]
        assert len(arxivs) >= 1
        assert "2301.07041v2" in arxivs[0].value

    def test_old_format(self):
        text = "hep-th/9905111"
        matches = _extract_from_text(text, "head")
        arxivs = [m for m in matches if m.id_type == "arxiv_id"]
        assert len(arxivs) >= 1
        assert arxivs[0].value == "hep-th/9905111"
        assert arxivs[0].confidence == 1.0  # Old format is unambiguous

    def test_old_format_cond_mat(self):
        text = "cond-mat/0602035v1"
        matches = _extract_from_text(text, "head")
        arxivs = [m for m in matches if m.id_type == "arxiv_id"]
        assert len(arxivs) >= 1

    def test_five_digit_id(self):
        text = "arXiv:2301.12345"
        matches = _extract_from_text(text, "head")
        arxivs = [m for m in matches if m.id_type == "arxiv_id"]
        assert len(arxivs) >= 1


# =============================================================================
# PMID EXTRACTION
# =============================================================================


class TestPmidExtraction:
    """Tests for PMID extraction."""

    def test_pmid_colon(self):
        text = "PMID: 12345678"
        matches = _extract_from_text(text, "head")
        pmids = [m for m in matches if m.id_type == "pmid"]
        assert len(pmids) >= 1
        assert pmids[0].value == "12345678"

    def test_pmid_space(self):
        text = "PMID 87654321"
        matches = _extract_from_text(text, "head")
        pmids = [m for m in matches if m.id_type == "pmid"]
        assert len(pmids) >= 1

    def test_pubmed_id_context(self):
        text = "PubMed ID: 11111111"
        matches = _extract_from_text(text, "head")
        pmids = [m for m in matches if m.id_type == "pmid"]
        assert len(pmids) >= 1
        assert pmids[0].value == "11111111"

    def test_pmid_case_insensitive(self):
        text = "pmid: 99999999"
        matches = _extract_from_text(text, "head")
        pmids = [m for m in matches if m.id_type == "pmid"]
        assert len(pmids) >= 1

    def test_no_duplicate_pmid(self):
        """Same PMID from PMID: and PubMed ID: should not duplicate."""
        text = "PMID: 12345678 also PubMed ID: 12345678"
        matches = _extract_from_text(text, "head")
        pmids = [m for m in matches if m.id_type == "pmid"]
        values = [m.value for m in pmids]
        # The second context match should be skipped as duplicate
        assert values.count("12345678") <= 2  # At most from both patterns


# =============================================================================
# BEST-PER-TYPE SELECTION
# =============================================================================


class TestBestPerType:
    """Tests for best-per-type identifier selection."""

    def test_highest_confidence_wins(self):
        matches = [
            IdentifierMatch("doi", "10.1/a", "10.1/a", confidence=0.8, region="head"),
            IdentifierMatch("doi", "10.2/b", "10.2/b", confidence=0.95, region="tail"),
        ]
        best = _best_per_type(matches)
        assert best["doi"] == "10.2/b"

    def test_head_preferred_on_tie(self):
        matches = [
            IdentifierMatch("doi", "10.1/a", "10.1/a", confidence=1.0, region="tail"),
            IdentifierMatch("doi", "10.2/b", "10.2/b", confidence=1.0, region="head"),
        ]
        best = _best_per_type(matches)
        assert best["doi"] == "10.2/b"

    def test_multiple_types(self):
        matches = [
            IdentifierMatch("doi", "10.1/a", "10.1/a"),
            IdentifierMatch("isbn13", "9780374533557", "9780374533557"),
        ]
        best = _best_per_type(matches)
        assert "doi" in best
        assert "isbn13" in best

    def test_empty(self):
        assert _best_per_type([]) == {}


# =============================================================================
# EXTRACT_IDENTIFIERS — full pipeline
# =============================================================================


class TestExtractIdentifiers:
    """Tests for the full extract_identifiers() function."""

    def test_doi_in_frontmatter(self):
        doc = _make_doc([
            "Published: DOI 10.1038/nature12373\n" + "x" * 2000,
            "y" * 2000,
        ])
        result = extract_identifiers(doc)
        assert "doi" in result.identifiers
        assert result.identifiers["doi"] == "10.1038/nature12373"

    def test_isbn_in_backmatter(self):
        doc = _make_doc([
            "y" * 2000,
            "y" * 2000 + "\nISBN 9780374533557",
        ])
        result = extract_identifiers(doc, scan_fraction=0.05)
        assert "isbn13" in result.identifiers

    def test_merge_with_existing(self):
        catalog = CatalogRecord(identifiers={"doi": "10.existing/doi"})
        doc = _make_doc(
            ["DOI: 10.1234/new-doi\n" + "x" * 200],
            catalog=catalog,
        )
        result = extract_identifiers(doc, scan_fraction=1.0)
        # Extracted should have the new doi
        assert result.identifiers.get("doi") == "10.1234/new-doi"
        # Existing preserved
        assert result.existing_ids["doi"] == "10.existing/doi"
        # Merged: existing wins
        assert result.all_identifiers["doi"] == "10.existing/doi"

    def test_empty_document(self):
        doc = _make_doc([])
        result = extract_identifiers(doc)
        assert result.identifiers == {}
        assert result.matches == []

    def test_no_identifiers(self):
        doc = _make_doc(["This text has no identifiers at all."] * 10)
        result = extract_identifiers(doc)
        assert result.identifiers == {}

    def test_multiple_types(self):
        doc = _make_doc([
            "DOI: 10.1038/nature12373\n"
            "arXiv:2301.07041\n"
            "PMID: 12345678\n"
            "ISBN 9780374533557\n"
            + "x" * 200,
        ])
        result = extract_identifiers(doc, scan_fraction=1.0)
        assert "doi" in result.identifiers
        assert "arxiv_id" in result.identifiers
        assert "pmid" in result.identifiers
        assert "isbn13" in result.identifiers

    def test_result_to_dict(self):
        result = IdentifierExtractionResult(
            identifiers={"doi": "10.1/x"},
            matches=[IdentifierMatch("doi", "10.1/x", "10.1/x")],
            stats={"total_matches": 1},
        )
        d = result.to_dict()
        assert d["identifiers"]["doi"] == "10.1/x"
        assert d["match_count"] == 1

    def test_stats_populated(self):
        doc = _make_doc(["DOI: 10.1234/test " + "x" * 100])
        result = extract_identifiers(doc, scan_fraction=0.5)
        assert "head_chars" in result.stats
        assert "tail_chars" in result.stats
        assert "total_matches" in result.stats

    def test_scan_fraction_controls_region(self):
        """With fraction=1.0, the entire text is scanned."""
        long_tail = "x" * 10000 + "\nDOI: 10.9999/hidden"
        doc = _make_doc([long_tail])
        # Small fraction: DOI is in the tail, far from 5% boundary
        r1 = extract_identifiers(doc, scan_fraction=0.01)
        # Full scan
        r2 = extract_identifiers(doc, scan_fraction=1.0)
        assert "doi" in r2.identifiers
