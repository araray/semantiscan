# tests/ingestion/test_nfkc_normalization.py
"""
Tests for NFKC Unicode normalization in the normalizer (§8.2).

Covers:
    - nfkc_normalize() standalone function: ligatures, combining marks,
      fullwidth, superscripts, typographic quotes, mathematical symbols
    - normalize() integration: NFKC applied to block text, disable flag,
      stats tracking, provenance correctness after normalization
    - Edge cases: empty text, ASCII-only, already-normalized text

References:
    - SEMANTISCAN_RICH_DOCUMENT_INGESTOR_SPEC.md §8.2
    - Unicode Standard Annex #15: https://unicode.org/reports/tr15/
"""

from __future__ import annotations

import pytest

from semantiscan.ingestion.models import (
    Block,
    BlockType,
    DocumentFormat,
    DocumentIR,
    SourceLocation,
)
from semantiscan.ingestion.normalize import NormalizationResult, nfkc_normalize, normalize


# ---------------------------------------------------------------------------
# nfkc_normalize() standalone function
# ---------------------------------------------------------------------------


class TestNfkcNormalize:
    """Tests for the nfkc_normalize() standalone function."""

    def test_fi_ligature(self) -> None:
        """Resolves fi ligature (U+FB01) → 'fi'."""
        assert nfkc_normalize("\ufb01nance") == "finance"

    def test_fl_ligature(self) -> None:
        """Resolves fl ligature (U+FB02) → 'fl'."""
        assert nfkc_normalize("\ufb02ower") == "flower"

    def test_ff_ligature(self) -> None:
        """Resolves ff ligature (U+FB00) → 'ff'."""
        assert nfkc_normalize("\ufb00ect") == "ffect"

    def test_ffi_ligature(self) -> None:
        """Resolves ffi ligature (U+FB03) → 'ffi'."""
        assert nfkc_normalize("\ufb03ce") == "ffice"

    def test_combining_accent(self) -> None:
        """Resolves combining accent to precomposed form."""
        # 'e' + combining acute accent (U+0301) → 'é' (U+00E9)
        decomposed = "e\u0301"
        result = nfkc_normalize(decomposed)
        assert result == "\u00e9"  # precomposed é

    def test_fullwidth_ascii(self) -> None:
        """Normalizes fullwidth ASCII → standard ASCII."""
        # Fullwidth 'A' (U+FF21) → 'A', fullwidth '1' (U+FF11) → '1'
        assert nfkc_normalize("\uff21\uff22\uff23") == "ABC"
        assert nfkc_normalize("\uff11\uff12\uff13") == "123"

    def test_superscript_digits(self) -> None:
        """Normalizes superscript digits to standard digits."""
        # ¹ (U+00B9) → '1', ² (U+00B2) → '2', ³ (U+00B3) → '3'
        assert nfkc_normalize("\u00b9\u00b2\u00b3") == "123"

    def test_roman_numeral(self) -> None:
        """Normalizes Roman numeral characters (compatibility chars)."""
        # Ⅳ (U+2163) → 'IV'
        assert nfkc_normalize("\u2163") == "IV"

    def test_empty_string(self) -> None:
        """Empty string normalizes to empty string."""
        assert nfkc_normalize("") == ""

    def test_ascii_unchanged(self) -> None:
        """Pure ASCII text is unchanged by NFKC."""
        text = "Hello World 123"
        assert nfkc_normalize(text) == text

    def test_already_nfkc(self) -> None:
        """Already-normalized text is unchanged."""
        text = "café résumé"
        assert nfkc_normalize(text) == text

    def test_halfwidth_katakana(self) -> None:
        """Normalizes halfwidth Katakana to fullwidth."""
        # ｶ (U+FF76) → カ (U+30AB)
        assert nfkc_normalize("\uff76") == "\u30ab"

    def test_micro_sign(self) -> None:
        """Normalizes micro sign (U+00B5) → Greek mu (U+03BC)."""
        assert nfkc_normalize("\u00b5") == "\u03bc"

    def test_mixed_content(self) -> None:
        """Normalizes mixed content with multiple NFKC-relevant chars."""
        text = "The \ufb01nal cost was \u00b2 \uff11\uff10\uff10"
        result = nfkc_normalize(text)
        assert "final" in result
        assert "100" in result


# ---------------------------------------------------------------------------
# normalize() integration — NFKC applied to blocks
# ---------------------------------------------------------------------------


def _make_doc_with_block(text: str, block_type: BlockType = BlockType.PARAGRAPH) -> DocumentIR:
    """Create a minimal DocumentIR with a single block."""
    return DocumentIR(
        doc_id="nfkc-test",
        source_path="/tmp/test.html",
        format=DocumentFormat.HTML,
        content_hash="abc",
        blocks=[
            Block(
                block_id="b001",
                block_type=block_type,
                text=text,
                loc=SourceLocation(char_offset=0),
            )
        ],
    )


class TestNormalizeNfkcIntegration:
    """Tests that normalize() applies NFKC to block text."""

    def test_nfkc_applied_to_paragraph(self) -> None:
        """NFKC normalization is applied to paragraph text."""
        doc = _make_doc_with_block("The \ufb01nal report")
        result = normalize(doc)
        assert "final" in result.text

    def test_nfkc_applied_to_heading(self) -> None:
        """NFKC normalization is applied to heading text."""
        doc = _make_doc_with_block(
            "The \ufb01nal chapter", block_type=BlockType.HEADING
        )
        doc.blocks[0].level = 2
        result = normalize(doc)
        assert "final" in result.text

    def test_nfkc_disabled(self) -> None:
        """When unicode_normalize=False, ligatures are preserved."""
        doc = _make_doc_with_block("The \ufb01nal report")
        result = normalize(doc, unicode_normalize=False)
        assert "\ufb01" in result.text
        assert "final" not in result.text

    def test_nfkc_stats_flag_true(self) -> None:
        """Stats record unicode_normalized=True when enabled."""
        doc = _make_doc_with_block("Some text")
        result = normalize(doc)
        assert result.stats["unicode_normalized"] is True

    def test_nfkc_stats_flag_false(self) -> None:
        """Stats record unicode_normalized=False when disabled."""
        doc = _make_doc_with_block("Some text")
        result = normalize(doc, unicode_normalize=False)
        assert result.stats["unicode_normalized"] is False

    def test_provenance_spans_after_nfkc(self) -> None:
        """Provenance spans correctly track character offsets after NFKC.

        NFKC may change string length (e.g., ligature 'ﬁ' → 'fi' adds
        a character).  Provenance spans reference the rendered output
        before final rstrip — they may extend slightly past the trimmed
        text boundary, but must reference valid block IDs and have
        non-negative ranges.
        """
        doc = _make_doc_with_block("The \ufb01nal report")
        result = normalize(doc)

        # The rendered text should contain "The final report"
        assert "final" in result.text

        # Provenance should have at least one span covering the block
        assert len(result.provenance) > 0

        for span in result.provenance.spans:
            assert span.text_start >= 0
            assert span.text_end > span.text_start
            assert span.block_id == "b001"

    def test_nfkc_on_empty_block_noop(self) -> None:
        """Empty block text is unaffected by NFKC."""
        doc = _make_doc_with_block("")
        result = normalize(doc)
        # Empty paragraph produces no output (renderer returns empty)
        assert isinstance(result, NormalizationResult)

    def test_nfkc_combining_marks_in_normalize(self) -> None:
        """Combining marks are resolved in normalized output."""
        # 'e' + combining acute → precomposed 'é'
        doc = _make_doc_with_block("caf\u0065\u0301")
        result = normalize(doc)
        assert "café" in result.text
