# semantiscan/ingestion/evaluation/extraction_fidelity.py
"""
Extraction fidelity metrics — measure accuracy of document extraction.

Compares extracted :class:`~semantiscan.ingestion.models.DocumentIR` output
against golden-truth fixtures to quantify extraction quality across three
dimensions:

1. **Text Accuracy** (§20.1): Character-level and word-level accuracy of
   extracted text against a ground-truth string.  Uses normalized edit
   distance (Levenshtein) for character accuracy and word overlap (F1)
   for word accuracy.

2. **Block Type Accuracy** (§20.1): Classification accuracy for block
   types (PARAGRAPH, HEADING, CODE, TABLE, etc.).  Compares extracted
   block types against expected types at matching positions.

3. **Metadata Completeness** (§20.1): Fraction of expected metadata
   fields (title, author, language, identifiers, etc.) that are correctly
   populated in the extracted ``CatalogRecord``.

All metrics return normalized ``[0.0, 1.0]`` scores.  Pure functions —
no side effects, no I/O.

References:
    - SEMANTISCAN_RICH_DOCUMENT_INGESTOR_SPEC.md §20.1 (Extraction Fidelity)

.. versionadded:: 0.40.0
"""

from __future__ import annotations

import logging
import re
import unicodedata
from dataclasses import dataclass, field
from typing import Any

logger = logging.getLogger(__name__)

__all__ = [
    "TextAccuracyResult",
    "BlockTypeAccuracyResult",
    "MetadataCompletenessResult",
    "ExtractionFidelityResult",
    "assess_text_accuracy",
    "assess_block_type_accuracy",
    "assess_metadata_completeness",
    "assess_extraction_fidelity",
]


# ---------------------------------------------------------------------------
# Data Models
# ---------------------------------------------------------------------------


@dataclass
class TextAccuracyResult:
    """Result of text extraction accuracy measurement.

    Attributes:
        char_accuracy: Character-level accuracy ``[0.0, 1.0]`` based on
            normalized edit distance.
        word_f1: Word-level F1 score ``[0.0, 1.0]`` based on word set
            overlap.
        word_precision: Word-level precision.
        word_recall: Word-level recall.
        extracted_length: Length of extracted text (characters).
        expected_length: Length of expected text (characters).
    """

    char_accuracy: float = 0.0
    word_f1: float = 0.0
    word_precision: float = 0.0
    word_recall: float = 0.0
    extracted_length: int = 0
    expected_length: int = 0

    def to_dict(self) -> dict[str, Any]:
        """Serialize to dictionary."""
        return {
            "char_accuracy": round(self.char_accuracy, 4),
            "word_f1": round(self.word_f1, 4),
            "word_precision": round(self.word_precision, 4),
            "word_recall": round(self.word_recall, 4),
            "extracted_length": self.extracted_length,
            "expected_length": self.expected_length,
        }


@dataclass
class BlockTypeAccuracyResult:
    """Result of block type classification accuracy measurement.

    Attributes:
        accuracy: Fraction of blocks with correct type ``[0.0, 1.0]``.
        total_blocks: Number of blocks compared.
        correct_blocks: Number of blocks with matching type.
        confusion: Confusion counts ``{(expected, got): count}``.
    """

    accuracy: float = 0.0
    total_blocks: int = 0
    correct_blocks: int = 0
    confusion: dict[tuple[str, str], int] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialize to dictionary."""
        confusion_serializable = {
            f"{exp}->{got}": count
            for (exp, got), count in self.confusion.items()
        }
        return {
            "accuracy": round(self.accuracy, 4),
            "total_blocks": self.total_blocks,
            "correct_blocks": self.correct_blocks,
            "confusion": confusion_serializable,
        }


@dataclass
class MetadataCompletenessResult:
    """Result of metadata field completeness measurement.

    Attributes:
        completeness: Fraction of expected fields present ``[0.0, 1.0]``.
        fields_expected: Number of fields in the expectation.
        fields_present: Number of fields correctly populated.
        fields_correct: Number of fields with matching values.
        missing_fields: List of field names not populated.
        incorrect_fields: List of field names with wrong values.
    """

    completeness: float = 0.0
    fields_expected: int = 0
    fields_present: int = 0
    fields_correct: int = 0
    missing_fields: list[str] = field(default_factory=list)
    incorrect_fields: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Serialize to dictionary."""
        return {
            "completeness": round(self.completeness, 4),
            "fields_expected": self.fields_expected,
            "fields_present": self.fields_present,
            "fields_correct": self.fields_correct,
            "missing_fields": list(self.missing_fields),
            "incorrect_fields": list(self.incorrect_fields),
        }


@dataclass
class ExtractionFidelityResult:
    """Composite extraction fidelity result.

    Attributes:
        text_accuracy: Text extraction accuracy sub-result.
        block_type_accuracy: Block type classification sub-result.
        metadata_completeness: Metadata completeness sub-result.
        overall: Weighted overall score ``[0.0, 1.0]``.
        issues: Human-readable diagnostic messages.
    """

    text_accuracy: TextAccuracyResult = field(default_factory=TextAccuracyResult)
    block_type_accuracy: BlockTypeAccuracyResult = field(
        default_factory=BlockTypeAccuracyResult
    )
    metadata_completeness: MetadataCompletenessResult = field(
        default_factory=MetadataCompletenessResult
    )
    overall: float = 0.0
    issues: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Serialize to dictionary."""
        return {
            "text_accuracy": self.text_accuracy.to_dict(),
            "block_type_accuracy": self.block_type_accuracy.to_dict(),
            "metadata_completeness": self.metadata_completeness.to_dict(),
            "overall": round(self.overall, 4),
            "issues": list(self.issues),
        }


# ---------------------------------------------------------------------------
# Text Accuracy
# ---------------------------------------------------------------------------

# Weights for the composite extraction fidelity score.
_WEIGHT_TEXT = 0.50
_WEIGHT_BLOCK_TYPE = 0.25
_WEIGHT_METADATA = 0.25


def _normalize_text(text: str) -> str:
    """Normalize text for comparison: NFKC, lowercase, collapse whitespace.

    Args:
        text: Raw text.

    Returns:
        Normalized text.
    """
    text = unicodedata.normalize("NFKC", text)
    text = text.lower()
    # Collapse all whitespace runs to single space
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _levenshtein_distance(s1: str, s2: str) -> int:
    """Compute Levenshtein (edit) distance between two strings.

    Uses the standard DP algorithm with O(min(m,n)) space.

    Args:
        s1: First string.
        s2: Second string.

    Returns:
        Minimum number of single-character edits (insertions,
        deletions, substitutions) to transform s1 into s2.
    """
    if len(s1) < len(s2):
        return _levenshtein_distance(s2, s1)
    if len(s2) == 0:
        return len(s1)

    prev_row = list(range(len(s2) + 1))
    for i, c1 in enumerate(s1):
        curr_row = [i + 1]
        for j, c2 in enumerate(s2):
            # Cost: 0 if match, 1 if substitution
            cost = 0 if c1 == c2 else 1
            curr_row.append(
                min(
                    curr_row[j] + 1,  # insertion
                    prev_row[j + 1] + 1,  # deletion
                    prev_row[j] + cost,  # substitution
                )
            )
        prev_row = curr_row

    return prev_row[-1]


def _tokenize_words(text: str) -> list[str]:
    """Tokenize text into lowercase words for overlap computation.

    Args:
        text: Input text.

    Returns:
        List of lowercase word tokens.
    """
    return re.findall(r"\w+", text.lower())


def assess_text_accuracy(
    extracted: str,
    expected: str,
) -> TextAccuracyResult:
    """Measure text extraction accuracy against ground truth.

    Computes two complementary metrics:
    - **Character accuracy:** ``1 - (edit_distance / max_len)`` on
      normalized text.  Sensitive to exact character reproduction.
    - **Word F1:** Precision/recall/F1 on word-set overlap.  More
      tolerant of whitespace and formatting differences.

    Args:
        extracted: Text extracted by the pipeline.
        expected: Ground-truth text.

    Returns:
        :class:`TextAccuracyResult` with both metrics.
    """
    if not expected and not extracted:
        return TextAccuracyResult(
            char_accuracy=1.0,
            word_f1=1.0,
            word_precision=1.0,
            word_recall=1.0,
            extracted_length=0,
            expected_length=0,
        )

    if not expected:
        return TextAccuracyResult(
            extracted_length=len(extracted),
            expected_length=0,
        )

    if not extracted:
        return TextAccuracyResult(
            extracted_length=0,
            expected_length=len(expected),
        )

    # Character-level accuracy via normalized edit distance
    norm_ext = _normalize_text(extracted)
    norm_exp = _normalize_text(expected)
    max_len = max(len(norm_ext), len(norm_exp))

    if max_len == 0:
        char_accuracy = 1.0
    else:
        edit_dist = _levenshtein_distance(norm_ext, norm_exp)
        char_accuracy = max(0.0, 1.0 - edit_dist / max_len)

    # Word-level F1 via multiset overlap
    ext_words = _tokenize_words(extracted)
    exp_words = _tokenize_words(expected)

    if not exp_words and not ext_words:
        word_precision = 1.0
        word_recall = 1.0
        word_f1 = 1.0
    elif not exp_words:
        word_precision = 0.0
        word_recall = 1.0
        word_f1 = 0.0
    elif not ext_words:
        word_precision = 1.0
        word_recall = 0.0
        word_f1 = 0.0
    else:
        ext_set = set(ext_words)
        exp_set = set(exp_words)
        overlap = ext_set & exp_set
        word_precision = len(overlap) / len(ext_set) if ext_set else 0.0
        word_recall = len(overlap) / len(exp_set) if exp_set else 0.0
        word_f1 = (
            2 * word_precision * word_recall / (word_precision + word_recall)
            if (word_precision + word_recall) > 0
            else 0.0
        )

    return TextAccuracyResult(
        char_accuracy=round(char_accuracy, 4),
        word_f1=round(word_f1, 4),
        word_precision=round(word_precision, 4),
        word_recall=round(word_recall, 4),
        extracted_length=len(extracted),
        expected_length=len(expected),
    )


# ---------------------------------------------------------------------------
# Block Type Accuracy
# ---------------------------------------------------------------------------


def assess_block_type_accuracy(
    extracted_types: list[str],
    expected_types: list[str],
) -> BlockTypeAccuracyResult:
    """Measure block type classification accuracy.

    Compares extracted block types against expected types at matching
    positions.  If the lists have different lengths, comparison covers
    the shorter list and remaining entries count as errors.

    Args:
        extracted_types: Block type strings from extraction (e.g.
            ``["paragraph", "heading", "code"]``).
        expected_types: Ground-truth block type strings.

    Returns:
        :class:`BlockTypeAccuracyResult` with accuracy and confusion.
    """
    if not expected_types and not extracted_types:
        return BlockTypeAccuracyResult(accuracy=1.0)

    total = max(len(expected_types), len(extracted_types))
    correct = 0
    confusion: dict[tuple[str, str], int] = {}

    min_len = min(len(expected_types), len(extracted_types))
    for i in range(min_len):
        exp = expected_types[i].lower().strip()
        got = extracted_types[i].lower().strip()
        if exp == got:
            correct += 1
        else:
            key = (exp, got)
            confusion[key] = confusion.get(key, 0) + 1

    # Extra blocks in one list but not the other
    if len(extracted_types) > min_len:
        for i in range(min_len, len(extracted_types)):
            key = ("_missing_", extracted_types[i].lower().strip())
            confusion[key] = confusion.get(key, 0) + 1
    elif len(expected_types) > min_len:
        for i in range(min_len, len(expected_types)):
            key = (expected_types[i].lower().strip(), "_missing_")
            confusion[key] = confusion.get(key, 0) + 1

    accuracy = correct / total if total > 0 else 1.0

    return BlockTypeAccuracyResult(
        accuracy=round(accuracy, 4),
        total_blocks=total,
        correct_blocks=correct,
        confusion=confusion,
    )


# ---------------------------------------------------------------------------
# Metadata Completeness
# ---------------------------------------------------------------------------


def assess_metadata_completeness(
    extracted_metadata: dict[str, Any],
    expected_metadata: dict[str, Any],
) -> MetadataCompletenessResult:
    """Measure metadata field completeness and correctness.

    For each field in ``expected_metadata``, checks whether the
    corresponding field in ``extracted_metadata`` is (a) present
    (non-None, non-empty) and (b) matches the expected value.

    Value matching is case-insensitive for strings; for lists,
    checks set containment.

    Args:
        extracted_metadata: Metadata dict from extraction.
        expected_metadata: Ground-truth metadata dict.

    Returns:
        :class:`MetadataCompletenessResult` with completeness score.
    """
    if not expected_metadata:
        return MetadataCompletenessResult(completeness=1.0)

    fields_expected = len(expected_metadata)
    fields_present = 0
    fields_correct = 0
    missing: list[str] = []
    incorrect: list[str] = []

    for key, expected_val in expected_metadata.items():
        extracted_val = extracted_metadata.get(key)

        # Check presence
        if extracted_val is None or extracted_val == "" or extracted_val == []:
            missing.append(key)
            continue

        fields_present += 1

        # Check correctness
        if _values_match(extracted_val, expected_val):
            fields_correct += 1
        else:
            incorrect.append(key)

    # Completeness: fraction of expected fields that are both present
    # and correct.
    completeness = fields_correct / fields_expected if fields_expected > 0 else 1.0

    return MetadataCompletenessResult(
        completeness=round(completeness, 4),
        fields_expected=fields_expected,
        fields_present=fields_present,
        fields_correct=fields_correct,
        missing_fields=missing,
        incorrect_fields=incorrect,
    )


def _values_match(extracted: Any, expected: Any) -> bool:
    """Check if extracted value matches expected (with tolerance).

    - Strings: case-insensitive, whitespace-normalized comparison.
    - Lists: extracted must contain all expected items (set containment).
    - Numbers: exact match.
    - Other: direct equality.

    Args:
        extracted: Value from extraction.
        expected: Ground-truth value.

    Returns:
        True if values match.
    """
    if isinstance(expected, str) and isinstance(extracted, str):
        return _normalize_text(extracted) == _normalize_text(expected)

    if isinstance(expected, list) and isinstance(extracted, list):
        # Set containment: all expected items must be in extracted
        exp_set = {
            _normalize_text(str(v)) if isinstance(v, str) else v
            for v in expected
        }
        ext_set = {
            _normalize_text(str(v)) if isinstance(v, str) else v
            for v in extracted
        }
        return exp_set.issubset(ext_set)

    return extracted == expected


# ---------------------------------------------------------------------------
# Composite Assessment
# ---------------------------------------------------------------------------


def assess_extraction_fidelity(
    *,
    extracted_text: str = "",
    expected_text: str = "",
    extracted_block_types: list[str] | None = None,
    expected_block_types: list[str] | None = None,
    extracted_metadata: dict[str, Any] | None = None,
    expected_metadata: dict[str, Any] | None = None,
    weight_text: float = _WEIGHT_TEXT,
    weight_block_type: float = _WEIGHT_BLOCK_TYPE,
    weight_metadata: float = _WEIGHT_METADATA,
) -> ExtractionFidelityResult:
    """Run all extraction fidelity assessments and produce composite score.

    Weights default to: text=0.50, block_type=0.25, metadata=0.25.

    Args:
        extracted_text: Extracted full text.
        expected_text: Ground-truth full text.
        extracted_block_types: List of extracted block type strings.
        expected_block_types: List of expected block type strings.
        extracted_metadata: Metadata dict from extraction.
        expected_metadata: Ground-truth metadata dict.
        weight_text: Weight for text accuracy in overall score.
        weight_block_type: Weight for block type accuracy.
        weight_metadata: Weight for metadata completeness.

    Returns:
        :class:`ExtractionFidelityResult` with all sub-results and
        weighted overall score.
    """
    text_result = assess_text_accuracy(extracted_text, expected_text)
    block_result = assess_block_type_accuracy(
        extracted_block_types or [],
        expected_block_types or [],
    )
    meta_result = assess_metadata_completeness(
        extracted_metadata or {},
        expected_metadata or {},
    )

    issues: list[str] = []
    if text_result.char_accuracy < 0.8:
        issues.append(
            f"Low text char accuracy: {text_result.char_accuracy:.3f} (expected >= 0.8)"
        )
    if text_result.word_f1 < 0.7:
        issues.append(
            f"Low word F1: {text_result.word_f1:.3f} (expected >= 0.7)"
        )
    if block_result.accuracy < 0.7:
        issues.append(
            f"Low block type accuracy: {block_result.accuracy:.3f} (expected >= 0.7)"
        )
    if meta_result.completeness < 0.5:
        issues.append(
            f"Low metadata completeness: {meta_result.completeness:.3f} (expected >= 0.5)"
        )

    # Use char_accuracy as the text component (most discriminative)
    total_weight = weight_text + weight_block_type + weight_metadata
    if total_weight <= 0:
        total_weight = 1.0

    overall = (
        text_result.char_accuracy * weight_text
        + block_result.accuracy * weight_block_type
        + meta_result.completeness * weight_metadata
    ) / total_weight

    return ExtractionFidelityResult(
        text_accuracy=text_result,
        block_type_accuracy=block_result,
        metadata_completeness=meta_result,
        overall=round(overall, 4),
        issues=issues,
    )
