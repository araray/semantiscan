# semantiscan/evaluation/chunk_quality.py
"""
Chunk quality assessment.

Provides heuristic and LLM-based assessments of chunk quality
along three dimensions:

- **Semantic Coherence**: Does the chunk represent a single logical
  unit?  Measured by internal topic consistency.
- **Boundary Quality**: Are chunk boundaries at natural break points
  (function/class boundaries, paragraph ends)?
- **Information Density**: Does the chunk contain meaningful content
  vs. boilerplate, whitespace, or noise?

These metrics help tune chunking parameters and identify low-quality
chunks that would hurt retrieval.

Usage::

    from semantiscan.evaluation.chunk_quality import (
        assess_information_density,
        assess_boundary_quality,
        assess_chunk_quality,
    )

    score = assess_information_density("def login(user, pw):\\n    ...")
    quality = assess_chunk_quality(chunk_text, language="python")

References:
    - SEMANTISCAN_SPECIFICATION.md §56 (Chunk Quality Assessment)
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Any

logger = logging.getLogger(__name__)

__all__ = [
    "ChunkQualityResult",
    "assess_chunk_quality",
    "assess_information_density",
    "assess_boundary_quality",
    "assess_coherence",
    "assess_size_appropriateness",
]


# ── Data Models ──────────────────────────────────────────────────────


@dataclass
class ChunkQualityResult:
    """Quality assessment for a single chunk.

    Attributes:
        information_density: Ratio of meaningful content to total
            content (0–1).  Higher is better.
        boundary_quality: How well the chunk boundaries align with
            natural break points (0–1).
        coherence: Internal topic consistency (0–1).
        size_score: How appropriate the chunk size is relative to
            the target range (0–1).
        overall: Weighted average of all quality dimensions.
        issues: List of identified quality issues.
    """

    information_density: float = 0.0
    boundary_quality: float = 0.0
    coherence: float = 0.0
    size_score: float = 0.0
    overall: float = 0.0
    issues: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Serialise to a plain dict."""
        return {
            "information_density": round(self.information_density, 4),
            "boundary_quality": round(self.boundary_quality, 4),
            "coherence": round(self.coherence, 4),
            "size_score": round(self.size_score, 4),
            "overall": round(self.overall, 4),
            "issues": self.issues,
        }


# ── Top-Level Assessor ───────────────────────────────────────────────


def assess_chunk_quality(
    text: str,
    *,
    language: str | None = None,
    min_size: int = 50,
    max_size: int = 2000,
    target_size: int = 1000,
) -> ChunkQualityResult:
    """Assess overall quality of a text chunk.

    Combines all heuristic quality dimensions into a single result.

    Args:
        text: The chunk text content.
        language: Programming language (if code), or ``None`` for prose.
        min_size: Minimum acceptable chunk size (characters).
        max_size: Maximum acceptable chunk size (characters).
        target_size: Ideal chunk size (characters).

    Returns:
        :class:`ChunkQualityResult` with per-dimension scores.
    """
    issues: list[str] = []

    density = assess_information_density(text, language=language)
    boundary = assess_boundary_quality(text, language=language)
    coherence = assess_coherence(text)
    size = assess_size_appropriateness(
        text,
        min_size=min_size,
        max_size=max_size,
        target_size=target_size,
    )

    # Issue detection
    if density < 0.3:
        issues.append("Low information density — mostly boilerplate or whitespace")
    if boundary < 0.5:
        issues.append("Poor boundary quality — chunk may be cut mid-construct")
    if coherence < 0.4:
        issues.append("Low coherence — chunk may mix unrelated topics")
    if size < 0.3:
        issues.append(
            f"Size issue — chunk is {len(text)} chars (target range: {min_size}–{max_size})"
        )

    # Weighted overall score
    # Weights reflect importance: density and coherence matter most
    overall = density * 0.30 + boundary * 0.25 + coherence * 0.30 + size * 0.15

    return ChunkQualityResult(
        information_density=density,
        boundary_quality=boundary,
        coherence=coherence,
        size_score=size,
        overall=overall,
        issues=issues,
    )


# ── Individual Metrics ───────────────────────────────────────────────


def assess_information_density(text: str, *, language: str | None = None) -> float:
    """Assess information density of a chunk.

    Measures the ratio of meaningful content to total content.
    Low-density chunks contain mostly whitespace, comments,
    boilerplate imports, or repeated patterns.

    Args:
        text: Chunk text content.
        language: Programming language (if code).

    Returns:
        Score in ``[0, 1]``.
    """
    if not text or not text.strip():
        return 0.0

    lines = text.split("\n")
    total_lines = len(lines)
    if total_lines == 0:
        return 0.0

    # Count meaningful vs. non-meaningful lines
    empty_lines = sum(1 for line in lines if not line.strip())
    comment_lines = _count_comment_lines(lines, language)
    import_lines = _count_import_lines(lines, language)

    meaningful = total_lines - empty_lines - comment_lines - import_lines
    line_density = max(0.0, meaningful / total_lines)

    # Check for repetition (repeated patterns reduce density)
    unique_lines = len(set(line.strip() for line in lines if line.strip()))
    non_empty = total_lines - empty_lines
    repetition_penalty = unique_lines / non_empty if non_empty > 0 else 1.0

    # Character-level: ratio of alphanumeric chars to total
    total_chars = len(text)
    alpha_chars = sum(1 for c in text if c.isalnum() or c == "_")
    char_density = alpha_chars / total_chars if total_chars > 0 else 0.0

    # Combine metrics
    return min(1.0, (line_density * 0.5 + repetition_penalty * 0.25 + char_density * 0.25))


def assess_boundary_quality(text: str, *, language: str | None = None) -> float:
    """Assess whether chunk boundaries are at natural break points.

    Good boundaries are at:
    - Function/class definition starts
    - Section/paragraph breaks
    - Logical block ends (closing braces, blank lines)

    Bad boundaries are at:
    - Mid-sentence / mid-expression
    - Inside string literals
    - Between a decorator and its function

    Args:
        text: Chunk text content.
        language: Programming language (if code).

    Returns:
        Score in ``[0, 1]``.
    """
    if not text or not text.strip():
        return 0.0

    score = 1.0
    lines = text.split("\n")

    # Check start boundary
    first_line = lines[0].strip() if lines else ""
    start_score = _assess_start_boundary(first_line, language)

    # Check end boundary
    last_line = lines[-1].strip() if lines else ""
    end_score = _assess_end_boundary(last_line, language)

    return (start_score + end_score) / 2.0


def assess_coherence(text: str) -> float:
    """Assess internal topic consistency of a chunk.

    Uses heuristic signals:
    - Vocabulary overlap between first and second half
    - Presence of topic transitions (e.g. unrelated headings)
    - Consistent indentation level (for code)

    Args:
        text: Chunk text content.

    Returns:
        Score in ``[0, 1]``.
    """
    if not text or len(text) < 20:
        return 1.0  # Too small to be incoherent

    # Split into halves and compare vocabulary overlap
    mid = len(text) // 2
    first_half = text[:mid]
    second_half = text[mid:]

    words_first = set(_extract_words(first_half))
    words_second = set(_extract_words(second_half))

    if not words_first or not words_second:
        return 0.5

    # Jaccard similarity between halves
    intersection = words_first & words_second
    union = words_first | words_second
    vocab_overlap = len(intersection) / len(union) if union else 0.0

    # Indentation consistency (for code)
    lines = [line for line in text.split("\n") if line.strip()]
    if lines:
        indents = [len(line) - len(line.lstrip()) for line in lines]
        if indents:
            avg_indent = sum(indents) / len(indents)
            indent_variance = sum((i - avg_indent) ** 2 for i in indents) / len(indents)
            # Normalise: low variance = high consistency
            indent_score = 1.0 / (1.0 + indent_variance / 16.0)
        else:
            indent_score = 1.0
    else:
        indent_score = 1.0

    return min(1.0, vocab_overlap * 0.6 + indent_score * 0.4)


def assess_size_appropriateness(
    text: str,
    *,
    min_size: int = 50,
    max_size: int = 2000,
    target_size: int = 1000,
) -> float:
    """Assess whether chunk size is appropriate.

    Args:
        text: Chunk text content.
        min_size: Minimum acceptable size.
        max_size: Maximum acceptable size.
        target_size: Ideal size.

    Returns:
        Score in ``[0, 1]``.
    """
    size = len(text)

    if size < min_size:
        # Too small: linearly penalise
        return max(0.0, size / min_size)

    if size > max_size:
        # Too large: penalise proportionally
        return max(0.0, 1.0 - (size - max_size) / max_size)

    # In range: peak at target, taper towards edges
    if size <= target_size:
        # Ramp up from min to target
        range_width = target_size - min_size
        if range_width <= 0:
            return 1.0
        return 0.7 + 0.3 * ((size - min_size) / range_width)
    else:
        # Ramp down from target to max
        range_width = max_size - target_size
        if range_width <= 0:
            return 1.0
        return 0.7 + 0.3 * ((max_size - size) / range_width)


# ── Private Helpers ──────────────────────────────────────────────────


def _count_comment_lines(lines: list[str], language: str | None) -> int:
    """Count lines that are pure comments."""
    comment_prefixes = {"#"}  # Default
    if language in (
        "javascript",
        "typescript",
        "java",
        "cpp",
        "c",
        "csharp",
        "go",
        "rust",
        "swift",
        "kotlin",
        "scala",
    ):
        comment_prefixes = {"//", "/*", "*", "*/"}
    elif language in ("python", "ruby", "shell", "r"):
        comment_prefixes = {"#"}
    elif language == "lua":
        comment_prefixes = {"--"}
    elif language == "sql":
        comment_prefixes = {"--", "/*", "*/"}

    count = 0
    for line in lines:
        stripped = line.strip()
        if stripped and any(stripped.startswith(p) for p in comment_prefixes):
            count += 1
    return count


def _count_import_lines(lines: list[str], language: str | None) -> int:
    """Count import/include lines (boilerplate)."""
    patterns = []
    if language in ("python",):
        patterns = [r"^\s*(import |from \S+ import )"]
    elif language in ("javascript", "typescript"):
        patterns = [r"^\s*(import |const \S+ = require)"]
    elif language in ("java", "kotlin", "scala"):
        patterns = [r"^\s*import "]
    elif language in ("go",):
        patterns = [r'^\s*"']  # Inside import block
    elif language in ("rust",):
        patterns = [r"^\s*use "]
    elif language in ("c", "cpp"):
        patterns = [r"^\s*#include "]

    if not patterns:
        return 0

    count = 0
    for line in lines:
        if any(re.match(p, line) for p in patterns):
            count += 1
    return count


def _assess_start_boundary(first_line: str, language: str | None) -> float:
    """Score how good the start boundary is."""
    if not first_line:
        return 0.5  # Neutral (empty start)

    # Good starts: function/class definitions, section headers
    good_patterns = [
        r"^(def |class |async def )",  # Python
        r"^(function |const |let |var |export |import )",  # JS/TS
        r"^(fn |pub fn |impl |struct |enum |trait |mod )",  # Rust
        r"^(func |type |package )",  # Go
        r"^(public |private |protected |class |interface )",  # Java
        r"^(#{1,6} )",  # Markdown headings
        r"^(\/\*\*|\/\/\/)",  # Doc comment starts
    ]
    for pat in good_patterns:
        if re.match(pat, first_line):
            return 1.0

    # OK starts: normal code/text lines
    if first_line[0].isalpha() or first_line[0] in ('"', "'", "#"):
        return 0.7

    # Bad starts: continuation lines (indented, mid-expression)
    if first_line[0] in (" ", "\t", ".", ",", ")", "]", "}"):
        return 0.3

    return 0.5


def _assess_end_boundary(last_line: str, language: str | None) -> float:
    """Score how good the end boundary is."""
    if not last_line:
        return 0.7  # Empty end is OK (blank line separator)

    # Good ends: closing constructs, blank lines
    good_patterns = [
        r"^(return |raise |pass$)",  # Python
        r"^[})\]];?$",  # Closing braces
        r"^```$",  # Code fence end
    ]
    for pat in good_patterns:
        if re.match(pat, last_line):
            return 1.0

    # OK ends: complete statements
    if last_line.endswith((".", ":", ";", ")", "}", "]")):
        return 0.8

    # Bad ends: mid-expression
    if last_line.endswith((",", "(", "{", "[")):
        return 0.3

    return 0.6


def _extract_words(text: str) -> list[str]:
    """Extract lowercase alphabetic tokens from text."""
    return [w.lower() for w in re.findall(r"[a-zA-Z_]\w{2,}", text)]
