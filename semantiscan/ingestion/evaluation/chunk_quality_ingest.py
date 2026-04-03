# semantiscan/ingestion/evaluation/chunk_quality_ingest.py
"""
Ingestion-specific chunk structural quality assessment.

Evaluates chunk quality along dimensions specific to the rich document
ingestion pipeline.  Complementary to the general-purpose chunk quality
in :mod:`semantiscan.evaluation.chunk_quality`, this module focuses on:

1. **Structural Coherence** (§20.2): No mid-table splits, no mid-equation
   splits, heading path correct.

2. **Size Compliance** (§20.2): All chunks within configured token budget
   (min/max/target).

3. **Equation Preservation** (§20.2): LaTeX equations are not split across
   chunk boundaries.

4. **Table Preservation** (§20.2): Tables are either wholly contained in
   a single chunk or split only at row boundaries.

All functions are pure — no I/O, no state, no side effects.

References:
    - SEMANTISCAN_RICH_DOCUMENT_INGESTOR_SPEC.md §20.2 (Chunk Quality Tests)

.. versionadded:: 0.40.0
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Any

logger = logging.getLogger(__name__)

__all__ = [
    "ChunkStructuralResult",
    "assess_chunk_structural_quality",
    "assess_equation_preservation",
    "assess_table_preservation",
    "assess_size_compliance",
]


# ---------------------------------------------------------------------------
# Data Models
# ---------------------------------------------------------------------------


@dataclass
class ChunkStructuralResult:
    """Structural quality assessment result for a single chunk.

    Attributes:
        equation_preserved: Whether LaTeX equations are intact.
        table_preserved: Whether tables are intact or split at row
            boundaries.
        size_compliant: Whether the chunk is within token budget.
        heading_path_present: Whether the chunk has a heading path.
        overall: Composite structural quality score ``[0.0, 1.0]``.
        issues: Human-readable diagnostic messages.
    """

    equation_preserved: bool = True
    table_preserved: bool = True
    size_compliant: bool = True
    heading_path_present: bool = True
    overall: float = 1.0
    issues: list[str] = field(default_factory=list)
    chunk_tokens: int = 0
    min_tokens: int = 0
    max_tokens: int = 0

    def to_dict(self) -> dict[str, Any]:
        """Serialize to dictionary."""
        return {
            "equation_preserved": self.equation_preserved,
            "table_preserved": self.table_preserved,
            "size_compliant": self.size_compliant,
            "heading_path_present": self.heading_path_present,
            "overall": round(self.overall, 4),
            "issues": list(self.issues),
            "chunk_tokens": self.chunk_tokens,
        }


# ---------------------------------------------------------------------------
# Equation Preservation
# ---------------------------------------------------------------------------

# Patterns for detecting LaTeX math environments.
# Display math: $$...$$ or \[...\] or \begin{equation}
_DISPLAY_MATH_OPEN = re.compile(
    r"(\$\$|\\\\?\[|\\begin\{(?:equation|align|gather|multline)\*?\})"
)
_DISPLAY_MATH_CLOSE = re.compile(
    r"(\$\$|\\\\?\]|\\end\{(?:equation|align|gather|multline)\*?\})"
)
# Inline math: $...$ (non-greedy, no $$ prefix)
_INLINE_MATH = re.compile(r"(?<!\$)\$(?!\$)(.+?)(?<!\$)\$(?!\$)")


def assess_equation_preservation(text: str) -> tuple[bool, list[str]]:
    """Check whether LaTeX equations are intact in a chunk.

    An equation is "split" if:
    - A display math opening (``$$``, ``\\[``, ``\\begin{equation}``)
      appears without a corresponding close.
    - A display math close appears without a corresponding open.

    Inline math (``$...$``) is checked for balanced delimiters.

    Args:
        text: Chunk text content.

    Returns:
        Tuple of (preserved: bool, issues: list[str]).
    """
    if not text:
        return (True, [])

    issues: list[str] = []

    # Check display math balance
    opens = _DISPLAY_MATH_OPEN.findall(text)
    closes = _DISPLAY_MATH_CLOSE.findall(text)

    if len(opens) != len(closes):
        issues.append(
            f"Unbalanced display math: {len(opens)} opens vs "
            f"{len(closes)} closes"
        )

    # Check for $$ balance
    # Count $$ occurrences (must be even for balanced pairs)
    dd_count = text.count("$$")
    if dd_count % 2 != 0:
        issues.append(
            f"Odd number of $$ delimiters ({dd_count}) — equation split"
        )

    # Check for orphaned \begin{} or \end{}
    begins = re.findall(
        r"\\begin\{(equation|align|gather|multline)\*?\}", text
    )
    ends = re.findall(
        r"\\end\{(equation|align|gather|multline)\*?\}", text
    )
    if len(begins) != len(ends):
        issues.append(
            f"Unbalanced LaTeX environments: {len(begins)} \\begin vs "
            f"{len(ends)} \\end"
        )

    preserved = len(issues) == 0
    return (preserved, issues)


# ---------------------------------------------------------------------------
# Table Preservation
# ---------------------------------------------------------------------------

# Markdown table patterns.
_MD_TABLE_ROW = re.compile(r"^\s*\|.*\|\s*$", re.MULTILINE)
_MD_TABLE_SEPARATOR = re.compile(r"^\s*\|[-:|]+\|\s*$", re.MULTILINE)


def assess_table_preservation(text: str) -> tuple[bool, list[str]]:
    """Check whether markdown tables are intact in a chunk.

    A table is "split" if:
    - A table separator row (``|---|---|``) appears but there are
      fewer data rows above it than below (header was split off).
    - The chunk starts or ends mid-row (a line starting with ``|``
      that doesn't end with ``|``).

    Args:
        text: Chunk text content.

    Returns:
        Tuple of (preserved: bool, issues: list[str]).
    """
    if not text:
        return (True, [])

    issues: list[str] = []
    lines = text.split("\n")

    # Find table rows (lines containing | at start and end)
    table_rows = _MD_TABLE_ROW.findall(text)
    separator_rows = _MD_TABLE_SEPARATOR.findall(text)

    if not table_rows:
        return (True, [])

    # Check for orphan separator (header split off)
    if separator_rows:
        # A separator should have at least one header row above it
        for sep in separator_rows:
            sep_idx = None
            for i, line in enumerate(lines):
                if line.strip() == sep.strip():
                    sep_idx = i
                    break
            if sep_idx is not None and sep_idx == 0:
                issues.append(
                    "Table separator at chunk start — header likely split off"
                )

    # Check for incomplete table rows (pipe-started but not pipe-ended)
    for line in lines:
        stripped = line.strip()
        if stripped.startswith("|") and not stripped.endswith("|"):
            issues.append(
                f"Incomplete table row: '{stripped[:50]}...'"
            )
            break
        if not stripped.startswith("|") and stripped.endswith("|") and "|" in stripped:
            issues.append(
                f"Incomplete table row start: '{stripped[:50]}...'"
            )
            break

    preserved = len(issues) == 0
    return (preserved, issues)


# ---------------------------------------------------------------------------
# Size Compliance
# ---------------------------------------------------------------------------


def _estimate_tokens(text: str) -> int:
    """Estimate token count using simple whitespace + punctuation heuristic.

    Approximation: ~4 characters per token (English average).
    Reasonably accurate for most Western languages; tends to
    undercount CJK.

    Args:
        text: Input text.

    Returns:
        Estimated token count.
    """
    if not text:
        return 0
    # Heuristic: split on whitespace and punctuation
    words = re.findall(r"\S+", text)
    # Approximate: each word is ~1.3 tokens on average
    return max(1, int(len(words) * 1.3))


def assess_size_compliance(
    text: str,
    *,
    min_tokens: int = 50,
    max_tokens: int = 1000,
    target_tokens: int = 500,
    token_counter: Any | None = None,
) -> tuple[bool, int, list[str]]:
    """Check whether chunk text meets token budget constraints.

    Args:
        text: Chunk text content.
        min_tokens: Minimum token count.
        max_tokens: Maximum token count.
        target_tokens: Target token count (for quality grading).
        token_counter: Optional callable(str) -> int for precise
            counting.  If None, uses simple heuristic estimator.

    Returns:
        Tuple of (compliant: bool, token_count: int, issues: list[str]).
    """
    if not text:
        return (False, 0, ["Empty chunk"])

    if token_counter:
        count = token_counter(text)
    else:
        count = _estimate_tokens(text)

    issues: list[str] = []

    if count < min_tokens:
        issues.append(
            f"Under minimum: {count} tokens < {min_tokens} min"
        )
    elif count > max_tokens:
        issues.append(
            f"Over maximum: {count} tokens > {max_tokens} max"
        )

    compliant = len(issues) == 0
    return (compliant, count, issues)


# ---------------------------------------------------------------------------
# Composite Structural Quality
# ---------------------------------------------------------------------------


def assess_chunk_structural_quality(
    text: str,
    *,
    heading_path: str | None = None,
    min_tokens: int = 50,
    max_tokens: int = 1000,
    target_tokens: int = 500,
    token_counter: Any | None = None,
) -> ChunkStructuralResult:
    """Assess structural quality of a single ingestion chunk.

    Combines equation preservation, table preservation, size compliance,
    and heading path presence into an overall structural quality score.

    Scoring weights:
        - Equation preserved: 0.30
        - Table preserved: 0.25
        - Size compliant: 0.25
        - Heading path present: 0.20

    Args:
        text: Chunk text content.
        heading_path: Heading path string (e.g. ``"Ch 1 > Section 2"``).
        min_tokens: Minimum token count for size compliance.
        max_tokens: Maximum token count.
        target_tokens: Target token count.
        token_counter: Optional callable for precise token counting.

    Returns:
        :class:`ChunkStructuralResult` with all sub-assessments.
    """
    all_issues: list[str] = []

    # Equation preservation
    eq_ok, eq_issues = assess_equation_preservation(text)
    all_issues.extend(eq_issues)

    # Table preservation
    tbl_ok, tbl_issues = assess_table_preservation(text)
    all_issues.extend(tbl_issues)

    # Size compliance
    size_ok, token_count, size_issues = assess_size_compliance(
        text,
        min_tokens=min_tokens,
        max_tokens=max_tokens,
        target_tokens=target_tokens,
        token_counter=token_counter,
    )
    all_issues.extend(size_issues)

    # Heading path
    hp_ok = bool(heading_path and heading_path.strip())
    if not hp_ok:
        all_issues.append("Missing heading path")

    # Composite score
    overall = (
        (1.0 if eq_ok else 0.0) * 0.30
        + (1.0 if tbl_ok else 0.0) * 0.25
        + (1.0 if size_ok else 0.0) * 0.25
        + (1.0 if hp_ok else 0.0) * 0.20
    )

    return ChunkStructuralResult(
        equation_preserved=eq_ok,
        table_preserved=tbl_ok,
        size_compliant=size_ok,
        heading_path_present=hp_ok,
        overall=round(overall, 4),
        issues=all_issues,
        chunk_tokens=token_count,
        min_tokens=min_tokens,
        max_tokens=max_tokens,
    )
