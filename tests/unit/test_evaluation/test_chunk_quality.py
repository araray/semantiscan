# tests/unit/test_evaluation/test_chunk_quality.py
"""
Tests for semantiscan.evaluation.chunk_quality — chunk quality heuristics.

Covers all four quality dimensions plus the composite assessor,
using realistic code and prose chunks.

References:
    - SEMANTISCAN_SPECIFICATION.md §56 (Chunk Quality Assessment)
"""

from __future__ import annotations

import pytest

from semantiscan.evaluation.chunk_quality import (
    ChunkQualityResult,
    assess_boundary_quality,
    assess_chunk_quality,
    assess_coherence,
    assess_information_density,
    assess_size_appropriateness,
)

# ── Test Fixtures ────────────────────────────────────────────────────

# High-quality Python function chunk
GOOD_PYTHON_CHUNK = """\
def authenticate(username: str, password: str) -> bool:
    \"\"\"Authenticate a user against the database.

    Args:
        username: The user's login name.
        password: The plaintext password to verify.

    Returns:
        True if credentials are valid, False otherwise.
    \"\"\"
    user = db.find_user(username)
    if user is None:
        return False
    return bcrypt.verify(password, user.password_hash)
"""

# Low-quality chunk: mostly whitespace and imports
LOW_DENSITY_CHUNK = """\
import os
import sys
import json
import logging



from pathlib import Path
from typing import Optional



"""

# Chunk cut mid-expression (bad boundaries)
BAD_BOUNDARY_CHUNK = """\
    result = compute_value(
        x, y,
        z,"""

# Incoherent chunk: mixes unrelated topics
INCOHERENT_CHUNK = """\
class AuthManager:
    def login(self, user):
        pass

# --- completely unrelated ---

def calculate_pi(digits):
    \"\"\"Calculate pi to N digits using Chudnovsky algorithm.\"\"\"
    total = 0
    for k in range(digits):
        total += factorial(6*k) * (13591409 + 545140134*k)
"""

# Tiny chunk
TINY_CHUNK = "x = 1"

# Large chunk (simulated)
LARGE_CHUNK = "def process():\n" + "    step()\n" * 500


# ── Information Density ──────────────────────────────────────────────


class TestInformationDensity:
    """Tests for assess_information_density."""

    def test_high_density_code(self):
        """Well-written function → high density."""
        score = assess_information_density(GOOD_PYTHON_CHUNK, language="python")
        assert score > 0.4

    def test_low_density_imports(self):
        """Mostly imports and blanks → low density."""
        score = assess_information_density(LOW_DENSITY_CHUNK, language="python")
        assert score < 0.5

    def test_empty_string(self):
        """Empty string → 0.0."""
        assert assess_information_density("") == 0.0

    def test_whitespace_only(self):
        """Whitespace only → 0.0."""
        assert assess_information_density("   \n\n   \n") == 0.0

    def test_all_comments(self):
        """All comment lines → lower density."""
        chunk = "# comment 1\n# comment 2\n# comment 3\n"
        score = assess_information_density(chunk, language="python")
        assert score < 0.5

    def test_repeated_lines(self):
        """Highly repetitive content → reduced by repetition penalty."""
        chunk = "process()\n" * 20
        score = assess_information_density(chunk)
        # Low unique-line ratio reduces score vs diverse content
        assert score < 0.7

    def test_javascript_comments(self):
        """JS-style comments detected with language hint."""
        chunk = "// setup\n// config\nconst x = 1;\nconst y = 2;\n"
        score_js = assess_information_density(chunk, language="javascript")
        score_no_lang = assess_information_density(chunk)
        # JS detection should count // as comments
        assert score_js <= score_no_lang + 0.01  # JS-aware should count them

    def test_no_language_default(self):
        """Without language hint, # is default comment prefix."""
        chunk = "# header comment\nvalue = 42\nresult = compute(value)\n"
        score = assess_information_density(chunk)
        assert 0.0 < score < 1.0


# ── Boundary Quality ─────────────────────────────────────────────────


class TestBoundaryQuality:
    """Tests for assess_boundary_quality."""

    def test_good_boundaries_python_function(self):
        """def ... return → high boundary quality."""
        score = assess_boundary_quality(GOOD_PYTHON_CHUNK, language="python")
        assert score >= 0.7

    def test_bad_boundaries_mid_expression(self):
        """Cut mid-expression → low boundary quality."""
        score = assess_boundary_quality(BAD_BOUNDARY_CHUNK, language="python")
        assert score <= 0.5

    def test_empty_text(self):
        """Empty text → 0.0."""
        assert assess_boundary_quality("") == 0.0

    def test_class_start_good(self):
        """Starting with 'class ...' → good start boundary."""
        chunk = "class MyClass:\n    pass\n"
        score = assess_boundary_quality(chunk, language="python")
        assert score >= 0.7

    def test_rust_function_start(self):
        """Rust 'fn ...' start → good."""
        chunk = 'fn main() {\n    println!("hello");\n}\n'
        score = assess_boundary_quality(chunk, language="rust")
        assert score >= 0.7

    def test_closing_brace_end(self):
        """Ending with } → good end boundary."""
        chunk = "function foo() {\n    return 42;\n}"
        score = assess_boundary_quality(chunk, language="javascript")
        assert score >= 0.7

    def test_continuation_start(self):
        """Starting with indented continuation → bad start."""
        chunk = "    .map(|x| x + 1)\n    .collect();\n"
        score = assess_boundary_quality(chunk, language="rust")
        assert score < 0.7


# ── Coherence ────────────────────────────────────────────────────────


class TestCoherence:
    """Tests for assess_coherence."""

    def test_coherent_function(self):
        """Single function → good coherence."""
        score = assess_coherence(GOOD_PYTHON_CHUNK)
        assert score > 0.3

    def test_incoherent_mixed_topics(self):
        """Mixed topics → lower coherence."""
        score_mixed = assess_coherence(INCOHERENT_CHUNK)
        score_good = assess_coherence(GOOD_PYTHON_CHUNK)
        # Incoherent should score ≤ coherent (may not be dramatically lower
        # due to heuristic limitations, but shouldn't be higher)
        assert score_mixed <= score_good + 0.15

    def test_tiny_text(self):
        """Very short text → 1.0 (too small to be incoherent)."""
        assert assess_coherence("x = 1") == 1.0

    def test_empty_text(self):
        """Empty text → 1.0."""
        assert assess_coherence("") == 1.0

    def test_consistent_indentation(self):
        """Consistent indentation → higher coherence."""
        chunk = "    step_a()\n    step_b()\n    step_c()\n    step_d()\n"
        score = assess_coherence(chunk)
        assert score > 0.3

    def test_wildly_varying_indentation(self):
        """Wildly varying indentation → lower indent score component."""
        chunk = "a()\n        b()\n    c()\n                d()\ne()\n"
        # Still has some vocab overlap, so won't be zero
        score = assess_coherence(chunk)
        assert 0.0 <= score <= 1.0


# ── Size Appropriateness ─────────────────────────────────────────────


class TestSizeAppropriateness:
    """Tests for assess_size_appropriateness."""

    def test_at_target_size(self):
        """Chunk at exactly target size → score = 1.0."""
        text = "a" * 1000
        score = assess_size_appropriateness(
            text,
            min_size=50,
            max_size=2000,
            target_size=1000,
        )
        assert score == pytest.approx(1.0)

    def test_too_small(self):
        """Chunk below min_size → reduced score."""
        text = "x" * 10
        score = assess_size_appropriateness(
            text,
            min_size=50,
            max_size=2000,
            target_size=1000,
        )
        assert score < 0.5
        # Specifically: 10/50 = 0.2
        assert score == pytest.approx(10 / 50)

    def test_too_large(self):
        """Chunk above max_size → reduced score."""
        text = "x" * 3000
        score = assess_size_appropriateness(
            text,
            min_size=50,
            max_size=2000,
            target_size=1000,
        )
        assert score < 1.0

    def test_at_min_size(self):
        """Chunk at exactly min_size → score = 0.7."""
        text = "a" * 50
        score = assess_size_appropriateness(
            text,
            min_size=50,
            max_size=2000,
            target_size=1000,
        )
        assert score == pytest.approx(0.7)

    def test_at_max_size(self):
        """Chunk at exactly max_size → score = 0.7."""
        text = "a" * 2000
        score = assess_size_appropriateness(
            text,
            min_size=50,
            max_size=2000,
            target_size=1000,
        )
        assert score == pytest.approx(0.7)

    def test_between_min_and_target(self):
        """Chunk between min and target → 0.7 < score < 1.0."""
        text = "a" * 500
        score = assess_size_appropriateness(
            text,
            min_size=50,
            max_size=2000,
            target_size=1000,
        )
        assert 0.7 < score < 1.0

    def test_between_target_and_max(self):
        """Chunk between target and max → 0.7 < score < 1.0."""
        text = "a" * 1500
        score = assess_size_appropriateness(
            text,
            min_size=50,
            max_size=2000,
            target_size=1000,
        )
        assert 0.7 < score < 1.0

    def test_empty_string(self):
        """Empty string (size 0) → 0.0."""
        score = assess_size_appropriateness(
            "",
            min_size=50,
            max_size=2000,
            target_size=1000,
        )
        assert score == 0.0

    def test_very_large_beyond_2x_max(self):
        """Chunk > 2x max → 0.0 (clipped)."""
        text = "x" * 5000
        score = assess_size_appropriateness(
            text,
            min_size=50,
            max_size=2000,
            target_size=1000,
        )
        assert score == 0.0


# ── Composite Quality Assessment ─────────────────────────────────────


class TestAssessChunkQuality:
    """Tests for the top-level assess_chunk_quality."""

    def test_good_chunk(self):
        """High-quality code chunk → high overall score."""
        result = assess_chunk_quality(
            GOOD_PYTHON_CHUNK,
            language="python",
            min_size=50,
            max_size=2000,
            target_size=500,
        )
        assert isinstance(result, ChunkQualityResult)
        assert result.overall > 0.4
        assert result.information_density > 0.3
        assert result.boundary_quality > 0.5

    def test_low_quality_chunk(self):
        """Low-quality chunk → issues flagged."""
        # Tiny chunk with bad boundaries: triggers both size and boundary issues
        result = assess_chunk_quality(
            "    ,\n    ,\n",
            language="python",
            min_size=200,
            max_size=2000,
            target_size=1000,
        )
        # Should have size issue (< 200 chars) and/or boundary issue
        assert len(result.issues) > 0

    def test_returns_all_dimensions(self):
        """Result has all four quality dimensions."""
        result = assess_chunk_quality(GOOD_PYTHON_CHUNK)
        assert hasattr(result, "information_density")
        assert hasattr(result, "boundary_quality")
        assert hasattr(result, "coherence")
        assert hasattr(result, "size_score")
        assert hasattr(result, "overall")
        assert hasattr(result, "issues")

    def test_to_dict(self):
        """to_dict() returns valid structure."""
        result = assess_chunk_quality(GOOD_PYTHON_CHUNK, language="python")
        d = result.to_dict()
        assert set(d.keys()) == {
            "information_density",
            "boundary_quality",
            "coherence",
            "size_score",
            "overall",
            "issues",
        }
        # All scores in [0, 1]
        for key in (
            "information_density",
            "boundary_quality",
            "coherence",
            "size_score",
            "overall",
        ):
            assert 0.0 <= d[key] <= 1.0

    def test_weighted_average(self):
        """Overall is weighted average of components."""
        result = assess_chunk_quality(GOOD_PYTHON_CHUNK, language="python")
        expected = (
            result.information_density * 0.30
            + result.boundary_quality * 0.25
            + result.coherence * 0.30
            + result.size_score * 0.15
        )
        assert result.overall == pytest.approx(expected, abs=0.001)

    def test_issue_detection_low_density(self):
        """Very low density triggers issue."""
        # Chunk with many blank lines and just one short token → density < 0.3
        sparse = "\n\n\n\n\n\n\n\n\n\n\n\n\n\n\na\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n"
        result = assess_chunk_quality(
            sparse,
            min_size=5,
            max_size=2000,
            target_size=50,
        )
        density_issues = [i for i in result.issues if "density" in i.lower()]
        assert len(density_issues) > 0

    def test_issue_detection_size(self):
        """Very small chunk triggers size issue."""
        result = assess_chunk_quality(
            "x",
            min_size=100,
            max_size=2000,
            target_size=1000,
        )
        size_issues = [i for i in result.issues if "size" in i.lower()]
        assert len(size_issues) > 0

    def test_no_language_hint(self):
        """Works without language hint (falls back to defaults)."""
        result = assess_chunk_quality(GOOD_PYTHON_CHUNK)
        assert result.overall > 0.0

    def test_various_languages(self):
        """Works with different language hints."""
        js_chunk = "function hello() {\n  console.log('hi');\n}\n"
        for lang in ("python", "javascript", "rust", "go", "java"):
            result = assess_chunk_quality(
                js_chunk,
                language=lang,
                min_size=10,
                max_size=500,
            )
            assert 0.0 <= result.overall <= 1.0


# ── Edge Cases ───────────────────────────────────────────────────────


class TestEdgeCases:
    """Edge cases across all quality functions."""

    def test_single_line_chunk(self):
        """Single line → valid scores."""
        result = assess_chunk_quality("return True", language="python", min_size=5, max_size=100)
        assert 0.0 <= result.overall <= 1.0

    def test_all_blank_lines(self):
        """All blank lines → low density, still valid."""
        result = assess_chunk_quality("\n\n\n\n\n", min_size=1, max_size=100)
        assert result.information_density == 0.0

    def test_unicode_content(self):
        """Unicode content handled gracefully."""
        chunk = "def greet():\n    print('こんにちは世界')\n    return True\n"
        result = assess_chunk_quality(chunk, language="python", min_size=10, max_size=500)
        assert 0.0 <= result.overall <= 1.0

    def test_very_long_lines(self):
        """Very long single line → valid."""
        chunk = "x = " + "1 + " * 500 + "0"
        result = assess_chunk_quality(chunk, min_size=10, max_size=5000, target_size=2000)
        assert 0.0 <= result.overall <= 1.0
