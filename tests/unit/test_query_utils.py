# tests/unit/test_query_utils.py
"""
Unit tests for the query pipeline utility module.

Covers:
- estimate_tokens_heuristic(): LLMCore token counting wrapper
- get_tokenizer(): LLMCore-backed compatibility callable

References:
    IP-AUDIT-0006 — module had zero direct test references
"""

from __future__ import annotations

from unittest.mock import patch

from llmcore.tokens import count_tokens

from semantiscan.pipelines.query_utils import estimate_tokens_heuristic, get_tokenizer

# ---------------------------------------------------------------------------
# estimate_tokens_heuristic
# ---------------------------------------------------------------------------


class TestEstimateTokensHeuristic:
    """Tests for the character-based token estimation fallback."""

    def test_basic_estimation(self):
        """Delegates to LLMCore count_tokens."""
        text = "a" * 100
        assert estimate_tokens_heuristic(text) == count_tokens(text)

    def test_empty_string(self):
        """Empty string should return 0 tokens."""
        assert estimate_tokens_heuristic("") == 0

    def test_short_string(self):
        """Short strings (< 4 chars) should return 1 (minimum)."""
        assert estimate_tokens_heuristic("hi") == 1
        assert estimate_tokens_heuristic("abc") == 1

    def test_exact_four_chars(self):
        """Exactly 4 chars → 1 token."""
        assert estimate_tokens_heuristic("abcd") == 1

    def test_longer_text(self):
        """Longer text should match LLMCore's shared primitive."""
        text = "hello world this is a test sentence with some words "  # 51 chars
        result = estimate_tokens_heuristic(text)
        assert result == count_tokens(text)

    def test_code_text(self):
        """Code should also use the shared primitive."""
        code = "def factorial(n):\n    return 1 if n <= 1 else n * factorial(n - 1)"
        result = estimate_tokens_heuristic(code)
        assert result == count_tokens(code)


# ---------------------------------------------------------------------------
# get_tokenizer
# ---------------------------------------------------------------------------


class TestGetTokenizer:
    """Tests for the tokenizer compatibility function."""

    def test_returns_callable(self):
        tokenizer = get_tokenizer("cl100k_base", model_name="gpt-4")

        assert callable(tokenizer)
        assert isinstance(tokenizer("hello"), int)

    def test_delegates_to_llmcore_with_model_name(self):
        with patch("semantiscan.pipelines.query_utils.count_tokens", return_value=42) as mock_count:
            tokenizer = get_tokenizer("cl100k_base", model_name="gpt-4")
            assert tokenizer("hello") == 42

        mock_count.assert_called_once_with("hello", model="gpt-4")

    def test_tokenizer_name_is_compatibility_only(self):
        with patch("semantiscan.pipelines.query_utils.count_tokens", return_value=7) as mock_count:
            tokenizer = get_tokenizer("p50k_base", model_name=None)
            assert tokenizer("hello") == 7

        mock_count.assert_called_once_with("hello", model=None)
