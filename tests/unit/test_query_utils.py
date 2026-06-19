# tests/unit/test_query_utils.py
"""
Unit tests for the query pipeline utility module.

Covers:
- estimate_tokens_heuristic(): shared Confy fallback estimation and edge cases
- get_tokenizer(): fallback chain when tiktoken is/isn't available

References:
    IP-AUDIT-0006 — module had zero direct test references
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

from confy.tokens import EstimateCounter

from semantiscan.pipelines.query_utils import estimate_tokens_heuristic, get_tokenizer

_estimate_counter = EstimateCounter()

# ---------------------------------------------------------------------------
# estimate_tokens_heuristic
# ---------------------------------------------------------------------------


class TestEstimateTokensHeuristic:
    """Tests for the character-based token estimation fallback."""

    def test_basic_estimation(self):
        """~4 chars per token, so 100 chars → 25 tokens."""
        assert estimate_tokens_heuristic("a" * 100) == 25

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
        """Longer text should scale linearly."""
        text = "hello world this is a test sentence with some words "  # 51 chars
        result = estimate_tokens_heuristic(text)
        assert result == _estimate_counter.count(text)

    def test_code_text(self):
        """Code should also use the same heuristic."""
        code = "def factorial(n):\n    return 1 if n <= 1 else n * factorial(n - 1)"
        result = estimate_tokens_heuristic(code)
        assert result == _estimate_counter.count(code)


# ---------------------------------------------------------------------------
# get_tokenizer
# ---------------------------------------------------------------------------


class TestGetTokenizer:
    """Tests for the tokenizer acquisition function."""

    def test_returns_none_when_tiktoken_unavailable(self):
        """When tiktoken is not installed, should return None."""
        with patch("semantiscan.pipelines.query_utils.tiktoken", None):
            result = get_tokenizer("cl100k_base", model_name="gpt-4")
        assert result is None

    def test_returns_callable_with_mock_tiktoken(self):
        """When tiktoken is available, should return a callable."""
        mock_encoding = MagicMock()
        mock_encoding.encode.return_value = [1, 2, 3]  # 3 tokens

        mock_tiktoken = MagicMock()
        mock_tiktoken.get_encoding.return_value = mock_encoding

        with patch("semantiscan.pipelines.query_utils.tiktoken", mock_tiktoken):
            tokenizer = get_tokenizer("cl100k_base")

        assert tokenizer is not None
        assert callable(tokenizer)
        assert tokenizer("hello") == 3

    def test_strategy_1_specific_name(self):
        """Explicitly named tokenizer should be tried first."""
        mock_encoding = MagicMock()
        mock_encoding.encode.return_value = [1, 2]

        mock_tiktoken = MagicMock()
        mock_tiktoken.get_encoding.return_value = mock_encoding

        with patch("semantiscan.pipelines.query_utils.tiktoken", mock_tiktoken):
            tokenizer = get_tokenizer("p50k_base")

        mock_tiktoken.get_encoding.assert_called_with("p50k_base")
        assert tokenizer is not None

    def test_strategy_2_model_inference(self):
        """When tokenizer_name fails, should try encoding_for_model."""
        mock_encoding = MagicMock()
        mock_encoding.encode.return_value = [1]

        mock_tiktoken = MagicMock()
        mock_tiktoken.get_encoding.side_effect = Exception("unknown encoding")
        mock_tiktoken.encoding_for_model.return_value = mock_encoding

        with patch("semantiscan.pipelines.query_utils.tiktoken", mock_tiktoken):
            tokenizer = get_tokenizer("bad_name", model_name="gpt-4")

        mock_tiktoken.encoding_for_model.assert_called_with("gpt-4")
        assert tokenizer is not None

    def test_strategy_3_fallback(self):
        """When both fail, should fall back to cl100k_base."""
        mock_encoding = MagicMock()
        mock_encoding.encode.return_value = [1, 2]

        mock_tiktoken = MagicMock()
        # First call (specific name) fails, second (model) fails
        call_count = 0

        def get_encoding(name):
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                raise Exception("unknown")
            return mock_encoding  # cl100k_base fallback succeeds

        mock_tiktoken.get_encoding.side_effect = get_encoding
        mock_tiktoken.encoding_for_model.side_effect = Exception("unknown model")

        with patch("semantiscan.pipelines.query_utils.tiktoken", mock_tiktoken):
            tokenizer = get_tokenizer("bad", model_name="bad_model")

        # Second get_encoding call should be for cl100k_base
        assert mock_tiktoken.get_encoding.call_count == 2
        assert tokenizer is not None

    def test_all_strategies_fail_returns_none(self):
        """If all strategies fail, should return None."""
        mock_tiktoken = MagicMock()
        mock_tiktoken.get_encoding.side_effect = Exception("fail")
        mock_tiktoken.encoding_for_model.side_effect = Exception("fail")

        with patch("semantiscan.pipelines.query_utils.tiktoken", mock_tiktoken):
            result = get_tokenizer("bad", model_name="bad")

        assert result is None

    def test_no_name_no_model_uses_fallback(self):
        """Both None should skip strategies 1+2, go straight to fallback."""
        mock_encoding = MagicMock()
        mock_encoding.encode.return_value = [1]

        mock_tiktoken = MagicMock()
        mock_tiktoken.get_encoding.return_value = mock_encoding

        with patch("semantiscan.pipelines.query_utils.tiktoken", mock_tiktoken):
            tokenizer = get_tokenizer(None, model_name=None)

        # Should call get_encoding with the fallback name
        mock_tiktoken.get_encoding.assert_called_with("cl100k_base")
        assert tokenizer is not None
