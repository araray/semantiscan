# tests/unit/test_query_formatting.py
"""
Comprehensive unit tests for the query pipeline formatting module.

Covers:
- format_retrieved_context(): empty input, source headers, line ranges, scores
- format_response_text(): plain text with/without sources, query rewriting
- format_response_json(): JSON structure, source formatting, content preview
- format_error_response(): text and JSON error output
- prepare_sources_for_output(): passthrough structure
- truncate_context_to_token_limit(): token budget, buffer, heuristic fallback

References:
    IP-AUDIT-0006 — module had zero direct test references
"""

from __future__ import annotations

import json

from semantiscan.pipelines.query_formatting import (
    format_error_response,
    format_response_json,
    format_response_text,
    format_retrieved_context,
    prepare_sources_for_output,
    truncate_context_to_token_limit,
)

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

SAMPLE_CHUNKS = [
    {
        "content": "def hello():\n    print('hi')",
        "metadata": {"file_path": "src/greet.py", "line_start": 10, "line_end": 12},
        "score": 0.95,
    },
    {
        "content": "class Foo:\n    pass",
        "metadata": {"file_path": "src/models.py", "line_start": 1, "line_end": 1},
        "score": 0.82,
    },
    {
        "content": "# comment only",
        "metadata": {"file_path": "src/util.py"},
        "score": None,
    },
]


# ---------------------------------------------------------------------------
# format_retrieved_context
# ---------------------------------------------------------------------------


class TestFormatRetrievedContext:
    """Tests for context string assembly from retrieved chunks."""

    def test_empty_chunks(self):
        """Empty input should produce a 'no context' message."""
        result = format_retrieved_context([])
        assert result == "[No relevant context found]"

    def test_show_sources_true(self):
        """Source headers should include file path, lines, and score."""
        result = format_retrieved_context(SAMPLE_CHUNKS[:1], show_sources_in_text=True)
        assert "[Source 1: src/greet.py (lines 10-12), relevance: 0.950]" in result
        assert "def hello():" in result

    def test_single_line_source(self):
        """When line_start == line_end, show 'line N' not 'lines N-N'."""
        result = format_retrieved_context(SAMPLE_CHUNKS[1:2], show_sources_in_text=True)
        assert "(line 1)" in result
        assert "lines" not in result

    def test_no_line_numbers(self):
        """When no line metadata present, only file path shown."""
        result = format_retrieved_context(SAMPLE_CHUNKS[2:3])
        assert "src/util.py" in result
        assert "line" not in result

    def test_no_score(self):
        """When score is None, relevance should not appear."""
        result = format_retrieved_context(SAMPLE_CHUNKS[2:3])
        assert "relevance" not in result

    def test_show_sources_false(self):
        """With show_sources_in_text=False, no source headers."""
        result = format_retrieved_context(SAMPLE_CHUNKS[:1], show_sources_in_text=False)
        assert "[Source" not in result
        assert "def hello():" in result

    def test_multiple_chunks_separated(self):
        """Multiple chunks should be separated by double newlines."""
        result = format_retrieved_context(SAMPLE_CHUNKS)
        # Count chunk separators
        assert result.count("[Source") == 3

    def test_missing_metadata(self):
        """Chunk with no metadata should use 'Unknown' for file_path."""
        chunks = [{"content": "data", "metadata": {}}]
        result = format_retrieved_context(chunks)
        assert "Unknown" in result


# ---------------------------------------------------------------------------
# format_response_text
# ---------------------------------------------------------------------------


class TestFormatResponseText:
    """Tests for plain-text response formatting."""

    def test_basic_answer(self):
        """Simple answer without rewriting or sources."""
        result = format_response_text(
            answer="42",
            query_original="meaning of life",
            query_rewritten=None,
            sources=[],
            show_sources=True,
        )
        assert "Answer:" in result
        assert "42" in result
        assert "Original Query" not in result

    def test_query_rewriting_shown(self):
        """When query was rewritten, both original and rewritten shown."""
        result = format_response_text(
            answer="answer",
            query_original="how auth works",
            query_rewritten="authentication module implementation",
            sources=[],
        )
        assert "Original Query: how auth works" in result
        assert "Rewritten Query: authentication module implementation" in result

    def test_rewrite_same_as_original_suppressed(self):
        """If rewritten == original, rewriting info should be suppressed."""
        result = format_response_text(
            answer="ans",
            query_original="test",
            query_rewritten="test",
            sources=[],
        )
        assert "Original Query" not in result
        assert "Rewritten Query" not in result

    def test_sources_displayed(self):
        """Sources should include numbered file paths and scores."""
        result = format_response_text(
            answer="ans",
            query_original="q",
            query_rewritten=None,
            sources=SAMPLE_CHUNKS[:2],
            show_sources=True,
        )
        assert "Sources:" in result
        assert "1. src/greet.py (lines 10-12) [relevance: 0.950]" in result
        assert "2. src/models.py (line 1) [relevance: 0.820]" in result

    def test_sources_hidden(self):
        """show_sources=False should suppress source listing."""
        result = format_response_text(
            answer="ans",
            query_original="q",
            query_rewritten=None,
            sources=SAMPLE_CHUNKS,
            show_sources=False,
        )
        assert "Sources:" not in result


# ---------------------------------------------------------------------------
# format_response_json
# ---------------------------------------------------------------------------


class TestFormatResponseJson:
    """Tests for JSON response formatting."""

    def test_structure(self):
        """JSON should contain answer, query_original, sources."""
        raw = format_response_json("ans", "q", None, [])
        data = json.loads(raw)
        assert data["answer"] == "ans"
        assert data["query_original"] == "q"
        assert data["query_rewritten"] is None
        assert data["sources"] == []

    def test_query_rewritten_included(self):
        """Rewritten query should appear when different from original."""
        raw = format_response_json("ans", "q", "q2", [])
        data = json.loads(raw)
        assert data["query_rewritten"] == "q2"

    def test_query_rewritten_same_as_original(self):
        """Same rewritten → query_rewritten should be None."""
        raw = format_response_json("ans", "q", "q", [])
        data = json.loads(raw)
        assert data["query_rewritten"] is None

    def test_source_formatting(self):
        """Sources should include file_path, lines, score, content_preview."""
        raw = format_response_json("ans", "q", None, SAMPLE_CHUNKS[:1])
        data = json.loads(raw)
        src = data["sources"][0]
        assert src["file_path"] == "src/greet.py"
        assert src["line_start"] == 10
        assert src["line_end"] == 12
        assert src["score"] == 0.95
        assert "def hello()" in src["content_preview"]

    def test_content_preview_truncated(self):
        """Content preview should be limited to 200 chars."""
        long_content = "x" * 500
        chunks = [{"content": long_content, "metadata": {}}]
        raw = format_response_json("ans", "q", None, chunks)
        data = json.loads(raw)
        assert len(data["sources"][0]["content_preview"]) == 200

    def test_valid_json(self):
        """Output must be valid JSON."""
        raw = format_response_json("a", "q", "q2", SAMPLE_CHUNKS)
        data = json.loads(raw)
        assert isinstance(data, dict)


# ---------------------------------------------------------------------------
# format_error_response
# ---------------------------------------------------------------------------


class TestFormatErrorResponse:
    """Tests for error response formatting."""

    def test_text_format(self):
        """Text errors should start with 'Error:'."""
        result = format_error_response("boom", format="text", query_original="q")
        assert "Error: boom" in result

    def test_json_format(self):
        """JSON errors should include error key and null answer."""
        raw = format_error_response("boom", format="json", query_original="q")
        data = json.loads(raw)
        assert data["error"] == "boom"
        assert data["answer"] is None
        assert data["query_original"] == "q"
        assert data["sources"] == []

    def test_json_with_rewritten_query(self):
        """Rewritten query in error response."""
        raw = format_error_response("err", format="json", query_original="q", query_rewritten="q2")
        data = json.loads(raw)
        assert data["query_rewritten"] == "q2"

    def test_json_rewrite_same_as_original(self):
        """Same rewrite should produce None."""
        raw = format_error_response("err", format="json", query_original="q", query_rewritten="q")
        data = json.loads(raw)
        assert data["query_rewritten"] is None


# ---------------------------------------------------------------------------
# prepare_sources_for_output
# ---------------------------------------------------------------------------


class TestPrepareSources:
    """Tests for source data extraction."""

    def test_basic_passthrough(self):
        """Sources should preserve content, score, metadata."""
        result = prepare_sources_for_output(SAMPLE_CHUNKS[:1])
        assert len(result) == 1
        assert result[0]["content"] == "def hello():\n    print('hi')"
        assert result[0]["score"] == 0.95
        assert result[0]["metadata"]["file_path"] == "src/greet.py"

    def test_empty_input(self):
        """Empty input returns empty list."""
        assert prepare_sources_for_output([]) == []

    def test_missing_fields_default(self):
        """Missing content/score/metadata should default gracefully."""
        result = prepare_sources_for_output([{}])
        assert result[0]["content"] == ""
        assert result[0]["score"] is None
        assert result[0]["metadata"] == {}


# ---------------------------------------------------------------------------
# truncate_context_to_token_limit
# ---------------------------------------------------------------------------


class TestTruncateContextToTokenLimit:
    """Tests for token-budget-aware context assembly."""

    def _token_counter(self, text: str) -> int:
        """Simple mock: 1 token per word."""
        return len(text.split())

    def test_all_chunks_fit(self):
        """When budget is large, all chunks should be included."""
        chunks = [
            {"content": "hello world", "metadata": {"file_path": "a.py"}, "score": 0.9},
            {"content": "foo bar", "metadata": {"file_path": "b.py"}, "score": 0.8},
        ]
        used, ctx = truncate_context_to_token_limit(
            chunks_with_metadata=chunks,
            token_estimator=self._token_counter,
            token_limit=1000,
            show_sources_in_text=False,
        )
        assert len(used) == 2
        assert "hello world" in ctx
        assert "foo bar" in ctx

    def test_truncation(self):
        """When budget is tight, later chunks should be dropped."""
        chunks = [
            {"content": "word " * 50, "metadata": {}, "score": 0.9},
            {"content": "more " * 50, "metadata": {}, "score": 0.8},
        ]
        used, ctx = truncate_context_to_token_limit(
            chunks_with_metadata=chunks,
            token_estimator=self._token_counter,
            token_limit=60,
            buffer_tokens=0,
            show_sources_in_text=False,
        )
        # First chunk is 50 tokens, second would exceed 60
        assert len(used) == 1

    def test_buffer_subtracted(self):
        """Buffer tokens should reduce available budget."""
        chunks = [{"content": "word " * 10, "metadata": {}, "score": 0.9}]
        used, ctx = truncate_context_to_token_limit(
            chunks_with_metadata=chunks,
            token_estimator=self._token_counter,
            token_limit=12,
            buffer_tokens=5,
            show_sources_in_text=False,
        )
        # Available = 12 - 5 = 7, chunk is 10 tokens
        # First chunk always included (even if over budget, as long as used_chunks is empty)
        assert len(used) == 1

    def test_zero_budget(self):
        """Zero or negative budget should return empty."""
        chunks = [{"content": "data", "metadata": {}}]
        used, ctx = truncate_context_to_token_limit(
            chunks_with_metadata=chunks,
            token_estimator=self._token_counter,
            token_limit=100,
            buffer_tokens=200,
        )
        assert used == []
        assert ctx == ""

    def test_show_sources_in_block(self):
        """With show_sources_in_text=True, file path header is in the block."""
        chunks = [
            {
                "content": "code here",
                "metadata": {"file_path": "app.py", "line_start": 5},
                "score": 0.9,
            }
        ]
        used, ctx = truncate_context_to_token_limit(
            chunks_with_metadata=chunks,
            token_estimator=self._token_counter,
            token_limit=1000,
            show_sources_in_text=True,
        )
        assert "--- app.py:5 ---" in ctx
        assert "code here" in ctx

    def test_token_estimator_error_fallback(self):
        """If token estimator raises, fallback to len//4 heuristic."""

        def bad_estimator(text):
            raise RuntimeError("broken")

        chunks = [{"content": "a" * 100, "metadata": {}, "score": 0.5}]
        used, ctx = truncate_context_to_token_limit(
            chunks_with_metadata=chunks,
            token_estimator=bad_estimator,
            token_limit=50,
            buffer_tokens=0,
            show_sources_in_text=False,
        )
        # 100 chars // 4 = 25 tokens, fits in 50
        assert len(used) == 1

    def test_empty_chunks(self):
        """No chunks should return empty results."""
        used, ctx = truncate_context_to_token_limit(
            chunks_with_metadata=[],
            token_estimator=self._token_counter,
            token_limit=1000,
        )
        assert used == []
        assert ctx == ""

    def test_strict_mode_skips_long_first_block(self):
        """Strict mode skips oversized first block, keeps smaller later one."""
        chunks = [
            {"content": "A" * 20, "metadata": {}, "score": 0.9},
            {"content": "B" * 5, "metadata": {}, "score": 0.8},
        ]
        used, ctx = truncate_context_to_token_limit(
            chunks_with_metadata=chunks,
            token_estimator=len,
            token_limit=10,
            buffer_tokens=0,
            show_sources_in_text=False,
            strict_token_limit=True,
        )
        assert len(used) == 1
        assert used[0]["content"] == "B" * 5
        assert ctx == "B" * 5

    def test_strict_mode_counts_separators(self):
        """Strict mode includes \\n\\n separators; one estimator call per candidate."""
        calls: list[str] = []

        def counting_est(text: str) -> int:
            calls.append(text)
            return len(text)

        chunks = [
            {
                "content": "abc",
                "metadata": {"file_path": "x.py", "line_start": 1},
                "score": 0.9,
            },
            {
                "content": "de",
                "metadata": {"file_path": "y.py", "line_start": 2},
                "score": 0.8,
            },
        ]

        # Block 1: "--- x.py:1 ---\nabc" = 18 chars
        # Block 2: "--- y.py:2 ---\nde" = 17 chars
        # Joined with "\n\n": 18 + 2 + 17 = 37 chars
        # Without separator: 18 + 17 = 35 chars
        # Pick limit = 36: with separator 37 > 36 → skip; without → 35 ≤ 36 → include.
        limit = 36
        used, ctx = truncate_context_to_token_limit(
            chunks_with_metadata=chunks,
            token_estimator=counting_est,
            token_limit=limit,
            buffer_tokens=0,
            show_sources_in_text=True,
            strict_token_limit=True,
        )

        # Separator cost causes second block to be skipped
        assert len(used) == 1
        assert used[0]["content"] == "abc"

        # Exactly one estimate per candidate (2 candidates)
        assert len(calls) == 2
        # First call: just block1 (no prior parts, so joined = block1)
        assert calls[0] == "--- x.py:1 ---\nabc"
        # Second call: block1 + "\n\n" + block2
        assert calls[1] == "--- x.py:1 ---\nabc\n\n--- y.py:2 ---\nde"
