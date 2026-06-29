# tests/unit/test_untested_modules.py
"""
Tests for previously untested modules (IP-AUDIT-0006).

Covers:
- semantiscan.events: EventBus, Event, on_event decorator, emit helper
- semantiscan.pipelines.query_formatting: Context/response formatting, truncation
- semantiscan.pipelines.query_utils: Tokenizer loading, heuristic estimation

References:
    - SEMANTISCAN_AUDIT_REPORT.md, IP-AUDIT-0006, IP-AUDIT-0021
"""

from __future__ import annotations

import json
import threading
from datetime import UTC, datetime

import pytest
from llmcore.tokens import count_tokens

from semantiscan.events import Event, EventBus, EventType, emit, event_bus, on_event
from semantiscan.pipelines.query_formatting import (
    format_error_response,
    format_response_json,
    format_response_text,
    format_retrieved_context,
    prepare_sources_for_output,
    truncate_context_to_token_limit,
)
from semantiscan.pipelines.query_utils import estimate_tokens_heuristic

# =========================================================================
# Event: data model
# =========================================================================


class TestEvent:
    """Tests for the Event dataclass."""

    def test_default_timestamp(self):
        """Event gets a UTC timestamp by default."""
        e = Event(event_type=EventType.CHUNK_CREATED)
        assert e.timestamp.tzinfo is not None
        assert e.timestamp.tzinfo == UTC

    def test_immutable(self):
        """Event is frozen (immutable)."""
        e = Event(event_type=EventType.CHUNK_CREATED, data={"x": 1})
        with pytest.raises(AttributeError):
            e.source = "new_source"  # type: ignore

    def test_to_dict(self):
        """to_dict serializes all fields."""
        e = Event(
            event_type=EventType.RETRIEVAL_COMPLETE,
            data={"count": 5},
            source="api.retrieve",
            duration_ms=42.5,
        )
        d = e.to_dict()
        assert d["event_type"] == "retrieval_complete"
        assert d["data"] == {"count": 5}
        assert d["source"] == "api.retrieve"
        assert d["duration_ms"] == 42.5
        # timestamp should be ISO format string
        datetime.fromisoformat(d["timestamp"])

    def test_to_dict_none_duration(self):
        """to_dict handles None duration_ms."""
        e = Event(event_type=EventType.ERROR)
        d = e.to_dict()
        assert d["duration_ms"] is None

    def test_default_data_is_empty_dict(self):
        """Default data is an empty dict (not shared between instances)."""
        e1 = Event(event_type=EventType.CHUNK_CREATED)
        e2 = Event(event_type=EventType.CHUNK_CREATED)
        assert e1.data == {}
        assert e2.data == {}
        assert e1.data is not e2.data


# =========================================================================
# EventType enum
# =========================================================================


class TestEventType:
    """Tests for the EventType enum."""

    def test_is_string_enum(self):
        """EventType values are strings."""
        assert isinstance(EventType.CHUNK_CREATED.value, str)
        assert EventType.CHUNK_CREATED == "chunk_created"

    def test_all_types_unique(self):
        """All enum values are unique."""
        values = [e.value for e in EventType]
        assert len(values) == len(set(values))

    def test_expected_types_exist(self):
        """Core event types are defined."""
        expected = [
            "CHUNK_CREATED",
            "INDEX_STARTED",
            "INDEX_COMPLETED",
            "RETRIEVAL_STARTED",
            "RETRIEVAL_COMPLETE",
            "CACHE_HIT",
            "CACHE_MISS",
            "LLM_CALL_STARTED",
            "LLM_CALL_COMPLETE",
            "ERROR",
            "PIPELINE_STARTED",
            "PIPELINE_COMPLETE",
        ]
        for name in expected:
            assert hasattr(EventType, name), f"Missing EventType.{name}"


# =========================================================================
# EventBus
# =========================================================================


class TestEventBus:
    """Tests for the EventBus class."""

    def test_register_and_emit(self):
        """Handler registered with .on() receives matching events."""
        bus = EventBus()
        received = []
        bus.on(EventType.CHUNK_CREATED, lambda e: received.append(e))
        bus.emit(Event(event_type=EventType.CHUNK_CREATED, data={"id": "c1"}))
        assert len(received) == 1
        assert received[0].data["id"] == "c1"

    def test_handler_not_called_for_other_types(self):
        """Handler only receives events of its registered type."""
        bus = EventBus()
        received = []
        bus.on(EventType.CHUNK_CREATED, lambda e: received.append(e))
        bus.emit(Event(event_type=EventType.INDEX_STARTED))
        assert len(received) == 0

    def test_multiple_handlers_same_type(self):
        """Multiple handlers for same type all get called."""
        bus = EventBus()
        counts = {"a": 0, "b": 0}
        bus.on(EventType.ERROR, lambda e: counts.__setitem__("a", counts["a"] + 1))
        bus.on(EventType.ERROR, lambda e: counts.__setitem__("b", counts["b"] + 1))
        bus.emit(Event(event_type=EventType.ERROR))
        assert counts == {"a": 1, "b": 1}

    def test_on_all_receives_everything(self):
        """Global handler receives all event types."""
        bus = EventBus()
        received = []
        bus.on_all(lambda e: received.append(e.event_type))
        bus.emit(Event(event_type=EventType.CHUNK_CREATED))
        bus.emit(Event(event_type=EventType.ERROR))
        bus.emit(Event(event_type=EventType.CACHE_HIT))
        assert len(received) == 3

    def test_off_removes_handler(self):
        """Handler removed via .off() stops receiving events."""
        bus = EventBus()
        received = []
        handler = lambda e: received.append(e)
        bus.on(EventType.ERROR, handler)
        bus.emit(Event(event_type=EventType.ERROR))
        assert len(received) == 1
        bus.off(EventType.ERROR, handler)
        bus.emit(Event(event_type=EventType.ERROR))
        assert len(received) == 1  # No new events

    def test_off_nonexistent_handler_safe(self):
        """off() with unknown handler doesn't raise."""
        bus = EventBus()
        bus.off(EventType.ERROR, lambda e: None)  # Should not raise

    def test_off_all_removes_global_handler(self):
        """off_all() removes a global handler."""
        bus = EventBus()
        received = []
        handler = lambda e: received.append(e)
        bus.on_all(handler)
        bus.emit(Event(event_type=EventType.ERROR))
        assert len(received) == 1
        bus.off_all(handler)
        bus.emit(Event(event_type=EventType.ERROR))
        assert len(received) == 1

    def test_disabled_bus_is_noop(self):
        """When enabled=False, emit does nothing."""
        bus = EventBus(enabled=False)
        received = []
        bus.on(EventType.ERROR, lambda e: received.append(e))
        bus.emit(Event(event_type=EventType.ERROR))
        assert len(received) == 0

    def test_enable_after_disable(self):
        """Re-enabling the bus restores emission."""
        bus = EventBus(enabled=False)
        received = []
        bus.on(EventType.ERROR, lambda e: received.append(e))
        bus.emit(Event(event_type=EventType.ERROR))
        assert len(received) == 0
        bus.enabled = True
        bus.emit(Event(event_type=EventType.ERROR))
        assert len(received) == 1

    def test_handler_exception_does_not_propagate(self):
        """Exception in handler is swallowed (logged, not raised)."""
        bus = EventBus()
        good_results = []

        def bad_handler(e):
            raise RuntimeError("boom")

        def good_handler(e):
            good_results.append(e)

        bus.on(EventType.ERROR, bad_handler)
        bus.on(EventType.ERROR, good_handler)
        # Should not raise, and good handler still runs
        bus.emit(Event(event_type=EventType.ERROR))
        assert len(good_results) == 1

    def test_handler_count(self):
        """handler_count returns correct counts."""
        bus = EventBus()
        bus.on(EventType.ERROR, lambda e: None)
        bus.on(EventType.ERROR, lambda e: None)
        bus.on(EventType.CACHE_HIT, lambda e: None)
        bus.on_all(lambda e: None)
        assert bus.handler_count(EventType.ERROR) == 2
        assert bus.handler_count(EventType.CACHE_HIT) == 1
        assert bus.handler_count() == 4  # 2 + 1 + 1 global

    def test_clear_removes_all(self):
        """clear() removes all handlers."""
        bus = EventBus()
        bus.on(EventType.ERROR, lambda e: None)
        bus.on_all(lambda e: None)
        assert bus.handler_count() == 2
        bus.clear()
        assert bus.handler_count() == 0

    def test_on_with_string_type(self):
        """Handler registration works with string event type."""
        bus = EventBus()
        received = []
        bus.on("chunk_created", lambda e: received.append(e))
        bus.emit(Event(event_type=EventType.CHUNK_CREATED))
        assert len(received) == 1

    def test_off_with_string_type(self):
        """Handler removal works with string event type."""
        bus = EventBus()
        handler = lambda e: None
        bus.on(EventType.ERROR, handler)
        bus.off("error", handler)
        assert bus.handler_count(EventType.ERROR) == 0

    def test_on_returns_callback(self):
        """on() returns the callback for decorator chaining."""
        bus = EventBus()
        fn = lambda e: None
        result = bus.on(EventType.ERROR, fn)
        assert result is fn

    def test_thread_safety(self):
        """Concurrent registration and emission don't crash."""
        bus = EventBus()
        results = []
        barrier = threading.Barrier(3)

        def register_and_emit():
            barrier.wait()
            handler = lambda e: results.append(1)
            bus.on(EventType.CHUNK_CREATED, handler)
            for _ in range(10):
                bus.emit(Event(event_type=EventType.CHUNK_CREATED))

        threads = [threading.Thread(target=register_and_emit) for _ in range(3)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=5)
        # Should have received some events without crashing
        assert len(results) > 0

    def test_async_handler_invoked(self):
        """Async handler is invoked (via asyncio.run when no loop)."""
        bus = EventBus()
        received = []

        async def async_handler(event):
            received.append(event.event_type)

        bus.on(EventType.CACHE_HIT, async_handler)
        bus.emit(Event(event_type=EventType.CACHE_HIT))
        assert len(received) == 1
        assert received[0] == EventType.CACHE_HIT


# =========================================================================
# Module-level helpers: on_event decorator, emit()
# =========================================================================


class TestModuleLevelHelpers:
    """Tests for module-level on_event decorator and emit function."""

    def setup_method(self):
        """Clear global bus before each test."""
        event_bus.clear()

    def test_on_event_decorator(self):
        """@on_event registers handler on global bus."""
        received = []

        @on_event(EventType.INDEX_COMPLETED)
        def my_handler(event):
            received.append(event)

        emit(EventType.INDEX_COMPLETED, data={"files": 10}, source="test")
        assert len(received) == 1
        assert received[0].data["files"] == 10
        assert received[0].source == "test"
        # Cleanup
        event_bus.off(EventType.INDEX_COMPLETED, my_handler)

    def test_emit_constructs_event(self):
        """emit() creates Event and dispatches on global bus."""
        received = []
        handler = lambda e: received.append(e)
        event_bus.on(EventType.LLM_CALL_COMPLETE, handler)

        emit(
            EventType.LLM_CALL_COMPLETE,
            data={"tokens": 500},
            source="api.ask",
            duration_ms=123.4,
        )
        assert len(received) == 1
        assert received[0].data["tokens"] == 500
        assert received[0].duration_ms == 123.4

    def test_emit_with_string_type(self):
        """emit() works with string event type."""
        received = []
        event_bus.on(EventType.ERROR, lambda e: received.append(e))
        emit("error", data={"msg": "fail"})
        assert len(received) == 1

    def test_emit_default_data_is_empty(self):
        """emit() with no data kwarg uses empty dict."""
        received = []
        event_bus.on(EventType.CACHE_MISS, lambda e: received.append(e))
        emit(EventType.CACHE_MISS)
        assert received[0].data == {}


# =========================================================================
# query_formatting: format_retrieved_context
# =========================================================================


class TestFormatRetrievedContext:
    """Tests for format_retrieved_context."""

    def test_empty_chunks(self):
        """Empty list returns no-context message."""
        result = format_retrieved_context([])
        assert result == "[No relevant context found]"

    def test_single_chunk_with_sources(self):
        """Single chunk with source header."""
        chunks = [
            {
                "content": "def foo(): pass",
                "metadata": {"file_path": "main.py", "line_start": 10, "line_end": 10},
                "score": 0.95,
            }
        ]
        result = format_retrieved_context(chunks)
        assert "[Source 1: main.py" in result
        assert "(line 10)" in result
        assert "relevance: 0.950" in result
        assert "def foo(): pass" in result

    def test_line_range(self):
        """Line range formatting for multi-line chunks."""
        chunks = [
            {
                "content": "code",
                "metadata": {"file_path": "a.py", "line_start": 5, "line_end": 15},
            }
        ]
        result = format_retrieved_context(chunks)
        assert "(lines 5-15)" in result

    def test_no_sources_flag(self):
        """show_sources_in_text=False omits source headers."""
        chunks = [{"content": "hello", "metadata": {"file_path": "x.py"}}]
        result = format_retrieved_context(chunks, show_sources_in_text=False)
        assert "[Source" not in result
        assert "hello" in result

    def test_multiple_chunks_separated(self):
        """Multiple chunks are separated by double newlines."""
        chunks = [
            {"content": "chunk1", "metadata": {}},
            {"content": "chunk2", "metadata": {}},
        ]
        result = format_retrieved_context(chunks)
        assert "chunk1" in result
        assert "chunk2" in result
        # Separated by double newline
        parts = result.split("\n\n")
        assert len(parts) >= 2

    def test_missing_metadata_graceful(self):
        """Missing metadata fields handled gracefully."""
        chunks = [{"content": "code", "metadata": {}}]
        result = format_retrieved_context(chunks)
        assert "Unknown" in result  # Default file path
        assert "code" in result


# =========================================================================
# query_formatting: format_response_text
# =========================================================================


class TestFormatResponseText:
    """Tests for format_response_text."""

    def test_basic_response(self):
        """Basic answer without query rewriting."""
        result = format_response_text(
            answer="The function returns 42.",
            query_original="what does foo do?",
            query_rewritten=None,
            sources=[],
        )
        assert "Answer:" in result
        assert "The function returns 42." in result
        assert "Original Query" not in result

    def test_with_rewritten_query(self):
        """Shows both original and rewritten query when different."""
        result = format_response_text(
            answer="answer",
            query_original="how auth?",
            query_rewritten="explain authentication implementation",
            sources=[],
        )
        assert "Original Query: how auth?" in result
        assert "Rewritten Query: explain authentication" in result

    def test_same_query_no_rewrite_shown(self):
        """When rewritten == original, no rewrite info shown."""
        result = format_response_text(
            answer="answer",
            query_original="same query",
            query_rewritten="same query",
            sources=[],
        )
        assert "Rewritten" not in result

    def test_sources_included(self):
        """Sources are listed when show_sources=True."""
        sources = [
            {"metadata": {"file_path": "auth.py", "line_start": 10, "line_end": 20}, "score": 0.9},
            {"metadata": {"file_path": "db.py", "line_start": 5}, "score": 0.8},
        ]
        result = format_response_text("answer", "q", None, sources, show_sources=True)
        assert "Sources:" in result
        assert "1. auth.py" in result
        assert "2. db.py" in result

    def test_sources_hidden(self):
        """Sources omitted when show_sources=False."""
        sources = [{"metadata": {"file_path": "auth.py"}, "score": 0.9}]
        result = format_response_text("answer", "q", None, sources, show_sources=False)
        assert "Sources:" not in result


# =========================================================================
# query_formatting: format_response_json
# =========================================================================


class TestFormatResponseJson:
    """Tests for format_response_json."""

    def test_valid_json(self):
        """Output is valid JSON."""
        result = format_response_json("answer", "question", None, [])
        parsed = json.loads(result)
        assert parsed["answer"] == "answer"
        assert parsed["query_original"] == "question"

    def test_rewritten_query_included(self):
        """Rewritten query appears when different from original."""
        result = format_response_json("a", "orig", "rewritten", [])
        parsed = json.loads(result)
        assert parsed["query_rewritten"] == "rewritten"

    def test_same_query_null_rewrite(self):
        """query_rewritten is null when same as original."""
        result = format_response_json("a", "orig", "orig", [])
        parsed = json.loads(result)
        assert parsed["query_rewritten"] is None

    def test_sources_formatted(self):
        """Sources include expected fields."""
        sources = [
            {
                "content": "x" * 300,
                "metadata": {
                    "file_path": "test.py",
                    "line_start": 1,
                    "line_end": 10,
                    "chunk_type": "function",
                },
                "score": 0.85,
            }
        ]
        result = format_response_json("a", "q", None, sources)
        parsed = json.loads(result)
        assert len(parsed["sources"]) == 1
        s = parsed["sources"][0]
        assert s["file_path"] == "test.py"
        assert s["score"] == 0.85
        assert s["chunk_type"] == "function"
        # Content preview truncated to 200 chars
        assert len(s["content_preview"]) <= 200


# =========================================================================
# query_formatting: format_error_response
# =========================================================================


class TestFormatErrorResponse:
    """Tests for format_error_response."""

    def test_text_format(self):
        """Text error format includes error message."""
        result = format_error_response("connection failed", "text", "my query")
        assert "Error: connection failed" in result

    def test_json_format(self):
        """JSON error format is valid JSON with expected fields."""
        result = format_error_response("timeout", "json", "my query")
        parsed = json.loads(result)
        assert parsed["error"] == "timeout"
        assert parsed["answer"] is None
        assert parsed["query_original"] == "my query"
        assert parsed["sources"] == []

    def test_json_with_rewrite(self):
        """JSON error includes rewritten query when different."""
        result = format_error_response("err", "json", "q", "rewritten q")
        parsed = json.loads(result)
        assert parsed["query_rewritten"] == "rewritten q"


# =========================================================================
# query_formatting: prepare_sources_for_output
# =========================================================================


class TestPrepareSources:
    """Tests for prepare_sources_for_output."""

    def test_extracts_fields(self):
        """Extracts content, score, metadata from chunk dicts."""
        chunks = [
            {"content": "code", "score": 0.9, "metadata": {"file_path": "x.py"}},
            {"content": "more", "metadata": {}},
        ]
        result = prepare_sources_for_output(chunks)
        assert len(result) == 2
        assert result[0]["content"] == "code"
        assert result[0]["score"] == 0.9
        assert result[0]["metadata"]["file_path"] == "x.py"

    def test_missing_fields_default(self):
        """Missing fields get safe defaults."""
        result = prepare_sources_for_output([{}])
        assert result[0]["content"] == ""
        assert result[0]["score"] is None
        assert result[0]["metadata"] == {}


# =========================================================================
# query_formatting: truncate_context_to_token_limit
# =========================================================================


class TestTruncateContext:
    """Tests for truncate_context_to_token_limit."""

    def _simple_estimator(self, text: str) -> int:
        """1 token per character for testing."""
        return len(text)

    def test_all_chunks_fit(self):
        """All chunks included when total is under limit."""
        chunks = [
            {"content": "a" * 10, "metadata": {}},
            {"content": "b" * 10, "metadata": {}},
        ]
        used, context = truncate_context_to_token_limit(
            chunks_with_metadata=chunks,
            token_estimator=self._simple_estimator,
            token_limit=1000,
            show_sources_in_text=False,
        )
        assert len(used) == 2

    def test_truncation_at_limit(self):
        """Chunks beyond token limit are excluded."""
        chunks = [
            {"content": "a" * 50, "metadata": {}},
            {"content": "b" * 50, "metadata": {}},
            {"content": "c" * 50, "metadata": {}},
        ]
        used, context = truncate_context_to_token_limit(
            chunks_with_metadata=chunks,
            token_estimator=self._simple_estimator,
            token_limit=120,
            buffer_tokens=10,
            show_sources_in_text=False,
        )
        # Budget is 110 chars, each chunk is 50 chars + separator
        assert len(used) == 2  # Third chunk would exceed
        assert "c" * 50 not in context

    def test_at_least_one_chunk_even_if_exceeds(self):
        """First chunk is always included even if over limit."""
        chunks = [{"content": "x" * 500, "metadata": {}}]
        used, context = truncate_context_to_token_limit(
            chunks_with_metadata=chunks,
            token_estimator=self._simple_estimator,
            token_limit=100,
            buffer_tokens=0,
            show_sources_in_text=False,
        )
        assert len(used) == 1  # Still included despite exceeding

    def test_zero_budget_returns_empty(self):
        """Zero or negative budget returns empty."""
        chunks = [{"content": "x", "metadata": {}}]
        used, context = truncate_context_to_token_limit(
            chunks_with_metadata=chunks,
            token_estimator=self._simple_estimator,
            token_limit=100,
            buffer_tokens=200,
            show_sources_in_text=False,
        )
        assert len(used) == 0
        assert context == ""

    def test_source_headers_count_toward_tokens(self):
        """Source headers add to token count when enabled."""
        chunks = [
            {"content": "a" * 40, "metadata": {"file_path": "test.py", "line_start": 1}},
            {"content": "b" * 40, "metadata": {"file_path": "test.py", "line_start": 2}},
        ]
        # With headers, each chunk is larger
        used_with, _ = truncate_context_to_token_limit(
            chunks_with_metadata=chunks,
            token_estimator=self._simple_estimator,
            token_limit=100,
            buffer_tokens=0,
            show_sources_in_text=True,
        )
        used_without, _ = truncate_context_to_token_limit(
            chunks_with_metadata=chunks,
            token_estimator=self._simple_estimator,
            token_limit=100,
            buffer_tokens=0,
            show_sources_in_text=False,
        )
        # With headers, fewer chunks may fit
        assert len(used_with) <= len(used_without)

    def test_estimator_exception_uses_heuristic(self):
        """If token_estimator raises, falls back to len/4 heuristic."""

        def broken_estimator(text):
            raise ValueError("broken")

        chunks = [{"content": "a" * 100, "metadata": {}}]
        used, context = truncate_context_to_token_limit(
            chunks_with_metadata=chunks,
            token_estimator=broken_estimator,
            token_limit=1000,
            show_sources_in_text=False,
        )
        assert len(used) == 1  # Should still work via fallback


# =========================================================================
# query_utils: estimate_tokens_heuristic
# =========================================================================


class TestEstimateTokensHeuristic:
    """Tests for the LLMCore-backed token estimation wrapper."""

    def test_basic_estimation(self):
        """Delegates to LLMCore."""
        text = "hello world!"
        result = estimate_tokens_heuristic(text)
        assert result == count_tokens(text)

    def test_empty_string(self):
        """Empty string returns 0."""
        result = estimate_tokens_heuristic("")
        assert result == 0

    def test_single_char(self):
        """Single char returns a non-negative count."""
        result = estimate_tokens_heuristic("a")
        assert result == count_tokens("a")

    def test_long_text(self):
        """Long text matches LLMCore's shared primitive."""
        text = "x" * 1000
        result = estimate_tokens_heuristic(text)
        assert result == count_tokens(text)

    def test_returns_int(self):
        """Always returns an integer."""
        assert isinstance(estimate_tokens_heuristic("test"), int)
