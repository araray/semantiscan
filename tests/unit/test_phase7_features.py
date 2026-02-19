# tests/unit/test_phase7_features.py
"""
Tests for Phase 7 features: Event system (§48), Builder pattern (§47),
Observability (§66), and Shell completions.

Covers:
    - EventType enumeration
    - Event dataclass immutability and serialization
    - EventBus registration, emission, and error isolation
    - on_event decorator
    - emit() convenience function
    - IndexBuilder fluent API and validation
    - PreparedIndex execution flow
    - MetricsCollector accumulation
    - StructuredLogHandler output
    - enable/disable observability
    - Shell completion script generation
    - CLI integration (completion command registered)
    - __init__.py export presence
"""

from __future__ import annotations

import asyncio
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

# =============================================================================
# EVENT SYSTEM TESTS (§48)
# =============================================================================


class TestEventType:
    """Test EventType enumeration."""

    def test_all_event_types_are_strings(self):
        """Every EventType member should be a valid string."""
        from semantiscan.events import EventType

        for member in EventType:
            assert isinstance(member.value, str)
            assert len(member.value) > 0

    def test_event_type_count(self):
        """Verify expected number of event types."""
        from semantiscan.events import EventType

        # At least the core set (chunking, indexing, retrieval, cache, collection, llm, embedding, error, lifecycle)
        assert len(EventType) >= 18

    def test_event_type_uniqueness(self):
        """All event type values must be unique."""
        from semantiscan.events import EventType

        values = [e.value for e in EventType]
        assert len(values) == len(set(values))

    def test_event_type_construction_from_string(self):
        """EventType should be constructable from string value."""
        from semantiscan.events import EventType

        assert EventType("chunk_created") == EventType.CHUNK_CREATED
        assert EventType("retrieval_complete") == EventType.RETRIEVAL_COMPLETE


class TestEvent:
    """Test Event dataclass."""

    def test_event_creation_defaults(self):
        """Event should have sensible defaults."""
        from semantiscan.events import Event, EventType

        event = Event(event_type=EventType.CHUNK_CREATED)
        assert event.event_type == EventType.CHUNK_CREATED
        assert isinstance(event.timestamp, datetime)
        assert event.data == {}
        assert event.source == ""
        assert event.duration_ms is None

    def test_event_creation_with_data(self):
        """Event should accept all fields."""
        from semantiscan.events import Event, EventType

        event = Event(
            event_type=EventType.RETRIEVAL_COMPLETE,
            data={"result_count": 5, "query": "test"},
            source="api.retrieve",
            duration_ms=42.5,
        )
        assert event.data["result_count"] == 5
        assert event.source == "api.retrieve"
        assert event.duration_ms == 42.5

    def test_event_immutability(self):
        """Event should be frozen (immutable)."""
        from semantiscan.events import Event, EventType

        event = Event(event_type=EventType.CHUNK_CREATED)
        with pytest.raises(AttributeError):
            event.source = "changed"  # type: ignore[misc]

    def test_event_to_dict(self):
        """to_dict should produce a serializable dict."""
        from semantiscan.events import Event, EventType

        event = Event(
            event_type=EventType.INDEX_COMPLETED,
            data={"files": 10},
            source="test",
            duration_ms=100.0,
        )
        d = event.to_dict()
        assert d["event_type"] == "index_completed"
        assert d["data"] == {"files": 10}
        assert d["source"] == "test"
        assert d["duration_ms"] == 100.0
        assert "timestamp" in d


class TestEventBus:
    """Test EventBus registration and dispatch."""

    def test_on_and_emit(self):
        """Basic handler registration and event dispatch."""
        from semantiscan.events import Event, EventBus, EventType

        bus = EventBus()
        received = []

        def handler(event: Event):
            received.append(event)

        bus.on(EventType.CHUNK_CREATED, handler)
        bus.emit(Event(event_type=EventType.CHUNK_CREATED, data={"id": "1"}))

        assert len(received) == 1
        assert received[0].data["id"] == "1"

    def test_multiple_handlers(self):
        """Multiple handlers for the same event type."""
        from semantiscan.events import Event, EventBus, EventType

        bus = EventBus()
        calls = []

        bus.on(EventType.CHUNK_CREATED, lambda e: calls.append("a"))
        bus.on(EventType.CHUNK_CREATED, lambda e: calls.append("b"))
        bus.emit(Event(event_type=EventType.CHUNK_CREATED))

        assert calls == ["a", "b"]

    def test_no_cross_dispatch(self):
        """Handlers only fire for their registered event type."""
        from semantiscan.events import Event, EventBus, EventType

        bus = EventBus()
        calls = []

        bus.on(EventType.CHUNK_CREATED, lambda e: calls.append("chunk"))
        bus.on(EventType.INDEX_COMPLETED, lambda e: calls.append("index"))
        bus.emit(Event(event_type=EventType.CHUNK_CREATED))

        assert calls == ["chunk"]

    def test_on_all_receives_everything(self):
        """Global handler receives all event types."""
        from semantiscan.events import Event, EventBus, EventType

        bus = EventBus()
        received = []

        bus.on_all(lambda e: received.append(e.event_type))
        bus.emit(Event(event_type=EventType.CHUNK_CREATED))
        bus.emit(Event(event_type=EventType.INDEX_COMPLETED))

        assert len(received) == 2
        assert EventType.CHUNK_CREATED in received
        assert EventType.INDEX_COMPLETED in received

    def test_off_removes_handler(self):
        """off() should remove a handler."""
        from semantiscan.events import Event, EventBus, EventType

        bus = EventBus()
        calls = []

        def handler(e):
            calls.append(1)

        bus.on(EventType.CHUNK_CREATED, handler)
        bus.emit(Event(event_type=EventType.CHUNK_CREATED))
        assert len(calls) == 1

        bus.off(EventType.CHUNK_CREATED, handler)
        bus.emit(Event(event_type=EventType.CHUNK_CREATED))
        assert len(calls) == 1  # no new call

    def test_off_nonexistent_is_safe(self):
        """off() for unregistered handler doesn't raise."""
        from semantiscan.events import EventBus, EventType

        bus = EventBus()
        bus.off(EventType.CHUNK_CREATED, lambda e: None)  # should not raise

    def test_disabled_bus_no_dispatch(self):
        """Disabled bus should not dispatch events."""
        from semantiscan.events import Event, EventBus, EventType

        bus = EventBus(enabled=False)
        calls = []

        bus.on(EventType.CHUNK_CREATED, lambda e: calls.append(1))
        bus.emit(Event(event_type=EventType.CHUNK_CREATED))

        assert calls == []

    def test_handler_exception_isolation(self):
        """Handler exceptions should not propagate to caller."""
        from semantiscan.events import Event, EventBus, EventType

        bus = EventBus()
        calls = []

        def bad_handler(e):
            raise RuntimeError("boom")

        def good_handler(e):
            calls.append("ok")

        bus.on(EventType.CHUNK_CREATED, bad_handler)
        bus.on(EventType.CHUNK_CREATED, good_handler)

        # Should not raise, and good_handler should still fire
        bus.emit(Event(event_type=EventType.CHUNK_CREATED))
        assert calls == ["ok"]

    def test_handler_count(self):
        """handler_count returns correct counts."""
        from semantiscan.events import EventBus, EventType

        bus = EventBus()
        bus.on(EventType.CHUNK_CREATED, lambda e: None)
        bus.on(EventType.CHUNK_CREATED, lambda e: None)
        bus.on(EventType.INDEX_COMPLETED, lambda e: None)
        bus.on_all(lambda e: None)

        assert bus.handler_count(EventType.CHUNK_CREATED) == 2
        assert bus.handler_count(EventType.INDEX_COMPLETED) == 1
        assert bus.handler_count() == 4  # 2 + 1 + 1 global

    def test_clear_removes_all(self):
        """clear() removes all handlers."""
        from semantiscan.events import EventBus, EventType

        bus = EventBus()
        bus.on(EventType.CHUNK_CREATED, lambda e: None)
        bus.on_all(lambda e: None)
        bus.clear()

        assert bus.handler_count() == 0

    def test_on_with_string_event_type(self):
        """on() should accept string event type values."""
        from semantiscan.events import Event, EventBus, EventType

        bus = EventBus()
        calls = []

        bus.on("chunk_created", lambda e: calls.append(1))
        bus.emit(Event(event_type=EventType.CHUNK_CREATED))

        assert calls == [1]


class TestOnEventDecorator:
    """Test the on_event decorator."""

    def test_decorator_registers_on_global_bus(self):
        """on_event should register on the global event bus."""
        from semantiscan.events import Event, EventType, event_bus

        initial_count = event_bus.handler_count(EventType.ERROR)

        # Use the decorator
        from semantiscan.events import on_event

        calls = []

        @on_event(EventType.ERROR)
        def my_handler(event: Event):
            calls.append(event)

        assert event_bus.handler_count(EventType.ERROR) == initial_count + 1

        # Clean up
        event_bus.off(EventType.ERROR, my_handler)

    def test_decorator_returns_original_function(self):
        """on_event should return the original function."""
        from semantiscan.events import EventType, on_event

        def my_func(event):
            pass

        result = on_event(EventType.ERROR)(my_func)
        assert result is my_func

        # Clean up
        from semantiscan.events import event_bus

        event_bus.off(EventType.ERROR, my_func)


class TestEmitConvenience:
    """Test the emit() convenience function."""

    def test_emit_dispatches_event(self):
        """emit() should create and dispatch an event."""
        from semantiscan.events import EventType, event_bus

        calls = []

        def handler(e):
            calls.append(e)

        event_bus.on(EventType.CACHE_HIT, handler)

        from semantiscan.events import emit

        emit(EventType.CACHE_HIT, data={"query": "test"}, source="test")

        assert len(calls) == 1
        assert calls[0].data["query"] == "test"

        event_bus.off(EventType.CACHE_HIT, handler)

    def test_emit_with_string_type(self):
        """emit() should accept string event type."""
        from semantiscan.events import EventType, event_bus

        calls = []

        def handler(e):
            calls.append(e)

        event_bus.on(EventType.CACHE_MISS, handler)

        from semantiscan.events import emit

        emit("cache_miss", data={"key": "val"})

        assert len(calls) == 1
        event_bus.off(EventType.CACHE_MISS, handler)


# =============================================================================
# BUILDER PATTERN TESTS (§47)
# =============================================================================


class TestIndexBuilder:
    """Test IndexBuilder fluent API."""

    def test_basic_construction(self):
        """Builder should accept a path."""
        from semantiscan.builder import IndexBuilder

        builder = IndexBuilder("/tmp/test")
        assert builder._path == Path("/tmp/test")

    def test_empty_path_raises(self):
        """Empty path should raise ValueError."""
        from semantiscan.builder import IndexBuilder

        with pytest.raises(ValueError, match="must not be empty"):
            IndexBuilder("")

    def test_fluent_chaining(self):
        """All setter methods return self."""
        from semantiscan.builder import IndexBuilder

        builder = (
            IndexBuilder("/tmp/test")
            .collection("test-proj")
            .languages(["python"])
            .strategy("tree_sitter")
            .incremental(True)
            .git_aware(True)
            .batch_size(50)
            .force(True)
        )

        assert builder._collection_name == "test-proj"
        assert builder._language_filter == ["python"]
        assert builder._chunking_strategy == "tree_sitter"
        assert builder._is_incremental is True
        assert builder._is_git_aware is True
        assert builder._batch_size == 50
        assert builder._force is True

    def test_invalid_strategy_raises(self):
        """Invalid chunking strategy should raise ValueError."""
        from semantiscan.builder import IndexBuilder

        with pytest.raises(ValueError, match="Invalid chunking strategy"):
            IndexBuilder("/tmp").strategy("nonexistent")

    def test_invalid_git_mode_raises(self):
        """Invalid git mode should raise ValueError."""
        from semantiscan.builder import IndexBuilder

        with pytest.raises(ValueError, match="Invalid git mode"):
            IndexBuilder("/tmp").git_mode("nonexistent")

    def test_git_mode_implies_git_aware(self):
        """Setting git_mode should imply git_aware=True."""
        from semantiscan.builder import IndexBuilder

        builder = IndexBuilder("/tmp").git_mode("incremental")
        assert builder._is_git_aware is True
        assert builder._git_mode == "incremental"

    def test_negative_batch_size_raises(self):
        """Non-positive batch_size should raise ValueError."""
        from semantiscan.builder import IndexBuilder

        with pytest.raises(ValueError, match="must be positive"):
            IndexBuilder("/tmp").batch_size(0)

    def test_empty_collection_raises(self):
        """Empty collection name should raise ValueError."""
        from semantiscan.builder import IndexBuilder

        with pytest.raises(ValueError, match="must not be empty"):
            IndexBuilder("/tmp").collection("")

    def test_contextual_without_llm_fails_at_build(self):
        """Contextual enrichment without LLM should fail at build()."""
        from semantiscan.builder import IndexBuilder
        from semantiscan.exceptions import ConfigurationError

        builder = IndexBuilder("/tmp").contextual_enrichment(True)
        with pytest.raises(ConfigurationError, match="requires an LLM"):
            builder.build()

    def test_build_produces_prepared_index(self):
        """build() should produce a PreparedIndex."""
        from semantiscan.builder import IndexBuilder, PreparedIndex

        builder = IndexBuilder("/tmp/test").collection("proj")
        prepared = builder.build()
        assert isinstance(prepared, PreparedIndex)

    def test_prepared_index_config_immutable(self):
        """PreparedIndex config should reflect builder state."""
        from semantiscan.builder import IndexBuilder

        mock_embedder = MagicMock()
        mock_storage = MagicMock()

        builder = (
            IndexBuilder("/tmp/test")
            .collection("proj")
            .languages(["python", "rust"])
            .strategy("agnostic")
            .incremental(True)
            .batch_size(25)
            .set_embedder(mock_embedder)
            .set_storage(mock_storage)
        )

        prepared = builder.build()
        cfg = prepared.config

        assert cfg.collection_name == "proj"
        assert cfg.language_filter == ["python", "rust"]
        assert cfg.chunking_strategy == "agnostic"
        assert cfg.is_incremental is True
        assert cfg.batch_size == 25
        assert cfg.embedder is mock_embedder
        assert cfg.storage is mock_storage

    def test_on_progress_callback(self):
        """on_progress should set the callback."""
        from semantiscan.builder import IndexBuilder

        calls = []
        builder = IndexBuilder("/tmp").on_progress(lambda c, t: calls.append((c, t)))
        assert builder._progress_callback is not None

    def test_config_method_merges(self):
        """config() should merge extra config."""
        from semantiscan.builder import IndexBuilder

        builder = IndexBuilder("/tmp").config({"key1": "val1"}).config({"key2": "val2"})
        assert builder._extra_config == {"key1": "val1", "key2": "val2"}

    @pytest.mark.asyncio
    async def test_run_without_embedder_raises(self):
        """run() without embedder should raise ConfigurationError."""
        from semantiscan.builder import IndexBuilder
        from semantiscan.exceptions import ConfigurationError

        mock_storage = MagicMock()
        prepared = IndexBuilder("/tmp").collection("proj").set_storage(mock_storage).build()

        with pytest.raises(ConfigurationError, match="requires an embedder"):
            await prepared.run()

    @pytest.mark.asyncio
    async def test_run_without_storage_raises(self):
        """run() without storage should raise ConfigurationError."""
        from semantiscan.builder import IndexBuilder
        from semantiscan.exceptions import ConfigurationError

        mock_embedder = MagicMock()
        prepared = IndexBuilder("/tmp").collection("proj").set_embedder(mock_embedder).build()

        with pytest.raises(ConfigurationError, match="requires a storage"):
            await prepared.run()

    @pytest.mark.asyncio
    async def test_run_without_collection_raises(self):
        """run() without collection should raise ConfigurationError."""
        from semantiscan.builder import IndexBuilder
        from semantiscan.exceptions import ConfigurationError

        prepared = IndexBuilder("/tmp").set_embedder(MagicMock()).set_storage(MagicMock()).build()

        with pytest.raises(ConfigurationError, match="requires a collection"):
            await prepared.run()

    @pytest.mark.asyncio
    async def test_run_delegates_to_index_codebase(self):
        """run() should delegate to api.index_codebase."""
        from semantiscan.builder import IndexBuilder
        from semantiscan.models.collections import IndexStats

        mock_stats = IndexStats(
            collection="proj",
            files_processed=5,
            chunks_created=20,
            duration_seconds=1.5,
        )

        with patch("semantiscan.api.index_codebase", new_callable=AsyncMock) as mock_fn:
            mock_fn.return_value = mock_stats

            mock_embedder = MagicMock()
            mock_storage = MagicMock()

            stats = await (
                IndexBuilder("/tmp/test")
                .collection("proj")
                .strategy("tree_sitter")
                .incremental(True)
                .batch_size(25)
                .set_embedder(mock_embedder)
                .set_storage(mock_storage)
                .build()
                .run()
            )

            assert stats.files_processed == 5
            assert stats.chunks_created == 20

            # Verify the call
            mock_fn.assert_called_once()
            call_kwargs = mock_fn.call_args[1]
            assert call_kwargs["collection"] == "proj"
            assert call_kwargs["mode"] == "incremental"


# =============================================================================
# OBSERVABILITY TESTS (§66)
# =============================================================================


class TestPipelineMetrics:
    """Test PipelineMetrics dataclass."""

    def test_default_metrics_are_zero(self):
        """Fresh metrics should be all zeros."""
        from semantiscan.observability import PipelineMetrics

        m = PipelineMetrics()
        d = m.to_dict()
        assert all(v == 0 or v == 0.0 for v in d.values())

    def test_to_prometheus_format(self):
        """to_prometheus() should produce valid Prometheus exposition text."""
        from semantiscan.observability import PipelineMetrics

        m = PipelineMetrics(index_operations=3, retrieval_operations=10)
        text = m.to_prometheus()
        assert "semantiscan_index_operations_total 3" in text
        assert "semantiscan_retrieval_operations_total 10" in text


class TestMetricsCollector:
    """Test MetricsCollector event processing."""

    def test_collects_index_metrics(self):
        """MetricsCollector should increment index counters."""
        from semantiscan.events import Event, EventBus, EventType
        from semantiscan.observability import MetricsCollector

        bus = EventBus()
        collector = MetricsCollector(bus=bus)

        bus.emit(
            Event(
                event_type=EventType.INDEX_COMPLETED,
                data={"files_processed": 10, "chunks_created": 50},
                duration_ms=1000.0,
            )
        )

        m = collector.metrics
        assert m.index_operations == 1
        assert m.files_indexed == 10
        assert m.chunks_created == 50
        assert m.index_total_ms == 1000.0

        collector.detach()

    def test_collects_retrieval_metrics(self):
        """MetricsCollector should track retrieval operations."""
        from semantiscan.events import Event, EventBus, EventType
        from semantiscan.observability import MetricsCollector

        bus = EventBus()
        collector = MetricsCollector(bus=bus)

        bus.emit(
            Event(
                event_type=EventType.RETRIEVAL_COMPLETE,
                data={"result_count": 5},
                duration_ms=42.0,
            )
        )

        m = collector.metrics
        assert m.retrieval_operations == 1
        assert m.retrieval_results_total == 5
        assert m.retrieval_total_ms == 42.0

        collector.detach()

    def test_collects_cache_metrics(self):
        """MetricsCollector should track cache hits and misses."""
        from semantiscan.events import Event, EventBus, EventType
        from semantiscan.observability import MetricsCollector

        bus = EventBus()
        collector = MetricsCollector(bus=bus)

        bus.emit(Event(event_type=EventType.CACHE_HIT))
        bus.emit(Event(event_type=EventType.CACHE_HIT))
        bus.emit(Event(event_type=EventType.CACHE_MISS))

        m = collector.metrics
        assert m.retrieval_cache_hits == 2
        assert m.retrieval_cache_misses == 1

        collector.detach()

    def test_collects_error_metrics(self):
        """MetricsCollector should track errors."""
        from semantiscan.events import Event, EventBus, EventType
        from semantiscan.observability import MetricsCollector

        bus = EventBus()
        collector = MetricsCollector(bus=bus)

        bus.emit(Event(event_type=EventType.ERROR))
        bus.emit(Event(event_type=EventType.INDEX_FAILED))

        m = collector.metrics
        assert m.total_errors == 2
        assert m.index_errors == 1

        collector.detach()

    def test_reset_zeros_counters(self):
        """reset() should zero all counters."""
        from semantiscan.events import Event, EventBus, EventType
        from semantiscan.observability import MetricsCollector

        bus = EventBus()
        collector = MetricsCollector(bus=bus)

        bus.emit(
            Event(
                event_type=EventType.INDEX_COMPLETED,
                data={"files_processed": 10, "chunks_created": 50},
            )
        )

        collector.reset()
        m = collector.metrics
        assert m.index_operations == 0
        assert m.files_indexed == 0

        collector.detach()

    def test_metrics_returns_snapshot(self):
        """metrics should return a copy, not a reference."""
        from semantiscan.events import Event, EventBus, EventType
        from semantiscan.observability import MetricsCollector

        bus = EventBus()
        collector = MetricsCollector(bus=bus)

        m1 = collector.metrics
        bus.emit(
            Event(
                event_type=EventType.INDEX_COMPLETED,
                data={"files_processed": 1, "chunks_created": 5},
            )
        )
        m2 = collector.metrics

        assert m1.index_operations == 0  # snapshot not mutated
        assert m2.index_operations == 1

        collector.detach()


class TestStructuredLogHandler:
    """Test StructuredLogHandler."""

    def test_handler_logs_events(self, caplog):
        """StructuredLogHandler should produce log records."""
        from semantiscan.events import Event, EventBus, EventType
        from semantiscan.observability import StructuredLogHandler

        bus = EventBus()
        handler = StructuredLogHandler(log_level=logging.INFO)
        bus.on_all(handler)

        with caplog.at_level(logging.INFO, logger="semantiscan.observability"):
            bus.emit(
                Event(
                    event_type=EventType.RETRIEVAL_COMPLETE,
                    source="api.retrieve",
                    duration_ms=50.0,
                )
            )

        assert len(caplog.records) >= 1
        record = caplog.records[-1]
        assert "retrieval_complete" in record.message

        bus.off_all(handler)

    def test_error_events_logged_at_error_level(self, caplog):
        """ERROR events should be logged at ERROR level."""
        from semantiscan.events import Event, EventBus, EventType
        from semantiscan.observability import StructuredLogHandler

        bus = EventBus()
        handler = StructuredLogHandler()
        bus.on_all(handler)

        with caplog.at_level(logging.DEBUG, logger="semantiscan.observability"):
            bus.emit(Event(event_type=EventType.ERROR, data={"msg": "test error"}))

        error_records = [r for r in caplog.records if r.levelno >= logging.ERROR]
        assert len(error_records) >= 1

        bus.off_all(handler)


class TestEnableDisableObservability:
    """Test enable_observability/disable_observability."""

    def test_enable_returns_collector(self):
        """enable_observability should return a MetricsCollector."""
        from semantiscan import observability

        # Reset global state
        observability._global_collector = None
        observability._global_log_handler = None

        collector = observability.enable_observability()
        assert isinstance(collector, observability.MetricsCollector)

        observability.disable_observability()

    def test_enable_is_idempotent(self):
        """Calling enable twice returns the same collector."""
        from semantiscan import observability

        observability._global_collector = None
        observability._global_log_handler = None

        c1 = observability.enable_observability()
        c2 = observability.enable_observability()
        assert c1 is c2

        observability.disable_observability()

    def test_get_metrics_without_enable(self):
        """get_metrics without enable returns zero metrics."""
        from semantiscan import observability

        observability._global_collector = None
        m = observability.get_metrics()
        assert m.index_operations == 0

    def test_disable_clears_state(self):
        """disable_observability should clear global state."""
        from semantiscan import observability

        observability._global_collector = None
        observability._global_log_handler = None

        observability.enable_observability()
        observability.disable_observability()

        assert observability._global_collector is None
        assert observability._global_log_handler is None


# =============================================================================
# SHELL COMPLETION TESTS
# =============================================================================


class TestShellCompletions:
    """Test shell completion script generation."""

    def test_bash_completion_script(self):
        """Bash completion script should contain key elements."""
        from semantiscan.cli.commands.completion import _BASH_SCRIPT

        assert "_semantiscan_completion" in _BASH_SCRIPT
        assert "COMP_WORDS" in _BASH_SCRIPT
        assert "complete" in _BASH_SCRIPT

    def test_zsh_completion_script(self):
        """Zsh completion script should contain key elements."""
        from semantiscan.cli.commands.completion import _ZSH_SCRIPT

        assert "compdef" in _ZSH_SCRIPT
        assert "_semantiscan" in _ZSH_SCRIPT

    def test_fish_completion_script(self):
        """Fish completion script should contain key elements."""
        from semantiscan.cli.commands.completion import _FISH_SCRIPT

        assert "__fish_semantiscan_complete" in _FISH_SCRIPT
        assert "complete" in _FISH_SCRIPT

    def test_all_shells_available(self):
        """All three shells should be in the _SHELLS dict."""
        from semantiscan.cli.commands.completion import _SHELLS

        assert "bash" in _SHELLS
        assert "zsh" in _SHELLS
        assert "fish" in _SHELLS


class TestCompletionCLICommand:
    """Test the completion CLI command."""

    def test_completion_command_exists(self):
        """The completion command should be importable."""
        from semantiscan.cli.commands.completion import completion_command

        assert completion_command is not None
        assert completion_command.name == "completion"

    def test_completion_command_registered(self):
        """The completion command should be registered in the CLI group."""
        try:
            from semantiscan.cli import cli

            commands = cli.commands if hasattr(cli, "commands") else {}
            assert "completion" in commands
        except ImportError:
            pytest.skip("CLI dependencies not available")

    def test_completion_bash_invocation(self):
        """Invoking completion bash should output script."""
        try:
            from click.testing import CliRunner

            from semantiscan.cli.commands.completion import completion_command

            runner = CliRunner()
            result = runner.invoke(completion_command, ["bash"])
            assert result.exit_code == 0
            assert "_semantiscan_completion" in result.output
        except ImportError:
            pytest.skip("click not available")

    def test_completion_zsh_invocation(self):
        """Invoking completion zsh should output script."""
        try:
            from click.testing import CliRunner

            from semantiscan.cli.commands.completion import completion_command

            runner = CliRunner()
            result = runner.invoke(completion_command, ["zsh"])
            assert result.exit_code == 0
            assert "compdef" in result.output
        except ImportError:
            pytest.skip("click not available")

    def test_completion_fish_invocation(self):
        """Invoking completion fish should output script."""
        try:
            from click.testing import CliRunner

            from semantiscan.cli.commands.completion import completion_command

            runner = CliRunner()
            result = runner.invoke(completion_command, ["fish"])
            assert result.exit_code == 0
            assert "__fish_semantiscan_complete" in result.output
        except ImportError:
            pytest.skip("click not available")

    def test_completion_invalid_shell(self):
        """Invalid shell should produce an error."""
        try:
            from click.testing import CliRunner

            from semantiscan.cli.commands.completion import completion_command

            runner = CliRunner()
            result = runner.invoke(completion_command, ["powershell"])
            assert result.exit_code != 0
        except ImportError:
            pytest.skip("click not available")


# =============================================================================
# PACKAGE EXPORT TESTS
# =============================================================================


class TestPhase7Exports:
    """Test that Phase 7 features are properly exported."""

    def test_event_type_in_init(self):
        """EventType should be importable from semantiscan."""
        from semantiscan import EventType

        assert EventType.CHUNK_CREATED is not None

    def test_event_in_init(self):
        """Event should be importable from semantiscan."""
        from semantiscan import Event

        assert Event is not None

    def test_on_event_in_init(self):
        """on_event should be importable from semantiscan."""
        from semantiscan import on_event

        assert callable(on_event)

    def test_emit_in_init(self):
        """emit should be importable from semantiscan."""
        from semantiscan import emit

        assert callable(emit)

    def test_event_bus_in_init(self):
        """event_bus should be importable from semantiscan."""
        from semantiscan import event_bus

        assert event_bus is not None

    def test_index_builder_in_init(self):
        """IndexBuilder should be importable from semantiscan."""
        from semantiscan import IndexBuilder

        assert IndexBuilder is not None

    def test_all_new_exports_in_dunder_all(self):
        """All new exports should be listed in __all__."""
        import semantiscan

        expected = [
            "IndexBuilder",
            "EventType",
            "Event",
            "on_event",
            "emit",
            "event_bus",
        ]

        for name in expected:
            assert name in semantiscan.__all__, f"{name} missing from __all__"


# =============================================================================
# API EVENT INTEGRATION TESTS
# =============================================================================


class TestAPIEventEmission:
    """Test that api.py functions emit events."""

    @pytest.mark.asyncio
    async def test_create_collection_emits_event(self):
        """create_collection should emit COLLECTION_CREATED."""
        from semantiscan.api import create_collection
        from semantiscan.events import EventType, event_bus

        events = []
        handler = lambda e: events.append(e)
        event_bus.on(EventType.COLLECTION_CREATED, handler)

        mock_storage = AsyncMock()
        await create_collection("test-col", storage=mock_storage)

        assert len(events) == 1
        assert events[0].data["name"] == "test-col"

        event_bus.off(EventType.COLLECTION_CREATED, handler)

    @pytest.mark.asyncio
    async def test_delete_collection_emits_event(self):
        """delete_collection should emit COLLECTION_DELETED."""
        from semantiscan.api import delete_collection
        from semantiscan.events import EventType, event_bus

        events = []
        handler = lambda e: events.append(e)
        event_bus.on(EventType.COLLECTION_DELETED, handler)

        mock_storage = AsyncMock()
        await delete_collection("test-col", storage=mock_storage)

        assert len(events) == 1
        assert events[0].data["name"] == "test-col"

        event_bus.off(EventType.COLLECTION_DELETED, handler)

    @pytest.mark.asyncio
    async def test_retrieve_emits_events(self):
        """retrieve should emit RETRIEVAL_STARTED and RETRIEVAL_COMPLETE."""
        from semantiscan.api import retrieve
        from semantiscan.events import EventType, event_bus

        events = []
        handler = lambda e: events.append(e)
        event_bus.on(EventType.RETRIEVAL_STARTED, handler)
        event_bus.on(EventType.RETRIEVAL_COMPLETE, handler)

        mock_storage = AsyncMock()
        mock_embedder = AsyncMock()
        mock_embedder.embed = AsyncMock(return_value=[[0.1] * 384])
        mock_embedder.dimension = 384

        mock_storage.query = AsyncMock(
            return_value=[{"id": "1", "document": "test content", "metadata": {}, "score": 0.9}]
        )

        await retrieve(
            "test query",
            collection="test-col",
            storage=mock_storage,
            embedder=mock_embedder,
        )

        event_types = [e.event_type for e in events]
        assert EventType.RETRIEVAL_STARTED in event_types
        assert EventType.RETRIEVAL_COMPLETE in event_types

        event_bus.off(EventType.RETRIEVAL_STARTED, handler)
        event_bus.off(EventType.RETRIEVAL_COMPLETE, handler)
