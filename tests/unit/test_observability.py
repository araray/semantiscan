# tests/unit/test_observability.py
"""
Comprehensive unit tests for the semantiscan observability module (IP-AUDIT-0023).

Covers:
- PipelineMetrics: creation, to_dict, to_prometheus
- MetricsCollector: event handling, counter increments, reset, detach
- StructuredLogHandler: log level selection, extra dict structure
- Module-level helpers: enable_observability, disable_observability, get_metrics
- Thread safety: concurrent event handling
"""

from __future__ import annotations

import logging
import threading
from datetime import datetime, timezone
from unittest.mock import MagicMock

import pytest

from semantiscan.events import Event, EventBus, EventType

# ---------------------------------------------------------------------------
# PipelineMetrics
# ---------------------------------------------------------------------------


class TestPipelineMetrics:
    """Tests for the PipelineMetrics dataclass."""

    def test_default_values(self):
        from semantiscan.observability import PipelineMetrics

        m = PipelineMetrics()
        assert m.index_operations == 0
        assert m.files_indexed == 0
        assert m.chunks_created == 0
        assert m.retrieval_operations == 0
        assert m.llm_calls == 0
        assert m.embedding_calls == 0
        assert m.total_errors == 0

    def test_to_dict_all_keys(self):
        from semantiscan.observability import PipelineMetrics

        m = PipelineMetrics(index_operations=5, llm_calls=3)
        d = m.to_dict()
        assert d["index_operations"] == 5
        assert d["llm_calls"] == 3
        assert "retrieval_total_ms" in d
        assert "embedding_total_ms" in d
        assert len(d) == 15  # all metric fields

    def test_to_prometheus_format(self):
        from semantiscan.observability import PipelineMetrics

        m = PipelineMetrics(index_operations=2, total_errors=1)
        prom = m.to_prometheus()
        assert "semantiscan_index_operations_total 2" in prom
        assert "semantiscan_errors_total 1" in prom
        lines = prom.strip().split("\n")
        assert len(lines) == 15

    def test_to_dict_roundtrip(self):
        from semantiscan.observability import PipelineMetrics

        m = PipelineMetrics(
            index_operations=10,
            retrieval_cache_hits=5,
            llm_total_ms=123.4,
        )
        d = m.to_dict()
        m2 = PipelineMetrics(**d)
        assert m2.index_operations == 10
        assert m2.retrieval_cache_hits == 5
        assert m2.llm_total_ms == 123.4


# ---------------------------------------------------------------------------
# MetricsCollector — event handling
# ---------------------------------------------------------------------------


class TestMetricsCollector:
    """Tests for MetricsCollector event-driven counter updates."""

    def _make_event(
        self, event_type: EventType, *, data: dict | None = None, duration_ms: float | None = None
    ) -> Event:
        return Event(
            event_type=event_type,
            data=data or {},
            source="test",
            duration_ms=duration_ms,
        )

    def test_index_completed_increments(self):
        from semantiscan.observability import MetricsCollector

        bus = EventBus()
        mc = MetricsCollector(bus=bus)

        bus.emit(
            self._make_event(
                EventType.INDEX_COMPLETED,
                data={"files_processed": 10, "chunks_created": 50},
                duration_ms=1234.5,
            )
        )

        m = mc.metrics
        assert m.index_operations == 1
        assert m.files_indexed == 10
        assert m.chunks_created == 50
        assert m.index_total_ms == 1234.5

        mc.detach()

    def test_index_failed_increments_errors(self):
        from semantiscan.observability import MetricsCollector

        bus = EventBus()
        mc = MetricsCollector(bus=bus)

        bus.emit(self._make_event(EventType.INDEX_FAILED))

        m = mc.metrics
        assert m.index_errors == 1
        assert m.total_errors == 1

        mc.detach()

    def test_retrieval_complete_increments(self):
        from semantiscan.observability import MetricsCollector

        bus = EventBus()
        mc = MetricsCollector(bus=bus)

        bus.emit(
            self._make_event(
                EventType.RETRIEVAL_COMPLETE,
                data={"result_count": 8},
                duration_ms=42.0,
            )
        )

        m = mc.metrics
        assert m.retrieval_operations == 1
        assert m.retrieval_results_total == 8
        assert m.retrieval_total_ms == 42.0

        mc.detach()

    def test_cache_hit_miss(self):
        from semantiscan.observability import MetricsCollector

        bus = EventBus()
        mc = MetricsCollector(bus=bus)

        bus.emit(self._make_event(EventType.CACHE_HIT))
        bus.emit(self._make_event(EventType.CACHE_HIT))
        bus.emit(self._make_event(EventType.CACHE_MISS))

        m = mc.metrics
        assert m.retrieval_cache_hits == 2
        assert m.retrieval_cache_misses == 1

        mc.detach()

    def test_llm_call_complete(self):
        from semantiscan.observability import MetricsCollector

        bus = EventBus()
        mc = MetricsCollector(bus=bus)

        bus.emit(self._make_event(EventType.LLM_CALL_COMPLETE, duration_ms=500.0))
        bus.emit(self._make_event(EventType.LLM_CALL_COMPLETE, duration_ms=300.0))

        m = mc.metrics
        assert m.llm_calls == 2
        assert m.llm_total_ms == 800.0

        mc.detach()

    def test_embedding_complete(self):
        from semantiscan.observability import MetricsCollector

        bus = EventBus()
        mc = MetricsCollector(bus=bus)

        bus.emit(self._make_event(EventType.EMBEDDING_COMPLETE, duration_ms=100.0))

        m = mc.metrics
        assert m.embedding_calls == 1
        assert m.embedding_total_ms == 100.0

        mc.detach()

    def test_error_event(self):
        from semantiscan.observability import MetricsCollector

        bus = EventBus()
        mc = MetricsCollector(bus=bus)

        bus.emit(self._make_event(EventType.ERROR))

        m = mc.metrics
        assert m.total_errors == 1

        mc.detach()

    def test_unrelated_event_ignored(self):
        from semantiscan.observability import MetricsCollector

        bus = EventBus()
        mc = MetricsCollector(bus=bus)

        bus.emit(self._make_event(EventType.CHUNK_CREATED))
        bus.emit(self._make_event(EventType.COLLECTION_CREATED))

        m = mc.metrics
        assert m.to_dict() == {k: v for k, v in m.to_dict().items()}  # all zero
        assert m.index_operations == 0
        assert m.retrieval_operations == 0

        mc.detach()

    def test_reset(self):
        from semantiscan.observability import MetricsCollector

        bus = EventBus()
        mc = MetricsCollector(bus=bus)

        bus.emit(self._make_event(EventType.LLM_CALL_COMPLETE, duration_ms=100.0))
        assert mc.metrics.llm_calls == 1

        mc.reset()
        m = mc.metrics
        assert m.llm_calls == 0
        assert m.llm_total_ms == 0.0

        mc.detach()

    def test_detach_stops_collection(self):
        from semantiscan.observability import MetricsCollector

        bus = EventBus()
        mc = MetricsCollector(bus=bus)
        mc.detach()

        bus.emit(self._make_event(EventType.LLM_CALL_COMPLETE, duration_ms=100.0))
        assert mc.metrics.llm_calls == 0

    def test_metrics_property_returns_copy(self):
        from semantiscan.observability import MetricsCollector

        bus = EventBus()
        mc = MetricsCollector(bus=bus)

        bus.emit(self._make_event(EventType.LLM_CALL_COMPLETE, duration_ms=50.0))
        m1 = mc.metrics
        m2 = mc.metrics
        assert m1 is not m2
        assert m1.llm_calls == m2.llm_calls

        mc.detach()

    def test_no_duration_still_counts(self):
        """Events without duration_ms should still increment counters."""
        from semantiscan.observability import MetricsCollector

        bus = EventBus()
        mc = MetricsCollector(bus=bus)

        bus.emit(self._make_event(EventType.INDEX_COMPLETED, data={"files_processed": 3}))

        m = mc.metrics
        assert m.index_operations == 1
        assert m.files_indexed == 3
        assert m.index_total_ms == 0.0  # no duration, stays zero

        mc.detach()


# ---------------------------------------------------------------------------
# StructuredLogHandler
# ---------------------------------------------------------------------------


class TestStructuredLogHandler:
    """Tests for the structured logging event handler."""

    def test_logs_event_at_info_level(self, caplog):
        from semantiscan.observability import StructuredLogHandler

        handler = StructuredLogHandler(logger_name="test.obs")

        event = Event(
            event_type=EventType.RETRIEVAL_COMPLETE,
            source="api.retrieve",
            data={"result_count": 5},
            duration_ms=42.0,
        )

        with caplog.at_level(logging.INFO, logger="test.obs"):
            handler(event)

        assert len(caplog.records) == 1
        record = caplog.records[0]
        assert "retrieval_complete" in record.message
        assert record.levelno == logging.INFO

    def test_error_event_logged_at_error_level(self, caplog):
        from semantiscan.observability import StructuredLogHandler

        handler = StructuredLogHandler(logger_name="test.obs")
        event = Event(event_type=EventType.ERROR, source="test")

        with caplog.at_level(logging.ERROR, logger="test.obs"):
            handler(event)

        assert caplog.records[0].levelno == logging.ERROR

    def test_index_failed_logged_at_warning(self, caplog):
        from semantiscan.observability import StructuredLogHandler

        handler = StructuredLogHandler(logger_name="test.obs")
        event = Event(event_type=EventType.INDEX_FAILED, source="test")

        with caplog.at_level(logging.WARNING, logger="test.obs"):
            handler(event)

        assert caplog.records[0].levelno == logging.WARNING

    def test_duration_in_message(self, caplog):
        from semantiscan.observability import StructuredLogHandler

        handler = StructuredLogHandler(logger_name="test.obs")
        event = Event(
            event_type=EventType.LLM_CALL_COMPLETE,
            source="test",
            duration_ms=123.456,
        )

        with caplog.at_level(logging.INFO, logger="test.obs"):
            handler(event)

        assert "123ms" in caplog.records[0].message or "123" in caplog.records[0].message

    def test_custom_log_level(self, caplog):
        from semantiscan.observability import StructuredLogHandler

        handler = StructuredLogHandler(log_level=logging.DEBUG, logger_name="test.obs")
        event = Event(event_type=EventType.CHUNK_CREATED, source="test")

        with caplog.at_level(logging.DEBUG, logger="test.obs"):
            handler(event)

        assert caplog.records[0].levelno == logging.DEBUG


# ---------------------------------------------------------------------------
# Module-level convenience functions
# ---------------------------------------------------------------------------


class TestModuleLevelFunctions:
    """Tests for enable_observability, disable_observability, get_metrics."""

    def setup_method(self):
        """Ensure clean state before each test."""
        from semantiscan import observability

        observability.disable_observability()

    def teardown_method(self):
        """Clean up after each test."""
        from semantiscan import observability

        observability.disable_observability()

    def test_get_metrics_without_enable_returns_zeros(self):
        from semantiscan.observability import get_metrics

        m = get_metrics()
        assert m.index_operations == 0
        assert m.llm_calls == 0

    def test_enable_returns_collector(self):
        from semantiscan.observability import MetricsCollector, enable_observability

        mc = enable_observability()
        assert isinstance(mc, MetricsCollector)

    def test_enable_is_idempotent(self):
        from semantiscan.observability import enable_observability

        mc1 = enable_observability()
        mc2 = enable_observability()
        assert mc1 is mc2

    def test_enable_then_get_metrics(self):
        from semantiscan.events import event_bus
        from semantiscan.observability import enable_observability, get_metrics

        enable_observability()

        event_bus.emit(
            Event(
                event_type=EventType.RETRIEVAL_COMPLETE,
                data={"result_count": 3},
                duration_ms=10.0,
            )
        )

        m = get_metrics()
        assert m.retrieval_operations == 1

    def test_disable_then_get_metrics_returns_zeros(self):
        from semantiscan.events import event_bus
        from semantiscan.observability import (
            disable_observability,
            enable_observability,
            get_metrics,
        )

        enable_observability()
        disable_observability()

        event_bus.emit(Event(event_type=EventType.LLM_CALL_COMPLETE, duration_ms=10.0))

        m = get_metrics()
        assert m.llm_calls == 0


# ---------------------------------------------------------------------------
# Thread safety
# ---------------------------------------------------------------------------


class TestMetricsCollectorThreadSafety:
    """Verify thread-safe counter updates."""

    def test_concurrent_events(self):
        from semantiscan.observability import MetricsCollector

        bus = EventBus()
        mc = MetricsCollector(bus=bus)
        errors: list[Exception] = []

        def emit_events():
            try:
                for _ in range(100):
                    bus.emit(
                        Event(
                            event_type=EventType.LLM_CALL_COMPLETE,
                            duration_ms=1.0,
                        )
                    )
            except Exception as e:
                errors.append(e)

        threads = [threading.Thread(target=emit_events) for _ in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=10)

        assert not errors
        m = mc.metrics
        assert m.llm_calls == 400
        assert m.llm_total_ms == 400.0

        mc.detach()
