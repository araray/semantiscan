# tests/unit/test_events.py
"""
Comprehensive unit tests for the semantiscan event system (IP-AUDIT-0021).

Covers:
- EventType: string enum values, completeness, uniqueness
- Event: dataclass creation, to_dict serialization, frozen immutability
- EventBus: registration (on, on_all), removal (off, off_all), emit dispatch
- EventBus: async handler support
- EventBus: handler error isolation (exception in handler doesn't crash emit)
- EventBus: enabled flag disables dispatch
- EventBus: handler_count, clear
- Module-level singleton: event_bus
- on_event decorator: registration on global bus
- emit() convenience function
- Thread safety: concurrent emit + register
"""

from __future__ import annotations

import asyncio
import sys
import threading
from datetime import UTC, datetime
from unittest.mock import MagicMock

import pytest

# ---------------------------------------------------------------------------
# EventType
# ---------------------------------------------------------------------------


class TestEventType:
    """Tests for the EventType string enum."""

    def test_event_types_are_strings(self):
        from semantiscan.events import EventType

        for member in EventType:
            assert isinstance(member.value, str)
            assert member.value == member.value.lower()

    def test_all_values_unique(self):
        from semantiscan.events import EventType

        values = [e.value for e in EventType]
        assert len(values) == len(set(values)), "Duplicate EventType values found"

    def test_core_event_types_exist(self):
        """Verify key event types required by other modules."""
        from semantiscan.events import EventType

        required = [
            "CHUNK_CREATED",
            "INDEX_STARTED",
            "INDEX_COMPLETED",
            "RETRIEVAL_STARTED",
            "RETRIEVAL_COMPLETE",
            "LLM_CALL_STARTED",
            "LLM_CALL_COMPLETE",
            "ERROR",
            "PIPELINE_STARTED",
            "PIPELINE_COMPLETE",
        ]
        for name in required:
            assert hasattr(EventType, name), f"Missing EventType.{name}"

    def test_event_type_from_string(self):
        from semantiscan.events import EventType

        assert EventType("chunk_created") == EventType.CHUNK_CREATED

    def test_event_type_invalid_string_raises(self):
        from semantiscan.events import EventType

        with pytest.raises(ValueError):
            EventType("nonexistent_event_type")


# ---------------------------------------------------------------------------
# Event dataclass
# ---------------------------------------------------------------------------


class TestEvent:
    """Tests for the Event dataclass."""

    def test_creation_with_defaults(self):
        from semantiscan.events import Event, EventType

        event = Event(event_type=EventType.CHUNK_CREATED)
        assert event.event_type == EventType.CHUNK_CREATED
        assert isinstance(event.timestamp, datetime)
        assert event.data == {}
        assert event.source == ""
        assert event.duration_ms is None

    def test_creation_with_all_fields(self):
        from semantiscan.events import Event, EventType

        ts = datetime(2025, 6, 15, 12, 0, 0, tzinfo=UTC)
        event = Event(
            event_type=EventType.RETRIEVAL_COMPLETE,
            timestamp=ts,
            data={"result_count": 5, "strategy": "dense"},
            source="api.retrieve",
            duration_ms=42.5,
        )
        assert event.event_type == EventType.RETRIEVAL_COMPLETE
        assert event.timestamp == ts
        assert event.data["result_count"] == 5
        assert event.source == "api.retrieve"
        assert event.duration_ms == 42.5

    def test_frozen_immutability(self):
        from semantiscan.events import Event, EventType

        event = Event(event_type=EventType.ERROR)
        with pytest.raises(AttributeError):
            event.source = "modified"  # type: ignore[misc]

    def test_to_dict(self):
        from semantiscan.events import Event, EventType

        ts = datetime(2025, 1, 1, 0, 0, 0, tzinfo=UTC)
        event = Event(
            event_type=EventType.INDEX_STARTED,
            timestamp=ts,
            data={"collection": "test"},
            source="manager",
            duration_ms=100.0,
        )
        d = event.to_dict()
        assert d["event_type"] == "index_started"
        assert d["timestamp"] == ts.isoformat()
        assert d["data"] == {"collection": "test"}
        assert d["source"] == "manager"
        assert d["duration_ms"] == 100.0

    def test_to_dict_none_duration(self):
        from semantiscan.events import Event, EventType

        event = Event(event_type=EventType.CHUNK_CREATED)
        d = event.to_dict()
        assert d["duration_ms"] is None

    def test_timestamp_is_utc(self):
        from semantiscan.events import Event, EventType

        event = Event(event_type=EventType.CHUNK_CREATED)
        assert event.timestamp.tzinfo is not None


# ---------------------------------------------------------------------------
# EventBus — registration and emission
# ---------------------------------------------------------------------------


class TestEventBus:
    """Tests for EventBus core functionality."""

    def test_on_registers_handler(self):
        from semantiscan.events import EventBus, EventType

        bus = EventBus()
        handler = MagicMock()
        bus.on(EventType.CHUNK_CREATED, handler)
        assert bus.handler_count(EventType.CHUNK_CREATED) == 1

    def test_on_with_string_event_type(self):
        from semantiscan.events import EventBus, EventType

        bus = EventBus()
        handler = MagicMock()
        bus.on("chunk_created", handler)
        assert bus.handler_count(EventType.CHUNK_CREATED) == 1

    def test_emit_dispatches_to_handler(self):
        from semantiscan.events import Event, EventBus, EventType

        bus = EventBus()
        handler = MagicMock()
        bus.on(EventType.CHUNK_CREATED, handler)

        event = Event(event_type=EventType.CHUNK_CREATED, data={"id": "c1"})
        bus.emit(event)

        handler.assert_called_once_with(event)

    def test_emit_only_dispatches_matching_type(self):
        from semantiscan.events import Event, EventBus, EventType

        bus = EventBus()
        chunk_handler = MagicMock()
        index_handler = MagicMock()
        bus.on(EventType.CHUNK_CREATED, chunk_handler)
        bus.on(EventType.INDEX_STARTED, index_handler)

        event = Event(event_type=EventType.CHUNK_CREATED)
        bus.emit(event)

        chunk_handler.assert_called_once()
        index_handler.assert_not_called()

    def test_multiple_handlers_for_same_type(self):
        from semantiscan.events import Event, EventBus, EventType

        bus = EventBus()
        h1, h2, h3 = MagicMock(), MagicMock(), MagicMock()
        bus.on(EventType.ERROR, h1)
        bus.on(EventType.ERROR, h2)
        bus.on(EventType.ERROR, h3)

        event = Event(event_type=EventType.ERROR)
        bus.emit(event)

        h1.assert_called_once_with(event)
        h2.assert_called_once_with(event)
        h3.assert_called_once_with(event)

    def test_on_all_receives_every_event(self):
        from semantiscan.events import Event, EventBus, EventType

        bus = EventBus()
        handler = MagicMock()
        bus.on_all(handler)

        e1 = Event(event_type=EventType.CHUNK_CREATED)
        e2 = Event(event_type=EventType.INDEX_STARTED)
        bus.emit(e1)
        bus.emit(e2)

        assert handler.call_count == 2
        handler.assert_any_call(e1)
        handler.assert_any_call(e2)

    def test_off_removes_handler(self):
        from semantiscan.events import Event, EventBus, EventType

        bus = EventBus()
        handler = MagicMock()
        bus.on(EventType.CHUNK_CREATED, handler)
        bus.off(EventType.CHUNK_CREATED, handler)

        bus.emit(Event(event_type=EventType.CHUNK_CREATED))
        handler.assert_not_called()

    def test_off_safe_when_not_registered(self):
        from semantiscan.events import EventBus, EventType

        bus = EventBus()
        handler = MagicMock()
        # Should not raise
        bus.off(EventType.CHUNK_CREATED, handler)

    def test_off_with_string_event_type(self):
        from semantiscan.events import Event, EventBus, EventType

        bus = EventBus()
        handler = MagicMock()
        bus.on(EventType.CHUNK_CREATED, handler)
        bus.off("chunk_created", handler)

        bus.emit(Event(event_type=EventType.CHUNK_CREATED))
        handler.assert_not_called()

    def test_off_all_removes_global_handler(self):
        from semantiscan.events import Event, EventBus, EventType

        bus = EventBus()
        handler = MagicMock()
        bus.on_all(handler)
        bus.off_all(handler)

        bus.emit(Event(event_type=EventType.CHUNK_CREATED))
        handler.assert_not_called()

    def test_off_all_safe_when_not_registered(self):
        from semantiscan.events import EventBus

        bus = EventBus()
        # Should not raise
        bus.off_all(MagicMock())


# ---------------------------------------------------------------------------
# EventBus — enabled flag
# ---------------------------------------------------------------------------


class TestEventBusEnabled:
    """Tests for the enabled/disabled master switch."""

    def test_disabled_bus_does_not_dispatch(self):
        from semantiscan.events import Event, EventBus, EventType

        bus = EventBus(enabled=False)
        handler = MagicMock()
        bus.on(EventType.CHUNK_CREATED, handler)

        bus.emit(Event(event_type=EventType.CHUNK_CREATED))
        handler.assert_not_called()

    def test_toggling_enabled(self):
        from semantiscan.events import Event, EventBus, EventType

        bus = EventBus(enabled=True)
        handler = MagicMock()
        bus.on(EventType.CHUNK_CREATED, handler)

        bus.enabled = False
        bus.emit(Event(event_type=EventType.CHUNK_CREATED))
        handler.assert_not_called()

        bus.enabled = True
        bus.emit(Event(event_type=EventType.CHUNK_CREATED))
        handler.assert_called_once()


# ---------------------------------------------------------------------------
# EventBus — handler error isolation
# ---------------------------------------------------------------------------


class TestEventBusErrorIsolation:
    """Tests that handler exceptions don't crash the event bus."""

    def test_handler_exception_does_not_propagate(self):
        from semantiscan.events import Event, EventBus, EventType

        bus = EventBus()

        def bad_handler(event):
            raise ValueError("Handler exploded")

        good_handler = MagicMock()

        bus.on(EventType.ERROR, bad_handler)
        bus.on(EventType.ERROR, good_handler)

        # Should not raise
        bus.emit(Event(event_type=EventType.ERROR))

        # Good handler still called despite bad handler raising
        good_handler.assert_called_once()

    def test_global_handler_exception_does_not_propagate(self):
        from semantiscan.events import Event, EventBus, EventType

        bus = EventBus()

        def bad_global(event):
            raise RuntimeError("Global handler exploded")

        typed_handler = MagicMock()

        bus.on_all(bad_global)
        bus.on(EventType.CHUNK_CREATED, typed_handler)

        bus.emit(Event(event_type=EventType.CHUNK_CREATED))
        typed_handler.assert_called_once()


# ---------------------------------------------------------------------------
# EventBus — async handlers
# ---------------------------------------------------------------------------


class TestEventBusAsync:
    """Tests for async handler support."""

    async def test_async_handler_called(self):
        from semantiscan.events import Event, EventBus, EventType

        bus = EventBus()
        received = []

        async def async_handler(event):
            received.append(event)

        bus.on(EventType.CHUNK_CREATED, async_handler)
        event = Event(event_type=EventType.CHUNK_CREATED, data={"id": "async_test"})
        bus.emit(event)

        # Allow task to complete
        await asyncio.sleep(0.05)
        assert len(received) == 1
        assert received[0].data["id"] == "async_test"

    async def test_async_handler_exception_isolated(self):
        from semantiscan.events import Event, EventBus, EventType

        bus = EventBus()

        async def bad_async(event):
            raise RuntimeError("Async handler failed")

        sync_handler = MagicMock()
        bus.on(EventType.ERROR, bad_async)
        bus.on(EventType.ERROR, sync_handler)

        # Should not raise
        bus.emit(Event(event_type=EventType.ERROR))
        sync_handler.assert_called_once()


# ---------------------------------------------------------------------------
# EventBus — introspection (handler_count, clear)
# ---------------------------------------------------------------------------


class TestEventBusIntrospection:
    """Tests for handler_count and clear."""

    def test_handler_count_typed(self):
        from semantiscan.events import EventBus, EventType

        bus = EventBus()
        bus.on(EventType.CHUNK_CREATED, MagicMock())
        bus.on(EventType.CHUNK_CREATED, MagicMock())
        bus.on(EventType.INDEX_STARTED, MagicMock())

        assert bus.handler_count(EventType.CHUNK_CREATED) == 2
        assert bus.handler_count(EventType.INDEX_STARTED) == 1
        assert bus.handler_count(EventType.ERROR) == 0

    def test_handler_count_total(self):
        from semantiscan.events import EventBus, EventType

        bus = EventBus()
        bus.on(EventType.CHUNK_CREATED, MagicMock())
        bus.on(EventType.INDEX_STARTED, MagicMock())
        bus.on_all(MagicMock())

        assert bus.handler_count() == 3  # 2 typed + 1 global

    def test_clear_removes_all(self):
        from semantiscan.events import EventBus, EventType

        bus = EventBus()
        bus.on(EventType.CHUNK_CREATED, MagicMock())
        bus.on(EventType.INDEX_STARTED, MagicMock())
        bus.on_all(MagicMock())

        bus.clear()
        assert bus.handler_count() == 0

    def test_clear_then_emit_is_noop(self):
        from semantiscan.events import Event, EventBus, EventType

        bus = EventBus()
        handler = MagicMock()
        bus.on(EventType.CHUNK_CREATED, handler)
        bus.clear()

        bus.emit(Event(event_type=EventType.CHUNK_CREATED))
        handler.assert_not_called()


# ---------------------------------------------------------------------------
# Module-level singleton
# ---------------------------------------------------------------------------


class TestModuleSingleton:
    """Tests for the global event_bus instance."""

    def test_event_bus_exists(self):
        from semantiscan.events import event_bus

        assert event_bus is not None

    def test_event_bus_is_eventbus_instance(self):
        from semantiscan.events import EventBus, event_bus

        assert isinstance(event_bus, EventBus)

    def test_event_bus_enabled_by_default(self):
        from semantiscan.events import event_bus

        assert event_bus.enabled is True


# ---------------------------------------------------------------------------
# on_event decorator
# ---------------------------------------------------------------------------


class TestOnEventDecorator:
    """Tests for the @on_event decorator."""

    def test_on_event_registers_function(self):
        from semantiscan.events import EventType, event_bus, on_event

        initial_count = event_bus.handler_count(EventType.CACHE_HIT)

        @on_event(EventType.CACHE_HIT)
        def my_handler(event):
            pass

        assert event_bus.handler_count(EventType.CACHE_HIT) == initial_count + 1

        # Clean up to avoid global state pollution
        event_bus.off(EventType.CACHE_HIT, my_handler)

    def test_on_event_with_string_type(self):
        from semantiscan.events import EventType, event_bus, on_event

        initial_count = event_bus.handler_count(EventType.CACHE_MISS)

        @on_event("cache_miss")
        def my_handler(event):
            pass

        assert event_bus.handler_count(EventType.CACHE_MISS) == initial_count + 1

        event_bus.off(EventType.CACHE_MISS, my_handler)

    def test_on_event_returns_original_function(self):
        from semantiscan.events import EventType, event_bus, on_event

        @on_event(EventType.CACHE_HIT)
        def my_handler(event):
            return "original"

        assert my_handler.__name__ == "my_handler"
        event_bus.off(EventType.CACHE_HIT, my_handler)


# ---------------------------------------------------------------------------
# emit() convenience function
# ---------------------------------------------------------------------------


class TestEmitConvenience:
    """Tests for the module-level emit() helper."""

    def test_emit_dispatches(self):
        from semantiscan.events import EventType, emit, event_bus

        handler = MagicMock()
        event_bus.on(EventType.EMBEDDING_STARTED, handler)

        try:
            emit(EventType.EMBEDDING_STARTED, data={"model": "test"})
            handler.assert_called_once()
            event = handler.call_args[0][0]
            assert event.event_type == EventType.EMBEDDING_STARTED
            assert event.data["model"] == "test"
        finally:
            event_bus.off(EventType.EMBEDDING_STARTED, handler)

    def test_emit_with_string_type(self):
        from semantiscan.events import EventType, emit, event_bus

        handler = MagicMock()
        event_bus.on(EventType.EMBEDDING_COMPLETE, handler)

        try:
            emit("embedding_complete", source="test_suite")
            handler.assert_called_once()
            event = handler.call_args[0][0]
            assert event.source == "test_suite"
        finally:
            event_bus.off(EventType.EMBEDDING_COMPLETE, handler)

    def test_emit_with_duration(self):
        from semantiscan.events import EventType, emit, event_bus

        handler = MagicMock()
        event_bus.on(EventType.RETRIEVAL_COMPLETE, handler)

        try:
            emit(EventType.RETRIEVAL_COMPLETE, duration_ms=42.5)
            event = handler.call_args[0][0]
            assert event.duration_ms == 42.5
        finally:
            event_bus.off(EventType.RETRIEVAL_COMPLETE, handler)

    def test_emit_invalid_string_raises(self):
        from semantiscan.events import emit

        with pytest.raises(ValueError):
            emit("totally_invalid_type")


# ---------------------------------------------------------------------------
# Thread safety
# ---------------------------------------------------------------------------


class TestEventBusThreadSafety:
    """Tests for thread-safe operation."""

    def test_concurrent_emit_and_register(self):
        from semantiscan.events import Event, EventBus, EventType

        bus = EventBus()
        call_count = {"value": 0}
        lock = threading.Lock()

        def counting_handler(event):
            with lock:
                call_count["value"] += 1

        bus.on(EventType.CHUNK_CREATED, counting_handler)

        errors: list[Exception] = []

        def emit_loop():
            try:
                for _ in range(50):
                    bus.emit(Event(event_type=EventType.CHUNK_CREATED))
            except Exception as e:
                errors.append(e)

        def register_loop():
            try:
                for _ in range(50):
                    h = MagicMock()
                    bus.on(EventType.INDEX_STARTED, h)
            except Exception as e:
                errors.append(e)

        t1 = threading.Thread(target=emit_loop)
        t2 = threading.Thread(target=register_loop)
        t1.start()
        t2.start()
        t1.join(timeout=5)
        t2.join(timeout=5)

        assert not errors, f"Thread safety violation: {errors}"
        assert call_count["value"] == 50


# ---------------------------------------------------------------------------
# Shared event spine forwarding (llmcore, plan S-3)
# ---------------------------------------------------------------------------


class TestSharedEventSpineForwarding:
    """Tests for additive forwarding onto the llmcore shared event spine."""

    def test_emitted_event_forwarded_as_unified_event_with_correlation_id(self):
        shared_events = pytest.importorskip("llmcore.shared_events")

        from semantiscan.events import Event, EventBus, EventType

        received: list[shared_events.UnifiedEvent] = []
        sink = received.append
        shared_events.register_sink(sink)
        try:
            bus = EventBus()
            with shared_events.correlation_context() as cid:
                bus.emit(
                    Event(
                        event_type=EventType.RETRIEVAL_COMPLETE,
                        data={"result_count": 3},
                        source="api.retrieve",
                        duration_ms=12.5,
                    )
                )

            assert len(received) == 1
            uev = received[0]
            assert isinstance(uev, shared_events.UnifiedEvent)
            assert uev.source == "semantiscan"
            assert uev.type == "retrieval_complete"
            assert uev.correlation_id == cid
            assert uev.payload["data"] == {"result_count": 3}
            assert uev.payload["source"] == "api.retrieve"
            assert uev.payload["duration_ms"] == 12.5
        finally:
            shared_events.unregister_sink(sink)

    def test_forwarded_without_correlation_context_has_none_id(self):
        shared_events = pytest.importorskip("llmcore.shared_events")

        from semantiscan.events import Event, EventBus, EventType

        received: list[shared_events.UnifiedEvent] = []
        sink = received.append
        shared_events.register_sink(sink)
        try:
            EventBus().emit(Event(event_type=EventType.CACHE_HIT))
            assert len(received) == 1
            assert received[0].correlation_id is None
        finally:
            shared_events.unregister_sink(sink)

    def test_module_level_emit_helper_is_forwarded(self):
        shared_events = pytest.importorskip("llmcore.shared_events")

        from semantiscan.events import EventType, emit

        received: list[shared_events.UnifiedEvent] = []
        sink = received.append
        shared_events.register_sink(sink)
        try:
            with shared_events.correlation_context("corr-fixed") as cid:
                emit(EventType.INDEX_STARTED, data={"collection": "c"}, source="mgr")
            assert len(received) == 1
            assert received[0].correlation_id == cid == "corr-fixed"
            assert received[0].type == "index_started"
        finally:
            shared_events.unregister_sink(sink)

    def test_disabled_bus_does_not_forward(self):
        shared_events = pytest.importorskip("llmcore.shared_events")

        from semantiscan.events import Event, EventBus, EventType

        received: list[shared_events.UnifiedEvent] = []
        sink = received.append
        shared_events.register_sink(sink)
        try:
            EventBus(enabled=False).emit(Event(event_type=EventType.CHUNK_CREATED))
            assert received == []
        finally:
            shared_events.unregister_sink(sink)

    def test_emit_still_works_without_llmcore(self, monkeypatch):
        import semantiscan.events as events_mod

        # Force the lazy soft-import to re-run, and make it fail.
        monkeypatch.setattr(events_mod, "_spine", events_mod._SPINE_UNSET)
        monkeypatch.setitem(sys.modules, "llmcore", None)
        monkeypatch.setitem(sys.modules, "llmcore.shared_events", None)

        bus = events_mod.EventBus()
        handler = MagicMock()
        bus.on(events_mod.EventType.CHUNK_CREATED, handler)

        # Must not raise; local dispatch is unaffected.
        bus.emit(events_mod.Event(event_type=events_mod.EventType.CHUNK_CREATED))

        handler.assert_called_once()
        # The failed import is cached as "unavailable".
        assert events_mod._spine is None
