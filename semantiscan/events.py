# semantiscan/events.py
"""
Event system for semantiscan (§48).

Provides a lightweight, thread-safe event bus for monitoring and extending
semantiscan's behavior at runtime.  Consumers register callbacks for
specific event types; producers emit events at key pipeline points.

Design:
    - Module-level singleton :data:`event_bus` for convenient access.
    - Decorator :func:`on_event` for declarative handler registration.
    - Async callbacks supported alongside sync callbacks.
    - No external dependencies (stdlib only).
    - Events carry structured :class:`Event` payloads with timestamps.

Usage:

    from semantiscan.events import EventType, on_event

    @on_event(EventType.CHUNK_CREATED)
    def log_chunk(event):
        print(f"Created chunk: {event.data.get('symbol_name')}")

    @on_event(EventType.RETRIEVAL_COMPLETE)
    def log_retrieval(event):
        print(f"Retrieved {event.data.get('result_count')} in {event.data.get('duration_ms'):.0f}ms")

References:
    - SEMANTISCAN_SPECIFICATION.md Section 48 (Event System & Callbacks)
    - SEMANTISCAN_SPECIFICATION.md Phase 7 (Advanced Features)
"""

from __future__ import annotations

import asyncio
import logging
import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import Enum
from typing import Any

logger = logging.getLogger(__name__)

# =============================================================================
# EVENT TYPES
# =============================================================================


class EventType(str, Enum):
    """Enumeration of all semantiscan event types.

    Events are grouped by subsystem.  Consumers can register handlers
    for any combination of these event types.
    """

    # -- Chunking events ---
    CHUNK_CREATED = "chunk_created"
    CHUNK_ENRICHED = "chunk_enriched"

    # -- Indexing events ---
    INDEX_STARTED = "index_started"
    INDEX_FILE_PROCESSED = "index_file_processed"
    INDEX_COMPLETED = "index_completed"
    INDEX_FAILED = "index_failed"

    # -- Retrieval events ---
    RETRIEVAL_STARTED = "retrieval_started"
    RETRIEVAL_COMPLETE = "retrieval_complete"
    QUERY_REWRITTEN = "query_rewritten"
    RERANKING_COMPLETE = "reranking_complete"

    # -- Cache events ---
    CACHE_HIT = "cache_hit"
    CACHE_MISS = "cache_miss"

    # -- Collection events ---
    COLLECTION_CREATED = "collection_created"
    COLLECTION_DELETED = "collection_deleted"

    # -- LLM events ---
    LLM_CALL_STARTED = "llm_call_started"
    LLM_CALL_COMPLETE = "llm_call_complete"

    # -- Embedding events ---
    EMBEDDING_STARTED = "embedding_started"
    EMBEDDING_COMPLETE = "embedding_complete"

    # -- LLM enrichment events (Phase 3 commentator) ---
    COMMIT_ANALYSIS_STARTED = "commit_analysis_started"
    COMMIT_ANALYSIS_COMPLETE = "commit_analysis_complete"
    COMMIT_ANALYSIS_FAILED = "commit_analysis_failed"
    CHUNK_ANNOTATION_STARTED = "chunk_annotation_started"
    CHUNK_ANNOTATION_COMPLETE = "chunk_annotation_complete"

    # -- Late chunking events (§59) ---
    LATE_CHUNKING_STARTED = "late_chunking_started"
    LATE_CHUNKING_FILE_COMPLETE = "late_chunking_file_complete"
    LATE_CHUNKING_COMPLETE = "late_chunking_complete"
    LATE_CHUNKING_FALLBACK = "late_chunking_fallback"

    # -- Hierarchical chunking events (§13) ---
    HIERARCHICAL_CONTEXT_INJECTED = "hierarchical_context_injected"

    # -- Memory events (§87, §204.3) ---
    MEMORY_ADDED = "memory_added"
    MEMORY_SEARCHED = "memory_searched"
    MEMORY_FORGOTTEN = "memory_forgotten"
    MEMORY_CONSOLIDATED = "memory_consolidated"
    MEMORY_IMPORTANCE_UPDATED = "memory_importance_updated"
    MEMORY_VECTOR_DESYNC = "memory_vector_desync"

    # -- Consolidation events (§96, §204.3 — hooks for Phase 9) ---
    CONSOLIDATION_STARTED = "consolidation_started"
    CONSOLIDATION_COMPLETED = "consolidation_completed"
    CONSOLIDATION_FAILED = "consolidation_failed"

    # -- MetaStore events (§212.3) ---
    ENTITY_CREATED = "entity_created"
    ENTITY_UPDATED = "entity_updated"
    FACT_UPSERTED = "fact_upserted"
    PATCH_APPLIED = "patch_applied"
    MIGRATION_COMPLETED = "migration_completed"

    # -- Enrichment events (Phase 10) ---
    ENRICHMENT_STARTED = "enrichment_started"
    ENRICHMENT_COMPLETED = "enrichment_completed"
    ENRICHMENT_FAILED = "enrichment_failed"

    # -- Rich document ingestion events (Part XVII, Phase 0) ---
    DOCUMENT_IDENTIFY_STARTED = "document_identify_started"
    DOCUMENT_IDENTIFY_COMPLETED = "document_identify_completed"
    DOCUMENT_EXTRACT_STARTED = "document_extract_started"
    DOCUMENT_EXTRACT_COMPLETED = "document_extract_completed"
    DOCUMENT_EXTRACT_FAILED = "document_extract_failed"
    DOCUMENT_NORMALIZE_COMPLETED = "document_normalize_completed"
    DOCUMENT_ENRICH_STARTED = "document_enrich_started"
    DOCUMENT_ENRICH_COMPLETED = "document_enrich_completed"
    DOCUMENT_CHUNK_COMPLETED = "document_chunk_completed"
    DOCUMENT_CATALOG_COMPLETED = "document_catalog_completed"
    DOCUMENT_INGESTED = "document_ingested"
    CHUNK_INGESTED = "chunk_ingested"
    ASSET_STORED = "asset_stored"
    BLOB_STORED = "blob_stored"
    BLOB_DEDUPLICATED = "blob_deduplicated"

    # -- Multimodal enrichment events (Part XVII §18.1, Phase 5) ---
    FORMULA_EXTRACTED = "formula_extracted"
    TABLE_EXTRACTED = "table_extracted"
    CHART_LINEARIZED = "chart_linearized"
    IMAGE_CAPTIONED = "image_captioned"
    CHEMICAL_RECOGNIZED = "chemical_recognized"
    IMAGE_EMBEDDED = "image_embedded"

    # -- Cataloging & web enrichment events (Part XVII §18.1, Phase 6) ---
    CATALOG_METADATA_EXTRACTED = "catalog_metadata_extracted"
    WEB_ENRICHMENT_COMPLETED = "web_enrichment_completed"
    WEB_ENRICHMENT_FAILED = "web_enrichment_failed"

    # -- Graph events (§104, §204.3 — hooks for Phase 9) ---
    GRAPH_TRAVERSE_COMPLETED = "graph_traverse_completed"
    GRAPH_FALLBACK_ACTIVATED = "graph_fallback_activated"
    GRAPH_UNAVAILABLE = "graph_unavailable"
    GRAPH_COMMUNITIES_UNAVAILABLE = "graph_communities_unavailable"
    GRAPH_SYNC_COMPLETED = "graph_sync_completed"

    # -- Cache invalidation events (§184, V-XIV-47) ---
    CACHE_INVALIDATED = "cache_invalidated"

    # -- Error events ---
    ERROR = "error"

    # -- Lifecycle events ---
    PIPELINE_STARTED = "pipeline_started"
    PIPELINE_COMPLETE = "pipeline_complete"


# =============================================================================
# EVENT DATA MODEL
# =============================================================================


@dataclass(frozen=True)
class Event:
    """Immutable event payload emitted by the event bus.

    Attributes:
        event_type: Discriminator for handler dispatch.
        timestamp: UTC datetime when the event was created.
        data: Arbitrary structured payload (keys depend on event_type).
        source: Optional identifier for the emitting component
                (e.g., ``"api.retrieve"``, ``"indexing.manager"``).
        duration_ms: Optional timing information (populated for
                     completion events).
    """

    event_type: EventType
    timestamp: datetime = field(default_factory=lambda: datetime.now(UTC))
    data: dict[str, Any] = field(default_factory=dict)
    source: str = ""
    duration_ms: float | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize to plain dict (suitable for JSON encoding).

        Returns:
            Dict with all fields.  ``timestamp`` is ISO-formatted.
        """
        return {
            "event_type": self.event_type.value,
            "timestamp": self.timestamp.isoformat(),
            "data": self.data,
            "source": self.source,
            "duration_ms": self.duration_ms,
        }


# =============================================================================
# SHARED EVENT SPINE FORWARDING (llmcore, plan S-3)
# =============================================================================

#: Sentinel meaning the ``llmcore.shared_events`` import has not been attempted.
_SPINE_UNSET = object()

#: Cached ``llmcore.shared_events`` module; ``None`` when unavailable.
_spine: Any = _SPINE_UNSET


def _get_spine() -> Any:
    """Return ``llmcore.shared_events`` if importable, else ``None``.

    The import is attempted lazily on first use and the result (module or
    ``None``) is cached. Soft dependency: semantiscan keeps working against
    environments without llmcore, or with an llmcore too old to provide
    ``shared_events``.
    """
    global _spine
    if _spine is _SPINE_UNSET:
        try:
            from llmcore import shared_events
        except ImportError:
            shared_events = None  # type: ignore[assignment]
        _spine = shared_events
    return _spine


def _forward_to_spine(event: Event) -> None:
    """Additively mirror *event* onto the llmcore shared event spine.

    Each dispatched :class:`Event` is forwarded as a
    ``llmcore.shared_events.UnifiedEvent`` with ``source="semantiscan"`` and
    the correlation id taken from the spine's contextvar (see
    ``llmcore.shared_events.correlation_context``).

    No-op when llmcore is unavailable or no spine sinks are registered, and
    never raises — spine forwarding must not disturb the emitting code path.
    """
    spine = _get_spine()
    if spine is None or not spine.has_sinks():
        return
    try:
        spine.emit(spine.new_event("semantiscan", event.event_type.value, event.to_dict()))
    except Exception:
        logger.debug(
            "Failed to forward %s to the shared event spine",
            event.event_type.value,
            exc_info=True,
        )


# =============================================================================
# EVENT BUS
# =============================================================================

# Type for both sync and async callbacks
EventCallback = Callable[[Event], Any]


class EventBus:
    """Central event dispatcher for semantiscan.

    Thread-safe: handlers can be registered and events emitted from
    any thread.  Async handlers are scheduled on the current event loop
    if one is running; otherwise they are called via
    ``asyncio.run()`` in a new loop.

    Example::

        bus = EventBus()

        def on_chunk(event: Event):
            print(event.data["chunk_id"])

        bus.on(EventType.CHUNK_CREATED, on_chunk)
        bus.emit(Event(event_type=EventType.CHUNK_CREATED, data={"chunk_id": "abc"}))

    Attributes:
        enabled: Master switch.  When ``False``, :meth:`emit` is a no-op.
    """

    def __init__(self, *, enabled: bool = True) -> None:
        self.enabled = enabled
        self._handlers: dict[EventType, list[EventCallback]] = {}
        self._global_handlers: list[EventCallback] = []
        self._lock = threading.Lock()

    # -- Registration ---------------------------------------------------------

    def on(
        self,
        event_type: EventType | str,
        callback: EventCallback,
    ) -> EventCallback:
        """Register a handler for a specific event type.

        Can be used as a plain method call or as a decorator.

        Args:
            event_type: The event type to listen for.
            callback: Sync or async callable ``(Event) -> Any``.

        Returns:
            The original *callback* (for decorator chaining).
        """
        if isinstance(event_type, str):
            event_type = EventType(event_type)

        with self._lock:
            self._handlers.setdefault(event_type, []).append(callback)
        return callback

    def on_all(self, callback: EventCallback) -> EventCallback:
        """Register a handler that receives **all** events.

        Args:
            callback: Sync or async callable ``(Event) -> Any``.

        Returns:
            The original *callback*.
        """
        with self._lock:
            self._global_handlers.append(callback)
        return callback

    def off(
        self,
        event_type: EventType | str,
        callback: EventCallback,
    ) -> None:
        """Remove a previously registered handler.

        Safe to call even if *callback* was never registered.

        Args:
            event_type: Event type the handler was registered for.
            callback: The handler to remove.
        """
        if isinstance(event_type, str):
            event_type = EventType(event_type)

        with self._lock:
            handlers = self._handlers.get(event_type, [])
            try:
                handlers.remove(callback)
            except ValueError:
                pass

    def off_all(self, callback: EventCallback) -> None:
        """Remove a global handler.

        Args:
            callback: The global handler to remove.
        """
        with self._lock:
            try:
                self._global_handlers.remove(callback)
            except ValueError:
                pass

    # -- Emission -------------------------------------------------------------

    def emit(self, event: Event) -> None:
        """Dispatch an event to all matching handlers.

        Handlers are invoked synchronously in registration order.
        Async handlers are detected via ``asyncio.iscoroutinefunction``
        and awaited if a running loop is available; otherwise they are
        run in a fresh loop.

        Exceptions raised by handlers are logged but do **not**
        propagate — the event bus never disrupts the caller's control
        flow.

        Each dispatched event is additionally mirrored onto the llmcore
        shared event spine when llmcore is importable and spine sinks are
        registered (see :func:`_forward_to_spine`); this is purely additive
        and never affects local dispatch.

        Args:
            event: The event to dispatch.
        """
        if not self.enabled:
            return

        with self._lock:
            typed_handlers = list(self._handlers.get(event.event_type, []))
            global_handlers = list(self._global_handlers)

        for handler in typed_handlers + global_handlers:
            self._invoke(handler, event)

        _forward_to_spine(event)

    def _invoke(self, handler: EventCallback, event: Event) -> None:
        """Safely invoke a single handler.

        Args:
            handler: Sync or async callable.
            event: Event payload.
        """
        try:
            if asyncio.iscoroutinefunction(handler):
                try:
                    loop = asyncio.get_running_loop()
                    loop.create_task(handler(event))  # type: ignore[arg-type]
                except RuntimeError:
                    # No running loop — create one
                    asyncio.run(handler(event))  # type: ignore[arg-type]
            else:
                handler(event)
        except Exception:
            logger.debug(
                "Event handler %s raised for %s",
                getattr(handler, "__name__", repr(handler)),
                event.event_type.value,
                exc_info=True,
            )

    # -- Introspection --------------------------------------------------------

    def handler_count(self, event_type: EventType | None = None) -> int:
        """Return the number of registered handlers.

        Args:
            event_type: If given, count only handlers for this type.
                        If ``None``, count all handlers including globals.

        Returns:
            Non-negative integer.
        """
        with self._lock:
            if event_type is not None:
                return len(self._handlers.get(event_type, []))
            total = sum(len(h) for h in self._handlers.values())
            total += len(self._global_handlers)
            return total

    def clear(self) -> None:
        """Remove all registered handlers."""
        with self._lock:
            self._handlers.clear()
            self._global_handlers.clear()


# =============================================================================
# MODULE-LEVEL SINGLETON
# =============================================================================

#: Global event bus instance.  Use :func:`on_event` or ``event_bus.on()``
#: to register handlers, and ``event_bus.emit()`` to dispatch events.
event_bus = EventBus()


# =============================================================================
# DECORATOR API
# =============================================================================


def on_event(
    event_type: EventType | str,
) -> Callable[[EventCallback], EventCallback]:
    """Decorator to register a function as an event handler on the global bus.

    Example::

        @on_event(EventType.RETRIEVAL_COMPLETE)
        def log_retrieval(event):
            print(f"Retrieved {event.data.get('result_count')} results")

    Args:
        event_type: Event type to listen for.

    Returns:
        Decorator that registers and returns the original function.
    """

    def decorator(fn: EventCallback) -> EventCallback:
        event_bus.on(event_type, fn)
        return fn

    return decorator


# =============================================================================
# HELPER: EMIT CONVENIENCE
# =============================================================================


def emit(
    event_type: EventType | str,
    *,
    data: dict[str, Any] | None = None,
    source: str = "",
    duration_ms: float | None = None,
) -> None:
    """Emit an event on the global bus with minimal boilerplate.

    This is a convenience wrapper that constructs an :class:`Event`
    and dispatches it.

    Args:
        event_type: Event type discriminator.
        data: Structured event payload.
        source: Emitting component identifier.
        duration_ms: Optional timing information.
    """
    if isinstance(event_type, str):
        event_type = EventType(event_type)

    event_bus.emit(
        Event(
            event_type=event_type,
            data=data or {},
            source=source,
            duration_ms=duration_ms,
        )
    )
