# semantiscan/observability.py
"""
Observability and diagnostics for semantiscan (§66).

Provides structured logging with context propagation, metrics
collection, and diagnostic utilities for monitoring semantiscan
in production deployments.

Design:
    - Integrates with the event system (§48) to collect metrics
      automatically from pipeline events.
    - Uses standard ``logging`` with structured extra dicts — no
      new logging frameworks required.
    - Thread-safe metric counters via :class:`threading.Lock`.
    - Opt-in: must be explicitly enabled via :func:`enable_observability`
      or by constructing a :class:`MetricsCollector`.

Usage:

    from semantiscan.observability import enable_observability, get_metrics

    # Enable structured logging and metrics collection
    enable_observability()

    # ... run semantiscan operations ...

    # Retrieve collected metrics
    metrics = get_metrics()
    print(metrics.to_dict())

References:
    - SEMANTISCAN_SPECIFICATION.md Section 66 (Observability & Diagnostics)
    - SEMANTISCAN_SPECIFICATION.md Phase 7 (Advanced Features)
"""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass, field
from typing import Any

from .events import Event, EventBus, EventType, event_bus

logger = logging.getLogger(__name__)


# =============================================================================
# STRUCTURED LOGGING
# =============================================================================


class StructuredLogHandler:
    """Event handler that writes structured log entries.

    Transforms semantiscan events into ``logging`` calls with
    structured ``extra`` dicts for consumption by JSON log
    formatters, log aggregators, or monitoring systems.

    Args:
        log_level: Default log level for events (default: ``INFO``).
        logger_name: Name of the logger to write to
                     (default: ``"semantiscan.observability"``).
    """

    def __init__(
        self,
        *,
        log_level: int = logging.INFO,
        logger_name: str = "semantiscan.observability",
    ) -> None:
        self._log_level = log_level
        self._logger = logging.getLogger(logger_name)

    def __call__(self, event: Event) -> None:
        """Handle an event by emitting a structured log entry.

        Args:
            event: The event to log.
        """
        extra: dict[str, Any] = {
            "event_type": event.event_type.value,
            "event_source": event.source,
            "event_timestamp": event.timestamp.isoformat(),
        }

        if event.duration_ms is not None:
            extra["duration_ms"] = event.duration_ms

        # Merge event data into extra (prefixed to avoid collisions)
        for key, value in event.data.items():
            extra[f"evt_{key}"] = value

        # Choose level based on event type
        level = self._log_level
        if event.event_type == EventType.ERROR:
            level = logging.ERROR
        elif event.event_type in (EventType.INDEX_FAILED,):
            level = logging.WARNING

        self._logger.log(
            level,
            "[%s] %s%s",
            event.event_type.value,
            event.source or "semantiscan",
            f" ({event.duration_ms:.0f}ms)" if event.duration_ms else "",
            extra=extra,
        )


# =============================================================================
# METRICS COLLECTOR
# =============================================================================


@dataclass
class PipelineMetrics:
    """Collected metrics from semantiscan operations.

    All fields are monotonically increasing counters or running
    aggregates.  Thread-safe when accessed via :class:`MetricsCollector`.
    """

    # Indexing
    index_operations: int = 0
    files_indexed: int = 0
    chunks_created: int = 0
    index_total_ms: float = 0.0
    index_errors: int = 0

    # Retrieval
    retrieval_operations: int = 0
    retrieval_total_ms: float = 0.0
    retrieval_cache_hits: int = 0
    retrieval_cache_misses: int = 0
    retrieval_results_total: int = 0

    # LLM
    llm_calls: int = 0
    llm_total_ms: float = 0.0

    # Embedding
    embedding_calls: int = 0
    embedding_total_ms: float = 0.0

    # Errors
    total_errors: int = 0

    def to_dict(self) -> dict[str, Any]:
        """Serialize metrics to dict.

        Returns:
            Dict with all metric fields.
        """
        return {
            "index_operations": self.index_operations,
            "files_indexed": self.files_indexed,
            "chunks_created": self.chunks_created,
            "index_total_ms": self.index_total_ms,
            "index_errors": self.index_errors,
            "retrieval_operations": self.retrieval_operations,
            "retrieval_total_ms": self.retrieval_total_ms,
            "retrieval_cache_hits": self.retrieval_cache_hits,
            "retrieval_cache_misses": self.retrieval_cache_misses,
            "retrieval_results_total": self.retrieval_results_total,
            "llm_calls": self.llm_calls,
            "llm_total_ms": self.llm_total_ms,
            "embedding_calls": self.embedding_calls,
            "embedding_total_ms": self.embedding_total_ms,
            "total_errors": self.total_errors,
        }

    @property
    def avg_retrieval_ms(self) -> float:
        """Average retrieval latency in ms.  ``0.0`` if no operations."""
        return (
            self.retrieval_total_ms / self.retrieval_operations
            if self.retrieval_operations
            else 0.0
        )

    @property
    def cache_hit_rate(self) -> float:
        """Query cache hit rate (0.0–1.0).  ``0.0`` if no cache lookups."""
        total = self.retrieval_cache_hits + self.retrieval_cache_misses
        return self.retrieval_cache_hits / total if total else 0.0

    @property
    def avg_index_ms(self) -> float:
        """Average indexing operation duration in ms.  ``0.0`` if no ops."""
        return self.index_total_ms / self.index_operations if self.index_operations else 0.0

    def to_prometheus(self) -> str:
        """Format metrics as Prometheus exposition text.

        Returns:
            Multi-line string in Prometheus text format.
        """
        lines = [
            f"semantiscan_index_operations_total {self.index_operations}",
            f"semantiscan_files_indexed_total {self.files_indexed}",
            f"semantiscan_chunks_created_total {self.chunks_created}",
            f"semantiscan_index_duration_ms_total {self.index_total_ms:.1f}",
            f"semantiscan_index_errors_total {self.index_errors}",
            f"semantiscan_retrieval_operations_total {self.retrieval_operations}",
            f"semantiscan_retrieval_duration_ms_total {self.retrieval_total_ms:.1f}",
            f"semantiscan_retrieval_cache_hits_total {self.retrieval_cache_hits}",
            f"semantiscan_retrieval_cache_misses_total {self.retrieval_cache_misses}",
            f"semantiscan_retrieval_results_total {self.retrieval_results_total}",
            f"semantiscan_llm_calls_total {self.llm_calls}",
            f"semantiscan_llm_duration_ms_total {self.llm_total_ms:.1f}",
            f"semantiscan_embedding_calls_total {self.embedding_calls}",
            f"semantiscan_embedding_duration_ms_total {self.embedding_total_ms:.1f}",
            f"semantiscan_errors_total {self.total_errors}",
        ]
        return "\n".join(lines)


class MetricsCollector:
    """Collects metrics from semantiscan events.

    Registers itself on an :class:`EventBus` as a global handler
    and updates :class:`PipelineMetrics` counters based on event data.

    Thread-safe: all counter updates are guarded by a lock.

    Args:
        bus: Event bus to attach to (default: global :data:`event_bus`).
    """

    def __init__(self, bus: EventBus | None = None) -> None:
        self._bus = bus or event_bus
        self._metrics = PipelineMetrics()
        self._lock = threading.Lock()
        self._bus.on_all(self._handle_event)

    @property
    def metrics(self) -> PipelineMetrics:
        """Access collected metrics (snapshot copy).

        Returns:
            Copy of current metrics.
        """
        with self._lock:
            return PipelineMetrics(**self._metrics.to_dict())

    def reset(self) -> None:
        """Reset all counters to zero."""
        with self._lock:
            self._metrics = PipelineMetrics()

    def detach(self) -> None:
        """Detach from the event bus (stop collecting)."""
        self._bus.off_all(self._handle_event)

    def _handle_event(self, event: Event) -> None:
        """Process a single event and update metrics.

        Args:
            event: Event to process.
        """
        with self._lock:
            m = self._metrics
            et = event.event_type

            if et == EventType.INDEX_COMPLETED:
                m.index_operations += 1
                m.files_indexed += event.data.get("files_processed", 0)
                m.chunks_created += event.data.get("chunks_created", 0)
                if event.duration_ms:
                    m.index_total_ms += event.duration_ms

            elif et == EventType.INDEX_FAILED:
                m.index_errors += 1
                m.total_errors += 1

            elif et == EventType.RETRIEVAL_COMPLETE:
                m.retrieval_operations += 1
                m.retrieval_results_total += event.data.get("result_count", 0)
                if event.duration_ms:
                    m.retrieval_total_ms += event.duration_ms

            elif et == EventType.CACHE_HIT:
                m.retrieval_cache_hits += 1

            elif et == EventType.CACHE_MISS:
                m.retrieval_cache_misses += 1

            elif et == EventType.LLM_CALL_COMPLETE:
                m.llm_calls += 1
                if event.duration_ms:
                    m.llm_total_ms += event.duration_ms

            elif et == EventType.EMBEDDING_COMPLETE:
                m.embedding_calls += 1
                if event.duration_ms:
                    m.embedding_total_ms += event.duration_ms

            elif et == EventType.ERROR:
                m.total_errors += 1


# =============================================================================
# MODULE-LEVEL CONVENIENCE
# =============================================================================

_global_collector: MetricsCollector | None = None
_global_log_handler: StructuredLogHandler | None = None


def enable_observability(
    *,
    bus: EventBus | None = None,
    log_level: int = logging.INFO,
) -> MetricsCollector:
    """Enable structured logging and metrics collection.

    Idempotent: calling multiple times returns the same collector.

    Args:
        bus: Event bus to attach to (default: global bus).
        log_level: Log level for structured event logs.

    Returns:
        The :class:`MetricsCollector` instance.
    """
    global _global_collector, _global_log_handler

    target_bus = bus or event_bus

    if _global_collector is None:
        _global_collector = MetricsCollector(bus=target_bus)

    if _global_log_handler is None:
        _global_log_handler = StructuredLogHandler(log_level=log_level)
        target_bus.on_all(_global_log_handler)

    return _global_collector


def disable_observability() -> None:
    """Disable observability and detach from the event bus."""
    global _global_collector, _global_log_handler

    if _global_collector is not None:
        _global_collector.detach()
        _global_collector = None

    if _global_log_handler is not None:
        event_bus.off_all(_global_log_handler)
        _global_log_handler = None


def get_metrics() -> PipelineMetrics:
    """Get current metrics snapshot.

    Returns:
        :class:`PipelineMetrics` snapshot. If observability is not
        enabled, returns a zero-valued metrics object.
    """
    if _global_collector is not None:
        return _global_collector.metrics
    return PipelineMetrics()
