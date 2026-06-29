"""Federated event helpers for Semantiscan.

This module adapts Semantiscan's local event bus and MetaStore event log to the
shared LLMCore ecosystem event envelope. It is intentionally opt-in: local
events continue to flow through the existing bus and stores unchanged.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from typing import Any

from llmcore.observability.federation import (
    EcosystemEvent,
    SourceSystem,
    federate_metastore_event,
    federate_semantiscan_event,
)

from .events import Event, EventBus, event_bus


def federate_event(
    event: Event | dict[str, Any],
    *,
    correlation_id: str | None = None,
    trace_context: dict[str, str] | None = None,
    source_component: str | None = None,
) -> EcosystemEvent:
    """Normalize a Semantiscan event-bus event."""

    return federate_semantiscan_event(
        event,
        correlation_id=correlation_id,
        trace_context=trace_context,
        source_component=source_component,
    )


def federate_events(
    events: Iterable[Event | dict[str, Any]],
    *,
    correlation_id: str | None = None,
    trace_context: dict[str, str] | None = None,
    source_component: str | None = None,
) -> list[EcosystemEvent]:
    """Normalize a collection of Semantiscan event-bus events."""

    return [
        federate_event(
            event,
            correlation_id=correlation_id,
            trace_context=trace_context,
            source_component=source_component,
        )
        for event in events
    ]


def federate_metastore_events(
    events: Iterable[Any],
    *,
    correlation_id: str | None = None,
    trace_context: dict[str, str] | None = None,
    source_component: str = "metastore",
) -> list[EcosystemEvent]:
    """Normalize Semantiscan MetaStore event-log rows or models."""

    return [
        federate_metastore_event(
            event,
            correlation_id=correlation_id,
            trace_context=trace_context,
            source_component=source_component,
        )
        for event in events
    ]


async def load_federated_metastore_events(
    store: Any,
    *,
    event_type: str | None = None,
    since_event_id: int | None = None,
    limit: int = 100,
    correlation_id: str | None = None,
    trace_context: dict[str, str] | None = None,
    source_component: str = "metastore",
) -> list[EcosystemEvent]:
    """Read a MetaStore event log and return federated events."""

    events = await store.get_events(
        event_type=event_type,
        since_event_id=since_event_id,
        limit=limit,
    )
    return federate_metastore_events(
        events,
        correlation_id=correlation_id,
        trace_context=trace_context,
        source_component=source_component,
    )


class FederatedEventCollector:
    """EventBus handler that collects or forwards federated events."""

    def __init__(
        self,
        *,
        bus: EventBus | None = None,
        callback: Callable[[EcosystemEvent], None] | None = None,
        correlation_id: str | None = None,
        trace_context: dict[str, str] | None = None,
        source_component: str | None = None,
        attach: bool = True,
    ) -> None:
        self._bus = bus or event_bus
        self._callback = callback
        self._correlation_id = correlation_id
        self._trace_context = trace_context
        self._source_component = source_component
        self._events: list[EcosystemEvent] = []
        self._attached = False

        if attach:
            self.attach()

    def __call__(self, event: Event) -> None:
        """Normalize an event-bus event and store or forward it."""

        federated = federate_event(
            event,
            correlation_id=self._correlation_id,
            trace_context=self._trace_context,
            source_component=self._source_component,
        )
        self._events.append(federated)
        if self._callback is not None:
            self._callback(federated)

    @property
    def events(self) -> list[EcosystemEvent]:
        """Return collected events."""

        return list(self._events)

    def clear(self) -> None:
        """Clear collected events."""

        self._events.clear()

    def attach(self) -> None:
        """Attach this collector to its event bus."""

        if not self._attached:
            self._bus.on_all(self)
            self._attached = True

    def detach(self) -> None:
        """Detach this collector from its event bus."""

        if self._attached:
            self._bus.off_all(self)
            self._attached = False


__all__ = [
    "EcosystemEvent",
    "FederatedEventCollector",
    "SourceSystem",
    "federate_event",
    "federate_events",
    "federate_metastore_events",
    "load_federated_metastore_events",
]
