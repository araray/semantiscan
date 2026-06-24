from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

import pytest

from semantiscan.events import Event, EventBus, EventType
from semantiscan.federation import (
    FederatedEventCollector,
    federate_event,
    federate_events,
    federate_metastore_events,
    load_federated_metastore_events,
)

TRACE_CONTEXT = {
    "traceparent": "00-0123456789abcdef0123456789abcdef-fedcba9876543210-01",
}


def test_federate_event_normalizes_semantiscan_event() -> None:
    event = Event(
        event_type=EventType.RETRIEVAL_COMPLETE,
        timestamp=datetime(2026, 6, 23, 12, 1, tzinfo=UTC),
        data={
            "collection_id": "docs",
            "run_id": "run-1",
            "result_count": 4,
            "trace_context": TRACE_CONTEXT,
        },
        source="api.retrieve",
        duration_ms=8.25,
    )

    federated = federate_event(event, correlation_id="corr-1")

    assert federated.source_system == "semantiscan"
    assert federated.source_component == "api.retrieve"
    assert federated.category == "custom"
    assert federated.event_type == "retrieval_complete"
    assert federated.session_id == "docs"
    assert federated.execution_id == "run-1"
    assert federated.correlation_id == "corr-1"
    assert federated.duration_ms == 8.25
    assert federated.trace_id == "0123456789abcdef0123456789abcdef"
    assert federated.payload["result_count"] == 4


def test_federate_events_normalizes_collections() -> None:
    events = [
        Event(event_type=EventType.INDEX_STARTED, data={"collection_id": "docs"}),
        Event(event_type=EventType.INDEX_COMPLETED, data={"collection_id": "docs"}),
    ]

    federated = federate_events(events)

    assert [event.event_type for event in federated] == [
        "index_started",
        "index_completed",
    ]
    assert all(event.session_id == "docs" for event in federated)


def test_federated_event_collector_attaches_to_event_bus() -> None:
    bus = EventBus()
    forwarded = []
    collector = FederatedEventCollector(
        bus=bus,
        callback=forwarded.append,
        correlation_id="corr-bus",
    )

    bus.emit(
        Event(
            event_type=EventType.CHUNK_CREATED,
            data={"chunk_id": "chunk-1"},
            source="indexing.manager",
        )
    )
    collector.detach()
    bus.emit(Event(event_type=EventType.CHUNK_CREATED, data={"chunk_id": "chunk-2"}))

    assert len(collector.events) == 1
    assert forwarded == collector.events
    assert collector.events[0].correlation_id == "corr-bus"
    assert collector.events[0].source_component == "indexing.manager"
    assert collector.events[0].payload["chunk_id"] == "chunk-1"


def test_federate_metastore_events_normalizes_rows() -> None:
    rows = [
        {
            "event_id": 42,
            "run_id": "run-42",
            "event_type": "CHUNK_INGESTED",
            "payload": {"chunk_id": "chunk-42", "trace_context": TRACE_CONTEXT},
            "created_at": "2026-06-23T12:02:00+00:00",
        }
    ]

    federated = federate_metastore_events(rows)

    assert len(federated) == 1
    assert federated[0].event_id == "42"
    assert federated[0].source_system == "semantiscan"
    assert federated[0].source_component == "metastore"
    assert federated[0].category == "metastore"
    assert federated[0].execution_id == "run-42"
    assert federated[0].trace_id == "0123456789abcdef0123456789abcdef"
    assert federated[0].payload["chunk_id"] == "chunk-42"


@pytest.mark.asyncio
async def test_load_federated_metastore_events_reads_store() -> None:
    class Store:
        async def get_events(
            self,
            *,
            event_type: str | None = None,
            since_event_id: int | None = None,
            limit: int = 100,
        ) -> list[dict[str, Any]]:
            assert event_type == "CHUNK_INGESTED"
            assert since_event_id == 10
            assert limit == 5
            return [
                {
                    "event_id": 11,
                    "run_id": "run-11",
                    "event_type": "CHUNK_INGESTED",
                    "payload": {"chunk_id": "chunk-11"},
                    "created_at": "2026-06-23T12:03:00+00:00",
                }
            ]

    federated = await load_federated_metastore_events(
        Store(),
        event_type="CHUNK_INGESTED",
        since_event_id=10,
        limit=5,
        correlation_id="corr-store",
    )

    assert len(federated) == 1
    assert federated[0].event_id == "11"
    assert federated[0].correlation_id == "corr-store"
    assert federated[0].payload["chunk_id"] == "chunk-11"
