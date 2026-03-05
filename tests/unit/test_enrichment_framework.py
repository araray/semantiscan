# tests/unit/test_enrichment_framework.py
"""
Tests for the Enrichment Framework (§70–72).

Covers validation checklist items:
    V-VI-14: ParserEnricher.process() extracts symbols and creates DEFINES edges.
    V-VI-15: ParserEnricher.process() skips non-code chunks (returns skipped=True).
    V-VI-19: EnrichmentManager.register() rejects duplicate enricher names.
    V-VI-20: EnrichmentManager.run_once() processes events in order and updates checkpoints.
    V-VI-21: EnrichmentManager.replay() processes all events since a given event_id.
    V-VI-22: Enrichment checkpoints survive application restart (stored in MetaStore).
    V-VI-23: Dead-lettered events are recorded and queryable.
    V-VI-24: Concurrent enrichers respect concurrent_enrichers semaphore limit.
"""

from __future__ import annotations

import asyncio
import json
from typing import Any
from unittest.mock import AsyncMock, patch

import pytest

from semantiscan.metastore.enrichment import (
    EnricherProtocol,
    EnrichmentConfig,
    EnrichmentError,
    EnrichmentManager,
    EnrichmentResult,
    EnrichmentRunStats,
)
from semantiscan.metastore.enrichment.enrichers.parser import ParserEnricher

# ═══════════════════════════════════════════════════════════════════════
# Helpers / Fixtures
# ═══════════════════════════════════════════════════════════════════════


def _run(coro):
    """Run an async coroutine synchronously."""
    return asyncio.run(coro)


class _StubEnricher:
    """Minimal enricher stub for testing the manager."""

    def __init__(
        self,
        name: str = "stub_enricher",
        namespace: str = "stub",
        event_types: list[str] | None = None,
        version: str = "1.0.0",
        process_fn=None,
    ):
        self._name = name
        self._namespace = namespace
        self._event_types = event_types or ["CHUNK_INGESTED"]
        self._version = version
        self._process_fn = process_fn
        self._initialized = False
        self._closed = False

    @property
    def name(self) -> str:
        return self._name

    @property
    def namespace(self) -> str:
        return self._namespace

    @property
    def event_types(self) -> list[str]:
        return self._event_types

    @property
    def version(self) -> str:
        return self._version

    async def process(self, event_payload: dict[str, Any]) -> EnrichmentResult:
        if self._process_fn:
            return await self._process_fn(event_payload)
        return EnrichmentResult(
            facts=[
                {
                    "entity_id": event_payload.get("chunk_entity_id", "e1"),
                    "key": "stub.processed",
                    "value": True,
                    "namespace": self._namespace,
                }
            ]
        )

    async def initialize(self) -> None:
        self._initialized = True

    async def close(self) -> None:
        self._closed = True


class _MockMetaStore:
    """In-memory mock implementing the MetaStore methods used by
    EnrichmentManager."""

    def __init__(self):
        self.entities: dict[str, dict] = {}
        self.facts: list[dict] = []
        self.edges: list[dict] = []
        self.events: list[dict] = []
        self._next_entity_id = 1
        self._next_event_id = 1

    async def ensure_schema(self):
        pass

    async def get_entity_by_key(self, natural_key: str) -> dict | None:
        for e in self.entities.values():
            if e.get("natural_key") == natural_key:
                return e
        return None

    async def upsert_entities(self, entities: list[dict]) -> list[str]:
        ids = []
        for ent in entities:
            nk = ent.get("natural_key", "")
            # Check existing
            existing = await self.get_entity_by_key(nk)
            if existing:
                ids.append(existing["entity_id"])
            else:
                eid = f"ent-{self._next_entity_id:04d}"
                self._next_entity_id += 1
                self.entities[eid] = {
                    "entity_id": eid,
                    "entity_type": ent.get("entity_type", "unknown"),
                    "natural_key": nk,
                    "pid": ent.get("pid"),
                }
                ids.append(eid)
        return ids

    async def resolve_entity(
        self,
        natural_key: str,
        entity_type: str,
        pid: str | None = None,
        source_run: str | None = None,
    ) -> str:
        existing = await self.get_entity_by_key(natural_key)
        if existing:
            return existing["entity_id"]
        ids = await self.upsert_entities(
            [{"entity_type": entity_type, "natural_key": natural_key, "pid": pid}]
        )
        return ids[0]

    async def put_facts(self, facts: list[dict], mode: str = "append") -> list[str]:
        ids = []
        for f in facts:
            if mode == "replace_key":
                # Mark existing facts with same entity_id+key as not current
                for existing in self.facts:
                    if existing.get("entity_id") == f.get("entity_id") and existing.get(
                        "key"
                    ) == f.get("key"):
                        existing["is_current"] = False
            fid = f"fact-{len(self.facts) + 1:04d}"
            self.facts.append({**f, "fact_id": fid, "is_current": True})
            ids.append(fid)
        return ids

    async def put_edges(self, edges: list[dict], mode: str = "append") -> list[str]:
        ids = []
        for e in edges:
            eid = f"edge-{len(self.edges) + 1:04d}"
            self.edges.append({**e, "edge_id": eid})
            ids.append(eid)
        return ids

    async def get_facts(
        self,
        entity_id: str,
        keys: list[str] | None = None,
        namespace: str | None = None,
        as_of: str | None = None,
        current_only: bool = True,
    ) -> list[dict]:
        results = []
        for f in self.facts:
            if f.get("entity_id") != entity_id:
                continue
            if keys and f.get("key") not in keys:
                continue
            if namespace and f.get("namespace") != namespace:
                continue
            if current_only and not f.get("is_current", True):
                continue
            results.append(f)
        return results

    async def emit_event(
        self,
        event_type: str,
        payload: dict,
        run_id: str | None = None,
    ) -> int:
        eid = self._next_event_id
        self._next_event_id += 1
        self.events.append(
            {
                "event_id": eid,
                "event_type": event_type,
                "payload": json.dumps(payload) if isinstance(payload, dict) else payload,
            }
        )
        return eid

    async def get_events(
        self,
        event_type: str | None = None,
        since_event_id: int | None = None,
        limit: int = 100,
    ) -> list[dict]:
        results = []
        for ev in self.events:
            eid = ev.get("event_id", 0)
            if since_event_id is not None and eid <= since_event_id:
                continue
            if event_type and ev.get("event_type") != event_type:
                continue
            results.append(ev)
            if len(results) >= limit:
                break
        return results

    async def close(self):
        pass


# ═══════════════════════════════════════════════════════════════════════
# §70.3 — EnrichmentResult
# ═══════════════════════════════════════════════════════════════════════


class TestEnrichmentResult:
    """Tests for the EnrichmentResult data model."""

    def test_empty_result(self):
        r = EnrichmentResult()
        assert r.is_empty is True
        assert r.skipped is False
        assert r.error is None
        assert r.stats == {"entities": 0, "facts": 0, "edges": 0, "events": 0}

    def test_non_empty_result(self):
        r = EnrichmentResult(
            entities=[{"entity_type": "function", "natural_key": "fn:hello"}],
            facts=[{"entity_id": "e1", "key": "code.lang", "value": "python"}],
            edges=[{"src_entity_id": "e1", "rel_type": "DEFINES", "dst_entity_id": "e2"}],
        )
        assert r.is_empty is False
        assert r.stats == {"entities": 1, "facts": 1, "edges": 1, "events": 0}

    def test_skipped_result(self):
        r = EnrichmentResult(skipped=True)
        assert r.is_empty is True
        assert r.skipped is True

    def test_error_result(self):
        r = EnrichmentResult(error="parse failed")
        assert r.error == "parse failed"
        assert r.is_empty is True


class TestEnrichmentRunStats:
    """Tests for EnrichmentRunStats aggregation."""

    def test_merge_successful_result(self):
        stats = EnrichmentRunStats()
        result = EnrichmentResult(
            entities=[{"natural_key": "nk"}],
            facts=[{"key": "k"}],
        )
        stats.merge("test_enricher", result)

        assert stats.total_processed == 1
        assert stats.total_skipped == 0
        assert stats.enricher_stats["test_enricher"]["processed"] == 1
        assert stats.enricher_stats["test_enricher"]["entities"] == 1
        assert stats.enricher_stats["test_enricher"]["facts"] == 1

    def test_merge_skipped_result(self):
        stats = EnrichmentRunStats()
        stats.merge("test_enricher", EnrichmentResult(skipped=True))
        assert stats.total_skipped == 1
        assert stats.total_processed == 0

    def test_merge_error_result(self):
        stats = EnrichmentRunStats()
        stats.merge("test_enricher", EnrichmentResult(error="boom"))
        assert stats.total_errors == 1
        assert stats.total_processed == 0


# ═══════════════════════════════════════════════════════════════════════
# §70.5 — EnrichmentConfig
# ═══════════════════════════════════════════════════════════════════════


class TestEnrichmentConfig:
    """Tests for EnrichmentConfig."""

    def test_defaults(self):
        cfg = EnrichmentConfig()
        assert cfg.enabled is True
        assert cfg.batch_size == 50
        assert cfg.max_retries == 3
        assert cfg.concurrent_enrichers == 4

    def test_from_dict(self):
        cfg = EnrichmentConfig.from_dict(
            {"batch_size": 100, "max_retries": 5, "unknown_key": "ignored"}
        )
        assert cfg.batch_size == 100
        assert cfg.max_retries == 5
        assert cfg.enabled is True  # default preserved

    def test_from_empty_dict(self):
        cfg = EnrichmentConfig.from_dict({})
        assert cfg.batch_size == 50  # all defaults


# ═══════════════════════════════════════════════════════════════════════
# §70.2 — EnricherProtocol
# ═══════════════════════════════════════════════════════════════════════


class TestEnricherProtocol:
    """Tests for protocol compliance."""

    def test_stub_satisfies_protocol(self):
        assert isinstance(_StubEnricher(), EnricherProtocol)

    def test_parser_satisfies_protocol(self):
        assert isinstance(ParserEnricher(), EnricherProtocol)


# ═══════════════════════════════════════════════════════════════════════
# §70.4 — EnrichmentManager: Registration
# ═══════════════════════════════════════════════════════════════════════


class TestEnrichmentManagerRegistration:
    """V-VI-19: register() rejects duplicate enricher names."""

    def test_register_enricher(self):
        store = _MockMetaStore()
        mgr = EnrichmentManager(store)
        mgr.register(_StubEnricher("e1"))
        assert "e1" in mgr.enrichers

    def test_register_duplicate_raises(self):
        """V-VI-19: Duplicate enricher names are rejected."""
        store = _MockMetaStore()
        mgr = EnrichmentManager(store)
        mgr.register(_StubEnricher("e1"))
        with pytest.raises(ValueError, match="already registered"):
            mgr.register(_StubEnricher("e1"))

    def test_register_multiple_enrichers(self):
        store = _MockMetaStore()
        mgr = EnrichmentManager(store)
        mgr.register(_StubEnricher("e1"))
        mgr.register(_StubEnricher("e2"))
        assert len(mgr.enrichers) == 2


# ═══════════════════════════════════════════════════════════════════════
# §70.4 / §72 — EnrichmentManager: run_once
# ═══════════════════════════════════════════════════════════════════════


class TestEnrichmentManagerRunOnce:
    """V-VI-20: run_once() processes events in order and updates checkpoints."""

    def test_run_once_processes_events(self):
        """V-VI-20: Events are dispatched to subscribed enrichers."""

        async def _test():
            store = _MockMetaStore()
            # Emit some CHUNK_INGESTED events
            await store.emit_event(
                "CHUNK_INGESTED",
                {"chunk_id": "c1", "chunk_entity_id": "e1", "language": "python"},
            )
            await store.emit_event(
                "CHUNK_INGESTED",
                {"chunk_id": "c2", "chunk_entity_id": "e2", "language": "python"},
            )

            mgr = EnrichmentManager(store, EnrichmentConfig(batch_size=10))
            mgr.register(_StubEnricher())

            stats = await mgr.run_once()

            assert stats.total_processed == 2
            assert stats.total_skipped == 0
            # Facts should have been written
            assert len(store.facts) > 0

        _run(_test())

    def test_run_once_updates_checkpoint(self):
        """V-VI-20: Checkpoint is updated after processing."""

        async def _test():
            store = _MockMetaStore()
            await store.emit_event("CHUNK_INGESTED", {"chunk_id": "c1", "language": "python"})

            mgr = EnrichmentManager(store, EnrichmentConfig(batch_size=10, checkpoint_interval=1))
            mgr.register(_StubEnricher())

            await mgr.run_once()

            # Checkpoint fact should exist
            # Find the checkpoint entity
            cp_entity = await store.get_entity_by_key("system://enrichment/checkpoints")
            assert cp_entity is not None
            cp_facts = await store.get_facts(
                entity_id=cp_entity["entity_id"],
                keys=["checkpoint.stub_enricher"],
            )
            assert len(cp_facts) >= 1
            assert cp_facts[-1]["value"] >= 1

        _run(_test())

    def test_run_once_skips_unsubscribed_event_types(self):
        """Events not matching enricher's event_types are not dispatched."""

        async def _test():
            store = _MockMetaStore()
            # Emit a non-matching event type
            await store.emit_event("ENTITY_CREATED", {"entity_id": "e1", "entity_type": "file"})

            mgr = EnrichmentManager(store)
            # This enricher only subscribes to CHUNK_INGESTED
            mgr.register(_StubEnricher(event_types=["CHUNK_INGESTED"]))

            stats = await mgr.run_once()
            assert stats.total_processed == 0

        _run(_test())

    def test_run_once_specific_enricher(self):
        """run_once(enricher_name=...) only runs that enricher."""

        async def _test():
            store = _MockMetaStore()
            await store.emit_event("CHUNK_INGESTED", {"chunk_id": "c1", "language": "python"})

            mgr = EnrichmentManager(store)
            mgr.register(_StubEnricher("e1"))
            mgr.register(_StubEnricher("e2"))

            stats = await mgr.run_once(enricher_name="e1")
            # Only e1 should appear in stats
            assert "e1" in stats.enricher_stats
            assert "e2" not in stats.enricher_stats

        _run(_test())

    def test_run_once_unknown_enricher_raises(self):
        async def _test():
            store = _MockMetaStore()
            mgr = EnrichmentManager(store)
            with pytest.raises(ValueError, match="Unknown enricher"):
                await mgr.run_once(enricher_name="nonexistent")

        _run(_test())


# ═══════════════════════════════════════════════════════════════════════
# §72.1 / §72.3 — EnrichmentManager: replay
# ═══════════════════════════════════════════════════════════════════════


class TestEnrichmentManagerReplay:
    """V-VI-21: replay() processes all events since a given event_id."""

    def test_replay_from_zero(self):
        """V-VI-21: Replay processes all historical events."""

        async def _test():
            store = _MockMetaStore()
            for i in range(5):
                await store.emit_event(
                    "CHUNK_INGESTED",
                    {"chunk_id": f"c{i}", "language": "python"},
                )

            mgr = EnrichmentManager(store, EnrichmentConfig(batch_size=10))
            mgr.register(_StubEnricher())

            stats = await mgr.replay("stub_enricher", since_event_id=0)
            assert stats.total_processed == 5

        _run(_test())

    def test_replay_from_midpoint(self):
        """V-VI-21: Replay only processes events after since_event_id."""

        async def _test():
            store = _MockMetaStore()
            for i in range(5):
                await store.emit_event(
                    "CHUNK_INGESTED",
                    {"chunk_id": f"c{i}", "language": "python"},
                )

            mgr = EnrichmentManager(store, EnrichmentConfig(batch_size=10))
            mgr.register(_StubEnricher())

            stats = await mgr.replay("stub_enricher", since_event_id=3)
            assert stats.total_processed == 2  # events 4 and 5

        _run(_test())

    def test_replay_unknown_enricher_raises(self):
        async def _test():
            store = _MockMetaStore()
            mgr = EnrichmentManager(store)
            with pytest.raises(ValueError, match="Unknown enricher"):
                await mgr.replay("nonexistent")

        _run(_test())


# ═══════════════════════════════════════════════════════════════════════
# §72.4 — Checkpoint persistence
# ═══════════════════════════════════════════════════════════════════════


class TestCheckpointPersistence:
    """V-VI-22: Enrichment checkpoints survive application restart."""

    def test_checkpoint_survives_restart(self):
        """V-VI-22: Checkpoint loaded from MetaStore on re-init."""

        async def _test():
            store = _MockMetaStore()
            await store.emit_event("CHUNK_INGESTED", {"chunk_id": "c1", "language": "python"})
            await store.emit_event("CHUNK_INGESTED", {"chunk_id": "c2", "language": "python"})

            # First run — processes events 1 and 2
            mgr1 = EnrichmentManager(store, EnrichmentConfig(batch_size=10, checkpoint_interval=1))
            mgr1.register(_StubEnricher())
            stats1 = await mgr1.run_once()
            assert stats1.total_processed == 2

            # Emit one more event
            await store.emit_event("CHUNK_INGESTED", {"chunk_id": "c3", "language": "python"})

            # Second run — simulates restart, should pick up from checkpoint
            mgr2 = EnrichmentManager(store, EnrichmentConfig(batch_size=10, checkpoint_interval=1))
            mgr2.register(_StubEnricher())
            stats2 = await mgr2.run_once()
            # Should only process event 3 (checkpoint loaded from store)
            assert stats2.total_processed == 1

        _run(_test())


# ═══════════════════════════════════════════════════════════════════════
# §72.5 — Dead letters
# ═══════════════════════════════════════════════════════════════════════


class TestDeadLetters:
    """V-VI-23: Dead-lettered events are recorded and queryable."""

    def test_dead_letter_on_persistent_error(self):
        """V-VI-23: Failed events are dead-lettered."""

        async def _failing_process(payload):
            raise ValueError("simulated persistent failure")

        async def _test():
            store = _MockMetaStore()
            await store.emit_event("CHUNK_INGESTED", {"chunk_id": "c1", "language": "python"})

            mgr = EnrichmentManager(
                store,
                EnrichmentConfig(
                    max_retries=0,
                    skip_on_persistent_failure=True,
                ),
            )
            mgr.register(_StubEnricher(process_fn=_failing_process))

            stats = await mgr.run_once()
            assert stats.dead_lettered == 1
            assert stats.total_errors == 1

            # Query dead letters
            dead = await mgr.get_dead_letters("stub_enricher")
            assert len(dead) == 1
            assert "simulated persistent failure" in dead[0].get("error", "")

        _run(_test())

    def test_no_skip_raises_on_persistent_failure(self):
        """When skip_on_persistent_failure=False, error propagates."""

        async def _failing_process(payload):
            raise ValueError("fatal")

        async def _test():
            store = _MockMetaStore()
            await store.emit_event("CHUNK_INGESTED", {"chunk_id": "c1", "language": "python"})

            mgr = EnrichmentManager(
                store,
                EnrichmentConfig(
                    max_retries=0,
                    skip_on_persistent_failure=False,
                ),
            )
            mgr.register(_StubEnricher(process_fn=_failing_process))

            with pytest.raises(EnrichmentError):
                await mgr.run_once()

        _run(_test())


# ═══════════════════════════════════════════════════════════════════════
# §72.6 — Concurrency
# ═══════════════════════════════════════════════════════════════════════


class TestConcurrency:
    """V-VI-24: Concurrent enrichers respect semaphore limit."""

    def test_semaphore_limits_concurrency(self):
        """V-VI-24: No more than concurrent_enrichers run in parallel."""

        max_concurrent = 0
        current_concurrent = 0
        lock = asyncio.Lock()

        async def _tracking_process(payload):
            nonlocal max_concurrent, current_concurrent
            async with lock:
                current_concurrent += 1
                max_concurrent = max(max_concurrent, current_concurrent)
            # Simulate work
            await asyncio.sleep(0.01)
            async with lock:
                current_concurrent -= 1
            return EnrichmentResult(
                facts=[{"entity_id": "e1", "key": "k", "value": 1, "namespace": "s"}]
            )

        async def _test():
            nonlocal max_concurrent
            store = _MockMetaStore()
            for i in range(10):
                await store.emit_event(
                    "CHUNK_INGESTED",
                    {"chunk_id": f"c{i}", "language": "python"},
                )

            cfg = EnrichmentConfig(
                concurrent_enrichers=2,
                batch_size=10,
                checkpoint_interval=100,
            )
            mgr = EnrichmentManager(store, cfg)

            # Register multiple enrichers that each process the same events
            for i in range(4):
                mgr.register(
                    _StubEnricher(
                        name=f"enricher_{i}",
                        process_fn=_tracking_process,
                    )
                )

            await mgr.run_once()
            # Semaphore should have limited concurrency to 2
            assert max_concurrent <= 2

        _run(_test())


# ═══════════════════════════════════════════════════════════════════════
# §71.2 — ParserEnricher
# ═══════════════════════════════════════════════════════════════════════


class TestParserEnricher:
    """V-VI-14 & V-VI-15: ParserEnricher functional tests."""

    def test_process_python_code(self):
        """V-VI-14: Extracts symbols and creates DEFINES edges for Python."""

        async def _test():
            enricher = ParserEnricher()
            await enricher.initialize()

            result = await enricher.process(
                {
                    "chunk_id": "c1",
                    "chunk_entity_id": "chunk-ent-001",
                    "file_path": "src/auth.py",
                    "language": "python",
                    "content": (
                        "def login(user: str, password: str) -> bool:\n"
                        '    """Authenticate a user."""\n'
                        "    return check_password(user, password)\n"
                        "\n"
                        "class AuthManager:\n"
                        "    def logout(self):\n"
                        "        pass\n"
                    ),
                    "repo": "myrepo",
                }
            )

            assert result.skipped is False
            assert result.error is None

            # Should produce symbol entities
            entity_types = [e["entity_type"] for e in result.entities]
            assert "function" in entity_types
            assert "class" in entity_types

            # Should produce DEFINES edges
            defines_edges = [e for e in result.edges if e["rel_type"] == "DEFINES"]
            assert len(defines_edges) >= 2  # chunk → login, chunk → AuthManager

            # Should produce structural facts
            fact_keys = [f["key"] for f in result.facts]
            assert "code.language" in fact_keys
            assert "code.structure" in fact_keys

            # Check FQN format
            nks = [e["natural_key"] for e in result.entities]
            assert any("sym:login" in nk for nk in nks)
            assert any("sym:AuthManager" in nk for nk in nks)

        _run(_test())

    def test_skip_non_code_chunk(self):
        """V-VI-15: Non-code chunks return skipped=True."""

        async def _test():
            enricher = ParserEnricher()
            await enricher.initialize()

            result = await enricher.process(
                {
                    "chunk_id": "c1",
                    "chunk_entity_id": "chunk-ent-001",
                    "file_path": "README.md",
                    "language": "markdown",
                    "content": "# Hello World\n\nThis is a readme.",
                }
            )

            assert result.skipped is True
            assert result.is_empty

        _run(_test())

    def test_skip_empty_content(self):
        """V-VI-15: Empty content returns skipped=True."""

        async def _test():
            enricher = ParserEnricher()
            await enricher.initialize()

            result = await enricher.process(
                {
                    "chunk_id": "c1",
                    "chunk_entity_id": "chunk-ent-001",
                    "file_path": "empty.py",
                    "language": "python",
                    "content": "",
                }
            )
            assert result.skipped is True

        _run(_test())

    def test_skip_unsupported_language(self):
        """V-VI-15: Unsupported languages return skipped=True."""

        async def _test():
            enricher = ParserEnricher()
            await enricher.initialize()

            result = await enricher.process(
                {
                    "chunk_id": "c1",
                    "chunk_entity_id": "chunk-ent-001",
                    "file_path": "main.cobol",
                    "language": "cobol",
                    "content": "IDENTIFICATION DIVISION.",
                }
            )
            assert result.skipped is True

        _run(_test())

    def test_extracts_imports(self):
        """Parser enricher creates IMPORTS edges."""

        async def _test():
            enricher = ParserEnricher()
            await enricher.initialize()

            result = await enricher.process(
                {
                    "chunk_id": "c1",
                    "chunk_entity_id": "chunk-ent-001",
                    "file_path": "main.py",
                    "language": "python",
                    "content": ("import os\nfrom pathlib import Path\n\ndef main():\n    pass\n"),
                }
            )

            imports_edges = [e for e in result.edges if e["rel_type"] == "IMPORTS"]
            assert len(imports_edges) == 2

        _run(_test())

    def test_extracts_signature_and_docstring(self):
        """Parser enricher captures signature and docstring facts."""

        async def _test():
            enricher = ParserEnricher()
            await enricher.initialize()

            result = await enricher.process(
                {
                    "chunk_id": "c1",
                    "chunk_entity_id": "chunk-ent-001",
                    "file_path": "main.py",
                    "language": "python",
                    "content": (
                        "def greet(name: str) -> str:\n"
                        '    """Say hello."""\n'
                        '    return f"Hello, {name}"\n'
                    ),
                }
            )

            sig_facts = [f for f in result.facts if f["key"] == "code.signature"]
            assert len(sig_facts) == 1
            assert "(name: str) -> str" in sig_facts[0]["value"]

            doc_facts = [f for f in result.facts if f["key"] == "code.docstring"]
            assert len(doc_facts) == 1
            assert "hello" in doc_facts[0]["value"].lower()

        _run(_test())

    def test_fqn_format_with_repo(self):
        """FQN includes repo prefix when provided."""
        fqn = ParserEnricher._build_fqn("src/auth.py", "login", "myrepo")
        assert fqn == "repo:myrepo/file:src/auth.py/sym:login"

    def test_fqn_format_without_repo(self):
        """FQN omits repo prefix when not provided."""
        fqn = ParserEnricher._build_fqn("auth.py", "login")
        assert fqn == "file:auth.py/sym:login"

    def test_graceful_degradation_on_syntax_error(self):
        """Syntax errors produce chunk-level facts only (no crash)."""

        async def _test():
            enricher = ParserEnricher()
            await enricher.initialize()

            result = await enricher.process(
                {
                    "chunk_id": "c1",
                    "chunk_entity_id": "chunk-ent-001",
                    "file_path": "broken.py",
                    "language": "python",
                    "content": "def broken(\n    pass  # missing close paren",
                }
            )

            # Should NOT raise, should degrade gracefully
            assert result.error is None
            # Chunk-level facts should still be produced
            lang_facts = [f for f in result.facts if f["key"] == "code.language"]
            assert len(lang_facts) >= 1

        _run(_test())


# ═══════════════════════════════════════════════════════════════════════
# Integration: EnrichmentManager + ParserEnricher
# ═══════════════════════════════════════════════════════════════════════


class TestManagerWithParser:
    """Integration: manager dispatches to ParserEnricher."""

    def test_end_to_end_enrichment(self):
        """Full pipeline: emit event → run_once → facts/edges written."""

        async def _test():
            store = _MockMetaStore()

            # Pre-create chunk entity
            [chunk_eid] = await store.upsert_entities(
                [{"entity_type": "chunk", "natural_key": "chunk://c1"}]
            )

            # Emit event
            await store.emit_event(
                "CHUNK_INGESTED",
                {
                    "chunk_id": "c1",
                    "chunk_entity_id": chunk_eid,
                    "file_path": "src/main.py",
                    "language": "python",
                    "content": "def hello():\n    pass\n",
                },
            )

            # Run enrichment
            mgr = EnrichmentManager(store, EnrichmentConfig(batch_size=10))
            mgr.register(ParserEnricher())
            stats = await mgr.run_once()

            assert stats.total_processed == 1

            # Verify entities created (symbol for 'hello')
            symbol_entities = [e for e in store.entities.values() if e["entity_type"] == "function"]
            assert len(symbol_entities) >= 1

            # Verify edges created (DEFINES)
            defines = [e for e in store.edges if e["rel_type"] == "DEFINES"]
            assert len(defines) >= 1

            # Verify facts created
            lang_facts = [f for f in store.facts if f["key"] == "code.language"]
            assert len(lang_facts) >= 1

        _run(_test())

    def test_enrichment_lifecycle(self):
        """Manager initializes and closes enrichers correctly."""

        async def _test():
            store = _MockMetaStore()
            enricher = _StubEnricher()

            mgr = EnrichmentManager(store)
            mgr.register(enricher)

            await mgr.initialize()
            assert enricher._initialized is True

            await mgr.close()
            assert enricher._closed is True

        _run(_test())
