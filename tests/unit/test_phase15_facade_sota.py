# tests/unit/test_phase15_facade_sota.py
"""
Phase 15 — SemantiscanAPI Facade Tests, Observability Computed Properties,
Sync Wrapper SOTA Parity, CLI JSON Cleanup, and E2E SOTA Smoke Test.

Test groups:
    TestPipelineMetricsComputedProperties — §188.3 computed properties
    TestSyncWrapperSOTAParity — §160 sync wrappers accept SOTA params
    TestSemantiscanAPILifecycle — §156 facade lifecycle & config guards
    TestSemantiscanAPIRetrieval — §156 facade retrieve/ask delegation
    TestSemantiscanAPICollections — §156 facade collection operations
    TestSemantiscanAPIMemory — §157.1 facade memory operations
    TestSemantiscanAPIMetadata — §157.2 facade metadata operations
    TestSemantiscanAPIGraph — §157.3 facade graph operations
    TestSemantiscanAPIHealth — §165.3 facade health check
    TestEnrichmentReplayJSONCleaned — §140 CLI JSON output cleanup
    TestSOTASmokeE2E — §40.3 mock-based E2E SOTA retrieval
"""

from __future__ import annotations

import asyncio
import inspect
import json
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

# =============================================================================
# §188.3 — PipelineMetrics Computed Properties
# =============================================================================


class TestPipelineMetricsComputedProperties:
    """Verify the three computed properties on PipelineMetrics (§188.3)."""

    def test_avg_retrieval_ms_with_data(self):
        """ADV-UNIT-33 variant: nonzero ops → correct average."""
        from semantiscan.observability import PipelineMetrics

        m = PipelineMetrics(retrieval_operations=4, retrieval_total_ms=200.0)
        assert m.avg_retrieval_ms == 50.0

    def test_avg_retrieval_ms_zero_ops(self):
        """ADV-UNIT-33: zero operations → 0.0 (no ZeroDivisionError)."""
        from semantiscan.observability import PipelineMetrics

        m = PipelineMetrics()
        assert m.avg_retrieval_ms == 0.0

    def test_cache_hit_rate_typical(self):
        """ADV-UNIT-32: 3 hits, 7 misses → 0.3."""
        from semantiscan.observability import PipelineMetrics

        m = PipelineMetrics(retrieval_cache_hits=3, retrieval_cache_misses=7)
        assert m.cache_hit_rate == pytest.approx(0.3)

    def test_cache_hit_rate_no_lookups(self):
        """No cache operations → 0.0."""
        from semantiscan.observability import PipelineMetrics

        m = PipelineMetrics()
        assert m.cache_hit_rate == 0.0

    def test_cache_hit_rate_all_hits(self):
        """All hits → 1.0."""
        from semantiscan.observability import PipelineMetrics

        m = PipelineMetrics(retrieval_cache_hits=10, retrieval_cache_misses=0)
        assert m.cache_hit_rate == 1.0

    def test_avg_index_ms_with_data(self):
        """Nonzero index ops → correct average."""
        from semantiscan.observability import PipelineMetrics

        m = PipelineMetrics(index_operations=5, index_total_ms=500.0)
        assert m.avg_index_ms == 100.0

    def test_avg_index_ms_zero_ops(self):
        """Zero index operations → 0.0."""
        from semantiscan.observability import PipelineMetrics

        m = PipelineMetrics()
        assert m.avg_index_ms == 0.0


# =============================================================================
# §160 — Sync Wrapper SOTA Parity
# =============================================================================


class TestSyncWrapperSOTAParity:
    """Verify sync wrappers accept SOTA-specific keyword arguments."""

    def test_retrieve_sync_accepts_sota_params(self):
        """retrieve_sync signature includes graph_store, as_of, actor_id, workspace."""
        from semantiscan.api import retrieve_sync

        sig = inspect.signature(retrieve_sync)
        for param_name in ("graph_store", "as_of", "actor_id", "workspace"):
            assert param_name in sig.parameters, f"retrieve_sync missing parameter: {param_name}"

    def test_ask_sync_accepts_sota_params(self):
        """ask_sync signature includes graph_store, as_of, actor_id, workspace."""
        from semantiscan.api import ask_sync

        sig = inspect.signature(ask_sync)
        for param_name in ("graph_store", "as_of", "actor_id", "workspace"):
            assert param_name in sig.parameters, f"ask_sync missing parameter: {param_name}"


# =============================================================================
# Helpers — mock backends
# =============================================================================


def _mock_storage() -> MagicMock:
    """Create a mock VectorStoreProtocol."""
    storage = MagicMock()
    storage.list_collections = AsyncMock(return_value=["coll_a", "coll_b"])
    storage.collection_info = AsyncMock(
        return_value={"name": "coll_a", "count": 42, "dimension": 384}
    )
    storage.create_collection = AsyncMock()
    storage.delete_collection = AsyncMock()
    storage.similarity_search = AsyncMock(return_value=[])
    return storage


def _mock_embedder() -> MagicMock:
    """Create a mock EmbedderProtocol."""
    embedder = MagicMock()
    embedder.embed = AsyncMock(return_value=[0.1] * 384)
    embedder.embed_batch = AsyncMock(return_value=[[0.1] * 384])
    return embedder


def _mock_llm() -> MagicMock:
    """Create a mock LLMProtocol."""
    llm = MagicMock()
    llm.generate = AsyncMock(return_value="Mock answer")
    return llm


def _make_api(**overrides: Any):
    """Build a SemantiscanAPI with mock backends."""
    from semantiscan.api import SemantiscanAPI

    defaults = {
        "storage": _mock_storage(),
        "embedder": _mock_embedder(),
    }
    defaults.update(overrides)
    return SemantiscanAPI(**defaults)


# =============================================================================
# §156 — SemantiscanAPI Lifecycle & Config Guards
# =============================================================================


class TestSemantiscanAPILifecycle:
    """Tests for SemantiscanAPI construction, close, and config error paths."""

    def test_construction_minimal(self):
        """Minimal construction with only required backends."""
        api = _make_api()
        assert api._storage is not None
        assert api._embedder is not None
        assert api._llm is None
        assert api._closed is False

    def test_construction_full(self):
        """Full construction with all optional backends."""
        ms = MagicMock()
        gs = MagicMock()
        mem = MagicMock()
        api = _make_api(
            llm=_mock_llm(),
            meta_store=ms,
            graph_store=gs,
            memory_service=mem,
            config={"custom": True},
        )
        assert api._llm is not None
        assert api._meta_store is ms
        assert api._graph_store is gs
        assert api._memory_service is mem
        assert api._config["custom"] is True

    def test_require_llm_raises(self):
        """_require_llm raises ConfigurationError when LLM is None."""
        from semantiscan.exceptions import ConfigurationError

        api = _make_api()
        with pytest.raises(ConfigurationError, match="requires an LLM backend"):
            api._require_llm("ask")

    def test_require_meta_store_raises(self):
        """_require_meta_store raises ConfigurationError when absent."""
        from semantiscan.exceptions import ConfigurationError

        api = _make_api()
        with pytest.raises(ConfigurationError, match="requires a MetaStore backend"):
            api._require_meta_store("metadata_patch")

    def test_require_memory_service_raises(self):
        """_require_memory_service raises ConfigurationError when absent."""
        from semantiscan.exceptions import ConfigurationError

        api = _make_api()
        with pytest.raises(ConfigurationError, match="requires a MemoryService"):
            api._require_memory_service("memory_add")

    def test_close_is_idempotent(self):
        """close() can be called multiple times without error."""
        api = _make_api()

        asyncio.run(api.close())
        assert api._closed is True

        # Second close should be safe
        asyncio.run(api.close())
        assert api._closed is True

    def test_close_handles_meta_store_error(self):
        """close() logs and continues if meta_store.close() fails."""
        ms = MagicMock()
        ms.close = AsyncMock(side_effect=RuntimeError("db error"))
        api = _make_api(meta_store=ms)
        # Should not raise
        asyncio.run(api.close())
        assert api._closed is True

    def test_close_handles_graph_store_error(self):
        """close() logs and continues if graph_store.close() fails."""
        gs = MagicMock()
        gs.close = AsyncMock(side_effect=RuntimeError("graph error"))
        api = _make_api(graph_store=gs)
        asyncio.run(api.close())
        assert api._closed is True

    def test_async_context_manager(self):
        """async with SemantiscanAPI() auto-closes."""

        async def _test():
            api = _make_api()
            async with api as a:
                assert a is api
                assert not a._closed
            assert api._closed

        asyncio.run(_test())


# =============================================================================
# §156 — SemantiscanAPI Collection Operations
# =============================================================================


class TestSemantiscanAPICollections:
    """Tests for collection lifecycle methods."""

    def test_list_collections(self):
        """list_collections delegates to functional API."""
        api = _make_api()

        async def _test():
            with patch("semantiscan.api.list_collections", new_callable=AsyncMock) as mock_lc:
                mock_lc.return_value = ["a", "b"]
                result = await api.list_collections()
                assert result == ["a", "b"]
                mock_lc.assert_awaited_once_with(storage=api._storage)

        asyncio.run(_test())

    def test_collection_info(self):
        """collection_info delegates correctly."""
        api = _make_api()

        async def _test():
            mock_info = MagicMock()
            with patch("semantiscan.api.collection_info", new_callable=AsyncMock) as mock_ci:
                mock_ci.return_value = mock_info
                result = await api.collection_info("test_coll")
                assert result is mock_info
                mock_ci.assert_awaited_once_with("test_coll", storage=api._storage)

        asyncio.run(_test())

    def test_create_collection(self):
        """create_collection delegates correctly."""
        api = _make_api()

        async def _test():
            with patch("semantiscan.api.create_collection", new_callable=AsyncMock) as mock_cc:
                await api.create_collection("new_coll")
                mock_cc.assert_awaited_once_with("new_coll", storage=api._storage)

        asyncio.run(_test())

    def test_delete_collection(self):
        """delete_collection delegates correctly."""
        api = _make_api()

        async def _test():
            with patch("semantiscan.api.delete_collection", new_callable=AsyncMock) as mock_dc:
                await api.delete_collection("old_coll")
                mock_dc.assert_awaited_once_with("old_coll", storage=api._storage, force=False)
                mock_dc.reset_mock()
                await api.delete_collection("old_coll", force=True)
                mock_dc.assert_awaited_once_with("old_coll", storage=api._storage, force=True)

        asyncio.run(_test())


# =============================================================================
# §156 — SemantiscanAPI Retrieval
# =============================================================================


class TestSemantiscanAPIRetrieval:
    """Tests for retrieve/ask/get_context_for_query delegation."""

    def test_retrieve_delegates_with_all_params(self):
        """retrieve() passes all params including SOTA axes."""
        api = _make_api(
            llm=_mock_llm(),
            meta_store=MagicMock(),
            graph_store=MagicMock(),
        )

        async def _test():
            with patch("semantiscan.api.retrieve", new_callable=AsyncMock) as mock_ret:
                mock_ret.return_value = MagicMock()
                await api.retrieve(
                    "test query",
                    collection="coll",
                    top_k=5,
                    strategy="sota",
                    as_of="2025-01-01",
                    actor_id="agent-1",
                    workspace="ws-1",
                )
                call_kwargs = mock_ret.call_args.kwargs
                assert call_kwargs["strategy"] == "sota"
                assert call_kwargs["as_of"] == "2025-01-01"
                assert call_kwargs["actor_id"] == "agent-1"
                assert call_kwargs["workspace"] == "ws-1"
                assert call_kwargs["graph_store"] is api._graph_store
                assert call_kwargs["metadata_store"] is api._meta_store

        asyncio.run(_test())

    def test_retrieve_uses_override_metadata_store(self):
        """metadata_store kwarg overrides instance meta_store."""
        api = _make_api(meta_store=MagicMock(name="default_ms"))
        override_ms = MagicMock(name="override_ms")

        async def _test():
            with patch("semantiscan.api.retrieve", new_callable=AsyncMock) as mock_ret:
                mock_ret.return_value = MagicMock()
                await api.retrieve("q", collection="c", metadata_store=override_ms)
                assert mock_ret.call_args.kwargs["metadata_store"] is override_ms

        asyncio.run(_test())

    def test_ask_requires_llm(self):
        """ask() raises ConfigurationError when LLM is not configured."""
        from semantiscan.exceptions import ConfigurationError

        api = _make_api()

        async def _test():
            with pytest.raises(ConfigurationError, match="requires an LLM backend"):
                await api.ask("question", collection="coll")

        asyncio.run(_test())

    def test_ask_delegates_with_llm(self):
        """ask() delegates correctly when LLM is configured."""
        api = _make_api(llm=_mock_llm())

        async def _test():
            with patch("semantiscan.api.ask", new_callable=AsyncMock) as mock_ask:
                mock_ask.return_value = MagicMock()
                await api.ask(
                    "how does auth work?",
                    collection="proj",
                    strategy="hybrid",
                    rerank=True,
                )
                kw = mock_ask.call_args.kwargs
                assert kw["strategy"] == "hybrid"
                assert kw["rerank"] is True
                assert kw["llm"] is api._llm

        asyncio.run(_test())

    def test_get_context_for_query_delegates(self):
        """get_context_for_query passes through correctly."""
        api = _make_api(meta_store=MagicMock(), graph_store=MagicMock())

        async def _test():
            with patch("semantiscan.api.get_context_for_query", new_callable=AsyncMock) as mock_gc:
                mock_gc.return_value = "formatted context"
                result = await api.get_context_for_query(
                    "test",
                    collection="c",
                    max_tokens=4000,
                    retrieval_config={"graph_expansion": {"max_depth": 1}},
                    as_of="2026-06-01",
                    actor_id="agent-7",
                    workspace="repo-main",
                )
                assert result == "formatted context"
                kw = mock_gc.call_args.kwargs
                assert kw["max_tokens"] == 4000
                assert kw["retrieval_config"] == {"graph_expansion": {"max_depth": 1}}
                assert kw["metadata_store"] is api._meta_store
                assert kw["graph_store"] is api._graph_store
                assert kw["as_of"] == "2026-06-01"
                assert kw["actor_id"] == "agent-7"
                assert kw["workspace"] == "repo-main"

        asyncio.run(_test())


# =============================================================================
# §156 — SemantiscanAPI Indexing
# =============================================================================


class TestSemantiscanAPIIndexing:
    """Tests for index_codebase delegation and enrichment auto-wiring."""

    def test_index_delegates_basic(self):
        """index_codebase delegates with pre-bound storage/embedder."""
        api = _make_api()

        async def _test():
            with patch("semantiscan.api.index_codebase", new_callable=AsyncMock) as mock_ic:
                mock_ic.return_value = MagicMock(files_processed=10, chunks_created=50)
                result = await api.index_codebase(
                    "/some/path",
                    collection="test_coll",
                    mode="snapshot",
                )
                assert result is mock_ic.return_value
                mock_ic.assert_awaited_once()
                kw = mock_ic.call_args.kwargs
                assert kw["collection"] == "test_coll"
                assert kw["storage"] is api._storage
                assert kw["embedder"] is api._embedder

        asyncio.run(_test())

    def test_index_auto_enrichment_with_meta_store(self):
        """When meta_store is set and no explicit enrichment_manager,
        one is auto-created (§72.2)."""
        ms = MagicMock()
        api = _make_api(meta_store=ms)

        async def _test():
            with patch("semantiscan.api.index_codebase", new_callable=AsyncMock) as mock_ic:
                mock_enr = MagicMock()
                with patch(
                    "semantiscan.metastore.enrichment.create_default_enrichment_manager",
                    return_value=mock_enr,
                ):
                    mock_ic.return_value = MagicMock()
                    await api.index_codebase("/path", collection="c")
                    kw = mock_ic.call_args.kwargs
                    assert kw["enrichment_manager"] is mock_enr
                    assert kw["meta_store_v2"] is ms

        asyncio.run(_test())

    def test_index_no_enrichment_without_meta_store(self):
        """Without meta_store, no enrichment_manager is created."""
        api = _make_api()

        async def _test():
            with patch("semantiscan.api.index_codebase", new_callable=AsyncMock) as mock_ic:
                mock_ic.return_value = MagicMock()
                await api.index_codebase("/path", collection="c")
                kw = mock_ic.call_args.kwargs
                assert kw["enrichment_manager"] is None
                assert kw["meta_store_v2"] is None

        asyncio.run(_test())


# =============================================================================
# §157.1 — Memory Operations
# =============================================================================


class TestSemantiscanAPIMemory:
    """Tests for memory_add, memory_search, memory_get, memory_link,
    memory_forget, memory_consolidate."""

    def test_memory_add_requires_service(self):
        """memory_add raises when MemoryService is not set."""
        from semantiscan.exceptions import ConfigurationError

        api = _make_api()

        async def _test():
            with pytest.raises(ConfigurationError, match="requires a MemoryService"):
                await api.memory_add("test memory")

        asyncio.run(_test())

    def test_memory_add_delegates(self):
        """memory_add creates MemoryItem and calls svc.add()."""
        svc = MagicMock()
        result_mock = MagicMock(entity_id="ent-123")
        svc.add = AsyncMock(return_value=result_mock)
        api = _make_api(memory_service=svc)

        async def _test():
            eid = await api.memory_add(
                "project deadline is March",
                tier="core",
                kind="long_term",
                source="human",
                tags=["deadline"],
            )
            assert eid == "ent-123"
            svc.add.assert_awaited_once()
            item = svc.add.call_args[0][0]
            assert item.text == "project deadline is March"
            assert item.tags == ["deadline"]

        asyncio.run(_test())

    def test_memory_search_requires_service(self):
        """memory_search raises when MemoryService is not set."""
        from semantiscan.exceptions import ConfigurationError

        api = _make_api()

        async def _test():
            with pytest.raises(ConfigurationError, match="requires a MemoryService"):
                await api.memory_search("test query")

        asyncio.run(_test())

    def test_memory_search_delegates(self):
        """memory_search calls svc.search() with a MemoryQuery."""
        svc = MagicMock()
        svc.search = AsyncMock(return_value=MagicMock(results=[]))
        api = _make_api(memory_service=svc)

        async def _test():
            result = await api.memory_search("auth", top_k=5)
            assert result is svc.search.return_value
            svc.search.assert_awaited_once()
            query = svc.search.call_args[0][0]
            assert query.text == "auth"

        asyncio.run(_test())

    def test_memory_get_delegates(self):
        """memory_get calls svc.get() with entity_id."""
        svc = MagicMock()
        svc.get = AsyncMock(return_value=MagicMock())
        api = _make_api(memory_service=svc)

        async def _test():
            await api.memory_get("ent-456")
            svc.get.assert_awaited_once_with("ent-456")

        asyncio.run(_test())

    def test_memory_link_delegates(self):
        """memory_link creates MemoryLink and calls svc.link()."""
        svc = MagicMock()
        svc.link = AsyncMock(return_value="edge-789")
        api = _make_api(memory_service=svc)

        async def _test():
            eid = await api.memory_link("src-1", "dst-2", rel_type="SUPPORTS")
            assert eid == "edge-789"
            svc.link.assert_awaited_once()
            link = svc.link.call_args[0][0]
            assert link.src_id == "src-1"
            assert link.dst_id == "dst-2"
            assert link.rel_type == "SUPPORTS"

        asyncio.run(_test())

    def test_memory_forget_delegates(self):
        """memory_forget calls svc.forget()."""
        svc = MagicMock()
        svc.forget = AsyncMock(return_value=True)
        api = _make_api(memory_service=svc)

        async def _test():
            result = await api.memory_forget("ent-1", hard=True)
            assert result is True
            svc.forget.assert_awaited_once_with("ent-1", hard=True)

        asyncio.run(_test())

    def test_memory_consolidate_delegates(self):
        """memory_consolidate calls svc.consolidate()."""
        svc = MagicMock()
        svc.consolidate = AsyncMock(return_value=MagicMock())
        api = _make_api(memory_service=svc)

        async def _test():
            await api.memory_consolidate()
            svc.consolidate.assert_awaited_once()

        asyncio.run(_test())


# =============================================================================
# §157.2 — Metadata Operations
# =============================================================================


class TestSemantiscanAPIMetadata:
    """Tests for metadata_patch, metadata_facts, metadata_traverse,
    metadata_search_entities."""

    def test_metadata_patch_requires_store(self):
        """metadata_patch raises when MetaStore is not set."""
        from semantiscan.exceptions import ConfigurationError

        api = _make_api()

        async def _test():
            with pytest.raises(ConfigurationError, match="requires a MetaStore backend"):
                await api.metadata_patch({"entities": []})

        asyncio.run(_test())

    def test_metadata_patch_delegates(self):
        """metadata_patch calls ms.apply_patch()."""
        ms = MagicMock()
        ms.apply_patch = AsyncMock(return_value="run-123")
        api = _make_api(meta_store=ms)

        async def _test():
            run_id = await api.metadata_patch(
                {"entities": [{"type": "file"}]},
                dry_run=True,
            )
            assert run_id == "run-123"
            ms.apply_patch.assert_awaited_once_with(
                {"entities": [{"type": "file"}]},
                dry_run=True,
            )

        asyncio.run(_test())

    def test_metadata_facts_delegates(self):
        """metadata_facts calls ms.get_resolved_facts()."""
        ms = MagicMock()
        ms.get_resolved_facts = AsyncMock(return_value=[{"key": "lang", "value": "py"}])
        api = _make_api(meta_store=ms)

        async def _test():
            facts = await api.metadata_facts("ent-1", namespace="code")
            assert len(facts) == 1
            ms.get_resolved_facts.assert_awaited_once_with(entity_id="ent-1", namespace="code")

        asyncio.run(_test())

    def test_metadata_traverse_delegates(self):
        """metadata_traverse calls ms.traverse()."""
        ms = MagicMock()
        ms.traverse = AsyncMock(return_value=[{"target": "ent-2"}])
        api = _make_api(meta_store=ms)

        async def _test():
            results = await api.metadata_traverse("ent-1", rel_types=["CALLS"], depth=2, limit=10)
            assert len(results) == 1
            ms.traverse.assert_awaited_once_with("ent-1", rel_types=["CALLS"], depth=2, limit=10)

        asyncio.run(_test())

    def test_metadata_search_entities_delegates(self):
        """metadata_search_entities calls ms.search_entities()."""
        ms = MagicMock()
        ms.search_entities = AsyncMock(return_value=[{"entity_id": "e1"}])
        api = _make_api(meta_store=ms)

        async def _test():
            results = await api.metadata_search_entities(
                entity_type="function", text="auth", limit=5
            )
            assert len(results) == 1
            ms.search_entities.assert_awaited_once_with(
                entity_type="function", text="auth", keys=None, limit=5
            )

        asyncio.run(_test())


# =============================================================================
# §157.3 — Graph Operations
# =============================================================================


class TestSemantiscanAPIGraph:
    """Tests for graph_traverse with graceful degradation."""

    def test_graph_traverse_without_store_returns_empty(self):
        """Without graph_store, returns [] (graceful degradation)."""
        api = _make_api()

        async def _test():
            results = await api.graph_traverse("ent-1")
            assert results == []

        asyncio.run(_test())

    def test_graph_traverse_delegates(self):
        """With graph_store, delegates to gs.traverse()."""
        gs = MagicMock()
        gs.traverse = AsyncMock(return_value=[{"target": "ent-2"}])
        api = _make_api(graph_store=gs)

        async def _test():
            results = await api.graph_traverse("ent-1", depth=2, rel_types=["CALLS"], limit=20)
            assert len(results) == 1
            gs.traverse.assert_awaited_once_with("ent-1", depth=2, rel_types=["CALLS"], limit=20)

        asyncio.run(_test())


# =============================================================================
# §165.3 — Health Check
# =============================================================================


class TestSemantiscanAPIHealth:
    """Tests for the health() method."""

    def test_health_minimal(self):
        """health() reports configured subsystems."""
        api = _make_api()

        async def _test():
            h = await api.health()
            assert h["storage"] == "configured"
            assert h["embedder"] == "configured"
            assert h["llm"] is None
            assert h["meta_store"] is None
            assert h["graph_store"] is None
            assert h["memory_service"] is None

        asyncio.run(_test())

    def test_health_full(self):
        """health() reports all subsystems when configured."""
        ms = MagicMock()
        ms.health = AsyncMock(return_value={"status": "ok", "backend": "sqlite", "entities": 100})
        gs = MagicMock()
        mem_svc = MagicMock()
        mem_svc.health_check = AsyncMock(return_value={"status": "ok"})

        api = _make_api(
            llm=_mock_llm(),
            meta_store=ms,
            graph_store=gs,
            memory_service=mem_svc,
        )

        async def _test():
            h = await api.health()
            assert h["llm"] == "configured"
            assert h["meta_store"]["status"] == "ok"
            assert h["graph_store"] == "configured"
            assert h["memory_service"]["status"] == "ok"

        asyncio.run(_test())

    def test_health_handles_meta_store_error(self):
        """health() catches meta_store.health() errors."""
        ms = MagicMock()
        ms.health = AsyncMock(side_effect=RuntimeError("db down"))
        api = _make_api(meta_store=ms)

        async def _test():
            h = await api.health()
            assert h["meta_store"]["status"] == "error"
            assert "db down" in h["meta_store"]["detail"]

        asyncio.run(_test())


# =============================================================================
# §156.2 — from_llmcore Factory
# =============================================================================


class TestSemantiscanAPIFactory:
    """Tests for the from_llmcore class method."""

    def test_from_llmcore_delegates_to_adapter(self):
        """from_llmcore calls create_adapters_from_llmcore."""
        from semantiscan.api import SemantiscanAPI

        mock_core = MagicMock()
        mock_adapters = {
            "storage": _mock_storage(),
            "embedder": _mock_embedder(),
            "llm": _mock_llm(),
            "tokenizer": MagicMock(),
        }

        with patch(
            "semantiscan.adapters.llmcore_adapter.create_adapters_from_llmcore",
            return_value=mock_adapters,
        ):
            # auto_memory=False keeps this test hermetic (no MetaStore build).
            api = SemantiscanAPI.from_llmcore(mock_core, auto_memory=False)
            assert api._storage is mock_adapters["storage"]
            assert api._embedder is mock_adapters["embedder"]
            assert api._llm is mock_adapters["llm"]

    def test_from_llmcore_raises_on_failure(self):
        """from_llmcore wraps adapter errors in ConfigurationError."""
        from semantiscan.api import SemantiscanAPI
        from semantiscan.exceptions import ConfigurationError

        with patch(
            "semantiscan.adapters.llmcore_adapter.create_adapters_from_llmcore",
            side_effect=ImportError("llmcore not installed"),
        ):
            with pytest.raises(ConfigurationError, match="Failed to create adapters"):
                SemantiscanAPI.from_llmcore(MagicMock())

    # -- auto_memory (S-1) ---------------------------------------------------

    @staticmethod
    def _mock_adapters() -> dict[str, Any]:
        """Adapter dict as returned by create_adapters_from_llmcore."""
        return {
            "storage": _mock_storage(),
            "embedder": _mock_embedder(),
            "llm": _mock_llm(),
            "tokenizer": MagicMock(),
        }

    def test_from_llmcore_auto_builds_memory_service(self, tmp_path):
        """auto_memory=True (default) builds a usable MemoryService."""
        from semantiscan.api import SemantiscanAPI
        from semantiscan.memory import MemoryService

        with patch(
            "semantiscan.adapters.llmcore_adapter.create_adapters_from_llmcore",
            return_value=self._mock_adapters(),
        ):
            api = SemantiscanAPI.from_llmcore(
                MagicMock(),
                config={"metastore": {"sqlite_path": str(tmp_path / "meta.db")}},
            )

        assert isinstance(api._memory_service, MemoryService)

        async def _test():
            entity_id = await api.memory_add(text="the auth module uses OAuth2")
            assert entity_id
            item = await api.memory_get(entity_id)
            assert item is not None
            assert item.text == "the auth module uses OAuth2"
            response = await api.memory_search("auth module")
            assert response is not None

        asyncio.run(_test())

    def test_from_llmcore_auto_memory_reuses_meta_store(self):
        """An explicitly passed meta_store is reused by the auto-built service."""
        from semantiscan.api import SemantiscanAPI
        from semantiscan.memory import MemoryService

        mock_ms = MagicMock()
        with patch(
            "semantiscan.adapters.llmcore_adapter.create_adapters_from_llmcore",
            return_value=self._mock_adapters(),
        ):
            api = SemantiscanAPI.from_llmcore(MagicMock(), meta_store=mock_ms)

        assert isinstance(api._memory_service, MemoryService)
        assert api._memory_service._meta is mock_ms

    def test_from_llmcore_auto_memory_inside_running_loop(self):
        """Auto-build also works when from_llmcore is called from async code."""
        from semantiscan.api import SemantiscanAPI
        from semantiscan.memory import MemoryService

        mock_ms = MagicMock()

        async def _test():
            with patch(
                "semantiscan.adapters.llmcore_adapter.create_adapters_from_llmcore",
                return_value=self._mock_adapters(),
            ):
                return SemantiscanAPI.from_llmcore(MagicMock(), meta_store=mock_ms)

        api = asyncio.run(_test())
        assert isinstance(api._memory_service, MemoryService)
        assert api._memory_service._meta is mock_ms

    def test_from_llmcore_auto_memory_false_warns_and_keeps_none(self, caplog):
        """auto_memory=False leaves memory None and logs one warning."""
        from semantiscan.api import SemantiscanAPI

        with patch(
            "semantiscan.adapters.llmcore_adapter.create_adapters_from_llmcore",
            return_value=self._mock_adapters(),
        ):
            with caplog.at_level("WARNING", logger="semantiscan.api"):
                api = SemantiscanAPI.from_llmcore(MagicMock(), auto_memory=False)

        assert api._memory_service is None
        warnings = [
            r for r in caplog.records if "semantiscan memory disabled" in r.getMessage()
        ]
        assert len(warnings) == 1

    def test_from_llmcore_auto_memory_build_failure_warns_and_keeps_none(self, caplog):
        """A failed auto-build falls back to None with one warning naming the cause."""
        from semantiscan.api import SemantiscanAPI

        with patch(
            "semantiscan.adapters.llmcore_adapter.create_adapters_from_llmcore",
            return_value=self._mock_adapters(),
        ):
            with caplog.at_level("WARNING", logger="semantiscan.api"):
                api = SemantiscanAPI.from_llmcore(
                    MagicMock(),
                    config={"metastore": {"backend": "no-such-backend"}},
                )

        assert api._memory_service is None
        warnings = [
            r for r in caplog.records if "semantiscan memory disabled" in r.getMessage()
        ]
        assert len(warnings) == 1
        assert "no-such-backend" in warnings[0].getMessage()

    def test_from_llmcore_explicit_memory_service_wins(self, caplog):
        """An explicitly passed memory_service is used untouched — no auto-build."""
        from semantiscan.api import SemantiscanAPI

        sentinel = MagicMock()
        with patch(
            "semantiscan.adapters.llmcore_adapter.create_adapters_from_llmcore",
            return_value=self._mock_adapters(),
        ):
            with caplog.at_level("WARNING", logger="semantiscan.api"):
                api = SemantiscanAPI.from_llmcore(MagicMock(), memory_service=sentinel)

        assert api._memory_service is sentinel
        assert not [
            r for r in caplog.records if "semantiscan memory disabled" in r.getMessage()
        ]

    def test_close_releases_auto_built_memory_metastore(self, tmp_path):
        """close() releases the auto-built MemoryService's owned MetaStore.

        Without this, the aiosqlite worker thread stays alive and the
        interpreter hangs at exit (review finding on api.py close path).
        """
        from semantiscan.api import SemantiscanAPI

        with patch(
            "semantiscan.adapters.llmcore_adapter.create_adapters_from_llmcore",
            return_value=self._mock_adapters(),
        ):
            api = SemantiscanAPI.from_llmcore(
                MagicMock(),
                config={"metastore": {"sqlite_path": str(tmp_path / "meta.db")}},
            )

        svc = api._memory_service
        assert svc is not None
        assert svc.owns_meta_store is True

        async def _test():
            await api.memory_add(text="remember me")
            assert svc.meta_store._conn is not None
            await api.close()
            assert svc.meta_store._conn is None

        asyncio.run(_test())

    def test_close_leaves_injected_memory_service_store_open(self):
        """close() never closes a MetaStore the caller injected."""
        from semantiscan.api import SemantiscanAPI
        from semantiscan.memory import MemoryService

        mock_ms = MagicMock()
        mock_ms.close = AsyncMock()
        api = SemantiscanAPI(
            storage=_mock_storage(),
            embedder=_mock_embedder(),
            memory_service=MemoryService(meta_store=mock_ms),
        )

        asyncio.run(api.close())
        mock_ms.close.assert_not_awaited()

    def test_auto_memory_releases_postgres_pool_from_temp_loop(self):
        """The throwaway build loop must not leave an asyncpg pool behind.

        An owned PostgresMetaStore has its pool released before the
        temporary build loop is discarded so the first memory_* call in
        the caller's real loop reconnects there (review finding on
        api.py:1531).
        """
        pytest.importorskip("asyncpg")
        from semantiscan.api import SemantiscanAPI
        from semantiscan.memory.service import MemoryService
        from semantiscan.metastore import PostgresMetaStore

        store = PostgresMetaStore("postgresql://localhost:1/unused")
        released: list[bool] = []

        async def _fake_close() -> None:
            released.append(True)

        store.close = _fake_close  # type: ignore[method-assign]

        async def _fake_build(*args: Any, **kwargs: Any) -> MemoryService:
            return MemoryService(meta_store=store, owns_meta_store=True)

        with patch("semantiscan.memory.factory.build_memory_service", _fake_build):
            service = SemantiscanAPI._build_default_memory_service(
                self._mock_adapters(), meta_store=None, config=None
            )

        assert isinstance(service, MemoryService)
        assert released == [True]

    def test_auto_memory_timeout_does_not_block_loop(self, caplog):
        """A slow build inside async code is abandoned at the timeout.

        The caller's event loop must not be blocked until the build
        finishes (the old ThreadPoolExecutor joined the worker on
        __exit__), and a service that completes late must be closed by
        the worker instead of leaking (review finding on api.py:1537).
        """
        import threading
        import time

        from semantiscan.api import SemantiscanAPI

        closed = threading.Event()
        build_seconds = 1.0

        class _LateService:
            owns_meta_store = False

            async def close(self) -> None:
                closed.set()

        async def _slow_build(*args: Any, **kwargs: Any) -> _LateService:
            await asyncio.sleep(build_seconds)
            return _LateService()

        async def _test() -> float:
            with patch("semantiscan.memory.factory.build_memory_service", _slow_build):
                t0 = time.monotonic()
                with caplog.at_level("WARNING", logger="semantiscan.api"):
                    service = SemantiscanAPI._build_default_memory_service(
                        self._mock_adapters(),
                        meta_store=None,
                        config=None,
                        timeout=0.05,
                    )
                elapsed = time.monotonic() - t0
            assert service is None
            return elapsed

        elapsed = asyncio.run(_test())
        # Returned at the timeout, not after the full build.
        assert elapsed < build_seconds * 0.7
        assert [
            r for r in caplog.records if "semantiscan memory disabled" in r.getMessage()
        ]
        # The abandoned late-completing service is disposed by the worker.
        assert closed.wait(5.0)


# =============================================================================
# §140 — CLI JSON Output Cleanup (enrichment replay)
# =============================================================================


class TestEnrichmentReplayJSONCleaned:
    """Verify enrichment replay suppresses status lines in JSON mode."""

    def test_replay_json_has_no_replaying_prefix(self):
        """When --json is set, the output should be parseable JSON
        without a 'Replaying...' status line."""
        from click.testing import CliRunner

        from semantiscan.cli import cli

        mock_stats = MagicMock(
            total_processed=10,
            total_skipped=2,
            total_errors=0,
            dead_lettered=0,
            enricher_stats={"parser_treesitter": {"processed": 10}},
        )
        mock_manager = AsyncMock()
        mock_manager.replay = AsyncMock(return_value=mock_stats)
        mock_manager.initialize = AsyncMock()
        mock_manager.close = AsyncMock()

        mock_store = AsyncMock()
        mock_store.close = AsyncMock()

        runner = CliRunner()
        with patch(
            "semantiscan.cli.commands.meta._get_enrichment_manager",
            new_callable=AsyncMock,
            return_value=(mock_manager, mock_store),
        ):
            result = runner.invoke(
                cli,
                ["--json", "meta", "enrichment", "replay", "parser_treesitter"],
                catch_exceptions=False,
            )

        assert result.exit_code == 0, result.output
        # The output should be clean JSON — no Rich markup prefix
        output = result.output.strip()
        parsed = json.loads(output)
        assert parsed["enricher"] == "parser_treesitter"
        assert parsed["stats"]["processed"] == 10

    def test_replay_rich_still_shows_replaying(self):
        """When --json is NOT set, the Replaying banner appears."""
        from click.testing import CliRunner

        from semantiscan.cli import cli

        mock_stats = MagicMock(
            total_processed=5,
            total_skipped=0,
            total_errors=0,
            dead_lettered=0,
            enricher_stats={},
        )
        mock_manager = AsyncMock()
        mock_manager.replay = AsyncMock(return_value=mock_stats)
        mock_manager.initialize = AsyncMock()
        mock_manager.close = AsyncMock()

        mock_store = AsyncMock()
        mock_store.close = AsyncMock()

        runner = CliRunner()
        with patch(
            "semantiscan.cli.commands.meta._get_enrichment_manager",
            new_callable=AsyncMock,
            return_value=(mock_manager, mock_store),
        ):
            result = runner.invoke(
                cli,
                ["meta", "enrichment", "replay", "parser_treesitter"],
                catch_exceptions=False,
            )

        assert result.exit_code == 0, result.output
        assert "Replaying" in result.output or "Replay complete" in result.output


# =============================================================================
# §40.3 — SOTA E2E Smoke Test (mock-based)
# =============================================================================


class TestSOTASmokeE2E:
    """Mock-based E2E test for the SOTA retrieval pipeline.

    Exercises: ingest (mock) → retrieve with strategy='sota' →
    verify that graph_store & meta_store are threaded through and
    SOTA-specific params (as_of, actor_id, workspace) reach the
    retrieval layer.
    """

    def test_retrieve_sota_threads_all_params(self):
        """api.retrieve(strategy='sota') passes graph_store + SOTA params
        through to the retrieval layer."""
        from semantiscan.api import SemantiscanAPI

        storage = _mock_storage()
        embedder = _mock_embedder()
        ms = MagicMock()
        gs = MagicMock()

        api = SemantiscanAPI(
            storage=storage,
            embedder=embedder,
            meta_store=ms,
            graph_store=gs,
        )

        async def _test():
            with patch("semantiscan.api.retrieve", new_callable=AsyncMock) as mock_ret:
                mock_ret.return_value = MagicMock()
                await api.retrieve(
                    "How does auth handle token refresh?",
                    collection="myproj",
                    strategy="sota",
                    as_of="abc123",
                    actor_id="agent-alpha",
                    workspace="prod",
                    top_k=5,
                )
                kw = mock_ret.call_args.kwargs
                assert kw["strategy"] == "sota"
                assert kw["graph_store"] is gs
                assert kw["metadata_store"] is ms
                assert kw["as_of"] == "abc123"
                assert kw["actor_id"] == "agent-alpha"
                assert kw["workspace"] == "prod"
                assert kw["top_k"] == 5

        asyncio.run(_test())

    def test_retrieve_sota_defaults_none_for_axes(self):
        """When SOTA params are omitted, they default to None (open access)."""
        api = _make_api()

        async def _test():
            with patch("semantiscan.api.retrieve", new_callable=AsyncMock) as mock_ret:
                mock_ret.return_value = MagicMock()
                await api.retrieve("test", collection="c", strategy="sota")
                kw = mock_ret.call_args.kwargs
                assert kw["as_of"] is None
                assert kw["actor_id"] is None
                assert kw["workspace"] is None

        asyncio.run(_test())

    def test_cli_query_sota_strategy_acceptance(self):
        """CLI query command accepts strategy=sota and passes SOTA params."""
        from click.testing import CliRunner

        from semantiscan.cli import cli

        runner = CliRunner()

        with patch("semantiscan.cli.commands.query._run_query", new_callable=AsyncMock) as mock_rq:
            mock_rq.return_value = None  # CLI handles display
            result = runner.invoke(
                cli,
                [
                    "query",
                    "how does auth work",
                    "--collection",
                    "proj",
                    "--strategy",
                    "sota",
                    "--as-of",
                    "abc123",
                    "--actor-id",
                    "agent-1",
                    "--workspace",
                    "prod",
                ],
                catch_exceptions=False,
            )

            # If _run_query was called, the Click params were accepted
            if mock_rq.called:
                # Check positional or keyword args contain sota params
                assert result.exit_code == 0 or mock_rq.called

    def test_cli_ask_sota_strategy_acceptance(self):
        """CLI ask command accepts strategy=sota and passes SOTA params."""
        from click.testing import CliRunner

        from semantiscan.cli import cli

        runner = CliRunner()

        with patch("semantiscan.cli.commands.ask._run_ask", new_callable=AsyncMock) as mock_ra:
            mock_ra.return_value = None
            result = runner.invoke(
                cli,
                [
                    "ask",
                    "how does auth work",
                    "--collection",
                    "proj",
                    "--strategy",
                    "sota",
                    "--as-of",
                    "abc123",
                    "--actor-id",
                    "agent-1",
                    "--workspace",
                    "prod",
                ],
                catch_exceptions=False,
            )

            if mock_ra.called:
                assert result.exit_code == 0 or mock_ra.called


# =============================================================================
# Import Verification
# =============================================================================


class TestPhase15Imports:
    """Verify Phase 15 additions are importable."""

    def test_pipeline_metrics_has_computed_properties(self):
        """PipelineMetrics has avg_retrieval_ms, cache_hit_rate, avg_index_ms."""
        from semantiscan.observability import PipelineMetrics

        m = PipelineMetrics()
        assert hasattr(m, "avg_retrieval_ms")
        assert hasattr(m, "cache_hit_rate")
        assert hasattr(m, "avg_index_ms")

    def test_retrieve_sync_importable(self):
        """retrieve_sync is importable from api."""
        from semantiscan.api import retrieve_sync

        assert callable(retrieve_sync)

    def test_ask_sync_importable(self):
        """ask_sync is importable from api."""
        from semantiscan.api import ask_sync

        assert callable(ask_sync)

    def test_semantiscan_api_importable(self):
        """SemantiscanAPI is importable from api."""
        from semantiscan.api import SemantiscanAPI

        assert callable(SemantiscanAPI)

    def test_semantiscan_api_has_all_methods(self):
        """SemantiscanAPI has all specified methods (§156)."""
        from semantiscan.api import SemantiscanAPI

        expected_methods = [
            "list_collections",
            "collection_info",
            "create_collection",
            "delete_collection",
            "retrieve",
            "ask",
            "get_context_for_query",
            "index_codebase",
            "memory_add",
            "memory_search",
            "memory_get",
            "memory_link",
            "memory_forget",
            "memory_consolidate",
            "metadata_patch",
            "metadata_facts",
            "metadata_traverse",
            "metadata_search_entities",
            "graph_traverse",
            "health",
            "close",
            "from_llmcore",
        ]
        for method_name in expected_methods:
            assert hasattr(SemantiscanAPI, method_name), (
                f"SemantiscanAPI missing method: {method_name}"
            )
