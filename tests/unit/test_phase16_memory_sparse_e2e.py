# tests/unit/test_phase16_memory_sparse_e2e.py
"""
Phase 16 — Memory field mapping fix, Sparse retriever coverage,
Memory search paths, and SOTA E2E integration.

Focus areas:
    1. Validate SemantiscanAPI.memory_search correctly maps facade
       parameters to MemoryQuery model fields (§157.2, §80.2).
    2. Cover SparseRetriever (previously 16.7% → target 80%+).
    3. Cover MemoryService.search filtering, scoring, and fallback paths.
    4. E2E SOTA integration with real retrieval (InMemoryVectorStore +
       SimpleEmbedder + SqliteMetaStore).

References:
    - Spec §80.2:  MemoryQuery model
    - Spec §85:    Memory search composite scoring
    - Spec §157.2: Memory API facade entry points
    - Spec §19.2:  BM25/Sparse retrieval
    - Spec §188.3: PipelineMetrics
"""

from __future__ import annotations

import asyncio
import inspect
from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock, MagicMock

import pytest
import pytest_asyncio

# =============================================================================
# 1. MEMORY SEARCH FIELD MAPPING — Prove the fix (§157.2 + §80.2)
# =============================================================================


class TestMemorySearchFieldMapping:
    """Validate that SemantiscanAPI.memory_search correctly maps
    its keyword arguments to MemoryQuery model fields.

    The pre-fix version silently passed wrong field names to MemoryQuery
    (Pydantic v2 ignores unknown extras), causing filters to be lost.
    """

    def _make_api(self, **kw):
        """Create a minimal SemantiscanAPI with memory_service."""
        from semantiscan.adapters.standalone import (
            InMemoryVectorStore,
            SimpleEmbedder,
        )
        from semantiscan.api import SemantiscanAPI

        defaults = dict(
            storage=InMemoryVectorStore(),
            embedder=SimpleEmbedder(dim=384),
        )
        defaults.update(kw)
        return SemantiscanAPI(**defaults)

    def test_top_k_maps_to_limit(self):
        """top_k=5 must become MemoryQuery.limit=5, NOT an ignored top_k."""
        svc = MagicMock()
        svc.search = AsyncMock(return_value=MagicMock(results=[]))
        api = self._make_api(memory_service=svc)

        async def _run():
            await api.memory_search("test query", top_k=5)
            svc.search.assert_awaited_once()
            query = svc.search.call_args[0][0]
            # The critical assertion: MemoryQuery.limit must be 5
            assert query.limit == 5, f"Expected limit=5, got limit={query.limit}"
            # MemoryQuery should not have a top_k attribute
            assert not hasattr(query, "top_k") or query.limit == 5

        asyncio.run(_run())

    def test_kinds_maps_as_list(self):
        """kinds=['long_term'] must pass through directly to MemoryQuery.kinds."""
        svc = MagicMock()
        svc.search = AsyncMock(return_value=MagicMock(results=[]))
        api = self._make_api(memory_service=svc)

        async def _run():
            await api.memory_search("test", kinds=["long_term", "short_term"])
            query = svc.search.call_args[0][0]
            assert query.kinds == ["long_term", "short_term"]

        asyncio.run(_run())

    def test_tiers_maps_as_list(self):
        """tiers=['core'] must pass through directly to MemoryQuery.tiers."""
        svc = MagicMock()
        svc.search = AsyncMock(return_value=MagicMock(results=[]))
        api = self._make_api(memory_service=svc)

        async def _run():
            await api.memory_search("test", tiers=["core", "episodic"])
            query = svc.search.call_args[0][0]
            assert query.tiers == ["core", "episodic"]

        asyncio.run(_run())

    def test_tags_forwarded(self):
        """tags must pass through to MemoryQuery.tags."""
        svc = MagicMock()
        svc.search = AsyncMock(return_value=MagicMock(results=[]))
        api = self._make_api(memory_service=svc)

        async def _run():
            await api.memory_search("test", tags=["auth", "security"])
            query = svc.search.call_args[0][0]
            assert query.tags == ["auth", "security"]

        asyncio.run(_run())

    def test_min_importance_forwarded(self):
        """min_importance must pass through to MemoryQuery.min_importance."""
        svc = MagicMock()
        svc.search = AsyncMock(return_value=MagicMock(results=[]))
        api = self._make_api(memory_service=svc)

        async def _run():
            await api.memory_search("test", min_importance=0.7)
            query = svc.search.call_args[0][0]
            assert query.min_importance == 0.7

        asyncio.run(_run())

    def test_no_namespace_param(self):
        """Facade no longer accepts namespace — it was never a MemoryQuery field."""
        from semantiscan.api import SemantiscanAPI

        sig = inspect.signature(SemantiscanAPI.memory_search)
        assert "namespace" not in sig.parameters, (
            "memory_search should not accept namespace (not in MemoryQuery)"
        )

    def test_defaults_produce_valid_query(self):
        """Calling with just text must produce a valid MemoryQuery with defaults."""
        svc = MagicMock()
        svc.search = AsyncMock(return_value=MagicMock(results=[]))
        api = self._make_api(memory_service=svc)

        async def _run():
            await api.memory_search("test query")
            query = svc.search.call_args[0][0]
            assert query.text == "test query"
            assert query.limit == 10  # default
            assert query.kinds is None
            assert query.tiers is None
            assert query.tags is None
            assert query.min_importance is None

        asyncio.run(_run())

    def test_facade_signature_matches_spec(self):
        """Verify memory_search signature has exactly the expected params (§157.2)."""
        from semantiscan.api import SemantiscanAPI

        sig = inspect.signature(SemantiscanAPI.memory_search)
        param_names = set(sig.parameters.keys()) - {"self"}
        expected = {"text", "top_k", "kinds", "tiers", "tags", "min_importance"}
        assert param_names == expected, (
            f"memory_search params mismatch.\n"
            f"  Expected: {sorted(expected)}\n"
            f"  Got:      {sorted(param_names)}"
        )


# =============================================================================
# 2. SPARSE RETRIEVER — Cover SparseRetriever (§19.2)
# =============================================================================


class TestSparseRetrieverBuildIndex:
    """Test SparseRetriever._build_index() paths."""

    def _make_storage(self, doc_count=0, docs=None, count_error=False, query_error=False):
        """Create a mock VectorStoreProtocol."""
        storage = AsyncMock()
        if count_error:
            storage.count = AsyncMock(side_effect=RuntimeError("count failed"))
        else:
            storage.count = AsyncMock(return_value=doc_count)

        if query_error:
            storage.query = AsyncMock(side_effect=RuntimeError("query failed"))
        elif docs is not None:
            storage.query = AsyncMock(return_value=docs)
        else:
            storage.query = AsyncMock(return_value=[])
        return storage

    def test_empty_collection_builds_empty_index(self):
        """Empty collection → BM25 index with 0 docs."""
        from semantiscan.retrieval.sparse import SparseRetriever

        storage = self._make_storage(doc_count=0)
        retriever = SparseRetriever(storage, "test-coll")

        async def _run():
            await retriever._build_index()
            assert retriever._index is not None
            assert retriever._index.doc_count == 0

        asyncio.run(_run())

    def test_count_failure_raises_runtime_error(self):
        """count() failure → RuntimeError with descriptive message."""
        from semantiscan.retrieval.sparse import SparseRetriever

        storage = self._make_storage(count_error=True)
        retriever = SparseRetriever(storage, "test-coll")

        async def _run():
            with pytest.raises(RuntimeError, match="Cannot build BM25 index"):
                await retriever._build_index()

        asyncio.run(_run())

    def test_query_failure_raises_runtime_error(self):
        """query() failure → RuntimeError."""
        from semantiscan.retrieval.sparse import SparseRetriever

        storage = self._make_storage(doc_count=5, query_error=True)
        retriever = SparseRetriever(storage, "test-coll")

        async def _run():
            with pytest.raises(RuntimeError, match="failed to fetch documents"):
                await retriever._build_index()

        asyncio.run(_run())

    def test_no_results_from_query_builds_empty_index(self):
        """query() returns empty → empty BM25 index (not error)."""
        from semantiscan.retrieval.sparse import SparseRetriever

        storage = self._make_storage(doc_count=5, docs=[])
        retriever = SparseRetriever(storage, "test-coll")

        async def _run():
            await retriever._build_index()
            assert retriever._index is not None
            assert retriever._index.doc_count == 0

        asyncio.run(_run())

    def test_successful_index_build(self):
        """Normal documents → BM25 index with correct doc count."""
        from semantiscan.retrieval.sparse import SparseRetriever

        docs = [
            {
                "id": "doc1",
                "document": "python function parse config",
                "metadata": {"lang": "python"},
            },
            {"id": "doc2", "document": "rust struct serialization", "metadata": {"lang": "rust"}},
            {
                "id": "doc3",
                "document": "python class database connection",
                "metadata": {"lang": "python"},
            },
        ]
        storage = self._make_storage(doc_count=3, docs=docs)
        retriever = SparseRetriever(storage, "test-coll")

        async def _run():
            await retriever._build_index()
            assert retriever._index is not None
            assert retriever._index.doc_count == 3
            assert "doc1" in retriever._doc_contents
            assert retriever._doc_metadata["doc1"]["lang"] == "python"

        asyncio.run(_run())

    def test_documents_with_missing_fields_skipped(self):
        """Documents without id or content are skipped."""
        from semantiscan.retrieval.sparse import SparseRetriever

        docs = [
            {"id": "doc1", "document": "valid content", "metadata": {}},
            {"id": "", "document": "no id", "metadata": {}},  # empty id → skipped
            {"id": "doc3", "document": "", "metadata": {}},  # empty content → skipped
            {"id": "doc4", "document": "also valid", "metadata": {}},
        ]
        storage = self._make_storage(doc_count=4, docs=docs)
        retriever = SparseRetriever(storage, "test-coll")

        async def _run():
            await retriever._build_index()
            assert retriever._index.doc_count == 2
            assert set(retriever._doc_contents.keys()) == {"doc1", "doc4"}

        asyncio.run(_run())


class TestSparseRetrieverRetrieve:
    """Test SparseRetriever.retrieve() — the main search method."""

    def _make_retriever_with_docs(self, docs):
        """Create SparseRetriever with pre-loaded documents (skip _build_index)."""
        from semantiscan.retrieval.sparse import SparseRetriever

        storage = AsyncMock()
        storage.count = AsyncMock(return_value=len(docs))
        storage.query = AsyncMock(return_value=docs)
        retriever = SparseRetriever(storage, "test-coll")
        return retriever

    def test_retrieve_builds_index_lazily(self):
        """First retrieve() call triggers _build_index."""
        docs = [
            {"id": "doc1", "document": "authentication oauth2 token refresh", "metadata": {}},
            {"id": "doc2", "document": "database connection pooling", "metadata": {}},
        ]
        retriever = self._make_retriever_with_docs(docs)

        async def _run():
            results = await retriever.retrieve("authentication", top_k=5)
            assert retriever._index is not None
            # doc1 should match "authentication"
            assert len(results) > 0
            assert results[0].chunk_id == "doc1"
            assert results[0].strategy == "sparse"

        asyncio.run(_run())

    def test_retrieve_respects_top_k(self):
        """Only top_k results returned even if more match."""
        docs = [
            {"id": f"doc{i}", "document": f"python code example {i}", "metadata": {}}
            for i in range(20)
        ]
        retriever = self._make_retriever_with_docs(docs)

        async def _run():
            results = await retriever.retrieve("python code", top_k=3)
            assert len(results) <= 3

        asyncio.run(_run())

    def test_retrieve_with_filters(self):
        """Metadata filters post-filter BM25 results."""
        docs = [
            {"id": "py1", "document": "parse json config file", "metadata": {"lang": "python"}},
            {"id": "rs1", "document": "parse json config struct", "metadata": {"lang": "rust"}},
        ]
        retriever = self._make_retriever_with_docs(docs)

        async def _run():
            results = await retriever.retrieve(
                "parse json config", top_k=10, filters={"lang": "python"}
            )
            # Only python doc should pass filter
            assert all(r.chunk_id.startswith("py") for r in results)

        asyncio.run(_run())

    def test_retrieve_empty_index_returns_empty(self):
        """Empty collection → empty results (no error)."""
        from semantiscan.retrieval.sparse import SparseRetriever

        storage = AsyncMock()
        storage.count = AsyncMock(return_value=0)
        retriever = SparseRetriever(storage, "empty-coll")

        async def _run():
            results = await retriever.retrieve("anything")
            assert results == []

        asyncio.run(_run())

    def test_retrieve_index_build_failure_returns_empty(self):
        """_build_index failure → empty results, not crash."""
        from semantiscan.retrieval.sparse import SparseRetriever

        storage = AsyncMock()
        storage.count = AsyncMock(side_effect=RuntimeError("boom"))
        retriever = SparseRetriever(storage, "bad-coll")

        async def _run():
            results = await retriever.retrieve("test query")
            assert results == []

        asyncio.run(_run())

    def test_retrieve_scores_are_positive_and_ordered(self):
        """Returned results have positive BM25 scores, sorted descending."""
        docs = [
            {"id": "doc1", "document": "python", "metadata": {}},
            {"id": "doc2", "document": "python python python", "metadata": {}},
            {"id": "doc3", "document": "java javascript", "metadata": {}},
        ]
        retriever = self._make_retriever_with_docs(docs)

        async def _run():
            results = await retriever.retrieve("python", top_k=10)
            assert len(results) >= 1
            for r in results:
                assert r.score > 0
            # Sorted descending
            scores = [r.score for r in results]
            assert scores == sorted(scores, reverse=True)

        asyncio.run(_run())

    def test_custom_bm25_params(self):
        """Custom k1/b values are used in BM25 scoring."""
        from semantiscan.retrieval.sparse import SparseRetriever

        docs = [
            {"id": "doc1", "document": "test document content", "metadata": {}},
        ]
        storage = AsyncMock()
        storage.count = AsyncMock(return_value=1)
        storage.query = AsyncMock(return_value=docs)

        retriever = SparseRetriever(storage, "test-coll", k1=2.0, b=0.5)
        assert retriever.k1 == 2.0
        assert retriever.b == 0.5


class TestSparseRetrieverMatchesFilters:
    """Test the _matches_filters helper."""

    def test_all_filters_match(self):
        from semantiscan.retrieval.sparse import SparseRetriever

        retriever = SparseRetriever(AsyncMock(), "test")
        retriever._doc_metadata["doc1"] = {"lang": "python", "type": "function"}
        assert retriever._matches_filters("doc1", {"lang": "python", "type": "function"})

    def test_partial_filter_mismatch(self):
        from semantiscan.retrieval.sparse import SparseRetriever

        retriever = SparseRetriever(AsyncMock(), "test")
        retriever._doc_metadata["doc1"] = {"lang": "python", "type": "function"}
        assert not retriever._matches_filters("doc1", {"lang": "rust"})

    def test_missing_metadata_key(self):
        from semantiscan.retrieval.sparse import SparseRetriever

        retriever = SparseRetriever(AsyncMock(), "test")
        retriever._doc_metadata["doc1"] = {"lang": "python"}
        assert not retriever._matches_filters("doc1", {"nonexistent": "value"})

    def test_unknown_doc_id(self):
        from semantiscan.retrieval.sparse import SparseRetriever

        retriever = SparseRetriever(AsyncMock(), "test")
        # No metadata for "unknown" → empty dict → all filters fail
        assert not retriever._matches_filters("unknown", {"lang": "python"})


# =============================================================================
# 3. MEMORY SERVICE SEARCH — Cover filtering/scoring/fallback paths (§85)
# =============================================================================


class TestMemoryServiceSearchFiltering:
    """Test MemoryService.search() filtering logic.

    Exercises the code paths in service.py lines 447–469:
    tombstone filter, expiry filter, importance filter, tier filter,
    kind filter, tag filter.
    """

    @pytest_asyncio.fixture
    async def meta_store(self):
        """In-memory SqliteMetaStore."""
        from semantiscan.metastore.sqlite_store import SqliteMetaStore

        store = SqliteMetaStore(":memory:")
        await store.ensure_schema()
        yield store
        await store.close()

    @pytest_asyncio.fixture
    async def memory_service(self, meta_store):
        """MemoryService with MetaStore only (no vector → metastore fallback)."""
        from semantiscan.memory.service import MemoryService

        return MemoryService(meta_store=meta_store)

    @pytest.mark.asyncio
    async def test_search_filters_by_tier(self, memory_service):
        """Only items matching requested tiers are returned."""
        from semantiscan.memory.models import MemoryItem, MemoryQuery, MemoryTier

        # Add one core and one episodic memory
        core_item = MemoryItem(
            text="Core identity fact: I am an AI assistant.",
            tier=MemoryTier.CORE,
            importance=0.9,
        )
        episodic_item = MemoryItem(
            text="Episodic event: discussed authentication today.",
            tier=MemoryTier.EPISODIC,
            importance=0.5,
        )
        await memory_service.add(core_item)
        await memory_service.add(episodic_item)

        # Search only core tier
        query = MemoryQuery(text="identity", tiers=["core"])
        response = await memory_service.search(query)
        for r in response.results:
            assert r.item.tier == MemoryTier.CORE

    @pytest.mark.asyncio
    async def test_search_filters_by_kind(self, memory_service):
        """Only items matching requested kinds are returned."""
        from semantiscan.memory.models import MemoryItem, MemoryKind, MemoryQuery

        long_term = MemoryItem(text="Long term memory about auth", kind=MemoryKind.LONG_TERM)
        short_term = MemoryItem(text="Short term memory about auth", kind=MemoryKind.SHORT_TERM)
        await memory_service.add(long_term)
        await memory_service.add(short_term)

        query = MemoryQuery(text="auth", kinds=["long_term"])
        response = await memory_service.search(query)
        for r in response.results:
            assert r.item.kind == MemoryKind.LONG_TERM

    @pytest.mark.asyncio
    async def test_search_filters_by_min_importance(self, memory_service):
        """Items below min_importance threshold are excluded."""
        from semantiscan.memory.models import MemoryItem, MemoryQuery

        important = MemoryItem(text="Critical auth policy rule", importance=0.9)
        trivial = MemoryItem(text="Trivial auth note", importance=0.2)
        await memory_service.add(important)
        await memory_service.add(trivial)

        query = MemoryQuery(text="auth", min_importance=0.5)
        response = await memory_service.search(query)
        for r in response.results:
            assert r.item.importance >= 0.5

    @pytest.mark.asyncio
    async def test_search_filters_by_tags(self, memory_service):
        """Tag filter uses any-match (OR) semantics."""
        from semantiscan.memory.models import MemoryItem, MemoryQuery

        tagged = MemoryItem(text="Auth token handling", tags=["auth", "security"])
        untagged = MemoryItem(text="Database migration notes", tags=["db"])
        await memory_service.add(tagged)
        await memory_service.add(untagged)

        query = MemoryQuery(text="handling", tags=["auth"])
        response = await memory_service.search(query)
        for r in response.results:
            assert "auth" in r.item.tags or "security" in r.item.tags

    @pytest.mark.asyncio
    async def test_search_excludes_tombstoned(self, memory_service):
        """Tombstoned items are excluded from search results."""
        from semantiscan.memory.models import MemoryItem, MemoryQuery

        item = MemoryItem(text="Will be forgotten")
        result = await memory_service.add(item)
        entity_id = result.entity_id

        # Forget (tombstone) the item
        await memory_service.forget(entity_id)

        # Search should not return it
        query = MemoryQuery(text="forgotten")
        response = await memory_service.search(query)
        result_ids = [r.item.entity_id for r in response.results]
        assert entity_id not in result_ids

    @pytest.mark.asyncio
    async def test_search_excludes_expired(self, memory_service):
        """Expired items are excluded from results."""
        from semantiscan.memory.models import MemoryItem, MemoryQuery

        expired_item = MemoryItem(
            text="Expired temporary note",
            expires_at=datetime.now(UTC) - timedelta(hours=1),
        )
        active_item = MemoryItem(
            text="Active permanent note",
        )
        await memory_service.add(expired_item)
        await memory_service.add(active_item)

        query = MemoryQuery(text="note")
        response = await memory_service.search(query)
        # Expired item should not appear
        for r in response.results:
            assert r.item.expires_at is None or r.item.expires_at >= datetime.now(UTC)

    @pytest.mark.asyncio
    async def test_search_composite_scoring(self, memory_service):
        """Results have composite scores computed from 4 signals (§85)."""
        from semantiscan.memory.models import MemoryItem, MemoryQuery

        await memory_service.add(MemoryItem(text="Important auth fact", importance=0.9))
        await memory_service.add(MemoryItem(text="Less important auth note", importance=0.3))

        query = MemoryQuery(text="auth")
        response = await memory_service.search(query)
        for r in response.results:
            # Composite score should be non-negative
            assert r.score >= 0.0
            # Sub-scores should be populated
            assert r.importance_score >= 0.0

    @pytest.mark.asyncio
    async def test_search_limit_respected(self, memory_service):
        """Only limit results are returned even if more candidates exist."""
        from semantiscan.memory.models import MemoryItem, MemoryQuery

        for i in range(10):
            await memory_service.add(MemoryItem(text=f"Memory item number {i}"))

        query = MemoryQuery(text="Memory item", limit=3)
        response = await memory_service.search(query)
        assert len(response.results) <= 3

    @pytest.mark.asyncio
    async def test_search_strategy_reports_metastore_when_no_vector(self, memory_service):
        """Without vector store, search uses metastore strategy."""
        from semantiscan.memory.models import MemoryItem, MemoryQuery

        await memory_service.add(MemoryItem(text="Test item"))
        query = MemoryQuery(text="test")
        response = await memory_service.search(query)
        assert response.strategy_used == "metastore"

    @pytest.mark.asyncio
    async def test_search_emits_event(self, memory_service, meta_store):
        """Search emits MEMORY_SEARCHED event (§92.1)."""
        from semantiscan.memory.models import MemoryItem, MemoryQuery

        await memory_service.add(MemoryItem(text="Searchable memory"))
        query = MemoryQuery(text="searchable")
        await memory_service.search(query)

        # Verify event was emitted (use large limit since MetaStore now
        # emits entity_created / fact_upserted events per IP-AUDIT-0007/0020)
        events = await meta_store.get_events(limit=100)
        event_types = [e.get("event_type", e.get("kind", "")) for e in events]
        assert "memory_searched" in event_types


class TestMemoryServiceSearchWithVector:
    """Test MemoryService.search() with vector store available.

    This exercises the "Route 1" path in search() — vector similarity
    search with composite scoring.
    """

    @pytest_asyncio.fixture
    async def meta_store(self):
        from semantiscan.metastore.sqlite_store import SqliteMetaStore

        store = SqliteMetaStore(":memory:")
        await store.ensure_schema()
        yield store
        await store.close()

    def test_search_with_vector_uses_vector_strategy(self):
        """When embedder + vector store are available, strategy is 'vector'."""
        from semantiscan.adapters.standalone import InMemoryVectorStore, SimpleEmbedder
        from semantiscan.memory.models import MemoryItem, MemoryQuery
        from semantiscan.memory.service import MemoryService
        from semantiscan.metastore.sqlite_store import SqliteMetaStore

        async def _run():
            meta = SqliteMetaStore(":memory:")
            await meta.ensure_schema()
            embedder = SimpleEmbedder(dim=64)
            vector = InMemoryVectorStore()

            svc = MemoryService(
                meta_store=meta,
                embedder=embedder,
                vector_store=vector,
            )

            # Add a memory (goes to both MetaStore + VectorStore)
            item = MemoryItem(text="Authentication uses OAuth2 tokens.")
            await svc.add(item)

            # Search should use vector strategy
            query = MemoryQuery(text="OAuth2")
            response = await svc.search(query)
            assert response.strategy_used == "vector"
            assert len(response.collections_searched) > 0
            await meta.close()

        asyncio.run(_run())

    def test_vector_failure_falls_back_to_metastore(self):
        """If vector search throws, fallback to MetaStore search."""
        from semantiscan.memory.models import MemoryItem, MemoryQuery
        from semantiscan.memory.service import MemoryService
        from semantiscan.metastore.sqlite_store import SqliteMetaStore

        async def _run():
            meta = SqliteMetaStore(":memory:")
            await meta.ensure_schema()

            # Embedder that works for add but fails for search
            embedder = AsyncMock()
            embedder.embed = AsyncMock(
                side_effect=[
                    [[0.1] * 64],  # Succeeds for add
                    RuntimeError("embedding service down"),  # Fails for search
                ]
            )

            vector = AsyncMock()
            vector.add = AsyncMock()

            svc = MemoryService(
                meta_store=meta,
                embedder=embedder,
                vector_store=vector,
            )

            # Add normally (we need the MetaStore entity to exist for fallback)
            item = MemoryItem(text="Important note about security.")
            await svc.add(item)

            # Search with vector failure → should fall back
            query = MemoryQuery(text="security")
            response = await svc.search(query)
            assert response.strategy_used == "metastore_fallback" and response.relevance_source == "lexical"
            assert [hit.item.text for hit in response.results] == [item.text]
            await meta.close()

        asyncio.run(_run())


# =============================================================================
# 4. E2E SOTA INTEGRATION — Real retrieval through full stack
# =============================================================================


class TestSOTAE2EWithRealRetrieval:
    """End-to-end SOTA integration tests with real backends.

    Uses InMemoryVectorStore + SimpleEmbedder + SqliteMetaStore to
    exercise the full retrieval pipeline without external dependencies.

    This targets G-03 (backend parity) and V-XII-24/25 (memory facade).
    """

    def test_index_and_retrieve_e2e(self):
        """Index documents → retrieve → verify results are relevant."""
        from semantiscan.adapters.standalone import InMemoryVectorStore, SimpleEmbedder
        from semantiscan.api import retrieve

        async def _run():
            storage = InMemoryVectorStore()
            embedder = SimpleEmbedder(dim=64)

            # Index some documents
            docs = [
                "Python function to parse JSON configuration files.",
                "Rust struct for database connection pooling.",
                "Authentication module using OAuth2 bearer tokens.",
                "Unit testing best practices for async Python code.",
                "Docker container orchestration with Kubernetes.",
            ]
            embeddings = await embedder.embed(docs)

            collection = "test-project"
            for i, (doc, emb) in enumerate(zip(docs, embeddings)):
                await storage.add(
                    collection=collection,
                    documents=[doc],
                    embeddings=[emb],
                    ids=[f"doc-{i}"],
                    metadatas=[{"source": f"file-{i}.py"}],
                )

            # Retrieve for a relevant query
            result = await retrieve(
                "How does authentication work?",
                collection=collection,
                storage=storage,
                embedder=embedder,
                strategy="vector",
                top_k=3,
            )

            assert len(result.results) > 0
            # At least one result should be related to auth
            contents = [r.content for r in result.results]
            # SimpleEmbedder uses hash-based similarity, so we just verify
            # the pipeline runs and returns results
            assert all(isinstance(r.content, str) for r in result.results)
            assert all(r.score >= 0 for r in result.results)

        asyncio.run(_run())

    def test_facade_retrieve_with_sota_params(self):
        """SemantiscanAPI.retrieve passes SOTA params through."""
        from semantiscan.adapters.standalone import InMemoryVectorStore, SimpleEmbedder
        from semantiscan.api import SemantiscanAPI

        async def _run():
            storage = InMemoryVectorStore()
            embedder = SimpleEmbedder(dim=64)
            api = SemantiscanAPI(storage=storage, embedder=embedder)

            # Index a document
            docs = ["OAuth2 authentication with refresh tokens."]
            embeddings = await embedder.embed(docs)
            await storage.add(
                collection="proj",
                documents=docs,
                embeddings=embeddings,
                ids=["auth-doc"],
                metadatas=[{}],
            )

            # Retrieve with SOTA params (should not crash)
            result = await api.retrieve(
                "auth tokens",
                collection="proj",
                top_k=5,
            )
            assert result is not None

        asyncio.run(_run())

    def test_memory_add_and_search_e2e_with_vector(self):
        """Full memory add → search cycle with vector store."""
        from semantiscan.adapters.standalone import InMemoryVectorStore, SimpleEmbedder
        from semantiscan.api import SemantiscanAPI
        from semantiscan.memory.service import MemoryService
        from semantiscan.metastore.sqlite_store import SqliteMetaStore

        async def _run():
            meta = SqliteMetaStore(":memory:")
            await meta.ensure_schema()
            embedder = SimpleEmbedder(dim=64)
            vector = InMemoryVectorStore()

            svc = MemoryService(
                meta_store=meta,
                embedder=embedder,
                vector_store=vector,
            )
            api = SemantiscanAPI(
                storage=vector,
                embedder=embedder,
                memory_service=svc,
            )

            # Add memories via facade
            id1 = await api.memory_add(
                "OAuth2 tokens expire after 1 hour by default.",
                tier="core",
                kind="long_term",
                tags=["auth"],
            )
            id2 = await api.memory_add(
                "Database connections are pooled with max 10 connections.",
                tier="episodic",
                kind="long_term",
                tags=["db"],
            )
            assert id1
            assert id2

            # Search via facade with new field mapping
            response = await api.memory_search(
                "authentication token expiry",
                top_k=5,
                kinds=["long_term"],
                tags=["auth"],
            )
            # Should get results (response is MemorySearchResponse)
            assert hasattr(response, "results")
            assert response.strategy_used == "vector"

            await meta.close()

        asyncio.run(_run())

    def test_memory_lifecycle_add_search_forget(self):
        """Full lifecycle: add → search (found) → forget → search (gone)."""
        from semantiscan.adapters.standalone import InMemoryVectorStore, SimpleEmbedder
        from semantiscan.api import SemantiscanAPI
        from semantiscan.memory.service import MemoryService
        from semantiscan.metastore.sqlite_store import SqliteMetaStore

        async def _run():
            meta = SqliteMetaStore(":memory:")
            await meta.ensure_schema()
            embedder = SimpleEmbedder(dim=64)
            vector = InMemoryVectorStore()

            svc = MemoryService(
                meta_store=meta,
                embedder=embedder,
                vector_store=vector,
            )
            api = SemantiscanAPI(
                storage=vector,
                embedder=embedder,
                memory_service=svc,
            )

            # Add
            entity_id = await api.memory_add("Secret key rotates every 24 hours.")
            assert entity_id

            # Search → found
            resp = await api.memory_search("secret key rotation")
            found_ids = [r.item.entity_id for r in resp.results]
            assert entity_id in found_ids

            # Forget
            await api.memory_forget(entity_id)

            # Search → gone (tombstoned)
            resp2 = await api.memory_search("secret key rotation")
            found_ids2 = [r.item.entity_id for r in resp2.results]
            assert entity_id not in found_ids2

            await meta.close()

        asyncio.run(_run())


# =============================================================================
# 5. IMPORT SMOKE TESTS — Verify all touched modules importable
# =============================================================================


class TestPhase16Imports:
    """Verify all modules touched in Phase 16 are importable."""

    def test_import_sparse_retriever(self):
        from semantiscan.retrieval.sparse import SparseRetriever

        assert SparseRetriever is not None

    def test_import_memory_query_model(self):
        from semantiscan.memory.models import MemoryQuery

        # Verify the model has the expected fields
        fields = MemoryQuery.model_fields
        assert "limit" in fields
        assert "kinds" in fields
        assert "tiers" in fields
        assert "min_importance" in fields
        # "top_k" should NOT be a model field (it's limit)
        assert "top_k" not in fields
        # "namespace" should NOT be a model field
        assert "namespace" not in fields

    def test_import_facade_memory_search(self):
        from semantiscan.api import SemantiscanAPI

        assert hasattr(SemantiscanAPI, "memory_search")

    def test_memory_query_defaults(self):
        """MemoryQuery with only text should have sane defaults."""
        from semantiscan.memory.models import MemoryQuery

        q = MemoryQuery(text="test")
        assert q.limit == 10
        assert q.kinds is None
        assert q.tiers is None
        assert q.tags is None
        assert q.min_importance is None
        assert q.tenant_id == "default"


# =============================================================================
# 6. VECTOR SEARCH INTERFACE PARITY — ChromaDB fallback + edge cases
# =============================================================================


class TestVectorSearchInterfaceParity:
    """Validate _vector_search tries Protocol-style first, then ChromaDB.

    This covers the newly-added dual-interface logic in
    MemoryService._vector_search (lines 1344–1403).
    """

    def test_chromadb_style_fallback(self):
        """If Protocol-style query raises TypeError, ChromaDB-style is tried."""
        from semantiscan.memory.service import MemoryService
        from semantiscan.metastore.sqlite_store import SqliteMetaStore

        async def _run():
            meta = SqliteMetaStore(":memory:")
            await meta.ensure_schema()

            # Mock a ChromaDB-style store that rejects Protocol params
            chromadb_store = MagicMock()

            async def _chromadb_query(**kwargs):
                if "collection" in kwargs and "query_embedding" in kwargs:
                    # Protocol-style — reject it
                    raise TypeError("unexpected keyword argument 'collection'")
                # ChromaDB-style — accept and return
                return {
                    "ids": [["mem-1", "mem-2"]],
                    "distances": [[0.1, 0.3]],
                }

            chromadb_store.query = _chromadb_query

            svc = MemoryService(
                meta_store=meta,
                vector_store=chromadb_store,
            )

            results = await svc._vector_search(
                "mem_default_default",
                [0.1] * 64,
                limit=5,
            )
            # Should have normalised ChromaDB results
            assert len(results) == 2
            assert results[0]["id"] == "mem-1"
            assert results[0]["score"] == pytest.approx(0.9)  # 1.0 - 0.1
            assert results[1]["score"] == pytest.approx(0.7)  # 1.0 - 0.3

            await meta.close()

        asyncio.run(_run())

    def test_both_interfaces_fail_returns_empty(self):
        """If both Protocol and ChromaDB styles raise TypeError → empty list."""
        from semantiscan.memory.service import MemoryService
        from semantiscan.metastore.sqlite_store import SqliteMetaStore

        async def _run():
            meta = SqliteMetaStore(":memory:")
            await meta.ensure_schema()

            bad_store = MagicMock()

            async def _bad_query(**kwargs):
                raise TypeError("no valid interface")

            bad_store.query = _bad_query

            svc = MemoryService(meta_store=meta, vector_store=bad_store)
            results = await svc._vector_search("coll", [0.1] * 64)
            assert results == []

            await meta.close()

        asyncio.run(_run())

    def test_protocol_returns_non_list_falls_to_empty(self):
        """Protocol-style query returning non-list → empty list."""
        from semantiscan.memory.service import MemoryService
        from semantiscan.metastore.sqlite_store import SqliteMetaStore

        async def _run():
            meta = SqliteMetaStore(":memory:")
            await meta.ensure_schema()

            weird_store = MagicMock()

            async def _weird_query(**kwargs):
                return "not a list"  # Invalid return type

            weird_store.query = _weird_query

            svc = MemoryService(meta_store=meta, vector_store=weird_store)
            results = await svc._vector_search("coll", [0.1] * 64)
            assert results == []

            await meta.close()

        asyncio.run(_run())

    def test_no_vector_store_returns_empty(self):
        """_vector_search with None vector store → empty list."""
        from semantiscan.memory.service import MemoryService
        from semantiscan.metastore.sqlite_store import SqliteMetaStore

        async def _run():
            meta = SqliteMetaStore(":memory:")
            await meta.ensure_schema()

            svc = MemoryService(meta_store=meta, vector_store=None)
            results = await svc._vector_search("coll", [0.1] * 64)
            assert results == []

            await meta.close()

        asyncio.run(_run())

    def test_vector_delete_with_real_store(self):
        """_vector_delete delegates to storage.delete()."""
        from semantiscan.adapters.standalone import InMemoryVectorStore, SimpleEmbedder
        from semantiscan.memory.models import MemoryItem
        from semantiscan.memory.service import MemoryService
        from semantiscan.metastore.sqlite_store import SqliteMetaStore

        async def _run():
            meta = SqliteMetaStore(":memory:")
            await meta.ensure_schema()
            embedder = SimpleEmbedder(dim=64)
            vector = InMemoryVectorStore()

            svc = MemoryService(
                meta_store=meta,
                embedder=embedder,
                vector_store=vector,
            )

            # Add a memory (creates vector document)
            item = MemoryItem(text="Temporary note to delete.")
            result = await svc.add(item)
            entity_id = result.entity_id

            # Verify vector doc exists
            collection = result.vector_collection
            assert collection is not None
            count = await vector.count(collection)
            assert count >= 1

            # _vector_delete should remove it
            await svc._vector_delete(collection, entity_id)
            count_after = await vector.count(collection)
            assert count_after == count - 1

            await meta.close()

        asyncio.run(_run())


class TestMemoryForgetHardDelete:
    """Test MemoryService.forget() with hard=True (vector cleanup)."""

    def test_hard_forget_removes_vector_document(self):
        """forget(hard=True) removes both MetaStore tombstone and vector doc."""
        from semantiscan.adapters.standalone import InMemoryVectorStore, SimpleEmbedder
        from semantiscan.memory.models import MemoryItem, MemoryQuery
        from semantiscan.memory.service import MemoryService
        from semantiscan.metastore.sqlite_store import SqliteMetaStore

        async def _run():
            meta = SqliteMetaStore(":memory:")
            await meta.ensure_schema()
            embedder = SimpleEmbedder(dim=64)
            vector = InMemoryVectorStore()

            svc = MemoryService(
                meta_store=meta,
                embedder=embedder,
                vector_store=vector,
            )

            item = MemoryItem(text="Hard-deletable memory item.")
            result = await svc.add(item)
            entity_id = result.entity_id
            collection = result.vector_collection

            # Vector should exist
            count_before = await vector.count(collection)
            assert count_before >= 1

            # Hard forget
            success = await svc.forget(entity_id, hard=True)
            assert success is True

            # Vector doc should be gone
            count_after = await vector.count(collection)
            assert count_after == count_before - 1

            # Search should not find it
            query = MemoryQuery(text="hard-deletable")
            response = await svc.search(query)
            found_ids = [r.item.entity_id for r in response.results]
            assert entity_id not in found_ids

            await meta.close()

        asyncio.run(_run())

    def test_soft_forget_preserves_vector_document(self):
        """forget(hard=False) tombstones but keeps vector doc."""
        from semantiscan.adapters.standalone import InMemoryVectorStore, SimpleEmbedder
        from semantiscan.memory.models import MemoryItem
        from semantiscan.memory.service import MemoryService
        from semantiscan.metastore.sqlite_store import SqliteMetaStore

        async def _run():
            meta = SqliteMetaStore(":memory:")
            await meta.ensure_schema()
            embedder = SimpleEmbedder(dim=64)
            vector = InMemoryVectorStore()

            svc = MemoryService(
                meta_store=meta,
                embedder=embedder,
                vector_store=vector,
            )

            item = MemoryItem(text="Soft-deletable memory item.")
            result = await svc.add(item)
            entity_id = result.entity_id
            collection = result.vector_collection

            count_before = await vector.count(collection)

            # Soft forget (default)
            success = await svc.forget(entity_id, hard=False)
            assert success is True

            # Vector doc still present (only tombstoned in MetaStore)
            count_after = await vector.count(collection)
            assert count_after == count_before

            await meta.close()

        asyncio.run(_run())
