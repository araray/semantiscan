# tests/unit/test_retrieval/test_graph_pipeline_wiring.py
"""
Tests for graph_store/meta_store forwarding through the SOTA pipeline.

Verifies that the api.py functions (retrieve, ask, get_context_for_query)
and the SemantiscanAPI class correctly forward graph_store and meta_store
to get_retriever(), enabling graph-enhanced retrieval end-to-end.

Phase 9C integration wiring — completes the GraphEnhancedRetriever
pipeline by connecting api.py → get_retriever() → GraphEnhancedRetriever.

Spec references:
    - §100.2: Pattern 1 — Graph-Enhanced Vector Search
    - §156: SemantiscanAPI facade
    - Phase 9C CONTINUATION.md: "Next Steps → Integration with api.py"
"""

from __future__ import annotations

from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from semantiscan.api import SemantiscanAPI, ask, get_context_for_query, retrieve
from semantiscan.models.queries import (
    QueryResult,
    RetrievalBatch,
)

# ---------------------------------------------------------------------------
# Test doubles
# ---------------------------------------------------------------------------


class StubEmbedder:
    """Minimal EmbedderProtocol stub."""

    async def embed(self, texts: list[str], **kw: Any) -> list[list[float]]:
        return [[0.1, 0.2] for _ in texts]


class StubStorage:
    """Minimal VectorStoreProtocol stub."""

    async def query(
        self,
        collection: str,
        query_embedding: list[float],
        top_k: int = 10,
        filters: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        return []

    async def create_collection(self, name: str, **kw: Any) -> None:
        pass

    async def list_collections(self) -> list[str]:
        return ["test"]

    async def get_collection_info(self, name: str) -> dict[str, Any]:
        return {"name": name, "count": 0}


class StubLLM:
    """Minimal LLMProtocol stub."""

    async def chat(self, message: str, **kw: Any) -> str:
        return "stubbed answer"


class StubGraphStore:
    """Minimal GraphStoreProtocol stub for wiring verification."""

    async def traverse(self, entity_id: str, **kw: Any) -> list[dict[str, Any]]:
        return [{"entity_id": "neighbor-1", "rel_type": "CALLS"}]

    async def close(self) -> None:
        pass


class StubMetaStore:
    """Minimal MetaStoreProtocol stub for wiring verification."""

    async def get_metadata_batch(self, chunk_ids: list[str]) -> dict[str, Any]:
        return {}

    async def close(self) -> None:
        pass


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def embedder() -> StubEmbedder:
    return StubEmbedder()


@pytest.fixture
def storage() -> StubStorage:
    return StubStorage()


@pytest.fixture
def llm() -> StubLLM:
    return StubLLM()


@pytest.fixture
def graph_store() -> StubGraphStore:
    return StubGraphStore()


@pytest.fixture
def meta_store() -> StubMetaStore:
    return StubMetaStore()


# ===========================================================================
# 1. Standalone retrieve() forwards graph_store + meta_store
# ===========================================================================


class TestRetrieveGraphForwarding:
    """retrieve() passes graph_store and meta_store to get_retriever()."""

    @pytest.mark.asyncio
    async def test_retrieve_forwards_graph_store_to_get_retriever(
        self,
        embedder: StubEmbedder,
        storage: StubStorage,
        graph_store: StubGraphStore,
        meta_store: StubMetaStore,
    ) -> None:
        """graph_store and meta_store are forwarded to get_retriever()."""
        mock_retriever = AsyncMock()
        mock_retriever.retrieve.return_value = []

        with patch(
            "semantiscan.retrieval.get_retriever", return_value=mock_retriever
        ) as mock_factory:
            await retrieve(
                "test query",
                collection="test",
                storage=storage,
                embedder=embedder,
                strategy="graph_enhanced",
                graph_store=graph_store,
                metadata_store=meta_store,
            )

            mock_factory.assert_called_once()
            call_kwargs = mock_factory.call_args.kwargs
            assert call_kwargs["graph_store"] is graph_store
            assert call_kwargs["meta_store"] is meta_store

    @pytest.mark.asyncio
    async def test_retrieve_without_graph_store_passes_none(
        self,
        embedder: StubEmbedder,
        storage: StubStorage,
    ) -> None:
        """When graph_store is omitted, None is forwarded (backward compat)."""
        mock_retriever = AsyncMock()
        mock_retriever.retrieve.return_value = []

        with patch(
            "semantiscan.retrieval.get_retriever", return_value=mock_retriever
        ) as mock_factory:
            await retrieve(
                "test query",
                collection="test",
                storage=storage,
                embedder=embedder,
                strategy="vector",
            )

            call_kwargs = mock_factory.call_args.kwargs
            assert call_kwargs["graph_store"] is None
            assert call_kwargs["meta_store"] is None

    @pytest.mark.asyncio
    async def test_retrieve_metadata_store_serves_dual_purpose(
        self,
        embedder: StubEmbedder,
        storage: StubStorage,
        meta_store: StubMetaStore,
    ) -> None:
        """metadata_store param is forwarded as both enrichment and meta_store."""
        mock_retriever = AsyncMock()
        mock_retriever.retrieve.return_value = []

        with patch(
            "semantiscan.retrieval.get_retriever", return_value=mock_retriever
        ) as mock_factory:
            await retrieve(
                "query",
                collection="test",
                storage=storage,
                embedder=embedder,
                strategy="graph_enhanced",
                metadata_store=meta_store,
            )

            # meta_store in get_retriever gets the metadata_store value
            call_kwargs = mock_factory.call_args.kwargs
            assert call_kwargs["meta_store"] is meta_store

    @pytest.mark.asyncio
    async def test_retrieve_merges_as_of_into_graph_config(
        self,
        embedder: StubEmbedder,
        storage: StubStorage,
        graph_store: StubGraphStore,
    ) -> None:
        """Top-level as_of scopes graph_enhanced traversal config."""
        mock_retriever = AsyncMock()
        mock_retriever.retrieve.return_value = []
        retrieval_config = {"max_depth": 3}

        with patch(
            "semantiscan.retrieval.get_retriever", return_value=mock_retriever
        ) as mock_factory:
            await retrieve(
                "query",
                collection="test",
                storage=storage,
                embedder=embedder,
                strategy="graph_enhanced",
                retrieval_config=retrieval_config,
                graph_store=graph_store,
                as_of="2026-06-01T00:00:00Z",
            )

            call_kwargs = mock_factory.call_args.kwargs
            assert call_kwargs["config"] == {
                "max_depth": 3,
                "as_of": "2026-06-01T00:00:00Z",
            }
            assert retrieval_config == {"max_depth": 3}

    @pytest.mark.asyncio
    async def test_retrieve_preserves_explicit_config_as_of(
        self,
        embedder: StubEmbedder,
        storage: StubStorage,
        graph_store: StubGraphStore,
    ) -> None:
        """Explicit retrieval_config as_of wins over the top-level default."""
        mock_retriever = AsyncMock()
        mock_retriever.retrieve.return_value = []

        with patch(
            "semantiscan.retrieval.get_retriever", return_value=mock_retriever
        ) as mock_factory:
            await retrieve(
                "query",
                collection="test",
                storage=storage,
                embedder=embedder,
                strategy="graph_enhanced",
                retrieval_config={"as_of": "config-sha"},
                graph_store=graph_store,
                as_of="top-level-sha",
            )

            assert mock_factory.call_args.kwargs["config"] == {"as_of": "config-sha"}


# ===========================================================================
# 2. Standalone ask() forwards graph_store
# ===========================================================================


class TestAskGraphForwarding:
    """ask() passes graph_store through to retrieve()."""

    @pytest.mark.asyncio
    async def test_ask_forwards_graph_store(
        self,
        embedder: StubEmbedder,
        storage: StubStorage,
        llm: StubLLM,
        graph_store: StubGraphStore,
        meta_store: StubMetaStore,
    ) -> None:
        """graph_store flows from ask() → retrieve() → get_retriever()."""
        mock_retriever = AsyncMock()
        mock_retriever.retrieve.return_value = []

        with patch(
            "semantiscan.retrieval.get_retriever", return_value=mock_retriever
        ) as mock_factory:
            await ask(
                "How does auth work?",
                collection="test",
                storage=storage,
                embedder=embedder,
                llm=llm,
                strategy="graph_enhanced",
                graph_store=graph_store,
                metadata_store=meta_store,
            )

            call_kwargs = mock_factory.call_args.kwargs
            assert call_kwargs["graph_store"] is graph_store
            assert call_kwargs["meta_store"] is meta_store


# ===========================================================================
# 3. Standalone get_context_for_query() forwards graph_store
# ===========================================================================


class TestGetContextGraphForwarding:
    """get_context_for_query() passes graph_store through."""

    @pytest.mark.asyncio
    async def test_get_context_forwards_graph_store(
        self,
        embedder: StubEmbedder,
        storage: StubStorage,
        graph_store: StubGraphStore,
        meta_store: StubMetaStore,
    ) -> None:
        """graph_store flows through get_context_for_query()."""
        mock_retriever = AsyncMock()
        mock_retriever.retrieve.return_value = []

        with patch(
            "semantiscan.retrieval.get_retriever", return_value=mock_retriever
        ) as mock_factory:
            context = await get_context_for_query(
                "query",
                collection="test",
                storage=storage,
                embedder=embedder,
                strategy="graph_enhanced",
                graph_store=graph_store,
                metadata_store=meta_store,
            )

            call_kwargs = mock_factory.call_args.kwargs
            assert call_kwargs["graph_store"] is graph_store
            assert call_kwargs["meta_store"] is meta_store
            assert context == ""

    @pytest.mark.asyncio
    async def test_get_context_forwards_retrieval_scope(
        self,
        embedder: StubEmbedder,
        storage: StubStorage,
        graph_store: StubGraphStore,
        meta_store: StubMetaStore,
    ) -> None:
        """Context assembly preserves retrieval config and temporal scope."""
        with patch("semantiscan.api.retrieve", new_callable=AsyncMock) as mock_retrieve:
            mock_retrieve.return_value = RetrievalBatch(results=[], query="query")

            await get_context_for_query(
                "query",
                collection="test",
                storage=storage,
                embedder=embedder,
                strategy="sota",
                retrieval_config={"graph_expansion": {"max_depth": 1}},
                graph_store=graph_store,
                metadata_store=meta_store,
                as_of="2026-06-01T00:00:00Z",
                actor_id="agent-7",
                workspace="repo-main",
            )

            call_kwargs = mock_retrieve.call_args.kwargs
            assert call_kwargs["retrieval_config"] == {"graph_expansion": {"max_depth": 1}}
            assert call_kwargs["graph_store"] is graph_store
            assert call_kwargs["metadata_store"] is meta_store
            assert call_kwargs["as_of"] == "2026-06-01T00:00:00Z"
            assert call_kwargs["actor_id"] == "agent-7"
            assert call_kwargs["workspace"] == "repo-main"


# ===========================================================================
# 4. SemantiscanAPI forwards self._graph_store
# ===========================================================================


class TestSemantiscanAPIGraphForwarding:
    """SemantiscanAPI class methods forward self._graph_store."""

    @pytest.mark.asyncio
    async def test_api_retrieve_forwards_graph_store(
        self,
        storage: StubStorage,
        embedder: StubEmbedder,
        graph_store: StubGraphStore,
        meta_store: StubMetaStore,
    ) -> None:
        """SemantiscanAPI.retrieve() forwards self._graph_store to retrieve()."""
        api = SemantiscanAPI(
            storage=storage,
            embedder=embedder,
            meta_store=meta_store,
            graph_store=graph_store,
        )

        with patch("semantiscan.api.retrieve", new_callable=AsyncMock) as mock_ret:
            mock_ret.return_value = RetrievalBatch(results=[], query="q")
            await api.retrieve("test", collection="test", strategy="graph_enhanced")

            call_kwargs = mock_ret.call_args.kwargs
            assert call_kwargs["graph_store"] is graph_store
            assert call_kwargs["metadata_store"] is meta_store

    @pytest.mark.asyncio
    async def test_api_retrieve_without_graph_store(
        self,
        storage: StubStorage,
        embedder: StubEmbedder,
    ) -> None:
        """SemantiscanAPI.retrieve() with no graph_store passes None."""
        api = SemantiscanAPI(storage=storage, embedder=embedder)

        with patch("semantiscan.api.retrieve", new_callable=AsyncMock) as mock_ret:
            mock_ret.return_value = RetrievalBatch(results=[], query="q")
            await api.retrieve("test", collection="test")

            call_kwargs = mock_ret.call_args.kwargs
            assert call_kwargs["graph_store"] is None

    @pytest.mark.asyncio
    async def test_api_ask_forwards_graph_store(
        self,
        storage: StubStorage,
        embedder: StubEmbedder,
        llm: StubLLM,
        graph_store: StubGraphStore,
        meta_store: StubMetaStore,
    ) -> None:
        """SemantiscanAPI.ask() forwards self._graph_store to ask()."""
        api = SemantiscanAPI(
            storage=storage,
            embedder=embedder,
            llm=llm,
            meta_store=meta_store,
            graph_store=graph_store,
        )

        with patch("semantiscan.api.ask", new_callable=AsyncMock) as mock_ask:
            mock_ask.return_value = QueryResult(answer="ans", sources=[], query="q")
            await api.ask("question", collection="test", strategy="graph_enhanced")

            call_kwargs = mock_ask.call_args.kwargs
            assert call_kwargs["graph_store"] is graph_store
            assert call_kwargs["metadata_store"] is meta_store

    @pytest.mark.asyncio
    async def test_api_get_context_forwards_graph_store(
        self,
        storage: StubStorage,
        embedder: StubEmbedder,
        graph_store: StubGraphStore,
        meta_store: StubMetaStore,
    ) -> None:
        """SemantiscanAPI.get_context_for_query() forwards stores."""
        api = SemantiscanAPI(
            storage=storage,
            embedder=embedder,
            meta_store=meta_store,
            graph_store=graph_store,
        )

        with patch("semantiscan.api.get_context_for_query", new_callable=AsyncMock) as mock_ctx:
            mock_ctx.return_value = "context"
            await api.get_context_for_query("query", collection="test")

            call_kwargs = mock_ctx.call_args.kwargs
            assert call_kwargs["graph_store"] is graph_store
            assert call_kwargs["metadata_store"] is meta_store


# ===========================================================================
# 5. get_retriever_from_adapters() forwards graph_store/meta_store
# ===========================================================================


class TestGetRetrieverFromAdaptersForwarding:
    """get_retriever_from_adapters() passes graph_store/meta_store through."""

    def test_forwards_graph_store_and_meta_store(
        self,
        graph_store: StubGraphStore,
        meta_store: StubMetaStore,
    ) -> None:
        """graph_store and meta_store are passed to get_retriever()."""
        from semantiscan.retrieval import get_retriever_from_adapters

        # Stub the protocol adapters to avoid needing real adapter types
        with patch("semantiscan.retrieval.get_retriever") as mock_factory:
            mock_factory.return_value = MagicMock()

            get_retriever_from_adapters(
                "graph_enhanced",
                embedding_adapter=MagicMock(),
                storage_adapter=MagicMock(),
                collection="test",
                graph_store=graph_store,
                meta_store=meta_store,
            )

            call_kwargs = mock_factory.call_args.kwargs
            assert call_kwargs["graph_store"] is graph_store
            assert call_kwargs["meta_store"] is meta_store

    def test_defaults_to_none_without_graph_store(self) -> None:
        """Without graph_store/meta_store, None is forwarded."""
        from semantiscan.retrieval import get_retriever_from_adapters

        with patch("semantiscan.retrieval.get_retriever") as mock_factory:
            mock_factory.return_value = MagicMock()

            get_retriever_from_adapters(
                "vector",
                embedding_adapter=MagicMock(),
                storage_adapter=MagicMock(),
                collection="test",
            )

            call_kwargs = mock_factory.call_args.kwargs
            assert call_kwargs.get("graph_store") is None
            assert call_kwargs.get("meta_store") is None
