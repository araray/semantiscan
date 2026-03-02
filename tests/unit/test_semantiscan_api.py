# tests/unit/test_semantiscan_api.py
"""
Unit tests for the SemantiscanAPI class-based facade (spec §156).

Tests verify:
- Construction with various backend combinations
- Delegation to functional API with pre-bound backends
- ConfigurationError when required backends are missing
- Memory, metadata, graph convenience methods
- Graceful degradation for optional subsystems
- Lifecycle (close, health, context manager)

Spec references:
    V-XII-22 through V-XII-34
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from semantiscan.api import SemantiscanAPI
from semantiscan.exceptions import ConfigurationError
from semantiscan.models.collections import CollectionInfo
from semantiscan.models.queries import QueryResult, RetrievalBatch, RetrievalResult

# ---------------------------------------------------------------------------
# Test doubles
# ---------------------------------------------------------------------------


class FakeEmbedder:
    """Minimal EmbedderProtocol stub."""

    async def embed(self, texts: list[str]) -> list[list[float]]:
        return [[0.1, 0.2, 0.3] for _ in texts]


class FakeVectorStore:
    """Minimal VectorStoreProtocol stub."""

    def __init__(self) -> None:
        self.collections: list[str] = ["default", "test-proj"]

    async def list_collections(self) -> list[str]:
        return sorted(self.collections)

    async def get_collection_info(self, name: str) -> dict[str, Any]:
        if name not in self.collections:
            raise ValueError(f"Collection {name} not found")
        return {"name": name, "count": 42}

    async def query(
        self,
        collection: str,
        query_embedding: list[float],
        top_k: int = 10,
        filters: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        return []

    async def add_documents(self, *args: Any, **kwargs: Any) -> None:
        pass

    async def delete_collection(self, name: str) -> None:
        if name in self.collections:
            self.collections.remove(name)

    async def create_collection(self, name: str, **kwargs: Any) -> None:
        self.collections.append(name)


class FakeLLM:
    """Minimal LLMProtocol stub."""

    async def chat(self, message: str, **kwargs: Any) -> str:
        return f"Answer about: {message[:30]}"


class FakeMetaStore:
    """Minimal MetaStoreProtocol stub for SemantiscanAPI tests."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self._closed = False

    async def apply_patch(
        self,
        patch: dict[str, Any],
        dry_run: bool = False,
    ) -> str:
        self.calls.append(("apply_patch", {"patch": patch, "dry_run": dry_run}))
        return "run-001"

    async def get_resolved_facts(self, **kwargs: Any) -> list[dict[str, Any]]:
        self.calls.append(("get_resolved_facts", kwargs))
        return [{"key": "language", "value_json": '"python"'}]

    async def traverse(self, entity_id: str, **kwargs: Any) -> list[dict[str, Any]]:
        self.calls.append(("traverse", {"entity_id": entity_id, **kwargs}))
        return [{"entity_id": "e2", "rel_type": "CALLS", "depth": 1}]

    async def search_entities(self, **kwargs: Any) -> list[dict[str, Any]]:
        self.calls.append(("search_entities", kwargs))
        return [{"entity_id": "e1", "entity_type": "function", "natural_key": "fn:hello"}]

    async def health(self) -> dict[str, Any]:
        return {"status": "ok", "tables": 6}

    async def close(self) -> None:
        self._closed = True


class FakeMemoryService:
    """Minimal MemoryService stub."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, Any]] = []

    async def add(self, item: Any) -> Any:
        self.calls.append(("add", item))
        item.entity_id = "mem-001"
        return item

    async def search(self, query: Any) -> Any:
        self.calls.append(("search", query))
        return MagicMock(results=[], total=0, duration_ms=1.0)

    async def get(self, entity_id: str) -> Any:
        self.calls.append(("get", entity_id))
        return None

    async def link(self, link: Any) -> str:
        self.calls.append(("link", link))
        return "edge-001"

    async def forget(self, entity_id: str, hard: bool = False) -> bool:
        self.calls.append(("forget", {"entity_id": entity_id, "hard": hard}))
        return True

    async def consolidate(self) -> Any:
        self.calls.append(("consolidate", None))
        return MagicMock(decayed=0, removed=0, duration_ms=5.0)

    async def health_check(self) -> dict[str, Any]:
        return {"status": "ok", "total_memories": 10}


class FakeGraphStore:
    """Minimal GraphStoreProtocol stub."""

    async def traverse(self, entity_id: str, **kwargs: Any) -> list[dict[str, Any]]:
        return [{"entity_id": "g1", "rel_type": "DEPENDS_ON"}]

    async def close(self) -> None:
        pass


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def storage() -> FakeVectorStore:
    return FakeVectorStore()


@pytest.fixture
def embedder() -> FakeEmbedder:
    return FakeEmbedder()


@pytest.fixture
def llm() -> FakeLLM:
    return FakeLLM()


@pytest.fixture
def meta_store() -> FakeMetaStore:
    return FakeMetaStore()


@pytest.fixture
def memory_service() -> FakeMemoryService:
    return FakeMemoryService()


@pytest.fixture
def graph_store() -> FakeGraphStore:
    return FakeGraphStore()


@pytest.fixture
def minimal_api(storage: FakeVectorStore, embedder: FakeEmbedder) -> SemantiscanAPI:
    """API with only required backends."""
    return SemantiscanAPI(storage=storage, embedder=embedder)


@pytest.fixture
def full_api(
    storage: FakeVectorStore,
    embedder: FakeEmbedder,
    llm: FakeLLM,
    meta_store: FakeMetaStore,
    memory_service: FakeMemoryService,
    graph_store: FakeGraphStore,
) -> SemantiscanAPI:
    """API with all backends configured."""
    return SemantiscanAPI(
        storage=storage,
        embedder=embedder,
        llm=llm,
        meta_store=meta_store,
        memory_service=memory_service,
        graph_store=graph_store,
    )


# ===========================================================================
# Construction tests
# ===========================================================================


class TestConstruction:
    """V-XII-22: SemantiscanAPI construction."""

    def test_minimal_construction(self, storage: FakeVectorStore, embedder: FakeEmbedder) -> None:
        """Minimal construction with only required backends."""
        api = SemantiscanAPI(storage=storage, embedder=embedder)
        assert api._storage is storage
        assert api._embedder is embedder
        assert api._llm is None
        assert api._meta_store is None
        assert api._memory_service is None
        assert api._graph_store is None

    def test_full_construction(self, full_api: SemantiscanAPI) -> None:
        """Full construction with all backends."""
        assert full_api._storage is not None
        assert full_api._embedder is not None
        assert full_api._llm is not None
        assert full_api._meta_store is not None
        assert full_api._memory_service is not None
        assert full_api._graph_store is not None

    def test_config_stored(self, storage: FakeVectorStore, embedder: FakeEmbedder) -> None:
        """Config dict is stored."""
        cfg = {"key": "value"}
        api = SemantiscanAPI(storage=storage, embedder=embedder, config=cfg)
        assert api._config == cfg

    def test_config_defaults_to_empty(self, minimal_api: SemantiscanAPI) -> None:
        """Config defaults to empty dict."""
        assert minimal_api._config == {}


# ===========================================================================
# Collection lifecycle
# ===========================================================================


class TestCollectionLifecycle:
    """Collection operations delegate to functional API."""

    @pytest.mark.asyncio
    async def test_list_collections(self, minimal_api: SemantiscanAPI) -> None:
        result = await minimal_api.list_collections()
        assert result == ["default", "test-proj"]

    @pytest.mark.asyncio
    async def test_delete_collection(self, minimal_api: SemantiscanAPI) -> None:
        await minimal_api.delete_collection("test-proj")
        result = await minimal_api.list_collections()
        assert "test-proj" not in result


# ===========================================================================
# Retrieval delegation
# ===========================================================================


class TestRetrieval:
    """Retrieval methods delegate with pre-bound backends."""

    @pytest.mark.asyncio
    async def test_retrieve_delegates(self, minimal_api: SemantiscanAPI) -> None:
        """V-XII-23: retrieve() delegates to functional retrieve()."""
        with patch("semantiscan.api.retrieve", new_callable=AsyncMock) as mock_ret:
            mock_ret.return_value = RetrievalBatch(results=[], query="test")
            result = await minimal_api.retrieve("test query", collection="default")
            mock_ret.assert_called_once()
            call_kwargs = mock_ret.call_args
            # Verify pre-bound backends passed
            assert call_kwargs.kwargs["storage"] is minimal_api._storage
            assert call_kwargs.kwargs["embedder"] is minimal_api._embedder

    @pytest.mark.asyncio
    async def test_get_context_delegates(self, minimal_api: SemantiscanAPI) -> None:
        """get_context_for_query() delegates correctly."""
        with patch("semantiscan.api.get_context_for_query", new_callable=AsyncMock) as mock_ctx:
            mock_ctx.return_value = "context string"
            result = await minimal_api.get_context_for_query(
                "query",
                collection="default",
                max_tokens=4000,
            )
            assert result == "context string"
            mock_ctx.assert_called_once()


# ===========================================================================
# ASK (requires LLM)
# ===========================================================================


class TestAsk:
    """V-XII-23: ask() delegates with bound backends."""

    @pytest.mark.asyncio
    async def test_ask_delegates(self, full_api: SemantiscanAPI) -> None:
        """ask() passes all backends to functional ask()."""
        with patch("semantiscan.api.ask", new_callable=AsyncMock) as mock_ask:
            mock_ask.return_value = QueryResult(
                answer="test answer",
                sources=[],
                query="q",
            )
            result = await full_api.ask("How does auth work?", collection="default")
            assert result.answer == "test answer"
            call_kwargs = mock_ask.call_args.kwargs
            assert call_kwargs["storage"] is full_api._storage
            assert call_kwargs["embedder"] is full_api._embedder
            assert call_kwargs["llm"] is full_api._llm

    @pytest.mark.asyncio
    async def test_ask_raises_without_llm(self, minimal_api: SemantiscanAPI) -> None:
        """V-XII-26 pattern: ask() raises ConfigurationError without LLM."""
        with pytest.raises(ConfigurationError, match="ask.*requires an LLM"):
            await minimal_api.ask("question", collection="default")


# ===========================================================================
# Memory operations
# ===========================================================================


class TestMemory:
    """Memory convenience methods (§157.1)."""

    @pytest.mark.asyncio
    async def test_memory_add(self, full_api: SemantiscanAPI) -> None:
        """V-XII-24: memory_add() creates a retrievable memory."""
        entity_id = await full_api.memory_add(
            "User prefers Python for data analysis",
            tier="core",
            tags=["preferences"],
        )
        assert entity_id == "mem-001"
        assert len(full_api._memory_service.calls) == 1
        call_name, item = full_api._memory_service.calls[0]
        assert call_name == "add"
        assert item.text == "User prefers Python for data analysis"

    @pytest.mark.asyncio
    async def test_memory_search(self, full_api: SemantiscanAPI) -> None:
        """V-XII-25: memory_search() returns results."""
        result = await full_api.memory_search("language preference")
        assert result is not None
        assert len(full_api._memory_service.calls) == 1

    @pytest.mark.asyncio
    async def test_memory_add_raises_without_service(
        self,
        minimal_api: SemantiscanAPI,
    ) -> None:
        """V-XII-26: memory_add() raises ConfigurationError without service."""
        with pytest.raises(ConfigurationError, match="memory_add.*requires a MemoryService"):
            await minimal_api.memory_add("test")

    @pytest.mark.asyncio
    async def test_memory_search_raises_without_service(
        self,
        minimal_api: SemantiscanAPI,
    ) -> None:
        with pytest.raises(ConfigurationError, match="memory_search.*requires a MemoryService"):
            await minimal_api.memory_search("test")

    @pytest.mark.asyncio
    async def test_memory_forget(self, full_api: SemantiscanAPI) -> None:
        """V-XII-27: memory_forget() tombstones the memory."""
        result = await full_api.memory_forget("mem-001")
        assert result is True
        call_name, args = full_api._memory_service.calls[0]
        assert call_name == "forget"
        assert args["entity_id"] == "mem-001"

    @pytest.mark.asyncio
    async def test_memory_link(self, full_api: SemantiscanAPI) -> None:
        edge_id = await full_api.memory_link("mem-001", "mem-002", rel_type="SUPPORTS")
        assert edge_id == "edge-001"

    @pytest.mark.asyncio
    async def test_memory_get(self, full_api: SemantiscanAPI) -> None:
        result = await full_api.memory_get("mem-001")
        assert len(full_api._memory_service.calls) == 1

    @pytest.mark.asyncio
    async def test_memory_consolidate(self, full_api: SemantiscanAPI) -> None:
        result = await full_api.memory_consolidate()
        assert result is not None


# ===========================================================================
# Metadata operations
# ===========================================================================


class TestMetadata:
    """Metadata convenience methods (§157.2)."""

    @pytest.mark.asyncio
    async def test_metadata_patch(
        self,
        full_api: SemantiscanAPI,
        meta_store: FakeMetaStore,
    ) -> None:
        """V-XII-28: metadata_patch() applies a valid patch."""
        patch = {"entities": [{"entity_type": "function", "natural_key": "fn:test"}]}
        run_id = await full_api.metadata_patch(patch)
        assert run_id == "run-001"
        assert meta_store.calls[0][0] == "apply_patch"

    @pytest.mark.asyncio
    async def test_metadata_facts(
        self,
        full_api: SemantiscanAPI,
        meta_store: FakeMetaStore,
    ) -> None:
        """V-XII-29: metadata_facts() returns resolved facts."""
        facts = await full_api.metadata_facts("entity-001")
        assert len(facts) == 1
        assert facts[0]["key"] == "language"

    @pytest.mark.asyncio
    async def test_metadata_patch_raises_without_store(
        self,
        minimal_api: SemantiscanAPI,
    ) -> None:
        """V-XII-30: metadata_patch() raises ConfigurationError without store."""
        with pytest.raises(ConfigurationError, match="metadata_patch.*requires a MetaStore"):
            await minimal_api.metadata_patch({})

    @pytest.mark.asyncio
    async def test_metadata_traverse(
        self,
        full_api: SemantiscanAPI,
        meta_store: FakeMetaStore,
    ) -> None:
        results = await full_api.metadata_traverse("entity-001", depth=2)
        assert len(results) == 1

    @pytest.mark.asyncio
    async def test_metadata_search_entities(
        self,
        full_api: SemantiscanAPI,
        meta_store: FakeMetaStore,
    ) -> None:
        results = await full_api.metadata_search_entities(entity_type="function")
        assert len(results) == 1


# ===========================================================================
# Graph operations
# ===========================================================================


class TestGraph:
    """Graph convenience methods (§157.3)."""

    @pytest.mark.asyncio
    async def test_graph_traverse_with_store(self, full_api: SemantiscanAPI) -> None:
        """V-XII-32: graph_traverse() returns neighbors with graph store."""
        results = await full_api.graph_traverse("entity-001")
        assert len(results) == 1
        assert results[0]["rel_type"] == "DEPENDS_ON"

    @pytest.mark.asyncio
    async def test_graph_traverse_graceful_degradation(
        self,
        minimal_api: SemantiscanAPI,
    ) -> None:
        """V-XII-31: graph_traverse() returns empty list without store."""
        results = await minimal_api.graph_traverse("entity-001")
        assert results == []


# ===========================================================================
# Lifecycle
# ===========================================================================


class TestLifecycle:
    """Lifecycle methods: close, health, context manager."""

    @pytest.mark.asyncio
    async def test_close_idempotent(self, full_api: SemantiscanAPI) -> None:
        """V-XII-34: close() is idempotent."""
        await full_api.close()
        await full_api.close()  # No error on second call

    @pytest.mark.asyncio
    async def test_close_calls_meta_store(
        self,
        full_api: SemantiscanAPI,
        meta_store: FakeMetaStore,
    ) -> None:
        """close() closes MetaStore."""
        await full_api.close()
        assert meta_store._closed is True

    @pytest.mark.asyncio
    async def test_health_full(self, full_api: SemantiscanAPI) -> None:
        """V-XII-33: health() reports all configured subsystems."""
        health = await full_api.health()
        assert health["storage"] == "configured"
        assert health["embedder"] == "configured"
        assert health["llm"] == "configured"
        assert health["meta_store"]["status"] == "ok"
        assert health["memory_service"]["status"] == "ok"
        assert health["graph_store"] == "configured"

    @pytest.mark.asyncio
    async def test_health_minimal(self, minimal_api: SemantiscanAPI) -> None:
        """health() reports None for unconfigured subsystems."""
        health = await minimal_api.health()
        assert health["storage"] == "configured"
        assert health["llm"] is None
        assert health["meta_store"] is None
        assert health["memory_service"] is None
        assert health["graph_store"] is None

    @pytest.mark.asyncio
    async def test_context_manager(
        self,
        storage: FakeVectorStore,
        embedder: FakeEmbedder,
        meta_store: FakeMetaStore,
    ) -> None:
        """async with SemantiscanAPI(...) as api: closes on exit."""
        async with SemantiscanAPI(
            storage=storage,
            embedder=embedder,
            meta_store=meta_store,
        ) as api:
            colls = await api.list_collections()
            assert len(colls) > 0
        # After exit, meta_store should be closed
        assert meta_store._closed is True


# ===========================================================================
# Index delegation
# ===========================================================================


class TestIndexing:
    """Indexing method delegates correctly."""

    @pytest.mark.asyncio
    async def test_index_delegates(self, minimal_api: SemantiscanAPI) -> None:
        """index_codebase() passes pre-bound backends."""
        with patch("semantiscan.api.index_codebase", new_callable=AsyncMock) as mock_idx:
            mock_idx.return_value = MagicMock(
                total_files=10,
                total_chunks=50,
                duration_ms=1000,
            )
            result = await minimal_api.index_codebase(
                "/tmp/project",
                collection="test",
            )
            mock_idx.assert_called_once()
            call_kwargs = mock_idx.call_args.kwargs
            assert call_kwargs["storage"] is minimal_api._storage
            assert call_kwargs["embedder"] is minimal_api._embedder
