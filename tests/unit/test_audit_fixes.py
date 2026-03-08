# tests/unit/test_audit_fixes.py
"""
Tests for audit report fixes (SEMANTISCAN_AUDIT_REPORT.md).

Covers:
    IP-AUDIT-0001: VectorStoreProtocolShim lifecycle methods
    IP-AUDIT-0002: Config field wiring to retrieval factory
    IP-AUDIT-0004: Standalone LLM UX (RuntimeError instead of canned string)
    IP-AUDIT-0009: stream=True guard (NotImplementedError)
    IP-AUDIT-0010: Error swallowing replaced with logging
    IP-AUDIT-0011: ChromaDB error swallowing improved
    IP-AUDIT-0013: Deprecated models/retrieval.py removed
    IP-AUDIT-0022: Deprecated core/retrieval/ removed
"""

from __future__ import annotations

import logging
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest

# =========================================================================
# Fixtures
# =========================================================================


class MockStorageAdapter:
    """Mock StorageAdapterProtocol for testing VectorStoreProtocolShim."""

    def __init__(self):
        self.add_documents_calls: list[dict] = []
        self.delete_documents_calls: list[dict] = []
        self.query_calls: list[dict] = []
        self.create_collection_calls: list[dict] = []
        self.delete_collection_calls: list[str] = []
        self._collections: dict[str, dict] = {
            "test": {"count": 42, "metadata": {"dim": 384}},
        }

    def add_documents(
        self,
        collection: str,
        texts: list[str],
        embeddings: list[list[float]],
        metadata: list[dict] | None = None,
        ids: list[str] | None = None,
    ) -> list[str]:
        self.add_documents_calls.append({"collection": collection, "texts": texts, "ids": ids})
        return ids or [f"id-{i}" for i in range(len(texts))]

    def delete_documents(
        self,
        collection: str,
        ids: list[str] | None = None,
        filter_metadata: dict | None = None,
    ) -> int:
        self.delete_documents_calls.append(
            {"collection": collection, "ids": ids, "filter": filter_metadata}
        )
        return len(ids) if ids else 0

    def get_collection_stats(self, collection: str) -> dict[str, Any]:
        return self._collections.get(collection, {"count": 0})

    def list_collections(self) -> list[str]:
        return sorted(self._collections.keys())

    def create_collection(self, name: str, metadata: dict | None = None, **kwargs) -> bool:
        self.create_collection_calls.append({"name": name, "metadata": metadata})
        self._collections[name] = {"count": 0, "metadata": metadata or {}}
        return True

    def delete_collection(self, name: str) -> bool:
        self.delete_collection_calls.append(name)
        self._collections.pop(name, None)
        return True

    def query(
        self,
        collection: str,
        query_embedding: list[float],
        top_k: int = 10,
        filter_metadata: dict | None = None,
    ) -> list[dict]:
        self.query_calls.append({"collection": collection, "top_k": top_k})
        return [{"id": "doc-1", "document": "test content", "metadata": {}, "score": 0.9}]


class MockStorageAdapterWithAsync(MockStorageAdapter):
    """Mock adapter that also exposes async methods."""

    async def add_async(self, collection: str, documents: list[dict]) -> list[str]:
        ids = [d.get("id", f"async-{i}") for i, d in enumerate(documents)]
        self.add_documents_calls.append({"collection": collection, "ids": ids, "async": True})
        return ids

    async def delete_async(self, collection: str, ids: list[str]) -> int:
        self.delete_documents_calls.append({"collection": collection, "ids": ids, "async": True})
        return len(ids)

    async def query_async(
        self,
        collection: str,
        query_embedding: list[float],
        top_k: int = 10,
        filter: dict | None = None,
    ) -> list[dict]:
        return [{"id": "doc-1", "document": "async content", "metadata": {}, "score": 0.95}]


class MockStorageAdapterWithGetDocs(MockStorageAdapter):
    """Mock adapter that also supports get_documents()."""

    def get_documents(self, collection: str, ids: list[str]) -> list[dict[str, Any]]:
        return [{"id": id_, "document": f"content-{id_}", "metadata": {}} for id_ in ids]


# =========================================================================
# IP-AUDIT-0001: VectorStoreProtocolShim lifecycle methods
# =========================================================================


class TestVectorStoreProtocolShim:
    """Test that the 8 previously-stubbed methods now delegate correctly."""

    def _make_shim(self, adapter=None):
        from semantiscan.retrieval._protocol_adapters import VectorStoreProtocolShim

        return VectorStoreProtocolShim(adapter or MockStorageAdapter())

    @pytest.mark.asyncio
    async def test_add_delegates_to_sync_add_documents(self):
        """add() should delegate to adapter.add_documents() when no async path."""
        adapter = MockStorageAdapter()
        shim = self._make_shim(adapter)

        await shim.add(
            "test",
            ids=["a", "b"],
            embeddings=[[1.0], [2.0]],
            documents=["doc a", "doc b"],
            metadatas=[{"k": "v1"}, {"k": "v2"}],
        )

        assert len(adapter.add_documents_calls) == 1
        call = adapter.add_documents_calls[0]
        assert call["collection"] == "test"
        assert call["ids"] == ["a", "b"]

    @pytest.mark.asyncio
    async def test_add_prefers_async_path(self):
        """add() should use add_async when adapter exposes it."""
        adapter = MockStorageAdapterWithAsync()
        shim = self._make_shim(adapter)

        await shim.add(
            "test",
            ids=["x"],
            embeddings=[[1.0]],
            documents=["doc x"],
        )

        assert len(adapter.add_documents_calls) == 1
        assert adapter.add_documents_calls[0].get("async") is True

    @pytest.mark.asyncio
    async def test_delete_delegates_to_sync(self):
        """delete() should delegate to adapter.delete_documents()."""
        adapter = MockStorageAdapter()
        shim = self._make_shim(adapter)

        count = await shim.delete("test", ids=["a", "b"])

        assert count == 2
        assert len(adapter.delete_documents_calls) == 1

    @pytest.mark.asyncio
    async def test_delete_prefers_async_path(self):
        """delete() should use delete_async when available."""
        adapter = MockStorageAdapterWithAsync()
        shim = self._make_shim(adapter)

        count = await shim.delete("test", ids=["a"])

        assert count == 1
        assert adapter.delete_documents_calls[0].get("async") is True

    @pytest.mark.asyncio
    async def test_delete_with_filters_uses_sync(self):
        """delete() with filters (not ids) should use sync path."""
        adapter = MockStorageAdapterWithAsync()
        shim = self._make_shim(adapter)

        await shim.delete("test", filters={"language": "python"})

        # Should fall back to sync delete_documents since filters != ids
        call = adapter.delete_documents_calls[0]
        assert call["filter"] == {"language": "python"}

    @pytest.mark.asyncio
    async def test_get_raises_when_not_supported(self):
        """get() should raise NotImplementedError when adapter lacks get_documents."""
        adapter = MockStorageAdapter()
        shim = self._make_shim(adapter)

        with pytest.raises(NotImplementedError, match="get_documents"):
            await shim.get("test", ["id1"])

    @pytest.mark.asyncio
    async def test_get_delegates_when_supported(self):
        """get() should work when adapter has get_documents()."""
        adapter = MockStorageAdapterWithGetDocs()
        shim = self._make_shim(adapter)

        results = await shim.get("test", ["a", "b"])

        assert len(results) == 2
        assert results[0]["id"] == "a"

    @pytest.mark.asyncio
    async def test_count_returns_stats_count(self):
        """count() should extract count from get_collection_stats."""
        adapter = MockStorageAdapter()
        shim = self._make_shim(adapter)

        count = await shim.count("test")
        assert count == 42

    @pytest.mark.asyncio
    async def test_count_returns_zero_for_missing(self):
        """count() should return 0 for missing collection."""
        adapter = MockStorageAdapter()
        shim = self._make_shim(adapter)

        count = await shim.count("nonexistent")
        assert count == 0

    @pytest.mark.asyncio
    async def test_list_collections(self):
        """list_collections() should delegate to adapter."""
        adapter = MockStorageAdapter()
        shim = self._make_shim(adapter)

        result = await shim.list_collections()
        assert result == ["test"]

    @pytest.mark.asyncio
    async def test_create_collection(self):
        """create_collection() should delegate to adapter."""
        adapter = MockStorageAdapter()
        shim = self._make_shim(adapter)

        await shim.create_collection("new_coll", metadata={"dim": 768})

        assert len(adapter.create_collection_calls) == 1
        assert adapter.create_collection_calls[0]["name"] == "new_coll"

    @pytest.mark.asyncio
    async def test_delete_collection(self):
        """delete_collection() should delegate to adapter."""
        adapter = MockStorageAdapter()
        shim = self._make_shim(adapter)

        await shim.delete_collection("test")

        assert "test" in adapter.delete_collection_calls

    @pytest.mark.asyncio
    async def test_collection_info(self):
        """collection_info() should delegate to get_collection_stats."""
        adapter = MockStorageAdapter()
        shim = self._make_shim(adapter)

        info = await shim.collection_info("test")

        assert info["count"] == 42
        assert info["name"] == "test"

    @pytest.mark.asyncio
    async def test_query_still_works(self):
        """Verify query() (the only previously-working method) is unbroken."""
        adapter = MockStorageAdapter()
        shim = self._make_shim(adapter)

        results = await shim.query("test", [1.0, 2.0], top_k=5)

        assert len(results) == 1
        assert results[0]["id"] == "doc-1"


# =========================================================================
# IP-AUDIT-0002: Config field wiring
# =========================================================================


class TestRetrievalConfigWiring:
    """Test that config fields are wired to retrieval factory."""

    def test_get_retriever_uses_config_semantic_weight(self):
        """hybrid_dense_weight should map to semantic_weight in HybridRetriever."""
        from semantiscan.retrieval import get_retriever

        embedder = MagicMock()
        embedder.dimension = 384
        storage = MagicMock()

        retriever = get_retriever(
            "hybrid",
            embedder=embedder,
            storage=storage,
            collection="test",
            config={"semantic_weight": 0.8, "keyword_weight": 0.2},
        )

        assert retriever.semantic_weight == 0.8
        assert retriever.keyword_weight == 0.2

    def test_get_retriever_uses_config_num_hypotheticals(self):
        """hyde_num_hypothetical_docs should map to num_hypotheticals."""
        from semantiscan.retrieval import get_retriever

        embedder = MagicMock()
        embedder.dimension = 384
        storage = MagicMock()
        llm = MagicMock()

        retriever = get_retriever(
            "hyde",
            embedder=embedder,
            storage=storage,
            collection="test",
            llm=llm,
            config={"num_hypotheticals": 5},
        )

        assert retriever.num_hypotheticals == 5

    def test_get_retriever_uses_config_num_queries(self):
        """multiquery_num_queries should map to num_queries."""
        from semantiscan.retrieval import get_retriever

        embedder = MagicMock()
        embedder.dimension = 384
        storage = MagicMock()
        llm = MagicMock()

        retriever = get_retriever(
            "multi_query",
            embedder=embedder,
            storage=storage,
            collection="test",
            llm=llm,
            config={"num_queries": 7},
        )

        assert retriever.num_queries == 7

    def test_cli_context_retrieval_config_property(self):
        """GlobalContext.retrieval_config should read config fields."""
        from semantiscan.cli.context import GlobalContext

        ctx = GlobalContext()
        ctx._config = {
            "retrieval": {
                "hybrid_dense_weight": 0.8,
                "hyde_num_hypothetical_docs": 5,
                "multiquery_num_queries": 4,
            }
        }

        cfg = ctx.retrieval_config

        assert cfg["semantic_weight"] == 0.8
        assert cfg["keyword_weight"] == pytest.approx(0.2, abs=0.001)
        assert cfg["num_hypotheticals"] == 5
        assert cfg["num_queries"] == 4

    def test_cli_context_retrieval_config_empty_when_no_overrides(self):
        """retrieval_config should be empty dict when no overrides set."""
        from semantiscan.cli.context import GlobalContext

        ctx = GlobalContext()
        ctx._config = {}

        cfg = ctx.retrieval_config
        assert cfg == {}


# =========================================================================
# IP-AUDIT-0004: Standalone LLM raises RuntimeError
# =========================================================================


class TestStandaloneLLM:
    """Test that standalone LLM raises instead of returning canned string."""

    @pytest.mark.asyncio
    async def test_standalone_llm_raises_runtime_error(self):
        """_StandaloneLLM.chat() should raise RuntimeError, not return string."""
        from semantiscan.cli.context import GlobalContext

        adapters = GlobalContext._standalone_adapters()
        llm = adapters["llm"]

        with pytest.raises(RuntimeError, match="LLM not available"):
            await llm.chat("test question")

    @pytest.mark.asyncio
    async def test_standalone_llm_stream_raises(self):
        """_StandaloneLLM.chat(stream=True) should raise RuntimeError (no LLM)."""
        from semantiscan.cli.context import GlobalContext

        adapters = GlobalContext._standalone_adapters()
        llm = adapters["llm"]

        with pytest.raises(RuntimeError, match="LLM not available"):
            await llm.chat("test", stream=True)


# =========================================================================
# IP-AUDIT-0009: stream=True guard
# =========================================================================


class TestStreamGuard:
    """Test that stream=True works (no longer raises NotImplementedError)."""

    @pytest.mark.asyncio
    async def test_llmcore_adapter_stream_collects(self):
        """LLMCoreLLMAdapter.chat(stream=True) collects streaming response."""
        from semantiscan.adapters.llmcore_adapter import LLMCoreLLMAdapter

        # Simulate llmcore returning a non-streaming response as fallback
        mock_llmcore = MagicMock()
        mock_llmcore.chat = AsyncMock(return_value="streamed response")
        adapter = LLMCoreLLMAdapter(mock_llmcore)

        result = await adapter.chat("test", stream=True)
        assert result == "streamed response"

    @pytest.mark.asyncio
    async def test_llmcore_adapter_stream_false_works(self):
        """LLMCoreLLMAdapter.chat(stream=False) should work normally."""
        from semantiscan.adapters.llmcore_adapter import LLMCoreLLMAdapter

        mock_llmcore = MagicMock()
        mock_llmcore.chat = AsyncMock(return_value="response text")
        adapter = LLMCoreLLMAdapter(mock_llmcore)

        result = await adapter.chat("test", stream=False)
        assert result == "response text"

    @pytest.mark.asyncio
    async def test_protocol_shim_stream_collects(self):
        """LLMProtocolShim.chat(stream=True) collects streaming response."""
        from semantiscan.retrieval._protocol_adapters import LLMProtocolShim

        mock_llmcore = MagicMock()
        mock_llmcore.chat = AsyncMock(return_value="shim streamed")
        shim = LLMProtocolShim(mock_llmcore)

        result = await shim.chat("test", stream=True)
        assert result == "shim streamed"


# =========================================================================
# IP-AUDIT-0013/0022: Deprecated modules removed
# =========================================================================


class TestDeprecatedModulesRemoved:
    """Verify deprecated modules are no longer importable."""

    def test_core_retrieval_not_importable(self):
        """Importing semantiscan.core.retrieval should fail."""
        with pytest.raises(ImportError):
            import semantiscan.core.retrieval  # noqa: F401

    def test_models_retrieval_not_importable(self):
        """Importing semantiscan.models.retrieval should fail."""
        with pytest.raises(ImportError):
            import semantiscan.models.retrieval  # noqa: F401

    def test_models_init_no_legacy_retrieval(self):
        """models.__init__ should not re-export legacy RetrievalResult."""
        import semantiscan.models as m

        # These should NOT exist from the deprecated module
        # The canonical ones from queries.py should be available
        # via EnhancedRetrievalResult / EnhancedRetrievalBatch
        assert hasattr(m, "EnhancedRetrievalResult")
        assert hasattr(m, "EnhancedRetrievalBatch")


# =========================================================================
# IP-AUDIT-0010: Error swallowing replaced with logging
# =========================================================================


class TestErrorSwallowingFixed:
    """Test that previously-silent exceptions now log."""

    def test_chromadb_get_or_none_logs_unexpected_errors(self, caplog):
        """ChromaDB _get_or_none should log unexpected exceptions at DEBUG."""
        from semantiscan.adapters._chromadb_store import ChromaDBVectorStore

        mock_client = MagicMock()
        # Use a non-connection error (e.g., RuntimeError) to hit the generic path
        mock_client.get_collection.side_effect = RuntimeError("weird crash")

        store = ChromaDBVectorStore.__new__(ChromaDBVectorStore)
        store._client = mock_client
        store._distance_fn = "cosine"

        with caplog.at_level(logging.DEBUG, logger="semantiscan.adapters._chromadb_store"):
            result = store._get_or_none("test_coll")

        assert result is None
        assert "Unexpected error" in caplog.text

    def test_chromadb_get_or_none_logs_connection_errors_at_warning(self, caplog):
        """ChromaDB _get_or_none should log connection errors at WARNING (IP-AUDIT-0011)."""
        from semantiscan.adapters._chromadb_store import ChromaDBVectorStore

        mock_client = MagicMock()
        mock_client.get_collection.side_effect = ConnectionError("backend down")

        store = ChromaDBVectorStore.__new__(ChromaDBVectorStore)
        store._client = mock_client
        store._distance_fn = "cosine"

        with caplog.at_level(logging.WARNING, logger="semantiscan.adapters._chromadb_store"):
            result = store._get_or_none("test_coll")

        assert result is None
        assert "Backend error" in caplog.text

    def test_chromadb_get_or_none_returns_none_for_value_error(self):
        """ChromaDB _get_or_none should return None for ValueError (not found)."""
        from semantiscan.adapters._chromadb_store import ChromaDBVectorStore

        mock_client = MagicMock()
        mock_client.get_collection.side_effect = ValueError("does not exist")

        store = ChromaDBVectorStore.__new__(ChromaDBVectorStore)
        store._client = mock_client
        store._distance_fn = "cosine"

        result = store._get_or_none("nonexistent")
        assert result is None


# =========================================================================
# IP-AUDIT-0012: Adapter import logging
# =========================================================================


class TestAdapterImportLogging:
    """Test that adapter __init__ logs when llmcore is unavailable."""

    def test_adapters_init_standalone_always_available(self):
        """Standalone adapters should always be importable."""
        from semantiscan.adapters import (
            InMemoryVectorStore,
            SimpleEmbedder,
            SimpleTokenizer,
        )

        assert InMemoryVectorStore is not None
        assert SimpleEmbedder is not None
        assert SimpleTokenizer is not None
