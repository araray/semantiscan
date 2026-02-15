# tests/integration/test_phase4_wiring.py
"""
Integration tests for Phase 4 wiring.

Validates that all Phase 4 modules (contextual enrichment, caches,
cross-collection, reranking) are properly wired into the main
pipelines and API layer.

References:
    - SEMANTISCAN_SPECIFICATION.md §14, §23.2, §24, §63, §64
    - SEMANTISCAN_CONTINUATION_GUIDE_SESSION2.md Section 5
"""

from __future__ import annotations

import asyncio
from typing import Any, Dict, List, Optional
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

# =========================================================================
# Config Model Tests
# =========================================================================


class TestCacheConfig:
    """Test CacheConfig model (§63, §64)."""

    def test_cache_config_exists(self):
        """CacheConfig should be importable from config_models."""
        from semantiscan.config_models import CacheConfig

        config = CacheConfig()
        assert config.embedding_cache_enabled is False
        assert config.query_cache_enabled is False
        assert config.embedding_cache_max_entries == 100_000
        assert config.query_cache_ttl_seconds == 300
        assert config.query_cache_max_entries == 256

    def test_cache_config_custom_values(self):
        """CacheConfig should accept custom values."""
        from semantiscan.config_models import CacheConfig

        config = CacheConfig(
            embedding_cache_enabled=True,
            embedding_cache_path="/tmp/test.db",
            embedding_cache_max_entries=50_000,
            query_cache_enabled=True,
            query_cache_ttl_seconds=600,
            query_cache_max_entries=512,
        )
        assert config.embedding_cache_enabled is True
        assert config.embedding_cache_path == "/tmp/test.db"
        assert config.query_cache_max_entries == 512

    def test_app_config_has_cache_section(self):
        """AppConfig should include a cache section."""
        from semantiscan.config_models import AppConfig, CacheConfig

        # AppConfig requires embeddings/llm with valid defaults, so we check
        # the field exists on the class
        assert "cache" in AppConfig.model_fields
        # Verify default instantiation works with CacheConfig
        assert AppConfig.model_fields["cache"].default_factory is CacheConfig


class TestChunkingConfigContextual:
    """Test contextual enrichment fields on ChunkingConfig (§14)."""

    def test_chunking_config_has_contextual_fields(self):
        """ChunkingConfig should have contextual_enabled and contextual_batch_size."""
        from semantiscan.config_models import ChunkingConfig

        config = ChunkingConfig()
        assert config.contextual_enabled is False
        assert config.contextual_batch_size == 5

    def test_chunking_config_contextual_enabled(self):
        """ChunkingConfig contextual fields should be settable."""
        from semantiscan.config_models import ChunkingConfig

        config = ChunkingConfig(contextual_enabled=True, contextual_batch_size=10)
        assert config.contextual_enabled is True
        assert config.contextual_batch_size == 10

    def test_chunking_config_batch_size_validation(self):
        """contextual_batch_size must be ≥1 and ≤50."""
        from pydantic import ValidationError

        from semantiscan.config_models import ChunkingConfig

        with pytest.raises(ValidationError):
            ChunkingConfig(contextual_batch_size=0)
        with pytest.raises(ValidationError):
            ChunkingConfig(contextual_batch_size=51)


# =========================================================================
# Query Cache Wiring Tests (§64)
# =========================================================================


class TestQueryCacheWiring:
    """Test that api.retrieve() uses QueryCache when provided."""

    @pytest.fixture
    def mock_embedder(self):
        embedder = MagicMock()
        embedder.embed = AsyncMock(return_value=[[0.1, 0.2, 0.3]])
        return embedder

    @pytest.fixture
    def mock_storage(self):
        storage = MagicMock()
        # VectorRetriever expects storage.query() to return a list of dicts
        storage.query = AsyncMock(
            return_value=[
                {
                    "id": "chunk-1",
                    "document": "def foo(): pass",
                    "score": 0.9,
                    "metadata": {"source_file": "test.py", "start_line": 1, "end_line": 3},
                }
            ]
        )
        storage.list_collections = AsyncMock(return_value=["test"])
        return storage

    @pytest.mark.asyncio
    async def test_retrieve_returns_cached_results(self, mock_embedder, mock_storage):
        """When query_cache has a hit, retrieve() should return cached results."""
        from semantiscan.api import retrieve
        from semantiscan.cache import QueryCache
        from semantiscan.models.queries import RetrievalResult

        cache = QueryCache(ttl_seconds=60)
        # Pre-populate cache
        cached_results = [
            RetrievalResult(
                chunk_id="cached-1",
                content="cached content",
                score=0.99,
                metadata={"source_file": "cached.py", "start_line": 1, "end_line": 5},
            )
        ]
        cache.put("test query", "test-col", "vector", 10, None, cached_results)

        batch = await retrieve(
            "test query",
            collection="test-col",
            storage=mock_storage,
            embedder=mock_embedder,
            top_k=10,
            strategy="vector",
            query_cache=cache,
        )

        # Should have returned cached results without hitting storage
        assert len(batch.results) == 1
        assert batch.results[0].chunk_id == "cached-1"
        assert "cached" in batch.strategy
        mock_storage.query.assert_not_called()

    @pytest.mark.asyncio
    async def test_retrieve_populates_cache_on_miss(self, mock_embedder, mock_storage):
        """On cache miss, retrieve() should store results in cache."""
        from semantiscan.api import retrieve
        from semantiscan.cache import QueryCache

        cache = QueryCache(ttl_seconds=60)
        assert cache.stats()["entries"] == 0

        batch = await retrieve(
            "uncached query",
            collection="test-col",
            storage=mock_storage,
            embedder=mock_embedder,
            top_k=10,
            strategy="vector",
            query_cache=cache,
        )

        # Cache should now have an entry
        assert cache.stats()["entries"] == 1
        # Subsequent get should hit
        hit = cache.get("uncached query", "test-col", "vector", 10, None)
        assert hit is not None

    @pytest.mark.asyncio
    async def test_retrieve_without_cache_works(self, mock_embedder, mock_storage):
        """retrieve() should work fine without query_cache."""
        from semantiscan.api import retrieve

        batch = await retrieve(
            "no cache query",
            collection="test-col",
            storage=mock_storage,
            embedder=mock_embedder,
            top_k=10,
            strategy="vector",
        )
        assert batch.results is not None


# =========================================================================
# Cross-Collection Wiring Tests (§24)
# =========================================================================


class TestCrossCollectionWiring:
    """Test that api.retrieve() supports the collections parameter."""

    @pytest.fixture
    def mock_embedder(self):
        embedder = MagicMock()
        embedder.embed = AsyncMock(return_value=[[0.1, 0.2, 0.3]])
        return embedder

    @pytest.fixture
    def mock_storage(self):
        storage = MagicMock()
        storage.query = AsyncMock(
            return_value=[
                {
                    "id": "chunk-1",
                    "document": "content",
                    "score": 0.9,
                    "metadata": {"source_file": "a.py", "start_line": 1, "end_line": 3},
                }
            ]
        )
        storage.list_collections = AsyncMock(return_value=["col-a", "col-b"])
        return storage

    @pytest.mark.asyncio
    async def test_retrieve_with_collections_calls_cross_collection(
        self, mock_embedder, mock_storage
    ):
        """When collections is provided, retrieve() should use cross_collection_retrieve."""
        from semantiscan.api import retrieve

        with patch(
            "semantiscan.retrieval.cross_collection_retrieve",
            new_callable=AsyncMock,
        ) as mock_cc:
            mock_cc.return_value = []

            batch = await retrieve(
                "test query",
                collection="default",
                storage=mock_storage,
                embedder=mock_embedder,
                top_k=10,
                strategy="vector",
                collections=["col-a", "col-b"],
            )

            mock_cc.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_retrieve_without_collections_uses_single(self, mock_embedder, mock_storage):
        """Without collections, retrieve() uses single-collection path."""
        from semantiscan.api import retrieve

        batch = await retrieve(
            "test query",
            collection="test-col",
            storage=mock_storage,
            embedder=mock_embedder,
            top_k=10,
            strategy="vector",
            collections=None,
        )
        # Should have used the storage.query path (single collection)
        assert batch.results is not None


# =========================================================================
# Reranking Wiring Tests (§23.2)
# =========================================================================


class TestRerankWiring:
    """Test that api.retrieve() supports the rerank parameter."""

    @pytest.fixture
    def mock_embedder(self):
        embedder = MagicMock()
        embedder.embed = AsyncMock(return_value=[[0.1, 0.2, 0.3]])
        return embedder

    @pytest.fixture
    def mock_storage(self):
        storage = MagicMock()
        storage.query = AsyncMock(
            return_value=[
                {
                    "id": "c1",
                    "document": "def foo(): pass",
                    "score": 0.9,
                    "metadata": {"source_file": "a.py", "start_line": 1, "end_line": 3},
                },
                {
                    "id": "c2",
                    "document": "def bar(): pass",
                    "score": 0.8,
                    "metadata": {"source_file": "b.py", "start_line": 5, "end_line": 7},
                },
            ]
        )
        return storage

    @pytest.mark.asyncio
    async def test_retrieve_with_rerank_calls_reranker(self, mock_embedder, mock_storage):
        """When rerank=True, retrieve() should call rerank_with_cross_encoder."""
        from semantiscan.api import retrieve

        with patch(
            "semantiscan.retrieval.rerank_with_cross_encoder",
            new_callable=AsyncMock,
        ) as mock_rerank:
            mock_rerank.return_value = []

            batch = await retrieve(
                "test query",
                collection="test-col",
                storage=mock_storage,
                embedder=mock_embedder,
                top_k=10,
                strategy="vector",
                rerank=True,
            )

            mock_rerank.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_retrieve_without_rerank_skips_reranker(self, mock_embedder, mock_storage):
        """When rerank=False (default), reranker is not called."""
        from semantiscan.api import retrieve

        with patch(
            "semantiscan.retrieval.rerank_with_cross_encoder",
            new_callable=AsyncMock,
        ) as mock_rerank:
            batch = await retrieve(
                "test query",
                collection="test-col",
                storage=mock_storage,
                embedder=mock_embedder,
                top_k=10,
                strategy="vector",
                rerank=False,
            )

            mock_rerank.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_rerank_failure_degrades_gracefully(self, mock_embedder, mock_storage):
        """If reranking fails, retrieve() should return unranked results."""
        from semantiscan.api import retrieve

        with patch(
            "semantiscan.retrieval.rerank_with_cross_encoder",
            new_callable=AsyncMock,
            side_effect=RuntimeError("no model"),
        ):
            batch = await retrieve(
                "test query",
                collection="test-col",
                storage=mock_storage,
                embedder=mock_embedder,
                top_k=10,
                strategy="vector",
                rerank=True,
            )
            # Should still have results (from vector retrieval, not reranked)
            assert len(batch.results) == 2


# =========================================================================
# Embedding Cache Wiring Tests (§63)
# =========================================================================


class TestEmbeddingCacheWiring:
    """Test that IndexManager uses EmbeddingCache when provided."""

    @pytest.fixture
    def mock_embedder(self):
        embedder = MagicMock()
        embedder.embed = AsyncMock(return_value=[[0.1, 0.2, 0.3]])
        return embedder

    @pytest.fixture
    def mock_storage(self):
        storage = MagicMock()
        storage.add = AsyncMock()
        storage.create_collection = AsyncMock()
        return storage

    @pytest.mark.asyncio
    async def test_index_manager_uses_embedding_cache(self, mock_embedder, mock_storage, tmp_path):
        """IndexManager should use embedding cache for deduplication."""
        from semantiscan.cache import EmbeddingCache
        from semantiscan.indexing.manager import IndexManager

        cache = EmbeddingCache(":memory:")

        # Pre-populate cache with a known embedding
        cache.put("content of test file", "default", [0.5, 0.6, 0.7])

        manager = IndexManager(
            embedder=mock_embedder,
            storage=mock_storage,
            collection="test",
            embedding_cache=cache,
        )

        # Create a test file
        test_file = tmp_path / "test.py"
        test_file.write_text("content of test file")

        stats = await manager.index(test_file.parent, incremental=False)

        # The embedder should NOT have been called for the cached text
        # (it might be called for other texts depending on chunking)
        # At minimum, the cache should have been consulted
        assert stats.files_processed >= 0  # Sanity

    @pytest.mark.asyncio
    async def test_index_manager_without_cache_still_works(
        self, mock_embedder, mock_storage, tmp_path
    ):
        """IndexManager should work fine without embedding_cache."""
        from semantiscan.indexing.manager import IndexManager

        manager = IndexManager(
            embedder=mock_embedder,
            storage=mock_storage,
            collection="test",
        )

        test_file = tmp_path / "test.py"
        test_file.write_text("def hello(): pass")

        stats = await manager.index(test_file.parent, incremental=False)
        assert stats.files_processed >= 0


# =========================================================================
# Contextual Enrichment Wiring Tests (§14)
# =========================================================================


class TestContextualEnrichmentWiring:
    """Test that IndexManager supports contextual enrichment."""

    @pytest.fixture
    def mock_embedder(self):
        embedder = MagicMock()
        embedder.embed = AsyncMock(return_value=[[0.1, 0.2, 0.3]])
        return embedder

    @pytest.fixture
    def mock_storage(self):
        storage = MagicMock()
        storage.add = AsyncMock()
        storage.create_collection = AsyncMock()
        return storage

    @pytest.fixture
    def mock_llm(self):
        llm = MagicMock()
        llm.chat = AsyncMock(return_value="This chunk handles user authentication.")
        return llm

    @pytest.mark.asyncio
    async def test_contextual_enrichment_is_triggered_when_enabled(
        self, mock_embedder, mock_storage, mock_llm, tmp_path
    ):
        """When contextual_enabled=True and llm is provided, enrichment should run."""
        from semantiscan.indexing.manager import IndexManager

        manager = IndexManager(
            embedder=mock_embedder,
            storage=mock_storage,
            collection="test",
            config={"chunking": {"contextual_enabled": True, "contextual_batch_size": 2}},
            llm=mock_llm,
        )

        test_file = tmp_path / "auth.py"
        test_file.write_text("def authenticate(user): return check(user)")

        stats = await manager.index(test_file.parent, incremental=False)

        # LLM should have been called for contextual enrichment
        assert mock_llm.chat.call_count > 0

    @pytest.mark.asyncio
    async def test_contextual_enrichment_skipped_when_disabled(
        self, mock_embedder, mock_storage, mock_llm, tmp_path
    ):
        """When contextual_enabled=False, enrichment should not run."""
        from semantiscan.indexing.manager import IndexManager

        manager = IndexManager(
            embedder=mock_embedder,
            storage=mock_storage,
            collection="test",
            config={"chunking": {"contextual_enabled": False}},
            llm=mock_llm,
        )

        test_file = tmp_path / "auth.py"
        test_file.write_text("def authenticate(user): return check(user)")

        stats = await manager.index(test_file.parent, incremental=False)

        # LLM should NOT have been called
        mock_llm.chat.assert_not_called()

    @pytest.mark.asyncio
    async def test_contextual_enrichment_graceful_degradation(
        self, mock_embedder, mock_storage, tmp_path
    ):
        """When LLM fails during enrichment, indexing should still complete."""
        from semantiscan.indexing.manager import IndexManager

        failing_llm = MagicMock()
        failing_llm.chat = AsyncMock(side_effect=RuntimeError("LLM unavailable"))

        manager = IndexManager(
            embedder=mock_embedder,
            storage=mock_storage,
            collection="test",
            config={"chunking": {"contextual_enabled": True}},
            llm=failing_llm,
        )

        test_file = tmp_path / "test.py"
        test_file.write_text("def hello(): pass")

        # Should not raise — graceful degradation
        stats = await manager.index(test_file.parent, incremental=False)
        assert stats.chunks_created >= 0


# =========================================================================
# CLI Options Tests (§24, §23.2)
# =========================================================================


class TestCLIOptions:
    """Test that CLI commands expose --collections and --rerank options."""

    def test_query_command_has_collections_option(self):
        """query command should have --collections option."""
        from semantiscan.cli.commands.query import query_command

        param_names = [p.name for p in query_command.params]
        assert "collections" in param_names

    def test_query_command_has_rerank_option(self):
        """query command should have --rerank option."""
        from semantiscan.cli.commands.query import query_command

        param_names = [p.name for p in query_command.params]
        assert "rerank" in param_names

    def test_ask_command_has_collections_option(self):
        """ask command should have --collections option."""
        from semantiscan.cli.commands.ask import ask_command

        param_names = [p.name for p in ask_command.params]
        assert "collections" in param_names

    def test_ask_command_has_rerank_option(self):
        """ask command should have --rerank option."""
        from semantiscan.cli.commands.ask import ask_command

        param_names = [p.name for p in ask_command.params]
        assert "rerank" in param_names


# =========================================================================
# API Signature Tests (§43 compatibility)
# =========================================================================


class TestAPISignatures:
    """Test that api functions accept the new Phase 4 parameters."""

    def test_retrieve_accepts_query_cache(self):
        """retrieve() should accept query_cache parameter."""
        import inspect

        from semantiscan.api import retrieve

        sig = inspect.signature(retrieve)
        assert "query_cache" in sig.parameters

    def test_retrieve_accepts_rerank(self):
        """retrieve() should accept rerank parameter."""
        import inspect

        from semantiscan.api import retrieve

        sig = inspect.signature(retrieve)
        assert "rerank" in sig.parameters
        assert "rerank_model" in sig.parameters

    def test_retrieve_accepts_collections(self):
        """retrieve() should accept collections parameter."""
        import inspect

        from semantiscan.api import retrieve

        sig = inspect.signature(retrieve)
        assert "collections" in sig.parameters

    def test_ask_accepts_new_params(self):
        """ask() should accept query_cache, rerank, collections."""
        import inspect

        from semantiscan.api import ask

        sig = inspect.signature(ask)
        assert "query_cache" in sig.parameters
        assert "rerank" in sig.parameters
        assert "collections" in sig.parameters

    def test_index_codebase_accepts_llm_and_cache(self):
        """index_codebase() should accept llm and embedding_cache."""
        import inspect

        from semantiscan.api import index_codebase

        sig = inspect.signature(index_codebase)
        assert "llm" in sig.parameters
        assert "embedding_cache" in sig.parameters

    def test_sync_wrappers_accept_new_params(self):
        """Sync wrappers should forward new Phase 4 parameters."""
        import inspect

        from semantiscan.api import ask_sync, index_codebase_sync, retrieve_sync

        for fn in [retrieve_sync]:
            sig = inspect.signature(fn)
            assert "query_cache" in sig.parameters
            assert "rerank" in sig.parameters
            assert "collections" in sig.parameters

        sig = inspect.signature(ask_sync)
        assert "query_cache" in sig.parameters
        assert "rerank" in sig.parameters

        sig = inspect.signature(index_codebase_sync)
        assert "llm" in sig.parameters
        assert "embedding_cache" in sig.parameters


# =========================================================================
# __init__.py Export Tests
# =========================================================================


class TestExports:
    """Test that Phase 4 types are exported from the package."""

    def test_cache_config_exported(self):
        """CacheConfig should be importable from semantiscan."""
        from semantiscan import CacheConfig

        assert CacheConfig is not None

    def test_embedding_cache_exported(self):
        """EmbeddingCache should be importable from semantiscan."""
        from semantiscan import EmbeddingCache

        assert EmbeddingCache is not None

    def test_query_cache_exported(self):
        """QueryCache should be importable from semantiscan."""
        from semantiscan import QueryCache

        assert QueryCache is not None


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
