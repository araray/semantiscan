# semantiscan/pipelines/test_phase3_integration.py
"""
Phase 3 (SYMBIOSIS) Integration Tests.

These tests verify the SemantiScan ↔ LLMCore vector delegation works correctly.

Test Categories:
1. Client Factory - Backend selection and creation
2. Pipeline Integration - Ingest/Query with both backends
3. Retriever Compatibility - Protocol compliance

Note: These tests use mocks to avoid requiring full LLMCore installation.
"""

# Avoid importing from semantiscan package directly to prevent dependency chain
# Instead, import specific modules directly
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

# Import only the modules we need to test
from core.vector_db import client_factory

# =============================================================================
# MOCK FIXTURES
# =============================================================================


@dataclass
class MockDatabaseConfig:
    """Mock database configuration for testing."""

    path: Path = Path("./test_db")
    collection_name: str = "test_collection"
    vector_backend: str = "chromadb"
    user_id: Optional[str] = None
    namespace: Optional[str] = None
    batch_size: int = 100
    enable_hybrid_search: bool = False


class MockChunk:
    """Mock chunk for testing."""

    def __init__(self, id: str, content: str, metadata: Dict[str, Any]):
        self.id = id
        self.content = content
        self.metadata = metadata


class MockVectorClient:
    """Mock vector client implementing VectorClientProtocol."""

    def __init__(self):
        self.chunks: List = []
        self.embeddings: List = []

    def add_chunks(self, chunks: List, embeddings: List[List[float]]) -> None:
        """Add chunks and embeddings."""
        self.chunks.extend(chunks)
        self.embeddings.extend(embeddings)

    def query(
        self,
        query_embedding: List[float],
        top_k: int = 5,
        where_filter: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        """Query for similar chunks."""
        # Return mock results
        results = []
        for i, (chunk, embedding) in enumerate(
            zip(self.chunks[:top_k], self.embeddings[:top_k])
        ):
            results.append(
                {
                    "id": chunk.id,
                    "content": chunk.content,
                    "metadata": chunk.metadata,
                    "distance": 0.1 * (i + 1),
                }
            )
        return results


class MockLLMCore:
    """Mock LLMCore instance for testing."""

    def __init__(self):
        self.storage = MagicMock()
        self.chat_calls = []

    async def chat(self, message: str, **kwargs) -> str:
        """Mock chat method."""
        self.chat_calls.append({"message": message, **kwargs})
        return "Mock LLM response"


# =============================================================================
# CLIENT FACTORY TESTS
# =============================================================================


class TestClientFactory:
    """Tests for the vector client factory."""

    def test_factory_import(self):
        """Test that factory can be imported."""
        from semantiscan.core.vector_db.client_factory import (
            VectorClientProtocol,
            create_vector_client,
            get_available_backends,
        )

        assert create_vector_client is not None
        assert VectorClientProtocol is not None
        assert get_available_backends is not None

    def test_get_available_backends(self):
        """Test listing available backends."""
        from semantiscan.core.vector_db.client_factory import get_available_backends

        backends = get_available_backends()

        assert isinstance(backends, list)
        assert "chromadb" in backends  # Always available
        # "llmcore" may or may not be present depending on installation

    def test_default_backend_is_chromadb(self):
        """Test that default backend is chromadb for backward compatibility."""
        from semantiscan.core.vector_db.client_factory import create_vector_client

        config = MockDatabaseConfig()
        # Don't set vector_backend - should default to chromadb
        delattr(config, "vector_backend")

        # This will try to create ChromaDB client which may fail without install
        # But we can verify the logic by mocking
        with patch(
            "semantiscan.core.vector_db.client_factory._create_chromadb_client"
        ) as mock_create:
            mock_create.return_value = MockVectorClient()

            client = create_vector_client(config)

            mock_create.assert_called_once_with(config)

    def test_chromadb_backend_selection(self):
        """Test explicit ChromaDB backend selection."""
        from semantiscan.core.vector_db.client_factory import create_vector_client

        config = MockDatabaseConfig(vector_backend="chromadb")

        with patch(
            "semantiscan.core.vector_db.client_factory._create_chromadb_client"
        ) as mock_create:
            mock_create.return_value = MockVectorClient()

            client = create_vector_client(config)

            mock_create.assert_called_once_with(config)

    def test_llmcore_backend_requires_instance(self):
        """Test that llmcore backend requires llmcore_instance."""
        from semantiscan.core.vector_db.client_factory import create_vector_client

        config = MockDatabaseConfig(vector_backend="llmcore")

        with pytest.raises(ValueError, match="llmcore_instance is required"):
            create_vector_client(config, llmcore_instance=None)

    def test_invalid_backend_raises_error(self):
        """Test that invalid backend raises ValueError."""
        from semantiscan.core.vector_db.client_factory import create_vector_client

        config = MockDatabaseConfig(vector_backend="invalid_backend")

        with pytest.raises(ValueError, match="Unknown vector_backend"):
            create_vector_client(config)


# =============================================================================
# PROTOCOL COMPLIANCE TESTS
# =============================================================================


class TestProtocolCompliance:
    """Tests for VectorClientProtocol compliance."""

    def test_mock_client_implements_protocol(self):
        """Test that MockVectorClient implements the protocol."""
        from semantiscan.core.vector_db.client_factory import VectorClientProtocol

        client = MockVectorClient()

        # Check protocol methods exist
        assert hasattr(client, "add_chunks")
        assert hasattr(client, "query")

        # Verify it's callable
        assert callable(client.add_chunks)
        assert callable(client.query)

    def test_protocol_add_chunks_signature(self):
        """Test add_chunks method signature."""
        client = MockVectorClient()

        chunks = [MockChunk("1", "test content", {"file": "test.py"})]
        embeddings = [[0.1, 0.2, 0.3]]

        # Should not raise
        client.add_chunks(chunks, embeddings)

        assert len(client.chunks) == 1
        assert len(client.embeddings) == 1

    def test_protocol_query_signature(self):
        """Test query method signature."""
        client = MockVectorClient()

        # Add some data first
        chunks = [MockChunk("1", "test content", {"file": "test.py"})]
        embeddings = [[0.1, 0.2, 0.3]]
        client.add_chunks(chunks, embeddings)

        # Query
        results = client.query(
            query_embedding=[0.1, 0.2, 0.3],
            top_k=5,
            where_filter={"file": "test.py"},
        )

        assert isinstance(results, list)


# =============================================================================
# RETRIEVER COMPATIBILITY TESTS
# =============================================================================


class TestRetrieverCompatibility:
    """Tests for Retriever with different backends."""

    def test_retriever_accepts_protocol_client(self):
        """Test that Retriever accepts any VectorClientProtocol client."""
        from semantiscan.core.retrieval.retriever import Retriever

        # Mock embedding manager
        mock_embedding_manager = MagicMock()
        mock_embedding_manager.get_embedding.return_value = [0.1, 0.2, 0.3]

        # Create retriever with mock client
        mock_client = MockVectorClient()

        # This should not raise
        retriever = Retriever(
            db_client=mock_client,
            embedding_manager=mock_embedding_manager,
            enable_hybrid_search=False,  # Disable to avoid BM25 issues
        )

        assert retriever.db_client is mock_client

    def test_retriever_bm25_disabled_for_non_chromadb(self):
        """Test that BM25 is gracefully disabled for non-ChromaDB backends."""
        from semantiscan.core.retrieval.retriever import Retriever

        mock_embedding_manager = MagicMock()
        mock_embedding_manager.get_embedding.return_value = [0.1, 0.2, 0.3]

        # Mock client without .collection attribute
        mock_client = MockVectorClient()
        assert not hasattr(mock_client, "collection")

        # Create retriever with hybrid search enabled
        retriever = Retriever(
            db_client=mock_client,
            embedding_manager=mock_embedding_manager,
            enable_hybrid_search=True,  # Will be disabled due to missing collection
        )

        # Hybrid search should be disabled because client doesn't have .collection
        assert retriever.enable_hybrid_search is False


# =============================================================================
# INTEGRATION FLOW TESTS
# =============================================================================


class TestIntegrationFlow:
    """Integration tests for the complete flow."""

    def test_add_and_query_with_mock_client(self):
        """Test adding and querying chunks through a mock client."""
        from semantiscan.core.vector_db.client_factory import VectorClientProtocol

        # Create mock client
        client = MockVectorClient()

        # Add chunks
        chunks = [
            MockChunk(
                "chunk_1",
                "def hello(): pass",
                {"file": "hello.py", "language": "python"},
            ),
            MockChunk(
                "chunk_2",
                "def world(): pass",
                {"file": "world.py", "language": "python"},
            ),
        ]
        embeddings = [
            [0.1, 0.2, 0.3, 0.4],
            [0.5, 0.6, 0.7, 0.8],
        ]

        client.add_chunks(chunks, embeddings)

        # Query
        results = client.query(
            query_embedding=[0.2, 0.3, 0.4, 0.5],
            top_k=2,
        )

        assert len(results) == 2
        assert results[0]["id"] == "chunk_1"
        assert results[0]["content"] == "def hello(): pass"

    def test_end_to_end_with_factory(self):
        """Test end-to-end flow using the factory."""
        from semantiscan.core.vector_db.client_factory import create_vector_client

        config = MockDatabaseConfig(vector_backend="chromadb")

        with patch(
            "semantiscan.core.vector_db.client_factory._create_chromadb_client"
        ) as mock_create:
            # Return our mock client
            mock_client = MockVectorClient()
            mock_create.return_value = mock_client

            # Create client through factory
            client = create_vector_client(config)

            # Use client
            chunks = [MockChunk("test_1", "test content", {"repo": "test"})]
            embeddings = [[0.1, 0.2]]

            client.add_chunks(chunks, embeddings)
            results = client.query([0.1, 0.2], top_k=1)

            assert len(results) == 1
            assert results[0]["id"] == "test_1"


# =============================================================================
# CONFIGURATION TESTS
# =============================================================================


class TestConfigurationIntegration:
    """Tests for configuration handling."""

    def test_database_config_accepts_new_fields(self):
        """Test that DatabaseConfig accepts Phase 3 fields."""
        try:
            from semantiscan.config_models import DatabaseConfig

            # Create config with Phase 3 fields
            config = DatabaseConfig(
                path=Path("./test_db"),
                collection_name="test",
                vector_backend="chromadb",
                user_id="user_123",
                namespace="project",
                batch_size=50,
                enable_hybrid_search=True,
            )

            assert config.vector_backend == "chromadb"
            assert config.user_id == "user_123"
            assert config.namespace == "project"
            assert config.batch_size == 50
            assert config.enable_hybrid_search is True

        except ImportError:
            pytest.skip("Full semantiscan config_models not available")

    def test_database_config_defaults(self):
        """Test default values for Phase 3 fields."""
        config = MockDatabaseConfig()

        assert config.vector_backend == "chromadb"
        assert config.user_id is None
        assert config.namespace is None
        assert config.batch_size == 100
        assert config.enable_hybrid_search is False


# =============================================================================
# MAIN
# =============================================================================


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
