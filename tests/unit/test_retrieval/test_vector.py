# tests/unit/test_retrieval/test_vector.py
"""Unit tests for VectorRetriever.

Tests cover:
- Basic retrieval flow (embed → query → convert)
- Empty results
- Filter passthrough
- Score and metadata preservation
"""

import pytest

from semantiscan.models.queries import RetrievalResult
from semantiscan.retrieval.vector import VectorRetriever

# =========================================================================
# Mock backends
# =========================================================================


class MockEmbedder:
    """Deterministic embedder returning fixed vectors."""

    async def embed(self, texts, *, model=None):
        return [[float(i)] * 3 for i in range(len(texts))]


class MockStorage:
    """Storage that returns canned results for any query."""

    def __init__(self, results=None):
        self._results = results or []
        self.last_query_args = {}

    async def query(self, collection, query_embedding, top_k=10, filters=None):
        self.last_query_args = {
            "collection": collection,
            "query_embedding": query_embedding,
            "top_k": top_k,
            "filters": filters,
        }
        return self._results

    async def create_collection(self, name, **kw):
        pass

    async def add(self, **kw):
        pass


# =========================================================================
# Tests
# =========================================================================


class TestVectorRetriever:
    """VectorRetriever: embed query → vector search → convert results."""

    @pytest.fixture()
    def storage_with_results(self):
        return MockStorage(
            results=[
                {
                    "id": "chunk_1",
                    "document": "def authenticate(user): ...",
                    "score": 0.95,
                    "metadata": {
                        "file_path": "auth.py",
                        "language": "python",
                        "start_line": "10",
                        "end_line": 18,
                        "chunk_entity_id": "entity_1",
                        "chunk_pid": "pid_1",
                        "namespace": "repo:test",
                    },
                },
                {
                    "id": "chunk_2",
                    "document": "class UserManager: ...",
                    "score": 0.80,
                    "metadata": {"file_path": "users.py"},
                },
            ]
        )

    @pytest.mark.asyncio
    async def test_basic_retrieval(self, storage_with_results):
        retriever = VectorRetriever(MockEmbedder(), storage_with_results, "test-col")
        results = await retriever.retrieve("authenticate user")

        assert len(results) == 2
        assert all(isinstance(r, RetrievalResult) for r in results)
        assert results[0].chunk_id == "chunk_1"
        assert results[0].score == 0.95
        assert results[0].strategy == "vector"
        assert results[0].metadata["file_path"] == "auth.py"
        assert results[0].citation is not None
        assert results[0].citation.source == "auth.py"
        assert results[0].citation.start_line == 10
        assert results[0].citation.end_line == 18
        assert results[0].citation.chunk_entity_id == "entity_1"
        assert results[0].citation.chunk_pid == "pid_1"
        assert results[0].citation.confidence == 0.95
        assert results[0].citation.namespace == "repo:test"

    @pytest.mark.asyncio
    async def test_passes_correct_collection(self, storage_with_results):
        retriever = VectorRetriever(MockEmbedder(), storage_with_results, "my-project")
        await retriever.retrieve("query")

        assert storage_with_results.last_query_args["collection"] == "my-project"

    @pytest.mark.asyncio
    async def test_passes_top_k(self, storage_with_results):
        retriever = VectorRetriever(MockEmbedder(), storage_with_results, "col")
        await retriever.retrieve("query", top_k=5)

        assert storage_with_results.last_query_args["top_k"] == 5

    @pytest.mark.asyncio
    async def test_passes_filters(self, storage_with_results):
        retriever = VectorRetriever(MockEmbedder(), storage_with_results, "col")
        await retriever.retrieve("query", filters={"language": "python"})

        assert storage_with_results.last_query_args["filters"] == {"language": "python"}

    @pytest.mark.asyncio
    async def test_empty_results(self):
        storage = MockStorage(results=[])
        retriever = VectorRetriever(MockEmbedder(), storage, "col")
        results = await retriever.retrieve("nonexistent")

        assert results == []

    @pytest.mark.asyncio
    async def test_content_preserved(self, storage_with_results):
        retriever = VectorRetriever(MockEmbedder(), storage_with_results, "col")
        results = await retriever.retrieve("query")

        assert results[0].content == "def authenticate(user): ..."
        assert results[1].content == "class UserManager: ..."

    @pytest.mark.asyncio
    async def test_missing_fields_default(self):
        """Items with missing keys should get sensible defaults."""
        storage = MockStorage(results=[{"some_field": "value"}])
        retriever = VectorRetriever(MockEmbedder(), storage, "col")
        results = await retriever.retrieve("query")

        assert len(results) == 1
        assert results[0].chunk_id == ""
        assert results[0].content == ""
        assert results[0].score == 0.0
        assert results[0].metadata == {}
        assert results[0].citation is None
