# tests/unit/test_standalone_adapters.py
"""
Tests for standalone adapter implementations.

These tests verify the in-memory vector store and simple embedder
work correctly as test doubles. They also serve as the behavioral
reference for the backend parity test suite — any behavior tested
here must also hold for ChromaDB and pgvector.

References:
    - SEMANTISCAN_SPECIFICATION.md Section 28 (Backend Parity Contract)
"""

import pytest

from semantiscan.adapters.standalone import (
    InMemoryVectorStore,
    SimpleEmbedder,
    SimpleTokenizer,
)
from semantiscan.exceptions import CollectionNotFoundError

# =============================================================================
# IN-MEMORY VECTOR STORE
# =============================================================================


class TestInMemoryVectorStoreBasic:
    """Basic CRUD operations on InMemoryVectorStore."""

    @pytest.mark.asyncio
    async def test_create_and_list_collections(self):
        """Can create collections and list them."""
        store = InMemoryVectorStore()
        await store.create_collection("alpha")
        await store.create_collection("beta")

        collections = await store.list_collections()
        assert collections == ["alpha", "beta"]

    @pytest.mark.asyncio
    async def test_create_collection_idempotent(self):
        """Creating an existing collection is a no-op."""
        store = InMemoryVectorStore()
        await store.create_collection("test")
        await store.create_collection("test")  # no error
        assert await store.count("test") == 0

    @pytest.mark.asyncio
    async def test_delete_collection(self):
        """Can delete a collection."""
        store = InMemoryVectorStore()
        await store.create_collection("doomed")
        await store.delete_collection("doomed")
        collections = await store.list_collections()
        assert "doomed" not in collections

    @pytest.mark.asyncio
    async def test_delete_collection_idempotent(self):
        """Deleting a nonexistent collection is a no-op."""
        store = InMemoryVectorStore()
        await store.delete_collection("nonexistent")  # no error

    @pytest.mark.asyncio
    async def test_add_and_count(self):
        """Can add documents and count them."""
        store = InMemoryVectorStore()
        await store.create_collection("test")
        await store.add(
            collection="test",
            ids=["d1", "d2"],
            embeddings=[[1.0, 0.0], [0.0, 1.0]],
            documents=["doc one", "doc two"],
        )
        assert await store.count("test") == 2

    @pytest.mark.asyncio
    async def test_add_auto_creates_collection(self):
        """Adding to a nonexistent collection auto-creates it."""
        store = InMemoryVectorStore()
        await store.add(
            collection="auto",
            ids=["d1"],
            embeddings=[[1.0, 0.0]],
            documents=["hello"],
        )
        assert "auto" in await store.list_collections()
        assert await store.count("auto") == 1

    @pytest.mark.asyncio
    async def test_add_upsert_semantics(self):
        """Adding with an existing ID updates the document."""
        store = InMemoryVectorStore()
        await store.add(
            collection="test",
            ids=["d1"],
            embeddings=[[1.0, 0.0]],
            documents=["original"],
        )
        await store.add(
            collection="test",
            ids=["d1"],
            embeddings=[[0.0, 1.0]],
            documents=["updated"],
        )
        assert await store.count("test") == 1
        results = await store.get("test", ["d1"])
        assert results[0]["document"] == "updated"

    @pytest.mark.asyncio
    async def test_add_length_mismatch_raises(self):
        """Mismatched input arrays raise ValueError."""
        store = InMemoryVectorStore()
        with pytest.raises(ValueError, match="mismatch"):
            await store.add(
                collection="test",
                ids=["d1", "d2"],
                embeddings=[[1.0, 0.0]],  # only 1
                documents=["a", "b"],
            )

    @pytest.mark.asyncio
    async def test_add_metadata_length_mismatch_raises(self):
        """Mismatched metadata array raises ValueError."""
        store = InMemoryVectorStore()
        with pytest.raises(ValueError, match="Metadata length mismatch"):
            await store.add(
                collection="test",
                ids=["d1"],
                embeddings=[[1.0]],
                documents=["a"],
                metadatas=[{"k": "v"}, {"k": "v2"}],  # too many
            )


class TestInMemoryVectorStoreQuery:
    """Query and retrieval operations."""

    @pytest.mark.asyncio
    async def test_query_returns_sorted_by_score(self):
        """Query results are ordered by descending similarity."""
        store = InMemoryVectorStore()
        await store.add(
            collection="test",
            ids=["far", "near", "mid"],
            embeddings=[[0.0, 1.0], [0.99, 0.14], [0.7, 0.7]],
            documents=["far doc", "near doc", "mid doc"],
        )
        results = await store.query("test", query_embedding=[1.0, 0.0], top_k=3)
        assert len(results) == 3
        assert results[0]["id"] == "near"
        assert results[0]["score"] > results[1]["score"] > results[2]["score"]

    @pytest.mark.asyncio
    async def test_query_top_k_limits_results(self):
        """top_k limits the number of returned results."""
        store = InMemoryVectorStore()
        await store.add(
            collection="test",
            ids=[f"d{i}" for i in range(10)],
            embeddings=[[float(i), 0.0] for i in range(10)],
            documents=[f"doc {i}" for i in range(10)],
        )
        results = await store.query("test", query_embedding=[5.0, 0.0], top_k=3)
        assert len(results) == 3

    @pytest.mark.asyncio
    async def test_query_with_metadata_filter(self):
        """Metadata filters restrict results."""
        store = InMemoryVectorStore()
        await store.add(
            collection="test",
            ids=["py1", "js1", "py2"],
            embeddings=[[1.0, 0.0], [0.9, 0.1], [0.8, 0.2]],
            documents=["python code 1", "js code", "python code 2"],
            metadatas=[
                {"language": "python"},
                {"language": "javascript"},
                {"language": "python"},
            ],
        )
        results = await store.query(
            "test",
            query_embedding=[1.0, 0.0],
            top_k=10,
            filters={"language": "python"},
        )
        assert len(results) == 2
        assert all(r["metadata"]["language"] == "python" for r in results)

    @pytest.mark.asyncio
    async def test_query_nonexistent_collection_raises(self):
        """Querying a nonexistent collection raises CollectionNotFoundError."""
        store = InMemoryVectorStore()
        with pytest.raises(CollectionNotFoundError):
            await store.query("ghost", query_embedding=[1.0], top_k=5)

    @pytest.mark.asyncio
    async def test_query_result_contains_expected_keys(self):
        """Each result dict has id, document, metadata, score."""
        store = InMemoryVectorStore()
        await store.add(
            collection="test",
            ids=["d1"],
            embeddings=[[1.0, 0.0]],
            documents=["hello"],
            metadatas=[{"key": "value"}],
        )
        results = await store.query("test", query_embedding=[1.0, 0.0], top_k=1)
        assert len(results) == 1
        r = results[0]
        assert set(r.keys()) == {"id", "document", "metadata", "score"}
        assert r["id"] == "d1"
        assert r["document"] == "hello"
        assert r["metadata"]["key"] == "value"
        assert isinstance(r["score"], float)


class TestInMemoryVectorStoreDeleteAndGet:
    """Delete and get operations."""

    @pytest.mark.asyncio
    async def test_delete_by_ids(self):
        """Can delete specific documents by ID."""
        store = InMemoryVectorStore()
        await store.add(
            collection="test",
            ids=["d1", "d2", "d3"],
            embeddings=[[1.0], [2.0], [3.0]],
            documents=["a", "b", "c"],
        )
        deleted = await store.delete("test", ids=["d1", "d3"])
        assert deleted == 2
        assert await store.count("test") == 1
        remaining = await store.get("test", ["d2"])
        assert len(remaining) == 1

    @pytest.mark.asyncio
    async def test_delete_by_filter(self):
        """Can delete documents matching a filter."""
        store = InMemoryVectorStore()
        await store.add(
            collection="test",
            ids=["d1", "d2", "d3"],
            embeddings=[[1.0], [2.0], [3.0]],
            documents=["a", "b", "c"],
            metadatas=[{"keep": True}, {"keep": False}, {"keep": False}],
        )
        deleted = await store.delete("test", filters={"keep": False})
        assert deleted == 2
        assert await store.count("test") == 1

    @pytest.mark.asyncio
    async def test_delete_requires_ids_or_filters(self):
        """Delete with neither ids nor filters raises ValueError."""
        store = InMemoryVectorStore()
        await store.create_collection("test")
        with pytest.raises(ValueError):
            await store.delete("test")

    @pytest.mark.asyncio
    async def test_delete_nonexistent_ids_returns_zero(self):
        """Deleting IDs that don't exist returns 0."""
        store = InMemoryVectorStore()
        await store.create_collection("test")
        deleted = await store.delete("test", ids=["ghost"])
        assert deleted == 0

    @pytest.mark.asyncio
    async def test_get_returns_matching_docs(self):
        """get() returns only requested IDs."""
        store = InMemoryVectorStore()
        await store.add(
            collection="test",
            ids=["d1", "d2", "d3"],
            embeddings=[[1.0], [2.0], [3.0]],
            documents=["a", "b", "c"],
        )
        results = await store.get("test", ["d1", "d3"])
        assert len(results) == 2
        ids = {r["id"] for r in results}
        assert ids == {"d1", "d3"}

    @pytest.mark.asyncio
    async def test_get_skips_missing_ids(self):
        """get() silently skips IDs that don't exist."""
        store = InMemoryVectorStore()
        await store.add(
            collection="test",
            ids=["d1"],
            embeddings=[[1.0]],
            documents=["a"],
        )
        results = await store.get("test", ["d1", "ghost"])
        assert len(results) == 1

    @pytest.mark.asyncio
    async def test_get_nonexistent_collection_returns_empty(self):
        """get() on nonexistent collection returns empty list."""
        store = InMemoryVectorStore()
        results = await store.get("ghost", ["d1"])
        assert results == []


class TestInMemoryVectorStoreCollectionInfo:
    """collection_info() tests."""

    @pytest.mark.asyncio
    async def test_collection_info_exists(self):
        """collection_info returns correct data."""
        store = InMemoryVectorStore()
        await store.create_collection("test", metadata={"desc": "test collection"})
        await store.add(
            collection="test",
            ids=["d1", "d2"],
            embeddings=[[1.0], [2.0]],
            documents=["a", "b"],
        )
        info = await store.collection_info("test")
        assert info["name"] == "test"
        assert info["count"] == 2
        assert info["metadata"]["desc"] == "test collection"

    @pytest.mark.asyncio
    async def test_collection_info_nonexistent_raises(self):
        """collection_info on nonexistent collection raises."""
        store = InMemoryVectorStore()
        with pytest.raises(CollectionNotFoundError):
            await store.collection_info("ghost")

    @pytest.mark.asyncio
    async def test_count_nonexistent_raises(self):
        """count() on nonexistent collection raises."""
        store = InMemoryVectorStore()
        with pytest.raises(CollectionNotFoundError):
            await store.count("ghost")


# =============================================================================
# SIMPLE EMBEDDER
# =============================================================================


class TestSimpleEmbedder:
    """Tests for the deterministic hash-based embedder."""

    @pytest.mark.asyncio
    async def test_embed_returns_correct_dimension(self):
        """Embedding vectors have the configured dimension."""
        embedder = SimpleEmbedder(dim=128)
        results = await embedder.embed(["hello world"])
        assert len(results) == 1
        assert len(results[0]) == 128

    @pytest.mark.asyncio
    async def test_embed_batch(self):
        """Can embed multiple texts at once."""
        embedder = SimpleEmbedder(dim=64)
        results = await embedder.embed(["a", "b", "c"])
        assert len(results) == 3
        for vec in results:
            assert len(vec) == 64

    @pytest.mark.asyncio
    async def test_embed_deterministic(self):
        """Same input always produces the same embedding."""
        embedder = SimpleEmbedder(dim=64)
        r1 = await embedder.embed(["test string"])
        r2 = await embedder.embed(["test string"])
        assert r1[0] == r2[0]

    @pytest.mark.asyncio
    async def test_embed_different_inputs_different_outputs(self):
        """Different inputs produce different embeddings."""
        embedder = SimpleEmbedder(dim=64)
        results = await embedder.embed(["hello", "world"])
        assert results[0] != results[1]

    @pytest.mark.asyncio
    async def test_embed_unit_normalized(self):
        """Embeddings are approximately unit-length."""
        import math

        embedder = SimpleEmbedder(dim=128)
        results = await embedder.embed(["test"])
        norm = math.sqrt(sum(x * x for x in results[0]))
        assert abs(norm - 1.0) < 1e-6

    @pytest.mark.asyncio
    async def test_embed_empty_raises(self):
        """Embedding empty list raises ValueError."""
        embedder = SimpleEmbedder()
        with pytest.raises(ValueError, match="empty"):
            await embedder.embed([])

    def test_dimension_property(self):
        """dimension property returns configured value."""
        assert SimpleEmbedder(dim=256).dimension == 256
        assert SimpleEmbedder(dim=384).dimension == 384


# =============================================================================
# SIMPLE TOKENIZER
# =============================================================================


class TestSimpleTokenizer:
    """Tests for the llmcore-backed tokenizer facade."""

    def test_count_tokens_basic(self):
        """Basic token counting."""
        from llmcore.tokens import count_tokens

        t = SimpleTokenizer()
        text = "hello world"
        count = t.count_tokens(text)
        assert count > 0
        assert count == count_tokens(text)

    def test_count_tokens_empty(self):
        """Empty string returns 0."""
        t = SimpleTokenizer()
        assert t.count_tokens("") == 0

    def test_count_tokens_scales_with_length(self):
        """Longer text produces higher count."""
        t = SimpleTokenizer()
        short = t.count_tokens("hello")
        long = t.count_tokens("hello world this is a longer string with many words")
        assert long > short
