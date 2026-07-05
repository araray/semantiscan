# tests/integration/test_backend_parity.py
"""
Backend Parity Test Suite — Phase 1 Core Deliverable.

This suite defines the CANONICAL behavior contract for vector store
backends. Every test in this module MUST pass identically on:

    1. InMemoryVectorStore  (always runs — reference implementation)
    2. ChromaDB             (runs if chromadb is installed)
    3. pgvector/PostgreSQL  (runs if SEMANTISCAN_TEST_PG_URL is set)

If a test passes on one backend but fails on another, it is a BUG
in the failing backend's adapter, NOT in the test.

Usage:
    # Run all backends (skip unavailable ones):
    pytest tests/integration/test_backend_parity.py -v

    # Run only pgvector:
    SEMANTISCAN_TEST_PG_URL="postgresql://user:pass@localhost:5432/testdb" \
    pytest tests/integration/test_backend_parity.py -v -k pgvector

    # Run only in-memory (fast, no deps):
    pytest tests/integration/test_backend_parity.py -v -k memory

Environment variables:
    SEMANTISCAN_TEST_PG_URL  — PostgreSQL connection URL with pgvector extension.
                               Example: postgresql://user:pass@localhost:5432/test_semantiscan

References:
    - SEMANTISCAN_SPECIFICATION.md Section 28 (Backend Parity Contract)
    - SEMANTISCAN_SPECIFICATION.md Phase 1 exit criteria
"""

from __future__ import annotations

import math
import os
import uuid
from collections.abc import AsyncGenerator

import pytest
import pytest_asyncio

from semantiscan.adapters.standalone import InMemoryVectorStore, SimpleEmbedder
from semantiscan.exceptions import CollectionNotFoundError

# =============================================================================
# BACKEND FIXTURES — one per backend, yielding a VectorStoreProtocol impl
# =============================================================================


@pytest_asyncio.fixture
async def memory_backend() -> AsyncGenerator[InMemoryVectorStore, None]:
    """In-memory backend — always available, reference implementation."""
    store = InMemoryVectorStore()
    yield store


@pytest_asyncio.fixture
async def chromadb_backend():
    """ChromaDB backend — requires chromadb package."""
    pytest.importorskip("chromadb")
    import chromadb

    from semantiscan.adapters._chromadb_store import ChromaDBVectorStore

    # Ephemeral client (in-memory, no persistence)
    client = chromadb.Client()
    store = ChromaDBVectorStore(client=client)
    yield store
    # Cleanup: delete all collections created during the test
    for name in await store.list_collections():
        await store.delete_collection(name)


@pytest_asyncio.fixture
async def pgvector_backend():
    """pgvector backend — requires SEMANTISCAN_TEST_PG_URL env var."""
    pg_url = os.environ.get("SEMANTISCAN_TEST_PG_URL")
    if not pg_url:
        pytest.skip("SEMANTISCAN_TEST_PG_URL not set")

    asyncpg = pytest.importorskip("asyncpg")
    from semantiscan.adapters._pgvector_store import PgVectorStore

    store = PgVectorStore(dsn=pg_url)
    await store.initialize()
    yield store

    # Cleanup: delete all test collections
    for name in await store.list_collections():
        if name.startswith("parity_"):
            await store.delete_collection(name)
    await store.close()


# =============================================================================
# PARAMETRIZED FIXTURE — runs each test on all available backends
# =============================================================================


@pytest_asyncio.fixture(
    params=["memory", "chromadb", "pgvector"],
)
async def vector_store(request):
    """Parametrized fixture: yields a vector store for each backend.

    Tests using this fixture run once per available backend.
    Unavailable backends are skipped automatically.
    """
    backend_name = request.param

    if backend_name == "memory":
        store = InMemoryVectorStore()
        yield store

    elif backend_name == "chromadb":
        try:
            import chromadb

            from semantiscan.adapters._chromadb_store import ChromaDBVectorStore
        except (ImportError, ModuleNotFoundError):
            pytest.skip("chromadb not installed")
            return
        client = chromadb.Client()
        store = ChromaDBVectorStore(client=client)
        yield store
        for name in await store.list_collections():
            await store.delete_collection(name)

    elif backend_name == "pgvector":
        pg_url = os.environ.get("SEMANTISCAN_TEST_PG_URL")
        if not pg_url:
            pytest.skip("SEMANTISCAN_TEST_PG_URL not set")
            return
        try:
            # Probe asyncpg here: _pgvector_store imports it lazily, so
            # importing the adapter alone would not surface its absence.
            import asyncpg  # noqa: F401

            from semantiscan.adapters._pgvector_store import PgVectorStore
        except (ImportError, ModuleNotFoundError):
            pytest.skip("asyncpg or _pgvector_store not available")
            return
        store = PgVectorStore(dsn=pg_url)
        await store.initialize()
        yield store
        for name in await store.list_collections():
            if name.startswith("parity_"):
                await store.delete_collection(name)
        await store.close()


# =============================================================================
# HELPERS
# =============================================================================


def _unique_collection() -> str:
    """Generate a unique test collection name."""
    return f"parity_{uuid.uuid4().hex[:12]}"


def _unit_vec(dim: int, index: int) -> list[float]:
    """Create a unit vector with 1.0 at the given index, 0.0 elsewhere."""
    vec = [0.0] * dim
    vec[index % dim] = 1.0
    return vec


def _cosine_sim(a: list[float], b: list[float]) -> float:
    """Compute cosine similarity."""
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(x * x for x in b))
    if na == 0 or nb == 0:
        return 0.0
    return dot / (na * nb)


# =============================================================================
# PARITY TEST SUITE — The Contract
# =============================================================================


class TestCollectionLifecycle:
    """Collection create/list/delete/info operations."""

    @pytest.mark.asyncio
    async def test_create_and_list(self, vector_store):
        """Creating a collection makes it appear in list_collections()."""
        name = _unique_collection()
        await vector_store.create_collection(name)
        collections = await vector_store.list_collections()
        assert name in collections

    @pytest.mark.asyncio
    async def test_create_is_idempotent(self, vector_store):
        """Creating an existing collection is a no-op (no error)."""
        name = _unique_collection()
        await vector_store.create_collection(name)
        await vector_store.create_collection(name)  # must not raise
        assert name in await vector_store.list_collections()

    @pytest.mark.asyncio
    async def test_delete_collection(self, vector_store):
        """Deleting a collection removes it from list_collections()."""
        name = _unique_collection()
        await vector_store.create_collection(name)
        await vector_store.delete_collection(name)
        assert name not in await vector_store.list_collections()

    @pytest.mark.asyncio
    async def test_delete_is_idempotent(self, vector_store):
        """Deleting a nonexistent collection is a no-op (no error)."""
        name = _unique_collection()
        await vector_store.delete_collection(name)  # must not raise

    @pytest.mark.asyncio
    async def test_collection_info_returns_count(self, vector_store):
        """collection_info() returns name and count."""
        name = _unique_collection()
        await vector_store.create_collection(name)
        info = await vector_store.collection_info(name)
        assert info["name"] == name
        assert info["count"] == 0

    @pytest.mark.asyncio
    async def test_collection_info_nonexistent_raises(self, vector_store):
        """collection_info() on nonexistent collection raises."""
        with pytest.raises(CollectionNotFoundError):
            await vector_store.collection_info(_unique_collection())

    @pytest.mark.asyncio
    async def test_list_collections_sorted(self, vector_store):
        """list_collections() returns names in sorted order."""
        names = [f"parity_z_{uuid.uuid4().hex[:4]}", f"parity_a_{uuid.uuid4().hex[:4]}"]
        for n in names:
            await vector_store.create_collection(n)
        result = await vector_store.list_collections()
        # Filter to only our test collections for sorting check
        test_names = [n for n in result if n in names]
        assert test_names == sorted(test_names)
        # Cleanup
        for n in names:
            await vector_store.delete_collection(n)


class TestAddAndCount:
    """Document add and count operations."""

    @pytest.mark.asyncio
    async def test_add_increases_count(self, vector_store):
        """Adding documents increases count()."""
        name = _unique_collection()
        await vector_store.create_collection(name)
        assert await vector_store.count(name) == 0

        await vector_store.add(
            collection=name,
            ids=["d1", "d2", "d3"],
            embeddings=[_unit_vec(8, 0), _unit_vec(8, 1), _unit_vec(8, 2)],
            documents=["doc1", "doc2", "doc3"],
        )
        assert await vector_store.count(name) == 3

    @pytest.mark.asyncio
    async def test_add_with_metadata(self, vector_store):
        """Documents can be stored with metadata."""
        name = _unique_collection()
        await vector_store.create_collection(name)
        await vector_store.add(
            collection=name,
            ids=["d1"],
            embeddings=[[1.0, 0.0, 0.0, 0.0]],
            documents=["hello"],
            metadatas=[{"language": "python", "line": 42}],
        )
        results = await vector_store.get(name, ["d1"])
        assert len(results) == 1
        assert results[0]["metadata"]["language"] == "python"

    @pytest.mark.asyncio
    async def test_add_upsert_semantics(self, vector_store):
        """Adding with existing ID updates the document (upsert)."""
        name = _unique_collection()
        await vector_store.create_collection(name)

        await vector_store.add(
            collection=name,
            ids=["d1"],
            embeddings=[[1.0, 0.0, 0.0, 0.0]],
            documents=["original"],
        )

        await vector_store.add(
            collection=name,
            ids=["d1"],
            embeddings=[[0.0, 1.0, 0.0, 0.0]],
            documents=["updated"],
        )

        assert await vector_store.count(name) == 1
        results = await vector_store.get(name, ["d1"])
        assert results[0]["document"] == "updated"

    @pytest.mark.asyncio
    async def test_add_auto_creates_collection(self, vector_store):
        """Adding to a nonexistent collection auto-creates it."""
        name = _unique_collection()
        await vector_store.add(
            collection=name,
            ids=["d1"],
            embeddings=[[1.0, 0.0]],
            documents=["hello"],
        )
        assert name in await vector_store.list_collections()
        assert await vector_store.count(name) == 1

    @pytest.mark.asyncio
    async def test_add_length_mismatch_raises(self, vector_store):
        """Mismatched array lengths raise ValueError."""
        name = _unique_collection()
        await vector_store.create_collection(name)
        with pytest.raises(ValueError):
            await vector_store.add(
                collection=name,
                ids=["d1", "d2"],
                embeddings=[[1.0, 0.0]],  # only 1 embedding for 2 ids
                documents=["a", "b"],
            )

    @pytest.mark.asyncio
    async def test_count_nonexistent_raises(self, vector_store):
        """count() on nonexistent collection raises."""
        with pytest.raises(CollectionNotFoundError):
            await vector_store.count(_unique_collection())


class TestQuery:
    """Vector similarity query operations."""

    @pytest.mark.asyncio
    async def test_query_returns_most_similar_first(self, vector_store):
        """The most similar document has the highest score."""
        name = _unique_collection()
        dim = 8
        await vector_store.create_collection(name)

        # Three documents: one very similar to query, one orthogonal, one opposite
        near_vec = [0.9, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        mid_vec = [0.5, 0.5, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0]
        far_vec = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]

        await vector_store.add(
            collection=name,
            ids=["near", "mid", "far"],
            embeddings=[near_vec, mid_vec, far_vec],
            documents=["near doc", "mid doc", "far doc"],
        )

        query_vec = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        results = await vector_store.query(name, query_embedding=query_vec, top_k=3)

        assert len(results) == 3
        assert results[0]["id"] == "near"
        assert results[-1]["id"] == "far"
        # Scores must be monotonically decreasing
        for i in range(len(results) - 1):
            assert results[i]["score"] >= results[i + 1]["score"]

    @pytest.mark.asyncio
    async def test_query_top_k_limits_results(self, vector_store):
        """top_k limits how many results are returned."""
        name = _unique_collection()
        dim = 4
        await vector_store.create_collection(name)

        ids = [f"d{i}" for i in range(20)]
        embeddings = [[float(i), 0.0, 0.0, 0.0] for i in range(20)]
        documents = [f"document {i}" for i in range(20)]

        await vector_store.add(collection=name, ids=ids, embeddings=embeddings, documents=documents)

        results = await vector_store.query(name, query_embedding=[10.0, 0.0, 0.0, 0.0], top_k=5)
        assert len(results) == 5

    @pytest.mark.asyncio
    async def test_query_result_keys(self, vector_store):
        """Each result has id, document, metadata, score."""
        name = _unique_collection()
        await vector_store.create_collection(name)
        await vector_store.add(
            collection=name,
            ids=["d1"],
            embeddings=[[1.0, 0.0, 0.0, 0.0]],
            documents=["hello world"],
            metadatas=[{"source": "test.py"}],
        )

        results = await vector_store.query(name, query_embedding=[1.0, 0.0, 0.0, 0.0], top_k=1)
        assert len(results) == 1
        r = results[0]
        assert "id" in r
        assert "document" in r
        assert "metadata" in r
        assert "score" in r
        assert r["id"] == "d1"
        assert r["document"] == "hello world"
        assert r["metadata"]["source"] == "test.py"
        assert isinstance(r["score"], float)

    @pytest.mark.asyncio
    async def test_query_with_metadata_filter(self, vector_store):
        """Metadata filters restrict which documents are searched."""
        name = _unique_collection()
        await vector_store.create_collection(name)

        await vector_store.add(
            collection=name,
            ids=["py1", "js1", "py2"],
            embeddings=[[1.0, 0.0, 0.0, 0.0], [0.9, 0.1, 0.0, 0.0], [0.8, 0.2, 0.0, 0.0]],
            documents=["python func", "js func", "python class"],
            metadatas=[
                {"language": "python"},
                {"language": "javascript"},
                {"language": "python"},
            ],
        )

        results = await vector_store.query(
            name,
            query_embedding=[1.0, 0.0, 0.0, 0.0],
            top_k=10,
            filters={"language": "python"},
        )

        assert len(results) == 2
        assert all(r["metadata"]["language"] == "python" for r in results)

    @pytest.mark.asyncio
    async def test_query_empty_collection_returns_empty(self, vector_store):
        """Querying an empty collection returns no results."""
        name = _unique_collection()
        await vector_store.create_collection(name)
        results = await vector_store.query(name, query_embedding=[1.0, 0.0, 0.0, 0.0], top_k=5)
        assert results == []

    @pytest.mark.asyncio
    async def test_query_nonexistent_collection_raises(self, vector_store):
        """Querying a nonexistent collection raises CollectionNotFoundError."""
        with pytest.raises(CollectionNotFoundError):
            await vector_store.query(
                _unique_collection(),
                query_embedding=[1.0, 0.0],
                top_k=5,
            )


class TestDelete:
    """Document deletion operations."""

    @pytest.mark.asyncio
    async def test_delete_by_ids(self, vector_store):
        """Can delete specific documents by ID."""
        name = _unique_collection()
        await vector_store.create_collection(name)
        await vector_store.add(
            collection=name,
            ids=["d1", "d2", "d3"],
            embeddings=[[1.0, 0.0], [0.0, 1.0], [0.5, 0.5]],
            documents=["a", "b", "c"],
        )

        deleted = await vector_store.delete(name, ids=["d1", "d3"])
        assert deleted == 2
        assert await vector_store.count(name) == 1

        remaining = await vector_store.get(name, ["d2"])
        assert len(remaining) == 1
        assert remaining[0]["document"] == "b"

    @pytest.mark.asyncio
    async def test_delete_nonexistent_ids(self, vector_store):
        """Deleting IDs that don't exist returns 0 (no error)."""
        name = _unique_collection()
        await vector_store.create_collection(name)
        deleted = await vector_store.delete(name, ids=["ghost1", "ghost2"])
        assert deleted == 0

    @pytest.mark.asyncio
    async def test_delete_requires_ids_or_filters(self, vector_store):
        """delete() with neither ids nor filters raises ValueError."""
        name = _unique_collection()
        await vector_store.create_collection(name)
        with pytest.raises(ValueError):
            await vector_store.delete(name)


class TestGet:
    """Get-by-ID operations."""

    @pytest.mark.asyncio
    async def test_get_returns_matching(self, vector_store):
        """get() returns documents matching the requested IDs."""
        name = _unique_collection()
        await vector_store.create_collection(name)
        await vector_store.add(
            collection=name,
            ids=["d1", "d2", "d3"],
            embeddings=[[1.0, 0.0], [0.0, 1.0], [0.5, 0.5]],
            documents=["a", "b", "c"],
            metadatas=[{"k": 1}, {"k": 2}, {"k": 3}],
        )

        results = await vector_store.get(name, ["d1", "d3"])
        assert len(results) == 2
        result_ids = {r["id"] for r in results}
        assert result_ids == {"d1", "d3"}

    @pytest.mark.asyncio
    async def test_get_preserves_metadata(self, vector_store):
        """get() returns metadata stored with the document."""
        name = _unique_collection()
        await vector_store.create_collection(name)
        await vector_store.add(
            collection=name,
            ids=["d1"],
            embeddings=[[1.0, 0.0]],
            documents=["hello"],
            metadatas=[{"language": "python", "line": 42}],
        )

        results = await vector_store.get(name, ["d1"])
        assert results[0]["metadata"]["language"] == "python"
        assert results[0]["metadata"]["line"] == 42

    @pytest.mark.asyncio
    async def test_get_skips_missing_ids(self, vector_store):
        """get() silently skips IDs not found in the collection."""
        name = _unique_collection()
        await vector_store.create_collection(name)
        await vector_store.add(
            collection=name,
            ids=["d1"],
            embeddings=[[1.0, 0.0]],
            documents=["hello"],
        )

        results = await vector_store.get(name, ["d1", "ghost"])
        assert len(results) == 1
        assert results[0]["id"] == "d1"


class TestEndToEndWorkflow:
    """Full ingest → query → delete workflows."""

    @pytest.mark.asyncio
    async def test_ingest_query_delete_cycle(self, vector_store):
        """Complete lifecycle: create → add → query → delete → verify empty."""
        name = _unique_collection()
        dim = 8
        embedder = SimpleEmbedder(dim=dim)

        # 1. Create collection
        await vector_store.create_collection(name)

        # 2. Embed and add documents
        documents = [
            "def authenticate(user, password): return check_creds(user, password)",
            "class UserManager: def create_user(self, name, email): pass",
            "def validate_jwt(token): import jwt; return jwt.decode(token)",
            "class DBPool: def __init__(self, dsn): self.dsn = dsn",
            "def load_config(path): import toml; return toml.load(path)",
        ]
        metadatas = [
            {"source_file": "auth.py", "language": "python"},
            {"source_file": "users.py", "language": "python"},
            {"source_file": "auth.py", "language": "python"},
            {"source_file": "db.py", "language": "python"},
            {"source_file": "config.py", "language": "python"},
        ]
        ids = [f"chunk_{i}" for i in range(len(documents))]
        embeddings = await embedder.embed(documents)

        await vector_store.add(
            collection=name,
            ids=ids,
            embeddings=embeddings,
            documents=documents,
            metadatas=metadatas,
        )
        assert await vector_store.count(name) == 5

        # 3. Query — auth-related query should rank auth docs higher
        query_embedding = (await embedder.embed(["authentication login password"]))[0]
        results = await vector_store.query(name, query_embedding=query_embedding, top_k=3)
        assert len(results) == 3
        # All results should have valid structure
        for r in results:
            assert r["id"] in ids
            assert isinstance(r["score"], float)
            assert r["metadata"]["language"] == "python"

        # 4. Query with filter — only auth.py
        auth_results = await vector_store.query(
            name,
            query_embedding=query_embedding,
            top_k=10,
            filters={"source_file": "auth.py"},
        )
        assert all(r["metadata"]["source_file"] == "auth.py" for r in auth_results)

        # 5. Delete specific chunks
        deleted = await vector_store.delete(name, ids=["chunk_0", "chunk_1"])
        assert deleted == 2
        assert await vector_store.count(name) == 3

        # 6. Verify deleted chunks are gone
        remaining = await vector_store.get(name, ["chunk_0", "chunk_1"])
        assert len(remaining) == 0

        # 7. Delete collection
        await vector_store.delete_collection(name)
        assert name not in await vector_store.list_collections()

    @pytest.mark.asyncio
    async def test_multiple_collections_isolated(self, vector_store):
        """Documents in one collection don't leak into another."""
        name_a = _unique_collection()
        name_b = _unique_collection()
        dim = 4

        await vector_store.create_collection(name_a)
        await vector_store.create_collection(name_b)

        # Add to collection A
        await vector_store.add(
            collection=name_a,
            ids=["a1"],
            embeddings=[[1.0, 0.0, 0.0, 0.0]],
            documents=["only in A"],
        )

        # Add to collection B
        await vector_store.add(
            collection=name_b,
            ids=["b1"],
            embeddings=[[0.0, 1.0, 0.0, 0.0]],
            documents=["only in B"],
        )

        assert await vector_store.count(name_a) == 1
        assert await vector_store.count(name_b) == 1

        # Query A should NOT return B's documents
        results_a = await vector_store.query(
            name_a,
            query_embedding=[0.0, 1.0, 0.0, 0.0],
            top_k=10,
        )
        assert all(r["id"] != "b1" for r in results_a)

        # Clean up
        await vector_store.delete_collection(name_a)
        await vector_store.delete_collection(name_b)

    @pytest.mark.asyncio
    async def test_large_batch_add(self, vector_store):
        """Can add a substantial batch of documents (100+)."""
        name = _unique_collection()
        dim = 16
        n = 100
        embedder = SimpleEmbedder(dim=dim)

        await vector_store.create_collection(name)

        ids = [f"doc_{i:04d}" for i in range(n)]
        documents = [
            f"Document number {i} with some content about topic {i % 10}" for i in range(n)
        ]
        embeddings = await embedder.embed(documents)
        metadatas = [{"index": i, "topic": f"topic_{i % 10}"} for i in range(n)]

        await vector_store.add(
            collection=name,
            ids=ids,
            embeddings=embeddings,
            documents=documents,
            metadatas=metadatas,
        )

        assert await vector_store.count(name) == n

        # Query should return top_k results
        query_emb = (await embedder.embed(["topic zero content"]))[0]
        results = await vector_store.query(name, query_embedding=query_emb, top_k=10)
        assert len(results) == 10

        # Clean up
        await vector_store.delete_collection(name)
