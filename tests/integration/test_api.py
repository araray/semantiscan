# tests/integration/test_api.py
"""
Integration tests for semantiscan's public API.

Uses in-memory backends (no external deps) to verify the full
API → protocol → adapter path works end-to-end.
"""

import pytest

from semantiscan.adapters.standalone import InMemoryVectorStore, SimpleEmbedder
from semantiscan.api import (
    ask,
    collection_info,
    create_collection,
    delete_collection,
    list_collections,
    retrieve,
)
from semantiscan.exceptions import CollectionNotFoundError
from semantiscan.models.collections import CollectionInfo
from semantiscan.models.queries import QueryResult, RetrievalBatch

# =============================================================================
# MOCK LLM (for ask() tests)
# =============================================================================


class MockLLM:
    """Simple mock LLM that echoes back context."""

    async def chat(
        self,
        message: str,
        *,
        system=None,
        session_id=None,
        enable_rag=False,
        save_session=False,
        stream=False,
        provider=None,
        model=None,
    ) -> str:
        return f"Answer based on context: {message[:100]}..."


class AsyncChunkMetaStore:
    """Async MetaStore v2 stub for retrieval enrichment tests."""

    def __init__(self, metadata: dict[str, dict]) -> None:
        self.metadata = metadata
        self.calls: list[list[str]] = []

    async def get_resolved_chunk_metadata(self, chunk_ids: list[str]) -> dict[str, dict]:
        self.calls.append(list(chunk_ids))
        return {chunk_id: self.metadata.get(chunk_id, {}) for chunk_id in chunk_ids}


# =============================================================================
# COLLECTION LIFECYCLE TESTS
# =============================================================================


class TestCollectionAPI:
    """Tests for collection management API functions."""

    @pytest.mark.asyncio
    async def test_create_and_list(self):
        """create_collection + list_collections flow."""
        store = InMemoryVectorStore()
        await create_collection("test-proj", storage=store)
        result = await list_collections(storage=store)
        assert "test-proj" in result

    @pytest.mark.asyncio
    async def test_collection_info(self):
        """collection_info returns CollectionInfo."""
        store = InMemoryVectorStore()
        await store.create_collection("proj", metadata={"desc": "test"})
        await store.add(
            "proj",
            ids=["d1"],
            embeddings=[[1.0, 0.0]],
            documents=["hello"],
        )

        info = await collection_info("proj", storage=store)
        assert isinstance(info, CollectionInfo)
        assert info.name == "proj"
        assert info.count == 1

    @pytest.mark.asyncio
    async def test_collection_info_not_found(self):
        """collection_info raises CollectionNotFoundError."""
        store = InMemoryVectorStore()
        with pytest.raises(CollectionNotFoundError):
            await collection_info("ghost", storage=store)

    @pytest.mark.asyncio
    async def test_delete_collection(self):
        """delete_collection removes it."""
        store = InMemoryVectorStore()
        await create_collection("doomed", storage=store)
        await delete_collection("doomed", storage=store)
        result = await list_collections(storage=store)
        assert "doomed" not in result

    @pytest.mark.asyncio
    async def test_delete_nonexistent_is_noop(self):
        """Deleting nonexistent collection doesn't raise."""
        store = InMemoryVectorStore()
        await delete_collection("ghost", storage=store)  # no error


# =============================================================================
# RETRIEVAL TESTS
# =============================================================================


class TestRetrieveAPI:
    """Tests for the retrieve() function."""

    @pytest.mark.asyncio
    async def test_basic_retrieval(self):
        """retrieve() returns a RetrievalBatch with scored results."""
        store = InMemoryVectorStore()
        embedder = SimpleEmbedder(dim=64)

        # Index some documents
        docs = [
            "def authenticate(user, password): return check(user, password)",
            "class UserManager: def create_user(self): pass",
            "def parse_config(path): return load(path)",
        ]
        embs = await embedder.embed(docs)
        await store.add(
            "test",
            ids=["c1", "c2", "c3"],
            embeddings=embs,
            documents=docs,
            metadatas=[
                {"source_file": "auth.py", "start_line": 1, "end_line": 1, "language": "python"},
                {"source_file": "users.py", "start_line": 1, "end_line": 1, "language": "python"},
                {"source_file": "config.py", "start_line": 1, "end_line": 1, "language": "python"},
            ],
        )

        batch = await retrieve(
            "authentication",
            collection="test",
            storage=store,
            embedder=embedder,
            top_k=2,
        )

        assert isinstance(batch, RetrievalBatch)
        assert len(batch) == 2
        assert batch.query == "authentication"
        assert batch.strategy == "vector"
        assert batch.duration_ms > 0

        # Results should have valid structure
        for r in batch.results:
            assert r.chunk_id in {"c1", "c2", "c3"}
            assert isinstance(r.score, float)
            assert r.content

    @pytest.mark.asyncio
    async def test_retrieve_enriches_citations_from_metastore_v2(self):
        """retrieve() uses async MetaStore v2 metadata to populate citations."""
        store = InMemoryVectorStore()
        embedder = SimpleEmbedder(dim=32)
        docs = ["def authenticate(user, password): return True"]
        embs = await embedder.embed(docs)
        await store.add(
            "test",
            ids=["c1"],
            embeddings=embs,
            documents=docs,
            metadatas=[{"source_file": "legacy.py"}],
        )
        meta_store = AsyncChunkMetaStore(
            {
                "c1": {
                    "chunk_id": "c1",
                    "chunk_entity_id": "chunk-ent-1",
                    "chunk_pid": "pid:chunk-1",
                    "file_entity_id": "file-ent-1",
                    "file_path": "src/auth.py",
                    "language": "python",
                    "start_line": 10,
                    "end_line": 14,
                    "collection": "test",
                }
            }
        )

        batch = await retrieve(
            "authenticate",
            collection="test",
            storage=store,
            embedder=embedder,
            top_k=1,
            metadata_store=meta_store,
        )

        assert meta_store.calls == [["c1"]]
        result = batch.results[0]
        assert result.metadata["chunk_entity_id"] == "chunk-ent-1"
        assert result.metadata["chunk_pid"] == "pid:chunk-1"
        assert result.source_file == "src/auth.py"
        assert result.start_line == 10
        assert result.end_line == 14
        assert result.citation is not None
        assert result.citation.chunk_entity_id == "chunk-ent-1"
        assert result.citation.chunk_pid == "pid:chunk-1"
        assert result.citation.file_entity_id == "file-ent-1"
        assert result.citation.source == "src/auth.py"

    @pytest.mark.asyncio
    async def test_retrieve_with_filter(self):
        """retrieve() applies metadata filters."""
        store = InMemoryVectorStore()
        embedder = SimpleEmbedder(dim=32)

        docs = ["auth code", "config code"]
        embs = await embedder.embed(docs)
        await store.add(
            "test",
            ids=["c1", "c2"],
            embeddings=embs,
            documents=docs,
            metadatas=[
                {"source_file": "auth.py"},
                {"source_file": "config.py"},
            ],
        )

        batch = await retrieve(
            "code",
            collection="test",
            storage=store,
            embedder=embedder,
            top_k=10,
            filters={"source_file": "auth.py"},
        )

        assert len(batch) == 1
        assert batch.results[0].metadata["source_file"] == "auth.py"

    @pytest.mark.asyncio
    async def test_retrieve_nonexistent_collection(self):
        """retrieve() on nonexistent collection raises."""
        store = InMemoryVectorStore()
        embedder = SimpleEmbedder(dim=32)

        with pytest.raises(CollectionNotFoundError):
            await retrieve(
                "test",
                collection="ghost",
                storage=store,
                embedder=embedder,
            )


# =============================================================================
# ASK (RAG) TESTS
# =============================================================================


class TestAskAPI:
    """Tests for the ask() RAG function."""

    @pytest.mark.asyncio
    async def test_basic_ask(self):
        """ask() returns a QueryResult with answer and sources."""
        store = InMemoryVectorStore()
        embedder = SimpleEmbedder(dim=64)
        llm = MockLLM()

        # Index documents
        docs = ["def login(): pass", "def logout(): pass"]
        embs = await embedder.embed(docs)
        await store.add(
            "proj",
            ids=["c1", "c2"],
            embeddings=embs,
            documents=docs,
            metadatas=[
                {"source_file": "auth.py", "start_line": 1, "end_line": 1},
                {"source_file": "auth.py", "start_line": 5, "end_line": 5},
            ],
        )

        result = await ask(
            "How does login work?",
            collection="proj",
            storage=store,
            embedder=embedder,
            llm=llm,
            top_k=2,
        )

        assert isinstance(result, QueryResult)
        assert result.has_answer
        assert result.source_count > 0
        assert result.query == "How does login work?"
        assert result.duration_ms > 0

    @pytest.mark.asyncio
    async def test_ask_sources_include_typed_citations(self):
        """ask() exposes typed citations in public sources when available."""
        store = InMemoryVectorStore()
        embedder = SimpleEmbedder(dim=32)
        llm = MockLLM()
        docs = ["def login(): return True"]
        embs = await embedder.embed(docs)
        await store.add(
            "proj",
            ids=["c1"],
            embeddings=embs,
            documents=docs,
            metadatas=[{"source_file": "legacy.py"}],
        )
        meta_store = AsyncChunkMetaStore(
            {
                "c1": {
                    "chunk_entity_id": "chunk-ent-1",
                    "chunk_pid": "pid:chunk-1",
                    "file_path": "src/auth.py",
                    "start_line": 1,
                    "end_line": 3,
                }
            }
        )

        result = await ask(
            "How does login work?",
            collection="proj",
            storage=store,
            embedder=embedder,
            llm=llm,
            top_k=1,
            metadata_store=meta_store,
        )

        assert result.sources
        citation = result.sources[0]["citation"]
        assert citation["chunk_entity_id"] == "chunk-ent-1"
        assert citation["chunk_pid"] == "pid:chunk-1"
        assert citation["source"] == "src/auth.py"

    @pytest.mark.asyncio
    async def test_ask_empty_collection(self):
        """ask() with empty collection returns a 'no results' answer."""
        store = InMemoryVectorStore()
        embedder = SimpleEmbedder(dim=32)
        llm = MockLLM()
        await store.create_collection("empty")

        result = await ask(
            "How does auth work?",
            collection="empty",
            storage=store,
            embedder=embedder,
            llm=llm,
        )

        assert isinstance(result, QueryResult)
        assert "no relevant" in result.answer.lower() or "not found" in result.answer.lower()
        assert result.source_count == 0
