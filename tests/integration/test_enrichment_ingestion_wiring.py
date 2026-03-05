# tests/integration/test_enrichment_ingestion_wiring.py
"""
Phase 12 — Enrichment → Ingestion Pipeline Wiring Tests (§72.2).

Verifies that:
    1. CHUNK_INGESTED event payloads include ``content`` and git metadata.
    2. ``EnrichmentManager.run_inline()`` is called after each event
       emission when an enrichment_manager is provided.
    3. Inline enrichers (ParserEnricher, GitAnnotatorEnricher) produce
       facts/entities during ingestion.
    4. Graceful degradation: enrichment failures don't crash ingestion.
    5. The API layer threads ``meta_store_v2`` and ``enrichment_manager``
       correctly.
    6. ``create_default_enrichment_manager()`` factory works.
    7. ``SemantiscanAPI.index_codebase()`` auto-constructs an
       enrichment manager when meta_store is available.

References:
    - Spec §58: Event-Driven Architecture
    - Spec §72.2: Inline Enrichment (Fast Path)
    - Spec §71.2–71.3: ParserEnricher, GitAnnotatorEnricher
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
import pytest_asyncio

from semantiscan.metastore.sqlite_store import SqliteMetaStore
from semantiscan.models.chunks import ChunkMetadata, ProcessedChunk

# =========================================================================
# Mock backends
# =========================================================================


class MockEmbedder:
    """Minimal embedder returning fixed-dimension vectors."""

    async def embed(self, texts: list[str]) -> list[list[float]]:
        return [[0.1] * 8 for _ in texts]

    async def embed_text(self, text: str) -> list[float]:
        return [0.1] * 8


class MockVectorStore:
    """Minimal vector store that stores documents in memory."""

    def __init__(self):
        self.documents: dict[str, dict[str, Any]] = {}
        self.collections: set[str] = set()

    async def create_collection(self, name: str) -> None:
        self.collections.add(name)

    async def add(
        self,
        collection: str,
        ids: list[str],
        embeddings: list[list[float]],
        documents: list[str],
        metadatas: list[dict[str, Any]] | None = None,
    ) -> None:
        for i, doc_id in enumerate(ids):
            self.documents[doc_id] = {
                "content": documents[i],
                "embedding": embeddings[i],
                "metadata": (metadatas[i] if metadatas else {}),
            }

    async def add_documents(
        self,
        collection: str,
        documents: list[str],
        embeddings: list[list[float]],
        ids: list[str],
        metadatas: list[dict[str, Any]] | None = None,
    ) -> None:
        await self.add(collection, ids, embeddings, documents, metadatas)

    async def count(self, collection: str) -> int:
        return len(self.documents)


# =========================================================================
# Fixtures
# =========================================================================


@pytest_asyncio.fixture
async def meta_store():
    """In-memory SQLite MetaStore for testing."""
    store = SqliteMetaStore(":memory:")
    await store.ensure_schema()
    yield store
    await store.close()


@pytest.fixture
def source_dir(tmp_path: Path) -> Path:
    """Create a minimal source directory with a Python file."""
    (tmp_path / "hello.py").write_text("def hello():\n    return 'world'\n")
    return tmp_path


@pytest.fixture
def source_dir_multi(tmp_path: Path) -> Path:
    """Source directory with multiple files (for richer tests)."""
    (tmp_path / "hello.py").write_text("def hello():\n    return 'world'\n")
    (tmp_path / "utils.py").write_text("import os\n\ndef get_cwd():\n    return os.getcwd()\n")
    return tmp_path


# =========================================================================
# Tests — CHUNK_INGESTED Payload Enrichment
# =========================================================================


class TestEventPayloadEnrichment:
    """Verify the CHUNK_INGESTED payload includes content and git metadata."""

    @pytest.mark.asyncio
    async def test_payload_includes_content(self, meta_store, source_dir):
        """The CHUNK_INGESTED event must include chunk content."""
        from semantiscan.indexing.manager import IndexManager

        manager = IndexManager(
            embedder=MockEmbedder(),
            storage=MockVectorStore(),
            collection="test-coll",
            meta_store_v2=meta_store,
        )
        await manager.index(source_dir)

        events = await meta_store.get_events(event_type="CHUNK_INGESTED")
        assert len(events) >= 1

        for event in events:
            payload = event["payload"]
            if isinstance(payload, str):
                payload = json.loads(payload)
            assert "content" in payload, "payload must include 'content'"
            assert len(payload["content"]) > 0, "content must not be empty"

    @pytest.mark.asyncio
    async def test_payload_includes_standard_fields(self, meta_store, source_dir):
        """Payload must have chunk_id, chunk_entity_id, file_path, language, collection."""
        from semantiscan.indexing.manager import IndexManager

        manager = IndexManager(
            embedder=MockEmbedder(),
            storage=MockVectorStore(),
            collection="test-coll",
            meta_store_v2=meta_store,
        )
        await manager.index(source_dir)

        events = await meta_store.get_events(event_type="CHUNK_INGESTED")
        required_keys = {"chunk_id", "chunk_entity_id", "file_path", "language", "collection"}
        for event in events:
            payload = event["payload"] if isinstance(event["payload"], dict) else {}
            for key in required_keys:
                assert key in payload, f"missing key '{key}' in payload"

    @pytest.mark.asyncio
    async def test_payload_includes_git_metadata_when_available(self, meta_store, tmp_path):
        """When chunk metadata has git fields, they appear in the event payload."""
        from semantiscan.indexing.manager import IndexManager

        # Create chunks with git metadata pre-populated
        chunk = ProcessedChunk(
            id="test:0",
            content="def foo(): pass\n",
            metadata=ChunkMetadata(
                file_path="test.py",
                language="python",
                commit_sha="abc12345",
                commit_author="Alice",
                commit_date="2025-01-01T00:00:00Z",
                commit_message="Initial commit",
                git_repo_name="my-repo",
            ),
        )

        manager = IndexManager(
            embedder=MockEmbedder(),
            storage=MockVectorStore(),
            collection="test-coll",
            meta_store_v2=meta_store,
        )

        # Directly call the registration method
        await manager._register_chunks_in_metastore([chunk])

        events = await meta_store.get_events(event_type="CHUNK_INGESTED")
        assert len(events) == 1

        payload = events[0]["payload"]
        if isinstance(payload, str):
            payload = json.loads(payload)

        assert payload["commit"] == "abc12345"
        assert payload["author"] == "Alice"
        assert payload["commit_date"] == "2025-01-01T00:00:00Z"
        assert payload["commit_message"] == "Initial commit"
        assert payload["repo"] == "my-repo"
        assert payload["content"] == "def foo(): pass\n"

    @pytest.mark.asyncio
    async def test_payload_omits_absent_git_fields(self, meta_store):
        """When chunk metadata has no git fields, they are absent (not None)."""
        from semantiscan.indexing.manager import IndexManager

        chunk = ProcessedChunk(
            id="test:0",
            content="x = 1\n",
            metadata=ChunkMetadata(file_path="test.py", language="python"),
        )

        manager = IndexManager(
            embedder=MockEmbedder(),
            storage=MockVectorStore(),
            collection="test-coll",
            meta_store_v2=meta_store,
        )
        await manager._register_chunks_in_metastore([chunk])

        events = await meta_store.get_events(event_type="CHUNK_INGESTED")
        assert len(events) == 1
        payload = events[0]["payload"]
        if isinstance(payload, str):
            payload = json.loads(payload)

        # Git fields should be absent (not present as None)
        assert "commit" not in payload
        assert "author" not in payload
        assert "repo" not in payload


# =========================================================================
# Tests — Inline Enrichment Invocation
# =========================================================================


class TestInlineEnrichmentInvocation:
    """Verify run_inline is called after each event emission."""

    @pytest.mark.asyncio
    async def test_run_inline_called_per_chunk(self, meta_store):
        """EnrichmentManager.run_inline is called once per chunk."""
        from semantiscan.indexing.manager import IndexManager

        mock_enr_manager = AsyncMock()
        mock_enr_manager.run_inline = AsyncMock()

        chunks = [
            ProcessedChunk(
                id=f"chunk:{i}",
                content=f"def fn{i}(): pass\n",
                metadata=ChunkMetadata(file_path=f"file{i}.py", language="python"),
            )
            for i in range(3)
        ]

        manager = IndexManager(
            embedder=MockEmbedder(),
            storage=MockVectorStore(),
            collection="test-coll",
            meta_store_v2=meta_store,
            enrichment_manager=mock_enr_manager,
        )
        await manager._register_chunks_in_metastore(chunks)

        assert mock_enr_manager.run_inline.call_count == 3

        # Each call should receive a positive event_id
        for call in mock_enr_manager.run_inline.call_args_list:
            event_id = call.args[0]
            assert isinstance(event_id, int)
            assert event_id > 0

    @pytest.mark.asyncio
    async def test_no_run_inline_without_enrichment_manager(self, meta_store):
        """When no enrichment_manager is provided, no crash occurs."""
        from semantiscan.indexing.manager import IndexManager

        chunk = ProcessedChunk(
            id="test:0",
            content="x = 1\n",
            metadata=ChunkMetadata(file_path="test.py", language="python"),
        )

        manager = IndexManager(
            embedder=MockEmbedder(),
            storage=MockVectorStore(),
            collection="test-coll",
            meta_store_v2=meta_store,
            # enrichment_manager intentionally omitted
        )
        # Should not crash
        await manager._register_chunks_in_metastore([chunk])

        events = await meta_store.get_events(event_type="CHUNK_INGESTED")
        assert len(events) == 1

    @pytest.mark.asyncio
    async def test_run_inline_failure_does_not_crash_ingestion(self, meta_store):
        """If run_inline raises, ingestion continues (graceful degradation)."""
        from semantiscan.indexing.manager import IndexManager

        mock_enr_manager = AsyncMock()
        mock_enr_manager.run_inline = AsyncMock(side_effect=RuntimeError("enrichment boom"))

        chunks = [
            ProcessedChunk(
                id=f"chunk:{i}",
                content=f"def fn{i}(): pass\n",
                metadata=ChunkMetadata(file_path=f"file{i}.py", language="python"),
            )
            for i in range(2)
        ]

        manager = IndexManager(
            embedder=MockEmbedder(),
            storage=MockVectorStore(),
            collection="test-coll",
            meta_store_v2=meta_store,
            enrichment_manager=mock_enr_manager,
        )

        # Should not raise despite enrichment failures
        await manager._register_chunks_in_metastore(chunks)

        # Both events should still have been emitted
        events = await meta_store.get_events(event_type="CHUNK_INGESTED")
        assert len(events) == 2

        # run_inline was attempted for both
        assert mock_enr_manager.run_inline.call_count == 2


# =========================================================================
# Helpers
# =========================================================================


async def _get_all_facts_by_namespace(
    meta_store: SqliteMetaStore, namespace: str
) -> list[dict[str, Any]]:
    """Query all facts in a namespace across all entities.

    Since ``get_facts()`` requires ``entity_id``, we first find all
    entities, then aggregate their facts by namespace.
    """
    all_facts: list[dict[str, Any]] = []
    for etype in ("chunk", "commit", "author", "function", "class", "method", "module"):
        entities = await meta_store.search_entities(entity_type=etype)
        for entity in entities:
            eid = entity.get("entity_id", "")
            if eid:
                facts = await meta_store.get_facts(eid, namespace=namespace)
                all_facts.extend(facts)
    return all_facts


# =========================================================================
# Tests — Real Enricher Integration
# =========================================================================


class TestRealEnricherIntegration:
    """Integration test: real enrichers produce facts during ingestion."""

    @pytest.mark.asyncio
    async def test_parser_enricher_creates_facts(self, meta_store, source_dir):
        """ParserEnricher adds code.* facts when run inline during ingestion."""
        from semantiscan.indexing.manager import IndexManager
        from semantiscan.metastore.enrichment import create_default_enrichment_manager

        enr_manager = create_default_enrichment_manager(meta_store)

        manager = IndexManager(
            embedder=MockEmbedder(),
            storage=MockVectorStore(),
            collection="test-coll",
            meta_store_v2=meta_store,
            enrichment_manager=enr_manager,
        )
        stats = await manager.index(source_dir)
        assert stats.chunks_created >= 1

        # Parser enricher should have created code.* facts
        all_facts = await _get_all_facts_by_namespace(meta_store, "parser")
        # At minimum, code.language should be present for Python chunks
        code_language_facts = [f for f in all_facts if f["key"] == "code.language"]
        assert len(code_language_facts) >= 1

    @pytest.mark.asyncio
    async def test_git_annotator_skips_non_git_chunks(self, meta_store, source_dir):
        """GitAnnotatorEnricher skips chunks without commit metadata."""
        from semantiscan.indexing.manager import IndexManager
        from semantiscan.metastore.enrichment import create_default_enrichment_manager

        enr_manager = create_default_enrichment_manager(meta_store)

        manager = IndexManager(
            embedder=MockEmbedder(),
            storage=MockVectorStore(),
            collection="test-coll",
            meta_store_v2=meta_store,
            enrichment_manager=enr_manager,
        )
        await manager.index(source_dir)

        # No git namespace facts should exist (no git metadata in payload)
        git_facts = await _get_all_facts_by_namespace(meta_store, "git")
        assert len(git_facts) == 0

    @pytest.mark.asyncio
    async def test_git_annotator_creates_facts_with_git_metadata(self, meta_store):
        """GitAnnotatorEnricher creates git.* facts when commit is in payload."""
        from semantiscan.indexing.manager import IndexManager
        from semantiscan.metastore.enrichment import create_default_enrichment_manager

        enr_manager = create_default_enrichment_manager(meta_store)

        chunk = ProcessedChunk(
            id="git-test:0",
            content="def foo(): pass\n",
            metadata=ChunkMetadata(
                file_path="foo.py",
                language="python",
                commit_sha="deadbeef",
                commit_author="Bob",
                commit_date="2025-06-01T12:00:00Z",
                commit_message="Add foo",
            ),
        )

        manager = IndexManager(
            embedder=MockEmbedder(),
            storage=MockVectorStore(),
            collection="test-coll",
            meta_store_v2=meta_store,
            enrichment_manager=enr_manager,
        )
        await manager._register_chunks_in_metastore([chunk])

        # Git annotator should have created git.* facts
        git_facts = await _get_all_facts_by_namespace(meta_store, "git")
        git_fact_keys = {f["key"] for f in git_facts}
        assert "git.commit" in git_fact_keys
        assert "git.author" in git_fact_keys

        # Commit entity should exist
        commit_entities = await meta_store.search_entities(entity_type="commit")
        assert len(commit_entities) >= 1

    @pytest.mark.asyncio
    async def test_parser_and_git_enrichers_coexist(self, meta_store):
        """Both enrichers produce results on the same chunk without conflict."""
        from semantiscan.indexing.manager import IndexManager
        from semantiscan.metastore.enrichment import create_default_enrichment_manager

        enr_manager = create_default_enrichment_manager(meta_store)

        chunk = ProcessedChunk(
            id="dual-test:0",
            content="def bar():\n    return 42\n",
            metadata=ChunkMetadata(
                file_path="bar.py",
                language="python",
                commit_sha="cafebabe",
                commit_author="Eve",
            ),
        )

        manager = IndexManager(
            embedder=MockEmbedder(),
            storage=MockVectorStore(),
            collection="test-coll",
            meta_store_v2=meta_store,
            enrichment_manager=enr_manager,
        )
        await manager._register_chunks_in_metastore([chunk])

        parser_facts = await _get_all_facts_by_namespace(meta_store, "parser")
        git_facts = await _get_all_facts_by_namespace(meta_store, "git")

        assert len(parser_facts) >= 1, "parser enricher should produce facts"
        assert len(git_facts) >= 1, "git enricher should produce facts"


# =========================================================================
# Tests — Factory Function
# =========================================================================


class TestCreateDefaultEnrichmentManager:
    """Tests for the create_default_enrichment_manager() factory."""

    @pytest.mark.asyncio
    async def test_creates_manager_with_inline_enrichers(self, meta_store):
        """Factory creates manager with ParserEnricher + GitAnnotatorEnricher."""
        from semantiscan.metastore.enrichment import create_default_enrichment_manager

        manager = create_default_enrichment_manager(meta_store)

        enricher_names = set(manager.enrichers.keys())
        assert "parser_treesitter" in enricher_names
        assert "git_annotator" in enricher_names

    @pytest.mark.asyncio
    async def test_factory_without_llm(self, meta_store):
        """Without include_llm, LLMSummarizer is not registered."""
        from semantiscan.metastore.enrichment import create_default_enrichment_manager

        manager = create_default_enrichment_manager(meta_store)
        assert "llm_summarizer" not in manager.enrichers

    @pytest.mark.asyncio
    async def test_factory_with_llm(self, meta_store):
        """With include_llm=True and an LLM client, LLMSummarizer is registered."""
        from semantiscan.metastore.enrichment import create_default_enrichment_manager

        mock_llm = MagicMock()
        manager = create_default_enrichment_manager(
            meta_store, include_llm=True, llm_client=mock_llm
        )
        assert "llm_summarizer" in manager.enrichers

    @pytest.mark.asyncio
    async def test_factory_with_custom_config(self, meta_store):
        """Factory accepts a custom EnrichmentConfig."""
        from semantiscan.metastore.enrichment import (
            EnrichmentConfig,
            create_default_enrichment_manager,
        )

        config = EnrichmentConfig(concurrent_enrichers=2, batch_size=10)
        manager = create_default_enrichment_manager(meta_store, config=config)
        assert manager.config.concurrent_enrichers == 2
        assert manager.config.batch_size == 10


# =========================================================================
# Tests — API Layer Threading
# =========================================================================


class TestAPILayerThreading:
    """Verify index_codebase() and SemantiscanAPI thread parameters correctly."""

    @pytest.mark.asyncio
    async def test_functional_api_accepts_meta_store_v2(self, meta_store, source_dir):
        """index_codebase() accepts and threads meta_store_v2."""
        from semantiscan.api import index_codebase

        stats = await index_codebase(
            str(source_dir),
            collection="test-coll",
            storage=MockVectorStore(),
            embedder=MockEmbedder(),
            meta_store_v2=meta_store,
        )
        assert stats.chunks_created >= 1

        events = await meta_store.get_events(event_type="CHUNK_INGESTED")
        assert len(events) >= 1

    @pytest.mark.asyncio
    async def test_functional_api_accepts_enrichment_manager(self, meta_store, source_dir):
        """index_codebase() accepts and threads enrichment_manager."""
        from semantiscan.api import index_codebase
        from semantiscan.metastore.enrichment import create_default_enrichment_manager

        enr_manager = create_default_enrichment_manager(meta_store)

        stats = await index_codebase(
            str(source_dir),
            collection="test-coll",
            storage=MockVectorStore(),
            embedder=MockEmbedder(),
            meta_store_v2=meta_store,
            enrichment_manager=enr_manager,
        )
        assert stats.chunks_created >= 1

        # Parser facts should exist (enrichment ran inline)
        parser_facts = await _get_all_facts_by_namespace(meta_store, "parser")
        assert len(parser_facts) >= 1

    @pytest.mark.asyncio
    async def test_semantiscan_api_auto_constructs_enrichment_manager(self, meta_store, source_dir):
        """SemantiscanAPI auto-creates enrichment manager from meta_store."""
        from semantiscan.api import SemantiscanAPI

        api = SemantiscanAPI(
            storage=MockVectorStore(),
            embedder=MockEmbedder(),
            meta_store=meta_store,
        )

        stats = await api.index_codebase(
            str(source_dir),
            collection="test-coll",
        )
        assert stats.chunks_created >= 1

        # Events should be emitted (meta_store_v2 wired)
        events = await meta_store.get_events(event_type="CHUNK_INGESTED")
        assert len(events) >= 1

        # Parser facts should exist (enrichment manager auto-created)
        parser_facts = await _get_all_facts_by_namespace(meta_store, "parser")
        assert len(parser_facts) >= 1

    @pytest.mark.asyncio
    async def test_semantiscan_api_no_meta_store_no_crash(self, source_dir):
        """SemantiscanAPI works without meta_store (no enrichment, no crash)."""
        from semantiscan.api import SemantiscanAPI

        api = SemantiscanAPI(
            storage=MockVectorStore(),
            embedder=MockEmbedder(),
            # meta_store intentionally omitted
        )

        stats = await api.index_codebase(
            str(source_dir),
            collection="test-coll",
        )
        assert stats.chunks_created >= 1

    @pytest.mark.asyncio
    async def test_semantiscan_api_explicit_enrichment_manager(self, meta_store, source_dir):
        """SemantiscanAPI uses an explicitly provided enrichment_manager."""
        from semantiscan.api import SemantiscanAPI

        mock_enr_manager = AsyncMock()
        mock_enr_manager.run_inline = AsyncMock()

        api = SemantiscanAPI(
            storage=MockVectorStore(),
            embedder=MockEmbedder(),
            meta_store=meta_store,
        )

        stats = await api.index_codebase(
            str(source_dir),
            collection="test-coll",
            enrichment_manager=mock_enr_manager,
        )
        assert stats.chunks_created >= 1

        # Explicit manager should have been called (not the auto-created one)
        assert mock_enr_manager.run_inline.call_count >= 1


# =========================================================================
# Tests — Event ID Monotonicity
# =========================================================================


class TestEventIDMonotonicity:
    """Verify event IDs passed to run_inline are monotonically increasing."""

    @pytest.mark.asyncio
    async def test_event_ids_monotonically_increase(self, meta_store):
        """Event IDs passed to run_inline should be strictly increasing."""
        from semantiscan.indexing.manager import IndexManager

        recorded_ids: list[int] = []

        async def capture_event_id(event_id: int):
            recorded_ids.append(event_id)

        mock_enr_manager = AsyncMock()
        mock_enr_manager.run_inline = AsyncMock(side_effect=capture_event_id)

        chunks = [
            ProcessedChunk(
                id=f"chunk:{i}",
                content=f"val{i} = {i}\n",
                metadata=ChunkMetadata(file_path=f"f{i}.py", language="python"),
            )
            for i in range(5)
        ]

        manager = IndexManager(
            embedder=MockEmbedder(),
            storage=MockVectorStore(),
            collection="test-coll",
            meta_store_v2=meta_store,
            enrichment_manager=mock_enr_manager,
        )
        await manager._register_chunks_in_metastore(chunks)

        assert len(recorded_ids) == 5
        for i in range(1, len(recorded_ids)):
            assert recorded_ids[i] > recorded_ids[i - 1], (
                f"Event IDs must be monotonically increasing: {recorded_ids}"
            )


# =========================================================================
# Tests — Import Verification
# =========================================================================


class TestImports:
    """Verify all new public symbols are importable."""

    def test_create_default_enrichment_manager_importable(self):
        from semantiscan.metastore.enrichment import create_default_enrichment_manager

        assert callable(create_default_enrichment_manager)

    def test_index_codebase_accepts_new_params(self):
        """Verify the function signature includes new params."""
        import inspect

        from semantiscan.api import index_codebase

        sig = inspect.signature(index_codebase)
        assert "meta_store_v2" in sig.parameters
        assert "enrichment_manager" in sig.parameters

    def test_index_manager_accepts_enrichment_manager(self):
        """Verify IndexManager.__init__ accepts enrichment_manager."""
        import inspect

        from semantiscan.indexing.manager import IndexManager

        sig = inspect.signature(IndexManager.__init__)
        assert "enrichment_manager" in sig.parameters

    def test_semantiscan_api_index_accepts_enrichment_manager(self):
        """Verify SemantiscanAPI.index_codebase accepts enrichment_manager."""
        import inspect

        from semantiscan.api import SemantiscanAPI

        sig = inspect.signature(SemantiscanAPI.index_codebase)
        assert "enrichment_manager" in sig.parameters
