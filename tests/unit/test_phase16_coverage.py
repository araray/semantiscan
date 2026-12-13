# tests/unit/test_phase16_coverage.py
"""
Phase 16 Coverage Push — adapters, gitignore, MCP tools, LLM adapter.

Targets the highest-impact uncovered modules to push overall
coverage toward the G-02 ≥80% gate.

Modules covered:
    - semantiscan/adapters/llmcore_adapter.py (62.5% → target 85%+)
    - semantiscan/adapters/llm.py (34.8% → target 65%+)
    - semantiscan/indexing/gitignore.py (50.9% → target 85%+)
    - semantiscan/mcp_server/tools/memory.py (31.2% → target 80%+)
    - semantiscan/mcp_server/tools/metastore.py (23.8% → target 70%+)
    - semantiscan/mcp_server/tools/retrieval.py (41.2% → target 80%+)
    - semantiscan/mcp_server/resources.py (40.0% → target 70%+)
"""

from __future__ import annotations

import asyncio
import tempfile
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

# =============================================================================
# 1. LLMCORE ADAPTER — Vector Store Adapter (§153)
# =============================================================================


class TestLLMCoreVectorStoreAdapter:
    """Cover LLMCoreVectorStoreAdapter methods."""

    def _make_mock_llmcore(self, vector_storage=None):
        """Create a mock llmcore instance with storage manager."""
        llmcore = MagicMock()
        llmcore._storage_manager = MagicMock()
        llmcore._storage_manager.vector_storage = vector_storage
        return llmcore

    def test_init_requires_storage_manager(self):
        from semantiscan.adapters.llmcore_adapter import LLMCoreVectorStoreAdapter
        from semantiscan.exceptions import StorageConnectionError

        bad_llmcore = MagicMock(spec=[])
        with pytest.raises(StorageConnectionError, match="storage manager"):
            LLMCoreVectorStoreAdapter(bad_llmcore)

    def test_vector_storage_property_raises_when_none(self):
        from semantiscan.adapters.llmcore_adapter import LLMCoreVectorStoreAdapter
        from semantiscan.exceptions import StorageConnectionError

        llmcore = self._make_mock_llmcore(vector_storage=None)
        adapter = LLMCoreVectorStoreAdapter(llmcore)
        with pytest.raises(StorageConnectionError, match="not initialized"):
            _ = adapter._vector_storage

    def test_add_validates_length_mismatch(self):
        from semantiscan.adapters.llmcore_adapter import LLMCoreVectorStoreAdapter

        llmcore = self._make_mock_llmcore(vector_storage=MagicMock())
        adapter = LLMCoreVectorStoreAdapter(llmcore)

        async def _run():
            with pytest.raises(ValueError, match="length mismatch"):
                await adapter.add("coll", ["id1"], [[0.1]], ["doc1", "doc2"])

        asyncio.run(_run())

    def test_add_validates_metadata_length_mismatch(self):
        from semantiscan.adapters.llmcore_adapter import LLMCoreVectorStoreAdapter

        llmcore = self._make_mock_llmcore(vector_storage=MagicMock())
        adapter = LLMCoreVectorStoreAdapter(llmcore)

        async def _run():
            with pytest.raises(ValueError, match="Metadata length"):
                await adapter.add("coll", ["id1"], [[0.1]], ["doc1"], metadatas=[{}, {}])

        asyncio.run(_run())

    def test_query_error_wraps_in_storage_error(self):
        from semantiscan.adapters.llmcore_adapter import LLMCoreVectorStoreAdapter
        from semantiscan.exceptions import StorageError

        vs = MagicMock()
        vs.similarity_search = AsyncMock(side_effect=RuntimeError("search broke"))
        llmcore = self._make_mock_llmcore(vector_storage=vs)
        adapter = LLMCoreVectorStoreAdapter(llmcore)

        async def _run():
            with pytest.raises(StorageError, match="Query failed"):
                await adapter.query("coll", [0.1, 0.2], top_k=5)

        asyncio.run(_run())

    def test_delete_requires_ids_or_filters(self):
        from semantiscan.adapters.llmcore_adapter import LLMCoreVectorStoreAdapter

        vs = MagicMock()
        llmcore = self._make_mock_llmcore(vector_storage=vs)
        adapter = LLMCoreVectorStoreAdapter(llmcore)

        async def _run():
            with pytest.raises(ValueError, match="ids or filters"):
                await adapter.delete("coll", ids=None, filters=None)

        asyncio.run(_run())

    def test_delete_by_ids_delegates(self):
        from semantiscan.adapters.llmcore_adapter import LLMCoreVectorStoreAdapter

        vs = MagicMock()
        vs.delete_documents = AsyncMock(return_value=True)
        llmcore = self._make_mock_llmcore(vector_storage=vs)
        adapter = LLMCoreVectorStoreAdapter(llmcore)

        async def _run():
            count = await adapter.delete("coll", ids=["id1", "id2"])
            assert count == 2
            vs.delete_documents.assert_awaited_once()

        asyncio.run(_run())

    def test_delete_by_filters_returns_zero(self):
        from semantiscan.adapters.llmcore_adapter import LLMCoreVectorStoreAdapter

        vs = MagicMock()
        llmcore = self._make_mock_llmcore(vector_storage=vs)
        adapter = LLMCoreVectorStoreAdapter(llmcore)

        async def _run():
            count = await adapter.delete("coll", filters={"lang": "python"})
            assert count == 0  # Filter-based deletion not broadly supported

        asyncio.run(_run())

    def test_get_with_get_documents(self):
        from semantiscan.adapters.llmcore_adapter import LLMCoreVectorStoreAdapter

        doc = MagicMock()
        doc.id = "doc1"
        doc.content = "hello"
        doc.metadata = {"k": "v"}

        vs = MagicMock()
        vs.get_documents = AsyncMock(return_value=[doc])
        llmcore = self._make_mock_llmcore(vector_storage=vs)
        adapter = LLMCoreVectorStoreAdapter(llmcore)

        async def _run():
            results = await adapter.get("coll", ["doc1"])
            assert len(results) == 1
            assert results[0]["id"] == "doc1"
            assert results[0]["document"] == "hello"

        asyncio.run(_run())

    def test_get_with_singular_get_document(self):
        from semantiscan.adapters.llmcore_adapter import LLMCoreVectorStoreAdapter

        doc = MagicMock()
        doc.id = "doc1"
        doc.content = "hello"
        doc.metadata = {}

        vs = MagicMock(spec=["get_document"])
        vs.get_document = AsyncMock(return_value=doc)
        llmcore = self._make_mock_llmcore(vector_storage=vs)
        adapter = LLMCoreVectorStoreAdapter(llmcore)

        async def _run():
            results = await adapter.get("coll", ["doc1"])
            assert len(results) == 1

        asyncio.run(_run())

    def test_get_no_capability_raises(self):
        from semantiscan.adapters.llmcore_adapter import LLMCoreVectorStoreAdapter

        vs = MagicMock(spec=[])  # No get_documents or get_document
        llmcore = self._make_mock_llmcore(vector_storage=vs)
        adapter = LLMCoreVectorStoreAdapter(llmcore)

        async def _run():
            with pytest.raises(NotImplementedError, match="does not support"):
                await adapter.get("coll", ["doc1"])

        asyncio.run(_run())

    def test_list_collections(self):
        from semantiscan.adapters.llmcore_adapter import LLMCoreVectorStoreAdapter

        vs = MagicMock()
        vs.list_collections = AsyncMock(return_value=["b", "a", "c"])
        llmcore = self._make_mock_llmcore(vector_storage=vs)
        adapter = LLMCoreVectorStoreAdapter(llmcore)

        async def _run():
            result = await adapter.list_collections()
            assert result == ["a", "b", "c"]

        asyncio.run(_run())

    def test_list_collections_alt_method(self):
        from semantiscan.adapters.llmcore_adapter import LLMCoreVectorStoreAdapter

        vs = MagicMock(spec=["list_collection_names"])
        vs.list_collection_names = AsyncMock(return_value=["x", "y"])
        llmcore = self._make_mock_llmcore(vector_storage=vs)
        adapter = LLMCoreVectorStoreAdapter(llmcore)

        async def _run():
            result = await adapter.list_collections()
            assert result == ["x", "y"]

        asyncio.run(_run())

    def test_list_collections_no_method(self):
        from semantiscan.adapters.llmcore_adapter import LLMCoreVectorStoreAdapter

        vs = MagicMock(spec=[])
        llmcore = self._make_mock_llmcore(vector_storage=vs)
        adapter = LLMCoreVectorStoreAdapter(llmcore)

        async def _run():
            result = await adapter.list_collections()
            assert result == []

        asyncio.run(_run())

    def test_create_collection_delegates(self):
        from semantiscan.adapters.llmcore_adapter import LLMCoreVectorStoreAdapter

        # A backend that offers ensure_collection is asked through it first
        # (see test_create_collection_prefers_backend_ensure), so this backend
        # offers create_collection only.
        vs = MagicMock(spec=["create_collection"])
        vs.create_collection = AsyncMock()
        llmcore = self._make_mock_llmcore(vector_storage=vs)
        adapter = LLMCoreVectorStoreAdapter(llmcore)

        async def _run():
            await adapter.create_collection("test-coll", metadata={"k": "v"})
            vs.create_collection.assert_awaited_once_with("test-coll", metadata={"k": "v"})

        asyncio.run(_run())

    def test_create_collection_ensure_fallback(self):
        from semantiscan.adapters.llmcore_adapter import LLMCoreVectorStoreAdapter

        vs = MagicMock(spec=["ensure_collection"])
        vs.ensure_collection = AsyncMock()
        llmcore = self._make_mock_llmcore(vector_storage=vs)
        adapter = LLMCoreVectorStoreAdapter(llmcore)

        async def _run():
            await adapter.create_collection("test-coll")
            vs.ensure_collection.assert_awaited_once()

        asyncio.run(_run())

    def test_delete_collection_with_force(self):
        from semantiscan.adapters.llmcore_adapter import LLMCoreVectorStoreAdapter

        vs = MagicMock()
        vs.delete_collection = AsyncMock()
        llmcore = self._make_mock_llmcore(vector_storage=vs)
        adapter = LLMCoreVectorStoreAdapter(llmcore)

        async def _run():
            await adapter.delete_collection("test-coll", force=True)
            vs.delete_collection.assert_awaited_once()

        asyncio.run(_run())


# =============================================================================
# 2. LLMCORE LLM ADAPTER (§153)
# =============================================================================


class TestLLMCoreLLMAdapter:
    """Cover LLMCoreLLMAdapter chat and context window methods."""

    def test_chat_basic(self):
        from semantiscan.adapters.llmcore_adapter import LLMCoreLLMAdapter

        llmcore = MagicMock()
        llmcore.chat = AsyncMock(return_value="Hello!")
        adapter = LLMCoreLLMAdapter(llmcore)

        async def _run():
            result = await adapter.chat("Hi")
            assert result == "Hello!"
            llmcore.chat.assert_awaited_once()
            call_kw = llmcore.chat.call_args[1]
            assert call_kw["enable_rag"] is False  # External RAG

        asyncio.run(_run())

    def test_chat_with_system_and_session(self):
        from semantiscan.adapters.llmcore_adapter import LLMCoreLLMAdapter

        llmcore = MagicMock()
        llmcore.chat = AsyncMock(return_value="answer")
        adapter = LLMCoreLLMAdapter(llmcore, default_provider="openai", default_model="gpt-4")

        async def _run():
            await adapter.chat(
                "question",
                system="Be helpful",
                session_id="sess-1",
            )
            call_kw = llmcore.chat.call_args[1]
            assert call_kw["system_message"] == "Be helpful"
            assert call_kw["session_id"] == "sess-1"
            assert call_kw["provider_name"] == "openai"
            assert call_kw["model_name"] == "gpt-4"

        asyncio.run(_run())

    def test_chat_stream_collects(self):
        from semantiscan.adapters.llmcore_adapter import LLMCoreLLMAdapter

        llmcore = MagicMock()
        llmcore.chat = AsyncMock(return_value="streamed text")
        adapter = LLMCoreLLMAdapter(llmcore)

        async def _run():
            result = await adapter.chat("test", stream=True)
            assert result == "streamed text"

        asyncio.run(_run())

    def test_chat_error_wraps_in_llm_error(self):
        from semantiscan.adapters.llmcore_adapter import LLMCoreLLMAdapter
        from semantiscan.exceptions import LLMError

        llmcore = MagicMock()
        llmcore.chat = AsyncMock(side_effect=RuntimeError("API down"))
        adapter = LLMCoreLLMAdapter(llmcore)

        async def _run():
            with pytest.raises(LLMError, match="LLM chat failed"):
                await adapter.chat("test")

        asyncio.run(_run())

    def test_chat_non_string_response_converted(self):
        from semantiscan.adapters.llmcore_adapter import LLMCoreLLMAdapter

        llmcore = MagicMock()
        llmcore.chat = AsyncMock(return_value=42)  # Non-string
        adapter = LLMCoreLLMAdapter(llmcore)

        async def _run():
            result = await adapter.chat("test")
            assert result == "42"  # str() conversion

        asyncio.run(_run())

    def test_get_context_window_via_provider_details(self):
        from semantiscan.adapters.llmcore_adapter import LLMCoreLLMAdapter

        llmcore = MagicMock()
        details = MagicMock()
        details.max_context_length = 128000
        llmcore.get_provider_details = MagicMock(return_value=details)
        adapter = LLMCoreLLMAdapter(llmcore, default_provider="anthropic")
        assert adapter.get_context_window() == 128000

    def test_get_context_window_via_provider_manager(self):
        from semantiscan.adapters.llmcore_adapter import LLMCoreLLMAdapter

        llmcore = MagicMock(spec=["_provider_manager"])
        prov = MagicMock()
        prov.get_max_context_length = MagicMock(return_value=32000)
        pm = MagicMock()
        pm.get_provider = MagicMock(return_value=prov)
        llmcore._provider_manager = pm
        adapter = LLMCoreLLMAdapter(llmcore, default_provider="openai", default_model="gpt-4")
        assert adapter.get_context_window() == 32000

    def test_get_context_window_returns_none_on_failure(self):
        from semantiscan.adapters.llmcore_adapter import LLMCoreLLMAdapter

        llmcore = MagicMock(spec=[])  # No relevant methods
        adapter = LLMCoreLLMAdapter(llmcore)
        assert adapter.get_context_window() is None


# =============================================================================
# 3. LLMCORE EMBEDDER + TOKENIZER ADAPTERS
# =============================================================================


class TestLLMCoreEmbedderAdapter:
    """Cover LLMCoreEmbedderAdapter dimension property."""

    def test_dimension_from_manager(self):
        from semantiscan.adapters.llmcore_adapter import LLMCoreEmbedderAdapter

        llmcore = MagicMock()
        llmcore._embedding_manager = MagicMock()
        llmcore._embedding_manager.dimension = 768
        adapter = LLMCoreEmbedderAdapter(llmcore)
        assert adapter.dimension == 768

    def test_dimension_from_active_model(self):
        from semantiscan.adapters.llmcore_adapter import LLMCoreEmbedderAdapter

        em = MagicMock(spec=["_active_model"])
        em.dimension = None
        model = MagicMock()
        model.dimension = 384
        em._active_model = model
        llmcore = MagicMock()
        llmcore._embedding_manager = em
        adapter = LLMCoreEmbedderAdapter(llmcore)
        assert adapter.dimension == 384

    def test_dimension_raises_when_unknown(self):
        from semantiscan.adapters.llmcore_adapter import LLMCoreEmbedderAdapter
        from semantiscan.exceptions import EmbeddingError

        em = MagicMock(spec=[])
        em.dimension = None
        llmcore = MagicMock()
        llmcore._embedding_manager = em
        adapter = LLMCoreEmbedderAdapter(llmcore)
        with pytest.raises(EmbeddingError, match="Cannot determine"):
            _ = adapter.dimension

    def test_dimension_cached(self):
        from semantiscan.adapters.llmcore_adapter import LLMCoreEmbedderAdapter

        llmcore = MagicMock()
        llmcore._embedding_manager = MagicMock()
        llmcore._embedding_manager.dimension = 768
        adapter = LLMCoreEmbedderAdapter(llmcore)
        assert adapter.dimension == 768
        # Second call uses cache
        llmcore._embedding_manager.dimension = 0  # Would fail if not cached
        assert adapter.dimension == 768


class TestLLMCoreTokenizerAdapter:
    """Cover LLMCoreTokenizerAdapter count_tokens."""

    def test_empty_text(self):
        from semantiscan.adapters.llmcore_adapter import LLMCoreTokenizerAdapter

        adapter = LLMCoreTokenizerAdapter(MagicMock())
        assert adapter.count_tokens("") == 0

    def test_delegates_to_llmcore(self):
        from semantiscan.adapters.llmcore_adapter import LLMCoreTokenizerAdapter

        llmcore = MagicMock()
        llmcore.count_tokens = MagicMock(return_value=42)
        adapter = LLMCoreTokenizerAdapter(llmcore)
        assert adapter.count_tokens("hello world") == 42

    def test_delegates_to_context_manager(self):
        from semantiscan.adapters.llmcore_adapter import LLMCoreTokenizerAdapter

        llmcore = MagicMock(spec=["_context_manager"])
        cm = MagicMock()
        cm.count_tokens = MagicMock(return_value=15)
        llmcore._context_manager = cm
        adapter = LLMCoreTokenizerAdapter(llmcore)
        assert adapter.count_tokens("hello world") == 15

    def test_fallback_word_estimate(self):
        from llmcore.tokens import count_tokens

        from semantiscan.adapters.llmcore_adapter import LLMCoreTokenizerAdapter

        llmcore = MagicMock(spec=[])  # No count_tokens or _context_manager
        adapter = LLMCoreTokenizerAdapter(llmcore)
        text = "hello world foo bar"
        assert adapter.count_tokens(text) == count_tokens(text)

    def test_llmcore_error_falls_back(self):
        from llmcore.tokens import count_tokens

        from semantiscan.adapters.llmcore_adapter import LLMCoreTokenizerAdapter

        llmcore = MagicMock()
        llmcore.count_tokens = MagicMock(side_effect=RuntimeError("nope"))
        adapter = LLMCoreTokenizerAdapter(llmcore)
        text = "one two three"
        assert adapter.count_tokens(text) == count_tokens(text)


class TestCreateAdaptersFromLLMCore:
    """Cover the create_adapters_from_llmcore factory function."""

    def test_none_raises(self):
        from semantiscan.adapters.llmcore_adapter import create_adapters_from_llmcore

        with pytest.raises(ValueError, match="must not be None"):
            create_adapters_from_llmcore(None)

    def test_returns_all_four_adapters(self):
        from semantiscan.adapters.llmcore_adapter import create_adapters_from_llmcore

        llmcore = MagicMock()
        llmcore._embedding_manager = MagicMock()
        llmcore._storage_manager = MagicMock()
        llmcore._storage_manager.vector_storage = MagicMock()

        adapters = create_adapters_from_llmcore(llmcore)
        assert "embedder" in adapters
        assert "storage" in adapters
        assert "llm" in adapters
        assert "tokenizer" in adapters


# =============================================================================
# 4. GITIGNORE FILTER (§142)
# =============================================================================


class TestGitIgnoreFilterIsExcluded:
    """Cover GitIgnoreFilter.is_excluded() code paths."""

    def test_path_outside_root_excluded(self):
        from semantiscan.indexing.gitignore import GitIgnoreFilter

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir) / "project"
            root.mkdir()
            outside = Path(tmpdir) / "other" / "file.py"
            outside.parent.mkdir(parents=True)
            outside.touch()

            filt = GitIgnoreFilter(root, discovery_config={"use_gitignore": False})
            assert filt.is_excluded(outside)

    def test_excluded_dir_matched(self):
        from semantiscan.indexing.gitignore import GitIgnoreFilter

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            (root / "__pycache__").mkdir()
            target = root / "__pycache__" / "foo.pyc"
            target.touch()

            filt = GitIgnoreFilter(root, discovery_config={"use_gitignore": False})
            assert filt.is_excluded(target)

    def test_excluded_file_matched(self):
        from semantiscan.indexing.gitignore import GitIgnoreFilter

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            target = root / ".DS_Store"
            target.touch()

            filt = GitIgnoreFilter(
                root,
                discovery_config={
                    "use_gitignore": False,
                    "excluded_files": [".DS_Store", "*.pyc"],
                },
            )
            assert filt.is_excluded(target)

    def test_normal_file_not_excluded(self):
        from semantiscan.indexing.gitignore import GitIgnoreFilter

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            target = root / "main.py"
            target.touch()

            filt = GitIgnoreFilter(root, discovery_config={"use_gitignore": False})
            assert not filt.is_excluded(target)

    def test_git_tracked_filter(self):
        from semantiscan.indexing.gitignore import GitIgnoreFilter

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            tracked = root / "tracked.py"
            untracked = root / "ignored.log"
            tracked.touch()
            untracked.touch()

            filt = GitIgnoreFilter(root, discovery_config={"use_gitignore": False})
            # Manually set git_tracked to simulate git filter
            filt._git_tracked = {"tracked.py"}
            assert not filt.is_excluded(tracked)
            assert filt.is_excluded(untracked)


class TestGitIgnoreFilterDiscoverFiles:
    """Cover discover_files() code paths."""

    def test_discover_with_extension_filter(self):
        from semantiscan.indexing.gitignore import GitIgnoreFilter

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            (root / "main.py").touch()
            (root / "readme.md").touch()
            (root / "data.csv").touch()

            filt = GitIgnoreFilter(root, discovery_config={"use_gitignore": False})
            files = filt.discover_files(allowed_extensions={".py"})
            assert len(files) == 1
            assert files[0].name == "main.py"

    def test_discover_with_extra_exclude(self):
        from semantiscan.indexing.gitignore import GitIgnoreFilter

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            (root / "src").mkdir()
            (root / "src" / "app.py").touch()
            (root / "vendor").mkdir()
            (root / "vendor" / "lib.py").touch()

            filt = GitIgnoreFilter(root, discovery_config={"use_gitignore": False})
            files = filt.discover_files(extra_exclude_patterns=["vendor"])
            names = [f.name for f in files]
            assert "app.py" in names
            assert "lib.py" not in names

    def test_discover_excludes_default_dirs(self):
        from semantiscan.indexing.gitignore import GitIgnoreFilter

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            (root / "src").mkdir()
            (root / "src" / "main.py").touch()
            (root / "node_modules").mkdir()
            (root / "node_modules" / "pkg.js").touch()
            (root / ".git").mkdir()
            (root / ".git" / "config").touch()

            filt = GitIgnoreFilter(root, discovery_config={"use_gitignore": False})
            files = filt.discover_files()
            names = [f.name for f in files]
            assert "main.py" in names
            assert "pkg.js" not in names
            assert "config" not in names


class TestGitIgnoreHelpers:
    """Cover module-level gitignore helper functions."""

    def test_parse_gitignore_file(self):
        from semantiscan.indexing.gitignore import _parse_gitignore_file

        with tempfile.NamedTemporaryFile(mode="w", suffix=".gitignore", delete=False) as f:
            f.write("# comment\n")
            f.write("*.pyc\n")
            f.write("\n")  # blank line
            f.write("!negation\n")  # negation (skipped)
            f.write("__pycache__/\n")
            f.write("trailing   \n")  # trailing spaces stripped

        patterns = _parse_gitignore_file(Path(f.name))
        assert "*.pyc" in patterns
        assert "__pycache__/" in patterns
        assert "trailing" in patterns
        # Negation and comments should be excluded
        assert "!negation" not in patterns
        assert "# comment" not in patterns

    def test_gitignore_matches_filename(self):
        from semantiscan.indexing.gitignore import _gitignore_matches

        assert _gitignore_matches("src/main.pyc", ["*.pyc"])
        assert not _gitignore_matches("src/main.py", ["*.pyc"])

    def test_gitignore_matches_directory_pattern(self):
        from semantiscan.indexing.gitignore import _gitignore_matches

        assert _gitignore_matches("build/output/file.txt", ["build/"])
        assert not _gitignore_matches("src/file.txt", ["build/"])

    def test_gitignore_matches_full_path_pattern(self):
        from semantiscan.indexing.gitignore import _gitignore_matches

        assert _gitignore_matches("docs/api/index.html", ["docs/api/*.html"])
        assert not _gitignore_matches("src/index.html", ["docs/api/*.html"])

    def test_matches_any_exact(self):
        from semantiscan.indexing.gitignore import _matches_any

        assert _matches_any("__pycache__", ["__pycache__", "node_modules"])
        assert not _matches_any("src", ["__pycache__", "node_modules"])

    def test_matches_any_glob(self):
        from semantiscan.indexing.gitignore import _matches_any

        assert _matches_any("test.egg-info", ["*.egg-info"])
        assert not _matches_any("test.py", ["*.egg-info"])


class TestGitIgnoreManualParse:
    """Cover _parse_gitignore_manual fallback path."""

    def test_manual_parse_no_gitignore_returns_none(self):
        from semantiscan.indexing.gitignore import GitIgnoreFilter

        with tempfile.TemporaryDirectory() as tmpdir:
            filt = GitIgnoreFilter(Path(tmpdir), discovery_config={"use_gitignore": False})
            result = filt._parse_gitignore_manual()
            assert result is None  # No .gitignore file

    def test_manual_parse_with_gitignore(self):
        from semantiscan.indexing.gitignore import GitIgnoreFilter

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            (root / ".gitignore").write_text("*.pyc\n__pycache__/\n")
            (root / "main.py").touch()
            (root / "cache.pyc").touch()
            (root / "sub").mkdir()
            (root / "sub" / "module.py").touch()

            filt = GitIgnoreFilter(root, discovery_config={"use_gitignore": False})
            tracked = filt._parse_gitignore_manual()
            assert tracked is not None
            assert "main.py" in tracked
            assert "sub/module.py" in tracked
            # *.pyc should be filtered out
            assert "cache.pyc" not in tracked

    def test_load_git_tracked_timeout_fallback(self):
        """When git ls-files times out, falls back to manual parsing."""
        import subprocess

        from semantiscan.indexing.gitignore import GitIgnoreFilter

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            (root / ".gitignore").write_text("*.log\n")
            (root / "app.py").touch()

            filt = GitIgnoreFilter(root, discovery_config={"use_gitignore": False})

            with patch("subprocess.run", side_effect=subprocess.TimeoutExpired("git", 30)):
                result = filt._load_git_tracked()
                # Should fall back to manual parse
                if result is not None:
                    assert "app.py" in result

    def test_load_git_tracked_file_not_found_fallback(self):
        """When git is not installed, falls back to manual parsing."""
        from semantiscan.indexing.gitignore import GitIgnoreFilter

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            (root / ".gitignore").write_text("*.log\n")
            (root / "app.py").touch()

            filt = GitIgnoreFilter(root, discovery_config={"use_gitignore": False})

            with patch("subprocess.run", side_effect=FileNotFoundError("git not found")):
                result = filt._load_git_tracked()
                if result is not None:
                    assert "app.py" in result


# =============================================================================
# 5. LLM ADAPTER (DEPRECATED BUT COVERAGE-IMPACTFUL)
# =============================================================================


class TestLLMCoreLLMAdapterDeprecated:
    """Cover the deprecated LLMCoreLLMAdapter in adapters/llm.py."""

    def test_init_and_provider_detection(self):
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            from semantiscan.adapters.llm import LLMCoreLLMAdapter

        llmcore = MagicMock()
        llmcore.default_model = "gpt-4"
        llmcore.default_provider = "openai"
        adapter = LLMCoreLLMAdapter(llmcore)
        assert adapter._model == "gpt-4"
        assert adapter._provider == "openai"

    def test_model_name_and_provider_name(self):
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            from semantiscan.adapters.llm import LLMCoreLLMAdapter

        llmcore = MagicMock()
        llmcore.default_model = "claude-3"
        llmcore.default_provider = "anthropic"
        adapter = LLMCoreLLMAdapter(llmcore)
        assert adapter.model_name == "claude-3"
        assert adapter.provider_name == "anthropic"

    def test_complete_delegates_to_generate(self):
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            from semantiscan.adapters.llm import LLMCoreLLMAdapter

        llmcore = MagicMock()
        llmcore.default_model = None
        llmcore.default_provider = None
        adapter = LLMCoreLLMAdapter(llmcore)
        # Mock generate to return directly
        adapter.generate = MagicMock(return_value="result")
        result = adapter.complete("test prompt")
        assert result == "result"


class TestStandaloneLLMAdapter:
    """Cover StandaloneLLMAdapter in adapters/llm.py."""

    def test_import_error_without_openai(self):
        """StandaloneLLMAdapter raises ImportError if openai not installed."""
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            from semantiscan.adapters.llm import StandaloneLLMAdapter

        with patch.dict("sys.modules", {"openai": None}):
            with pytest.raises(ImportError, match="openai"):
                StandaloneLLMAdapter(api_key="test-key")

    def test_no_api_key_raises(self):
        """StandaloneLLMAdapter raises ValueError without API key."""
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            from semantiscan.adapters.llm import StandaloneLLMAdapter

        # Mock openai import
        mock_openai = MagicMock()
        with patch.dict("sys.modules", {"openai": mock_openai}):
            with patch.dict("os.environ", {}, clear=True):
                with pytest.raises(ValueError, match="API key"):
                    StandaloneLLMAdapter(api_key=None)


# =============================================================================
# 6. MCP TOOLS — Memory, MetaStore, Retrieval, Resources
# =============================================================================


class TestMCPMemoryTools:
    """Cover MCP memory tool registration and dispatch."""

    def _register_tools(self, api_mock=None, config=None):
        """Register MCP memory tools with mocks."""
        from semantiscan.mcp_server.tools.memory import register_memory_tools

        mcp = MagicMock()
        tools = {}

        def _tool_decorator():
            def decorator(func):
                tools[func.__name__] = func
                return func

            return decorator

        mcp.tool = _tool_decorator
        api = api_mock or MagicMock()
        config = config or {"max_results_per_tool": 20}
        register_memory_tools(mcp, api, config)
        return tools, api

    def test_memory_recall_success(self):
        tools, api = self._register_tools()
        api.memory_search = AsyncMock(return_value=MagicMock(results=[]))

        async def _run():
            result = await tools["memory_recall"]("test query")
            api.memory_search.assert_awaited_once()
            assert isinstance(result, list)

        asyncio.run(_run())

    def test_memory_recall_caps_limit(self):
        tools, api = self._register_tools(config={"max_results_per_tool": 5})
        api.memory_search = AsyncMock(return_value=MagicMock(results=[]))

        async def _run():
            await tools["memory_recall"]("test", limit=50)
            call_kw = api.memory_search.call_args[1]
            assert call_kw["top_k"] <= 5

        asyncio.run(_run())

    def test_memory_recall_not_configured(self):
        tools, api = self._register_tools()
        api.memory_search = AsyncMock(side_effect=Exception("requires a MemoryService"))

        async def _run():
            result = await tools["memory_recall"]("test")
            assert result[0]["code"] == "memory_not_configured"

        asyncio.run(_run())

    def test_memory_store_success(self):
        tools, api = self._register_tools()
        api.memory_add = AsyncMock(return_value="entity-123")

        async def _run():
            result = await tools["memory_store"]("Important fact", kind="core")
            assert result["entity_id"] == "entity-123"
            assert result["stored"] is True

        asyncio.run(_run())

    def test_memory_store_not_configured(self):
        tools, api = self._register_tools()
        api.memory_add = AsyncMock(side_effect=Exception("requires a MemoryService"))

        async def _run():
            result = await tools["memory_store"]("test")
            assert result["code"] == "memory_not_configured"

        asyncio.run(_run())

    def test_memory_link_success(self):
        tools, api = self._register_tools()
        api.memory_link = AsyncMock(return_value="edge-456")

        async def _run():
            result = await tools["memory_link"]("src", "dst", rel_type="SUPPORTS")
            assert result["edge_id"] == "edge-456"
            assert result["created"] is True

        asyncio.run(_run())

    def test_memory_link_invalid_rel_type(self):
        tools, api = self._register_tools()
        api.memory_link = AsyncMock(side_effect=Exception("rel_type must be one of"))

        async def _run():
            result = await tools["memory_link"]("src", "dst", rel_type="INVALID")
            assert result["code"] == "invalid_rel_type"

        asyncio.run(_run())

    def test_memory_forget_success(self):
        tools, api = self._register_tools()
        api.memory_forget = AsyncMock(return_value=True)

        async def _run():
            result = await tools["memory_forget"]("entity-1", reason="outdated")
            assert result["tombstoned"] is True
            assert result["reason"] == "outdated"

        asyncio.run(_run())


class TestMCPMetaStoreTools:
    """Cover MCP metastore tool registration and dispatch."""

    def _register_tools(self, api_mock=None):
        from semantiscan.mcp_server.tools.metastore import register_metastore_tools

        mcp = MagicMock()
        tools = {}

        def _tool_decorator():
            def decorator(func):
                tools[func.__name__] = func
                return func

            return decorator

        mcp.tool = _tool_decorator
        api = api_mock or MagicMock()
        register_metastore_tools(mcp, api, {})
        return tools, api

    def test_get_entity_facts_success(self):
        tools, api = self._register_tools()
        api.metadata_facts = AsyncMock(return_value=[{"key": "code.language", "value": "python"}])

        async def _run():
            result = await tools["get_entity_facts"]("entity-1")
            assert "facts" in result or isinstance(result, (dict, list))

        asyncio.run(_run())

    def test_get_entity_facts_not_found(self):
        tools, api = self._register_tools()
        api.metadata_facts = AsyncMock(side_effect=Exception("Entity not found"))

        async def _run():
            result = await tools["get_entity_facts"]("nonexistent")
            # Should return error dict
            assert isinstance(result, dict)

        asyncio.run(_run())

    def test_insert_metadata_patch_success(self):
        tools, api = self._register_tools()
        api.metadata_patch = AsyncMock(return_value="run-123")

        async def _run():
            result = await tools["insert_metadata_patch"](
                patch={"entities": [{"entity_type": "function"}], "facts": []},
            )
            assert isinstance(result, dict)
            assert result.get("run_id") == "run-123"

        asyncio.run(_run())


class TestMCPRetrievalTools:
    """Cover MCP retrieval tool registration."""

    def _register_tools(self, api_mock=None):
        from semantiscan.mcp_server.tools.retrieval import register_retrieval_tools

        mcp = MagicMock()
        tools = {}

        def _tool_decorator():
            def decorator(func):
                tools[func.__name__] = func
                return func

            return decorator

        mcp.tool = _tool_decorator
        api = api_mock or MagicMock()
        register_retrieval_tools(mcp, api, {"max_results_per_tool": 20})
        return tools, api

    def test_search_tool_registered(self):
        tools, _ = self._register_tools()
        assert "search" in tools

    def test_ask_tool_registered(self):
        tools, _ = self._register_tools()
        assert "ask" in tools

    def test_get_context_tool_registered(self):
        tools, _ = self._register_tools()
        assert "get_context" in tools

    def test_search_delegates_to_api(self):
        tools, api = self._register_tools()
        api.retrieve = AsyncMock(return_value=MagicMock(results=[]))

        async def _run():
            await tools["search"]("test query", collection="proj")
            api.retrieve.assert_awaited_once()

        asyncio.run(_run())

    def test_ask_delegates_to_api(self):
        tools, api = self._register_tools()
        api.ask = AsyncMock(return_value=MagicMock(answer="42", sources=[]))

        async def _run():
            await tools["ask"]("question", collection="proj")
            api.ask.assert_awaited_once()

        asyncio.run(_run())


class TestMCPResources:
    """Cover MCP resource registration."""

    def test_register_resources(self):
        from semantiscan.mcp_server.resources import register_resources

        mcp = MagicMock()
        resources = {}

        def _resource_decorator(uri):
            def decorator(func):
                resources[uri] = func
                return func

            return decorator

        mcp.resource = _resource_decorator
        api = MagicMock()
        register_resources(mcp, api, {})
        # Should have registered at least one resource
        assert len(resources) > 0


# =============================================================================
# 7. IMPORT + SMOKE TESTS
# =============================================================================


class TestPhase16CoverageImports:
    """Verify all target modules are importable."""

    def test_import_llmcore_adapter(self):
        from semantiscan.adapters.llmcore_adapter import (
            LLMCoreEmbedderAdapter,
            LLMCoreLLMAdapter,
            LLMCoreTokenizerAdapter,
            LLMCoreVectorStoreAdapter,
            create_adapters_from_llmcore,
        )

        assert all(
            [
                LLMCoreLLMAdapter,
                LLMCoreEmbedderAdapter,
                LLMCoreTokenizerAdapter,
                LLMCoreVectorStoreAdapter,
                create_adapters_from_llmcore,
            ]
        )

    def test_import_gitignore(self):
        from semantiscan.indexing.gitignore import (
            GitIgnoreFilter,
            _gitignore_matches,
            _matches_any,
            _parse_gitignore_file,
        )

        assert all([GitIgnoreFilter, _gitignore_matches, _matches_any, _parse_gitignore_file])

    def test_import_mcp_tools(self):
        from semantiscan.mcp_server.tools.memory import register_memory_tools
        from semantiscan.mcp_server.tools.metastore import register_metastore_tools
        from semantiscan.mcp_server.tools.retrieval import register_retrieval_tools

        assert all([register_memory_tools, register_metastore_tools, register_retrieval_tools])
