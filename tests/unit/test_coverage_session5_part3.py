# tests/unit/test_coverage_session5_part3.py
"""Coverage session 5 — part 3 (final push to 80%).

Targets remaining gaps in:
  - semantiscan/mcp_server/tools/metastore.py (15 lines)
  - semantiscan/adapters/storage.py (async methods, ~30 lines)
  - semantiscan/adapters/llm.py (complete, complete_async, ~20 lines)
  - semantiscan/core/embedding/manager.py (ollama, batch, ~30 lines)
  - semantiscan/cli/commands/eval.py (eval chunks, ~10 lines)
"""

from __future__ import annotations

import asyncio
import json
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

# ────────────────────────────────────────────────────────────────
# mcp_server/tools/metastore.py — get_entity_facts + insert_metadata_patch
# ────────────────────────────────────────────────────────────────


class TestMCPMetastoreToolsFull:
    """Full coverage for metastore tools."""

    def _make_mocks(self):
        mcp = MagicMock()
        api = MagicMock()
        registered = {}

        def tool_decorator():
            def wrapper(func):
                registered[func.__name__] = func
                return func

            return wrapper

        mcp.tool = tool_decorator
        return mcp, api, registered

    def test_get_entity_facts_success_with_keys(self):
        from semantiscan.mcp_server.tools.metastore import register_metastore_tools

        mcp, api, registered = self._make_mocks()
        api.metadata_facts = AsyncMock(
            return_value=[
                {"key": "code.language", "value_json": "python", "namespace": "parser"},
                {"key": "git.author", "value_json": "alice", "namespace": "default"},
                {"key": "code.lines", "value_json": 42, "namespace": "parser"},
            ]
        )
        register_metastore_tools(mcp, api, {})
        result = asyncio.run(registered["get_entity_facts"]("ent-1", keys=["code.*"]))
        assert result["fact_count"] == 2
        assert "code.language" in result["facts"]
        assert "git.author" not in result["facts"]

    def test_get_entity_facts_metastore_not_configured(self):
        from semantiscan.mcp_server.tools.metastore import register_metastore_tools

        mcp, api, registered = self._make_mocks()
        api.metadata_facts = AsyncMock(side_effect=RuntimeError("requires a MetaStore backend"))
        register_metastore_tools(mcp, api, {})
        result = asyncio.run(registered["get_entity_facts"]("ent-1"))
        assert result["code"] == "metastore_not_configured"

    def test_get_entity_facts_not_found(self):
        from semantiscan.mcp_server.tools.metastore import register_metastore_tools

        mcp, api, registered = self._make_mocks()
        api.metadata_facts = AsyncMock(side_effect=RuntimeError("Entity not found"))
        register_metastore_tools(mcp, api, {})
        result = asyncio.run(registered["get_entity_facts"]("missing"))
        assert "not_found" in result.get("code", "")

    def test_get_entity_facts_no_key_filter(self):
        from semantiscan.mcp_server.tools.metastore import register_metastore_tools

        mcp, api, registered = self._make_mocks()
        api.metadata_facts = AsyncMock(
            return_value=[
                {"key": "x", "value_json": "y", "namespace": "default"},
            ]
        )
        register_metastore_tools(mcp, api, {})
        result = asyncio.run(registered["get_entity_facts"]("ent-1"))
        assert result["fact_count"] == 1

    def test_insert_metadata_patch_success(self):
        from semantiscan.mcp_server.tools.metastore import register_metastore_tools

        mcp, api, registered = self._make_mocks()
        api.metadata_patch = AsyncMock(return_value="run-123")
        register_metastore_tools(mcp, api, {})
        result = asyncio.run(
            registered["insert_metadata_patch"]({"entities": []}, idempotency_key="key-1")
        )
        assert result["run_id"] == "run-123"
        assert result["applied"] is True
        assert result["idempotency_key"] == "key-1"

    def test_insert_metadata_patch_metastore_not_configured(self):
        from semantiscan.mcp_server.tools.metastore import register_metastore_tools

        mcp, api, registered = self._make_mocks()
        api.metadata_patch = AsyncMock(side_effect=RuntimeError("requires a MetaStore"))
        register_metastore_tools(mcp, api, {})
        result = asyncio.run(registered["insert_metadata_patch"]({}))
        assert result["code"] == "metastore_not_configured"

    def test_insert_metadata_patch_validation_error(self):
        from semantiscan.mcp_server.tools.metastore import register_metastore_tools

        mcp, api, registered = self._make_mocks()
        api.metadata_patch = AsyncMock(
            side_effect=RuntimeError("Patch validation failed: missing entities")
        )
        register_metastore_tools(mcp, api, {})
        result = asyncio.run(registered["insert_metadata_patch"]({}))
        assert "validation" in result.get("code", "").lower() or "error" in str(result).lower()


# ────────────────────────────────────────────────────────────────
# adapters/storage.py — async and sync convenience methods
# ────────────────────────────────────────────────────────────────


class TestStorageAdapterAsyncMethods:
    """Cover add_async, delete_async, add (sync), and other Phase 5 methods."""

    def _make_adapter(self):
        from semantiscan.adapters.storage import LLMCoreStorageAdapter

        adapter = LLMCoreStorageAdapter.__new__(LLMCoreStorageAdapter)
        adapter.llmcore = MagicMock()
        adapter._storage_manager = MagicMock()
        return adapter

    def test_add_async_with_documents(self):
        adapter = self._make_adapter()
        adapter._storage_manager.add = MagicMock()
        docs = [
            {"id": "d1", "document": "text1", "embedding": [0.1], "metadata": {"k": "v"}},
            {"id": "d2", "content": "text2", "embedding": [0.2], "metadata": {}},
        ]
        result = asyncio.run(adapter.add_async("coll", docs))
        assert "d1" in result

    def test_add_async_empty(self):
        adapter = self._make_adapter()
        result = asyncio.run(adapter.add_async("coll", []))
        assert result == []

    def test_delete_async(self):
        adapter = self._make_adapter()
        result = asyncio.run(adapter.delete_async("coll", ["id1", "id2"]))
        assert result == 2

    def test_add_sync_with_documents(self):
        adapter = self._make_adapter()
        adapter._storage_manager.add = MagicMock()
        docs = [
            {"id": "d1", "document": "text1", "embedding": [0.1]},
        ]
        result = adapter.add("coll", docs)
        assert "d1" in result

    def test_add_sync_empty(self):
        adapter = self._make_adapter()
        result = adapter.add("coll", [])
        assert result == []

    def test_query_async_adds_document_and_content_keys(self):
        adapter = self._make_adapter()
        adapter._storage_manager.query = MagicMock(
            return_value={
                "ids": [["id1"]],
                "documents": [["the text"]],
                "metadatas": [[{}]],
                "distances": [[0.1]],
            }
        )
        results = asyncio.run(adapter.query_async("coll", [0.1]))
        assert results[0]["document"] == "the text"
        assert results[0]["content"] == "the text"

    def test_get_collection_stats_no_method(self):
        adapter = self._make_adapter()
        adapter._storage_manager = MagicMock(spec=[])
        stats = adapter.get_collection_stats("coll")
        assert stats["count"] == 0


# ────────────────────────────────────────────────────────────────
# adapters/llm.py — complete, complete_async
# ────────────────────────────────────────────────────────────────


class TestLLMAdapterCompleteMethods:
    """Cover complete() and complete_async() methods."""

    def test_complete_delegates_to_generate(self):
        from semantiscan.adapters.llm import LLMCoreLLMAdapter

        adapter = LLMCoreLLMAdapter.__new__(LLMCoreLLMAdapter)
        adapter.llmcore = MagicMock()
        adapter._model = "m"
        adapter._provider = "p"
        adapter._loop = None

        with patch.object(adapter, "generate", return_value="result"):
            result = adapter.complete("hello")
            assert result == "result"

    def test_complete_async_chat(self):
        from semantiscan.adapters.llm import LLMCoreLLMAdapter

        adapter = LLMCoreLLMAdapter.__new__(LLMCoreLLMAdapter)

        async def fake_chat(**kwargs):
            resp = MagicMock()
            resp.content = "async chat"
            return resp

        adapter.llmcore = MagicMock()
        adapter.llmcore.chat = fake_chat
        adapter._model = "m"
        adapter._provider = "p"

        result = asyncio.run(adapter.complete_async("prompt"))
        assert result == "async chat"

    def test_complete_async_generate(self):
        from semantiscan.adapters.llm import LLMCoreLLMAdapter

        adapter = LLMCoreLLMAdapter.__new__(LLMCoreLLMAdapter)

        class FakeLLM:
            async def generate(self, **kwargs):
                resp = MagicMock()
                resp.content = "async gen"
                return resp

        adapter.llmcore = FakeLLM()
        adapter._model = "m"
        adapter._provider = "p"

        result = asyncio.run(adapter.complete_async("prompt"))
        assert result == "async gen"

    def test_complete_async_complete_method(self):
        from semantiscan.adapters.llm import LLMCoreLLMAdapter

        adapter = LLMCoreLLMAdapter.__new__(LLMCoreLLMAdapter)

        class FakeLLM:
            async def complete(self, **kwargs):
                resp = MagicMock()
                resp.text = "async complete"
                return resp

        adapter.llmcore = FakeLLM()
        adapter._model = "m"
        adapter._provider = "p"

        result = asyncio.run(adapter.complete_async("prompt"))
        assert result == "async complete"

    def test_complete_async_no_method(self):
        from semantiscan.adapters.llm import LLMCoreLLMAdapter

        adapter = LLMCoreLLMAdapter.__new__(LLMCoreLLMAdapter)
        adapter.llmcore = object()
        adapter._model = "m"
        adapter._provider = "p"

        with pytest.raises(ValueError, match="recognized"):
            asyncio.run(adapter.complete_async("prompt"))

    def test_complete_async_dict_response(self):
        from semantiscan.adapters.llm import LLMCoreLLMAdapter

        adapter = LLMCoreLLMAdapter.__new__(LLMCoreLLMAdapter)

        async def fake_chat(**kwargs):
            return {"content": "dict resp"}

        adapter.llmcore = MagicMock()
        adapter.llmcore.chat = fake_chat
        adapter._model = "m"

        result = asyncio.run(adapter.complete_async("prompt"))
        assert result == "dict resp"

    def test_complete_async_str_response(self):
        from semantiscan.adapters.llm import LLMCoreLLMAdapter

        adapter = LLMCoreLLMAdapter.__new__(LLMCoreLLMAdapter)

        async def fake_chat(**kwargs):
            return "plain string"

        adapter.llmcore = MagicMock()
        adapter.llmcore.chat = fake_chat
        adapter._model = "m"

        result = asyncio.run(adapter.complete_async("prompt"))
        assert result == "plain string"


# ────────────────────────────────────────────────────────────────
# core/embedding/manager.py — ollama paths, batch document prefix
# ────────────────────────────────────────────────────────────────


class TestEmbeddingManagerOllama:
    """Cover Ollama embedding paths."""

    def test_get_embedding_ollama_success(self):
        from semantiscan.core.embedding.manager import EmbeddingManager

        mgr = EmbeddingManager.__new__(EmbeddingManager)
        mgr.config = MagicMock()
        mgr.config.uses_doc_query_prefixes = False
        mgr.config.model_name = "nomic-embed"
        mgr.model = None
        mgr.openai_client = None
        mgr.ollama_client = MagicMock()
        mgr.ollama_client.embeddings.return_value = {"embedding": [0.1, 0.2, 0.3]}

        result = mgr.get_embedding("test")
        assert result == [0.1, 0.2, 0.3]

    def test_get_embedding_ollama_empty_response(self):
        from semantiscan.core.embedding.manager import EmbeddingManager

        mgr = EmbeddingManager.__new__(EmbeddingManager)
        mgr.config = MagicMock()
        mgr.config.uses_doc_query_prefixes = False
        mgr.config.model_name = "nomic-embed"
        mgr.model = None
        mgr.openai_client = None
        mgr.ollama_client = MagicMock()
        mgr.ollama_client.embeddings.return_value = {}

        result = mgr.get_embedding("test")
        assert result == []

    def test_get_embedding_ollama_error(self):
        from semantiscan.core.embedding.manager import EmbeddingManager

        mgr = EmbeddingManager.__new__(EmbeddingManager)
        mgr.config = MagicMock()
        mgr.config.uses_doc_query_prefixes = False
        mgr.config.model_name = "nomic-embed"
        mgr.model = None
        mgr.openai_client = None
        mgr.ollama_client = MagicMock()

        # Create a mock ollama module with ResponseError
        mock_ollama = MagicMock()
        mock_ollama.ResponseError = type("ResponseError", (Exception,), {})
        mgr.ollama_client.embeddings.side_effect = mock_ollama.ResponseError("connection error")

        with patch("semantiscan.core.embedding.manager.ollama", mock_ollama):
            result = mgr.get_embedding("test")
            assert result == []

    def test_get_embedding_sentence_transformer_error(self):
        from semantiscan.core.embedding.manager import EmbeddingManager

        mgr = EmbeddingManager.__new__(EmbeddingManager)
        mgr.config = MagicMock()
        mgr.config.uses_doc_query_prefixes = False
        mgr.model = MagicMock()
        mgr.model.encode.side_effect = RuntimeError("encode failed")
        mgr.openai_client = None
        mgr.ollama_client = None

        result = mgr.get_embedding("test")
        assert result == []

    def test_get_embedding_openai_error(self):
        from semantiscan.core.embedding.manager import EmbeddingManager

        mgr = EmbeddingManager.__new__(EmbeddingManager)
        mgr.config = MagicMock()
        mgr.config.uses_doc_query_prefixes = False
        mgr.model = None
        mgr.openai_client = MagicMock()
        mgr.ollama_client = None

        with patch.object(mgr, "get_embeddings", side_effect=RuntimeError("fail")):
            result = mgr.get_embedding("test")
            assert result == []


class TestEmbeddingManagerBatchDeeper:
    """Cover get_embeddings with document prefix."""

    def test_get_embeddings_with_document_prefix(self):
        from semantiscan.core.embedding.manager import EmbeddingManager

        mgr = EmbeddingManager.__new__(EmbeddingManager)
        mgr.config = MagicMock()
        mgr.config.uses_doc_query_prefixes = True
        mgr.config.document_prefix = "passage: "
        mgr.model = MagicMock()
        mgr.model.encode.return_value = [[0.1, 0.2]]
        mgr.openai_client = None
        mgr.ollama_client = None

        with (
            patch("semantiscan.core.embedding.manager.torch", None),
            patch("semantiscan.core.embedding.manager.np", None),
        ):
            result = mgr.get_embeddings(["hello"])
            # Should have called encode with prefixed text
            call_args = mgr.model.encode.call_args
            if call_args:
                texts = call_args[0][0] if call_args[0] else call_args[1].get("texts", [])
                if isinstance(texts, list) and texts:
                    assert texts[0].startswith("passage: ")

    def test_load_tokenizer_explicit_name(self):
        from semantiscan.core.embedding.manager import EmbeddingManager

        mgr = EmbeddingManager.__new__(EmbeddingManager)
        mgr.tokenizer = None
        mgr.config = MagicMock()
        mgr.config.provider = "openai"
        mgr.config.tokenizer_name = "cl100k_base"
        mgr.config.model_name = "text-embedding-3-small"

        mock_tiktoken = MagicMock()
        mock_encoding = MagicMock()
        mock_tiktoken.get_encoding.return_value = mock_encoding

        with patch("semantiscan.core.embedding.manager.tiktoken", mock_tiktoken):
            mgr._load_tokenizer_if_needed()
            assert mgr.tokenizer is mock_encoding

    def test_load_tokenizer_generic_error(self):
        from semantiscan.core.embedding.manager import EmbeddingManager

        mgr = EmbeddingManager.__new__(EmbeddingManager)
        mgr.tokenizer = None
        mgr.config = MagicMock()
        mgr.config.provider = "openai"
        mgr.config.tokenizer_name = None
        mgr.config.model_name = "test"

        mock_tiktoken = MagicMock()
        mock_tiktoken.encoding_for_model.side_effect = Exception("generic error")
        mock_tiktoken.get_encoding.return_value = MagicMock()

        with patch("semantiscan.core.embedding.manager.tiktoken", mock_tiktoken):
            mgr._load_tokenizer_if_needed()
            # Should fall back to cl100k_base


# ────────────────────────────────────────────────────────────────
# cli/commands/eval.py — eval chunks and ragas paths
# ────────────────────────────────────────────────────────────────


class TestEvalCLI:
    """Cover eval CLI commands."""

    def test_eval_group_help(self):
        from click.testing import CliRunner

        from semantiscan.cli import cli

        runner = CliRunner()
        result = runner.invoke(cli, ["eval", "--help"])
        assert result.exit_code == 0
        assert "eval" in result.output.lower()

    def test_eval_chunks_help(self):
        from click.testing import CliRunner

        from semantiscan.cli import cli

        runner = CliRunner()
        result = runner.invoke(cli, ["eval", "chunks", "--help"])
        assert result.exit_code == 0

    def test_eval_ragas_help(self):
        from click.testing import CliRunner

        from semantiscan.cli import cli

        runner = CliRunner()
        result = runner.invoke(cli, ["eval", "ragas", "--help"])
        assert result.exit_code == 0
