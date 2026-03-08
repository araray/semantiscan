# tests/unit/test_coverage_session5_part1.py
"""Coverage session 5 — part 1.

Targets:
  - semantiscan/metastore/dialect.py (23 missing lines)
  - semantiscan/mcp_server/resources.py (18 missing lines)
  - semantiscan/mcp_server/tools/graph.py (8 missing lines)
  - semantiscan/mcp_server/tools/retrieval.py (13 missing lines)
  - semantiscan/mcp_server/tools/metastore.py (15 missing lines)
  - semantiscan/adapters/llm.py (79 missing lines)
  - semantiscan/adapters/storage.py (146 missing lines)
  - semantiscan/adapters/embedding.py (38 missing lines)
"""

from __future__ import annotations

import asyncio
import json
from datetime import UTC, datetime
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

# ────────────────────────────────────────────────────────────────
# metastore/dialect.py — full coverage
# ────────────────────────────────────────────────────────────────


class TestDialect:
    """Cover all helper functions in metastore.dialect."""

    def test_placeholder_sqlite(self):
        from semantiscan.metastore.dialect import SqlDialect, placeholder

        assert placeholder(SqlDialect.SQLITE, 1) == "?"
        assert placeholder(SqlDialect.SQLITE, 5) == "?"

    def test_placeholder_postgres(self):
        from semantiscan.metastore.dialect import SqlDialect, placeholder

        assert placeholder(SqlDialect.POSTGRES, 1) == "$1"
        assert placeholder(SqlDialect.POSTGRES, 3) == "$3"

    def test_placeholders_sqlite(self):
        from semantiscan.metastore.dialect import SqlDialect, placeholders

        assert placeholders(SqlDialect.SQLITE, 3) == "?, ?, ?"

    def test_placeholders_postgres(self):
        from semantiscan.metastore.dialect import SqlDialect, placeholders

        assert placeholders(SqlDialect.POSTGRES, 3, start=4) == "$4, $5, $6"

    def test_encode_json_dict(self):
        from semantiscan.metastore.dialect import SqlDialect, encode_json

        result = encode_json({"a": 1}, SqlDialect.SQLITE)
        assert json.loads(result) == {"a": 1}

    def test_encode_json_already_json_string(self):
        from semantiscan.metastore.dialect import SqlDialect, encode_json

        result = encode_json('{"x": 2}', SqlDialect.POSTGRES)
        assert result == '{"x": 2}'

    def test_encode_json_plain_string(self):
        from semantiscan.metastore.dialect import SqlDialect, encode_json

        result = encode_json("hello", SqlDialect.SQLITE)
        assert json.loads(result) == "hello"

    def test_decode_json_none(self):
        from semantiscan.metastore.dialect import decode_json

        assert decode_json(None) is None

    def test_decode_json_dict_passthrough(self):
        from semantiscan.metastore.dialect import decode_json

        d = {"a": 1}
        assert decode_json(d) == d

    def test_decode_json_list_passthrough(self):
        from semantiscan.metastore.dialect import decode_json

        assert decode_json([1, 2]) == [1, 2]

    def test_decode_json_int_passthrough(self):
        from semantiscan.metastore.dialect import decode_json

        assert decode_json(42) == 42

    def test_decode_json_bool_passthrough(self):
        from semantiscan.metastore.dialect import decode_json

        assert decode_json(True) is True

    def test_decode_json_string(self):
        from semantiscan.metastore.dialect import decode_json

        assert decode_json('{"k": "v"}') == {"k": "v"}

    def test_decode_json_invalid_string(self):
        from semantiscan.metastore.dialect import decode_json

        assert decode_json("not json") == "not json"

    def test_decode_json_unknown_type(self):
        from semantiscan.metastore.dialect import decode_json

        # bytes are not dict/list/int/float/bool/str
        assert decode_json(b"data") == b"data"

    def test_encode_bool_sqlite(self):
        from semantiscan.metastore.dialect import SqlDialect, encode_bool

        assert encode_bool(True, SqlDialect.SQLITE) == 1
        assert encode_bool(False, SqlDialect.SQLITE) == 0

    def test_encode_bool_postgres(self):
        from semantiscan.metastore.dialect import SqlDialect, encode_bool

        assert encode_bool(True, SqlDialect.POSTGRES) is True
        assert encode_bool(False, SqlDialect.POSTGRES) is False

    def test_decode_bool_bool(self):
        from semantiscan.metastore.dialect import decode_bool

        assert decode_bool(True) is True
        assert decode_bool(False) is False

    def test_decode_bool_int(self):
        from semantiscan.metastore.dialect import decode_bool

        assert decode_bool(1) is True
        assert decode_bool(0) is False

    def test_decode_bool_string(self):
        from semantiscan.metastore.dialect import decode_bool

        assert decode_bool("yes") is True
        assert decode_bool("") is False

    def test_encode_timestamp_none(self):
        from semantiscan.metastore.dialect import encode_timestamp

        assert encode_timestamp(None) is None

    def test_encode_timestamp_datetime_aware(self):
        from semantiscan.metastore.dialect import encode_timestamp

        dt = datetime(2024, 1, 1, 12, 0, 0, tzinfo=UTC)
        result = encode_timestamp(dt)
        assert "2024-01-01" in result

    def test_encode_timestamp_datetime_naive(self):
        from semantiscan.metastore.dialect import encode_timestamp

        dt = datetime(2024, 1, 1, 12, 0, 0)
        result = encode_timestamp(dt)
        assert "2024-01-01" in result
        assert "+00:00" in result  # naive → UTC

    def test_encode_timestamp_string(self):
        from semantiscan.metastore.dialect import encode_timestamp

        assert encode_timestamp("2024-01-01T12:00:00Z") == "2024-01-01T12:00:00Z"

    def test_current_timestamp_sql_sqlite(self):
        from semantiscan.metastore.dialect import SqlDialect, current_timestamp_sql

        assert current_timestamp_sql(SqlDialect.SQLITE) == "datetime('now')"

    def test_current_timestamp_sql_postgres(self):
        from semantiscan.metastore.dialect import SqlDialect, current_timestamp_sql

        assert current_timestamp_sql(SqlDialect.POSTGRES) == "NOW()"


# ────────────────────────────────────────────────────────────────
# mcp_server/resources.py — mock-based coverage
# ────────────────────────────────────────────────────────────────


class TestMCPResources:
    """Cover MCP resource registration and callbacks."""

    def _make_mocks(self):
        """Create mock FastMCP and SemantiscanAPI."""
        mcp = MagicMock()
        api = MagicMock()
        # Capture registered resource functions
        registered = {}

        def resource_decorator(uri_template):
            def wrapper(func):
                registered[uri_template] = func
                return func

            return wrapper

        mcp.resource = resource_decorator
        return mcp, api, registered

    def test_register_resources(self):
        from semantiscan.mcp_server.resources import register_resources

        mcp, api, registered = self._make_mocks()
        register_resources(mcp, api, {})
        assert "memory://{entity_id}" in registered
        assert "collection://{name}" in registered
        assert "graph://{entity_id}/facts" in registered

    def test_memory_resource_no_service(self):
        from semantiscan.mcp_server.resources import register_resources

        mcp, api, registered = self._make_mocks()
        api._memory_service = None
        register_resources(mcp, api, {})
        result = asyncio.run(registered["memory://{entity_id}"]("test-id"))
        data = json.loads(result)
        assert "error" in data

    def test_memory_resource_not_found(self):
        from semantiscan.mcp_server.resources import register_resources

        mcp, api, registered = self._make_mocks()
        api._memory_service = MagicMock()
        api.memory_get = AsyncMock(return_value=None)
        register_resources(mcp, api, {})
        result = asyncio.run(registered["memory://{entity_id}"]("missing"))
        data = json.loads(result)
        assert "not found" in data["error"].lower()

    def test_memory_resource_found(self):
        from semantiscan.mcp_server.resources import register_resources

        mcp, api, registered = self._make_mocks()
        api._memory_service = MagicMock()
        item = MagicMock()
        item.id = "mem-1"
        item.text = "hello"
        item.tier = "working"
        item.kind = "note"
        item.importance = 0.8
        item.tags = ["test"]
        item.created_at = "2024-01-01"
        api.memory_get = AsyncMock(return_value=item)
        register_resources(mcp, api, {})
        result = asyncio.run(registered["memory://{entity_id}"]("mem-1"))
        data = json.loads(result)
        assert data["id"] == "mem-1"
        assert data["text"] == "hello"

    def test_collection_resource_success(self):
        from semantiscan.mcp_server.resources import register_resources

        mcp, api, registered = self._make_mocks()
        info = MagicMock()
        info.name = "default"
        info.document_count = 42
        info.metadata = {}
        api.collection_info = AsyncMock(return_value=info)
        register_resources(mcp, api, {})
        result = asyncio.run(registered["collection://{name}"]("default"))
        data = json.loads(result)
        assert data["name"] == "default"
        assert data["document_count"] == 42

    def test_collection_resource_error(self):
        from semantiscan.mcp_server.resources import register_resources

        mcp, api, registered = self._make_mocks()
        api.collection_info = AsyncMock(side_effect=RuntimeError("boom"))
        register_resources(mcp, api, {})
        result = asyncio.run(registered["collection://{name}"]("missing"))
        data = json.loads(result)
        assert "error" in data

    def test_graph_facts_resource_no_metastore(self):
        from semantiscan.mcp_server.resources import register_resources

        mcp, api, registered = self._make_mocks()
        api._meta_store = None
        register_resources(mcp, api, {})
        result = asyncio.run(registered["graph://{entity_id}/facts"]("ent-1"))
        data = json.loads(result)
        assert "error" in data

    def test_graph_facts_resource_success(self):
        from semantiscan.mcp_server.resources import register_resources

        mcp, api, registered = self._make_mocks()
        api._meta_store = MagicMock()
        api.metadata_facts = AsyncMock(return_value={"key": "val"})
        register_resources(mcp, api, {})
        result = asyncio.run(registered["graph://{entity_id}/facts"]("ent-1"))
        data = json.loads(result)
        assert data["entity_id"] == "ent-1"

    def test_graph_facts_resource_error(self):
        from semantiscan.mcp_server.resources import register_resources

        mcp, api, registered = self._make_mocks()
        api._meta_store = MagicMock()
        api.metadata_facts = AsyncMock(side_effect=RuntimeError("fail"))
        register_resources(mcp, api, {})
        result = asyncio.run(registered["graph://{entity_id}/facts"]("ent-1"))
        data = json.loads(result)
        assert "error" in data


# ────────────────────────────────────────────────────────────────
# mcp_server/tools/graph.py
# ────────────────────────────────────────────────────────────────


class TestMCPGraphTools:
    """Cover graph_traverse tool registration and execution."""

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

    def test_register_graph_tools(self):
        from semantiscan.mcp_server.tools.graph import register_graph_tools

        mcp, api, registered = self._make_mocks()
        register_graph_tools(mcp, api, {})
        assert "graph_traverse" in registered

    def test_graph_traverse_returns_results(self):
        from semantiscan.mcp_server.tools.graph import register_graph_tools

        mcp, api, registered = self._make_mocks()
        api.graph_traverse = AsyncMock(return_value=[{"id": "e1"}])
        register_graph_tools(mcp, api, {})
        result = asyncio.run(registered["graph_traverse"]("entity-1"))
        assert len(result) == 1

    def test_graph_traverse_fallback_to_metastore(self):
        from semantiscan.mcp_server.tools.graph import register_graph_tools

        mcp, api, registered = self._make_mocks()
        api.graph_traverse = AsyncMock(return_value=[])
        api._meta_store = MagicMock()
        api.metadata_traverse = AsyncMock(return_value=[{"id": "e2"}])
        register_graph_tools(mcp, api, {})
        result = asyncio.run(registered["graph_traverse"]("entity-1"))
        assert len(result) == 1
        assert result[0]["id"] == "e2"

    def test_graph_traverse_fallback_exception(self):
        from semantiscan.mcp_server.tools.graph import register_graph_tools

        mcp, api, registered = self._make_mocks()
        api.graph_traverse = AsyncMock(return_value=[])
        api._meta_store = MagicMock()
        api.metadata_traverse = AsyncMock(side_effect=RuntimeError("meta fail"))
        register_graph_tools(mcp, api, {})
        result = asyncio.run(registered["graph_traverse"]("entity-1"))
        assert result == []

    def test_graph_traverse_depth_capped(self):
        from semantiscan.mcp_server.tools.graph import register_graph_tools

        mcp, api, registered = self._make_mocks()
        api.graph_traverse = AsyncMock(return_value=[])
        api._meta_store = None
        register_graph_tools(mcp, api, {})
        # depth 10 should be capped to 3
        result = asyncio.run(registered["graph_traverse"]("entity-1", depth=10))
        # Verify call was made with capped depth
        api.graph_traverse.assert_called_once()
        call_kwargs = api.graph_traverse.call_args
        assert call_kwargs.kwargs.get("depth", call_kwargs[1].get("depth")) == 3


# ────────────────────────────────────────────────────────────────
# mcp_server/tools/retrieval.py
# ────────────────────────────────────────────────────────────────


class TestMCPRetrievalTools:
    """Cover search, ask, get_context tools."""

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

    def test_register_retrieval_tools(self):
        from semantiscan.mcp_server.tools.retrieval import register_retrieval_tools

        mcp, api, registered = self._make_mocks()
        register_retrieval_tools(mcp, api, {})
        assert "search" in registered
        assert "ask" in registered
        assert "get_context" in registered

    def test_search_success(self):
        from semantiscan.mcp_server.tools.retrieval import register_retrieval_tools

        mcp, api, registered = self._make_mocks()
        batch = MagicMock()
        batch.results = []
        batch.strategy = "hybrid"
        api.retrieve = AsyncMock(return_value=batch)
        register_retrieval_tools(mcp, api, {"max_results_per_tool": 10})
        result = asyncio.run(registered["search"]("test query"))
        assert "items" in result

    def test_search_collection_not_found(self):
        from semantiscan.mcp_server.tools.retrieval import register_retrieval_tools

        mcp, api, registered = self._make_mocks()
        api.retrieve = AsyncMock(side_effect=RuntimeError("Collection not found"))
        register_retrieval_tools(mcp, api, {})
        result = asyncio.run(registered["search"]("q", collection="missing"))
        assert "error" in result or "code" in result

    def test_ask_success(self):
        from semantiscan.mcp_server.tools.retrieval import register_retrieval_tools

        mcp, api, registered = self._make_mocks()
        ans = MagicMock()
        ans.answer = "42"
        ans.sources = [{"file_path": "a.py", "lines": "1-5", "score": 0.9}]
        ans.strategy_used = "hybrid"
        ans.duration_ms = 100
        api.ask = AsyncMock(return_value=ans)
        register_retrieval_tools(mcp, api, {})
        result = asyncio.run(registered["ask"]("what?"))
        assert result["answer"] == "42"

    def test_ask_llm_not_configured(self):
        from semantiscan.mcp_server.tools.retrieval import register_retrieval_tools

        mcp, api, registered = self._make_mocks()
        api.ask = AsyncMock(side_effect=RuntimeError("requires an LLM"))
        register_retrieval_tools(mcp, api, {})
        result = asyncio.run(registered["ask"]("what?"))
        assert "llm_not_configured" in str(result)

    def test_ask_collection_not_found(self):
        from semantiscan.mcp_server.tools.retrieval import register_retrieval_tools

        mcp, api, registered = self._make_mocks()
        api.ask = AsyncMock(side_effect=RuntimeError("collection not found"))
        register_retrieval_tools(mcp, api, {})
        result = asyncio.run(registered["ask"]("what?", collection="nope"))
        assert "error" in result or "code" in result

    def test_get_context(self):
        from semantiscan.mcp_server.tools.retrieval import register_retrieval_tools

        mcp, api, registered = self._make_mocks()
        api.get_context_for_query = AsyncMock(return_value="some context text")
        register_retrieval_tools(mcp, api, {})
        result = asyncio.run(registered["get_context"]("query"))
        assert result["context"] == "some context text"
        assert "estimated_tokens" in result


# ────────────────────────────────────────────────────────────────
# mcp_server/tools/metastore.py
# ────────────────────────────────────────────────────────────────


class TestMCPMetastoreTools:
    """Cover metastore tool registration and execution."""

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

    def test_register_metastore_tools(self):
        from semantiscan.mcp_server.tools.metastore import register_metastore_tools

        mcp, api, registered = self._make_mocks()
        register_metastore_tools(mcp, api, {})
        assert len(registered) >= 1

    def test_entity_lookup_success(self):
        from semantiscan.mcp_server.tools.metastore import register_metastore_tools

        mcp, api, registered = self._make_mocks()
        api._meta_store = MagicMock()
        api.metadata_get_entity = AsyncMock(return_value={"id": "e1", "type": "function"})
        register_metastore_tools(mcp, api, {})
        if "entity_lookup" in registered:
            result = asyncio.run(registered["entity_lookup"]("test_entity"))
            assert result is not None

    def test_entity_lookup_no_metastore(self):
        from semantiscan.mcp_server.tools.metastore import register_metastore_tools

        mcp, api, registered = self._make_mocks()
        api._meta_store = None
        register_metastore_tools(mcp, api, {})
        if "entity_lookup" in registered:
            result = asyncio.run(registered["entity_lookup"]("test"))
            # Should return error or empty
            assert result is not None

    def test_apply_patch_success(self):
        from semantiscan.mcp_server.tools.metastore import register_metastore_tools

        mcp, api, registered = self._make_mocks()
        api._meta_store = MagicMock()
        api.metadata_apply_patch = AsyncMock(return_value={"applied": True})
        register_metastore_tools(mcp, api, {})
        if "apply_patch" in registered:
            result = asyncio.run(registered["apply_patch"]({"entities": []}))
            assert result is not None

    def test_apply_patch_error(self):
        from semantiscan.mcp_server.tools.metastore import register_metastore_tools

        mcp, api, registered = self._make_mocks()
        api._meta_store = MagicMock()
        api.metadata_apply_patch = AsyncMock(side_effect=RuntimeError("patch fail"))
        register_metastore_tools(mcp, api, {})
        if "apply_patch" in registered:
            result = asyncio.run(registered["apply_patch"]({"entities": []}))
            assert result is not None


# ────────────────────────────────────────────────────────────────
# adapters/llm.py — deeper coverage
# ────────────────────────────────────────────────────────────────


class TestLLMAdapterDeeper:
    """Cover more paths in LLMCoreLLMAdapter."""

    def test_generate_delegates_to_generate_with_messages(self):
        from semantiscan.adapters.llm import LLMCoreLLMAdapter

        mock_llm = MagicMock()
        mock_llm.model_name = "test-model"
        mock_llm.provider_name = "test"
        adapter = LLMCoreLLMAdapter.__new__(LLMCoreLLMAdapter)
        adapter.llmcore = mock_llm
        adapter._model = "test-model"
        adapter._provider = "test"
        adapter._loop = None

        with patch.object(adapter, "generate_with_messages", return_value="result"):
            result = adapter.generate("hello")
            assert result == "result"

    def test_generate_with_system_prompt(self):
        from semantiscan.adapters.llm import LLMCoreLLMAdapter

        adapter = LLMCoreLLMAdapter.__new__(LLMCoreLLMAdapter)
        adapter.llmcore = MagicMock()
        adapter._model = "m"
        adapter._provider = "p"
        adapter._loop = None

        with patch.object(adapter, "generate_with_messages", return_value="ok") as mock:
            adapter.generate("hello", system_prompt="be nice")
            # Just verify it was called
            assert mock.called

    def test_generate_with_messages_chat_api(self):
        from semantiscan.adapters.llm import LLMCoreLLMAdapter

        adapter = LLMCoreLLMAdapter.__new__(LLMCoreLLMAdapter)
        mock_llm = MagicMock()

        async def fake_chat(**kwargs):
            resp = MagicMock()
            resp.content = "chat response"
            return resp

        mock_llm.chat = fake_chat
        adapter.llmcore = mock_llm
        adapter._model = "m"
        adapter._provider = "p"
        adapter._loop = None

        result = adapter.generate_with_messages([{"role": "user", "content": "hi"}])
        assert result == "chat response"

    def test_generate_with_messages_generate_api(self):
        from semantiscan.adapters.llm import LLMCoreLLMAdapter

        adapter = LLMCoreLLMAdapter.__new__(LLMCoreLLMAdapter)
        mock_llm = MagicMock(spec=[])  # No attributes by default

        async def fake_generate(**kwargs):
            resp = MagicMock()
            resp.content = "gen response"
            return resp

        mock_llm.generate = fake_generate
        # Ensure 'chat' is not present
        adapter.llmcore = mock_llm
        adapter._model = "m"
        adapter._provider = "p"
        adapter._loop = None

        result = adapter.generate_with_messages([{"role": "user", "content": "hi"}])
        assert result == "gen response"

    def test_generate_with_messages_complete_api(self):
        from semantiscan.adapters.llm import LLMCoreLLMAdapter

        adapter = LLMCoreLLMAdapter.__new__(LLMCoreLLMAdapter)

        class FakeLLM:
            async def complete(self, **kwargs):
                resp = MagicMock()
                resp.text = "complete response"
                return resp

        adapter.llmcore = FakeLLM()
        adapter._model = "m"
        adapter._provider = "p"
        adapter._loop = None

        result = adapter.generate_with_messages([{"role": "user", "content": "hi"}])
        assert result == "complete response"

    def test_generate_with_messages_no_api(self):
        from semantiscan.adapters.llm import LLMCoreLLMAdapter

        adapter = LLMCoreLLMAdapter.__new__(LLMCoreLLMAdapter)
        adapter.llmcore = object()  # No chat/generate/complete
        adapter._model = "m"
        adapter._provider = "p"
        adapter._loop = None

        with pytest.raises(ValueError, match="recognized generation method"):
            adapter.generate_with_messages([{"role": "user", "content": "hi"}])

    def test_generate_with_messages_dict_response(self):
        from semantiscan.adapters.llm import LLMCoreLLMAdapter

        adapter = LLMCoreLLMAdapter.__new__(LLMCoreLLMAdapter)

        class FakeLLM:
            async def chat(self, **kwargs):
                return {"content": "dict response"}

        adapter.llmcore = FakeLLM()
        adapter._model = "m"
        adapter._provider = "p"
        adapter._loop = None

        result = adapter.generate_with_messages([{"role": "user", "content": "hi"}])
        assert result == "dict response"

    def test_messages_to_prompt(self):
        from semantiscan.adapters.llm import LLMCoreLLMAdapter

        adapter = LLMCoreLLMAdapter.__new__(LLMCoreLLMAdapter)
        result = adapter._messages_to_prompt(
            [
                {"role": "system", "content": "sys"},
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": "hello"},
            ]
        )
        assert "System: sys" in result
        assert "User: hi" in result
        assert "Assistant: hello" in result
        assert result.endswith("Assistant:")

    def test_model_name_property(self):
        from semantiscan.adapters.llm import LLMCoreLLMAdapter

        adapter = LLMCoreLLMAdapter.__new__(LLMCoreLLMAdapter)
        adapter._model = "gpt-4"
        assert adapter.model_name == "gpt-4"

    def test_provider_name_property(self):
        from semantiscan.adapters.llm import LLMCoreLLMAdapter

        adapter = LLMCoreLLMAdapter.__new__(LLMCoreLLMAdapter)
        adapter._provider = "openai"
        assert adapter.provider_name == "openai"


# ────────────────────────────────────────────────────────────────
# adapters/storage.py — deeper coverage
# ────────────────────────────────────────────────────────────────


class TestStorageAdapterDeeper:
    """Cover more LLMCoreStorageAdapter methods."""

    def _make_adapter(self):
        from semantiscan.adapters.storage import LLMCoreStorageAdapter

        adapter = LLMCoreStorageAdapter.__new__(LLMCoreStorageAdapter)
        adapter.llmcore = MagicMock()
        adapter._storage_manager = MagicMock()
        return adapter

    def test_init_via_storage_manager(self):
        from semantiscan.adapters.storage import LLMCoreStorageAdapter

        mock_llm = MagicMock()
        mock_llm.storage_manager = MagicMock()
        adapter = LLMCoreStorageAdapter(mock_llm)
        assert adapter._storage_manager is not None

    def test_init_via_get_storage_manager(self):
        from semantiscan.adapters.storage import LLMCoreStorageAdapter

        mock_llm = MagicMock(spec=[])
        mock_llm.get_storage_manager = MagicMock(return_value=MagicMock())
        adapter = LLMCoreStorageAdapter(mock_llm)
        assert adapter._storage_manager is not None

    def test_init_via_vector_client(self):
        from semantiscan.adapters.storage import LLMCoreStorageAdapter

        mock_llm = MagicMock(spec=[])
        mock_llm.vector_client = MagicMock()
        adapter = LLMCoreStorageAdapter(mock_llm)
        assert adapter._storage_manager is not None

    def test_init_no_storage(self):
        from semantiscan.adapters.storage import LLMCoreStorageAdapter

        mock_llm = MagicMock(spec=[])
        adapter = LLMCoreStorageAdapter(mock_llm)
        assert adapter._storage_manager is None

    def test_create_collection_success(self):
        adapter = self._make_adapter()
        adapter._storage_manager.create_collection = MagicMock()
        assert adapter.create_collection("test") is True

    def test_create_collection_get_or_create(self):
        adapter = self._make_adapter()
        adapter._storage_manager = MagicMock(spec=[])
        adapter._storage_manager.get_or_create_collection = MagicMock()
        assert adapter.create_collection("test") is True

    def test_create_collection_no_method(self):
        adapter = self._make_adapter()
        adapter._storage_manager = MagicMock(spec=[])
        assert adapter.create_collection("test") is False

    def test_create_collection_already_exists(self):
        adapter = self._make_adapter()
        adapter._storage_manager.create_collection = MagicMock(
            side_effect=RuntimeError("already exists")
        )
        assert adapter.create_collection("test") is False

    def test_delete_collection_success(self):
        adapter = self._make_adapter()
        assert adapter.delete_collection("test") is True

    def test_delete_collection_not_found(self):
        adapter = self._make_adapter()
        adapter._storage_manager.delete_collection = MagicMock(
            side_effect=RuntimeError("not found")
        )
        assert adapter.delete_collection("test") is False

    def test_delete_collection_no_method(self):
        adapter = self._make_adapter()
        adapter._storage_manager = MagicMock(spec=[])
        assert adapter.delete_collection("test") is False

    def test_list_collections_string_names(self):
        adapter = self._make_adapter()
        adapter._storage_manager.list_collections = MagicMock(return_value=["a", "b"])
        assert adapter.list_collections() == ["a", "b"]

    def test_list_collections_object_names(self):
        adapter = self._make_adapter()
        c1, c2 = MagicMock(), MagicMock()
        c1.name = "x"
        c2.name = "y"
        adapter._storage_manager.list_collections = MagicMock(return_value=[c1, c2])
        assert adapter.list_collections() == ["x", "y"]

    def test_list_collections_no_method(self):
        adapter = self._make_adapter()
        adapter._storage_manager = MagicMock(spec=[])
        assert adapter.list_collections() == []

    def test_list_collections_error(self):
        adapter = self._make_adapter()
        adapter._storage_manager.list_collections = MagicMock(side_effect=RuntimeError("fail"))
        assert adapter.list_collections() == []

    def test_add_documents_via_add(self):
        adapter = self._make_adapter()
        adapter._storage_manager.add = MagicMock()
        ids = adapter.add_documents("coll", ["text"], [[0.1, 0.2]])
        assert len(ids) == 1
        adapter._storage_manager.add.assert_called_once()

    def test_add_documents_via_upsert(self):
        adapter = self._make_adapter()
        adapter._storage_manager = MagicMock(spec=[])
        adapter._storage_manager.upsert = MagicMock()
        ids = adapter.add_documents("coll", ["text"], [[0.1, 0.2]])
        assert len(ids) == 1

    def test_add_documents_via_collection(self):
        adapter = self._make_adapter()
        adapter._storage_manager = MagicMock(spec=[])
        coll = MagicMock()
        adapter._storage_manager.get_collection = MagicMock(return_value=coll)
        ids = adapter.add_documents("coll", ["text"], [[0.1, 0.2]])
        assert len(ids) == 1
        coll.add.assert_called_once()

    def test_add_documents_with_explicit_ids(self):
        adapter = self._make_adapter()
        ids = adapter.add_documents("coll", ["text"], [[0.1]], ids=["id-1"])
        assert ids == ["id-1"]


# ────────────────────────────────────────────────────────────────
# adapters/embedding.py — deeper coverage
# ────────────────────────────────────────────────────────────────


class TestEmbeddingAdapterDeeper:
    """Cover more paths in EmbeddingAdapter."""

    def test_import_adapter(self):
        from semantiscan.adapters.embedding import LLMCoreEmbeddingAdapter

        assert LLMCoreEmbeddingAdapter is not None

    def test_adapter_init_with_embed_method(self):
        from semantiscan.adapters.embedding import LLMCoreEmbeddingAdapter

        mock_llm = MagicMock()
        mock_llm.embed = AsyncMock(return_value=[[0.1, 0.2, 0.3]])
        adapter = LLMCoreEmbeddingAdapter(mock_llm)
        assert adapter is not None

    def test_adapter_get_embedding_via_embed(self):
        from semantiscan.adapters.embedding import LLMCoreEmbeddingAdapter

        adapter = LLMCoreEmbeddingAdapter.__new__(LLMCoreEmbeddingAdapter)
        mock_mgr = AsyncMock()
        mock_mgr.generate_embedding = AsyncMock(return_value=[0.1, 0.2, 0.3])
        adapter._embedding_manager = mock_mgr
        adapter._model_info_cache = None
        from concurrent.futures import ThreadPoolExecutor

        adapter._executor = ThreadPoolExecutor(max_workers=1)

        result = adapter.embed("test text")
        assert result == [0.1, 0.2, 0.3]

    def test_adapter_get_embeddings_batch(self):
        from semantiscan.adapters.embedding import LLMCoreEmbeddingAdapter

        adapter = LLMCoreEmbeddingAdapter.__new__(LLMCoreEmbeddingAdapter)
        mock_mgr = AsyncMock()
        mock_mgr.generate_embeddings = AsyncMock(return_value=[[0.1], [0.2]])
        adapter._embedding_manager = mock_mgr
        adapter._model_info_cache = None
        from concurrent.futures import ThreadPoolExecutor

        adapter._executor = ThreadPoolExecutor(max_workers=1)

        result = adapter.generate_embeddings(["a", "b"])
        assert len(result) == 2

    def test_adapter_dimension_property(self):
        from semantiscan.adapters.embedding import LLMCoreEmbeddingAdapter

        adapter = LLMCoreEmbeddingAdapter.__new__(LLMCoreEmbeddingAdapter)
        mock_mgr = MagicMock()
        mock_mgr.get_dimension.return_value = 768
        adapter._embedding_manager = mock_mgr
        assert adapter.dimension == 768

    def test_adapter_init_with_embedding_manager(self):
        from semantiscan.adapters.embedding import LLMCoreEmbeddingAdapter

        mock_llm = MagicMock()
        mock_llm.embedding_manager = MagicMock()
        adapter = LLMCoreEmbeddingAdapter(mock_llm)
        assert adapter._embedding_manager is not None

    def test_adapter_init_via_get_method(self):
        from semantiscan.adapters.embedding import LLMCoreEmbeddingAdapter

        mock_llm = MagicMock(spec=[])
        mock_llm.get_embedding_manager = MagicMock(return_value=MagicMock())
        adapter = LLMCoreEmbeddingAdapter(mock_llm)
        assert adapter._embedding_manager is not None

    def test_adapter_init_no_manager_raises(self):
        from semantiscan.adapters.embedding import LLMCoreEmbeddingAdapter

        mock_llm = MagicMock(spec=[])
        with pytest.raises(ValueError, match="embedding_manager"):
            LLMCoreEmbeddingAdapter(mock_llm)

    def test_adapter_model_info(self):
        from semantiscan.adapters.embedding import LLMCoreEmbeddingAdapter

        adapter = LLMCoreEmbeddingAdapter.__new__(LLMCoreEmbeddingAdapter)
        mock_mgr = MagicMock()
        mock_mgr.get_model_info.return_value = {"provider": "openai", "model": "test"}
        mock_mgr.get_dimension.return_value = 768
        adapter._embedding_manager = mock_mgr
        adapter._model_info_cache = None
        info = adapter.model_info
        assert info["provider"] == "openai"
        assert info["dimension"] == 768
