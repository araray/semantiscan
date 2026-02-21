# tests/unit/test_tools/test_rag_tools.py
"""
Tests for agent RAG tool definitions and execution dispatch (§53).

References:
    - SEMANTISCAN_SPECIFICATION.md Section 53 (Agent RAG Tools)
"""

from __future__ import annotations

import json

import pytest

from semantiscan.tools.rag_tools import (
    AGENT_RAG_TOOLS,
    ToolDefinition,
    ToolExecutionResult,
    ToolParameter,
    execute_tool,
    get_anthropic_tools,
    get_openai_tools,
)

# =============================================================================
# TOOL DEFINITION SCHEMA TESTS
# =============================================================================


class TestToolDefinitions:
    """Verify the tool catalogue matches spec §53."""

    def test_all_tools_defined(self):
        """All spec-required tools are defined."""
        tool_names = {t.name for t in AGENT_RAG_TOOLS}
        expected = {"rag_search", "rag_ask", "rag_ingest", "rag_collections", "rag_status"}
        assert tool_names == expected

    def test_tool_definitions_are_frozen(self):
        """ToolDefinition instances are immutable."""
        tool = AGENT_RAG_TOOLS[0]
        with pytest.raises(AttributeError):
            tool.name = "hacked"  # type: ignore[misc]

    def test_rag_search_parameters(self):
        """rag_search has the correct parameters."""
        tool = next(t for t in AGENT_RAG_TOOLS if t.name == "rag_search")
        param_names = [p.name for p in tool.parameters]
        assert "query" in param_names
        assert "collection" in param_names
        assert "top_k" in param_names
        assert "strategy" in param_names

    def test_rag_collections_no_params(self):
        """rag_collections has no parameters."""
        tool = next(t for t in AGENT_RAG_TOOLS if t.name == "rag_collections")
        assert len(tool.parameters) == 0

    def test_required_optional_flags(self):
        """Required/optional flags are correct on rag_search."""
        tool = next(t for t in AGENT_RAG_TOOLS if t.name == "rag_search")
        params = {p.name: p for p in tool.parameters}
        assert params["query"].required is True
        assert params["collection"].required is True
        assert params["top_k"].required is False
        assert params["strategy"].required is False


# =============================================================================
# OPENAI FORMAT CONVERSION
# =============================================================================


class TestOpenAIFormat:
    """Verify OpenAI function-calling schema generation."""

    def test_all_tools_convert(self):
        """All tools convert without error."""
        tools = get_openai_tools()
        assert len(tools) == len(AGENT_RAG_TOOLS)

    def test_openai_schema_structure(self):
        """Each converted tool has the correct top-level structure."""
        tools = get_openai_tools()
        for tool in tools:
            assert tool["type"] == "function"
            func = tool["function"]
            assert "name" in func
            assert "description" in func
            assert "parameters" in func
            assert func["parameters"]["type"] == "object"

    def test_required_params_listed(self):
        """Required parameters appear in the 'required' list."""
        tools = get_openai_tools()
        search_tool = next(t for t in tools if t["function"]["name"] == "rag_search")
        schema = search_tool["function"]["parameters"]
        assert "query" in schema["required"]
        assert "collection" in schema["required"]
        # Optional params should not be in required
        assert "top_k" not in schema.get("required", [])

    def test_enum_preserved(self):
        """Enum values are preserved in the schema."""
        tools = get_openai_tools()
        search_tool = next(t for t in tools if t["function"]["name"] == "rag_search")
        strategy_prop = search_tool["function"]["parameters"]["properties"]["strategy"]
        assert "enum" in strategy_prop
        assert "vector" in strategy_prop["enum"]
        assert "hybrid" in strategy_prop["enum"]

    def test_serializable_to_json(self):
        """OpenAI schema is JSON-serializable."""
        tools = get_openai_tools()
        dumped = json.dumps(tools)
        assert len(dumped) > 0


# =============================================================================
# ANTHROPIC FORMAT CONVERSION
# =============================================================================


class TestAnthropicFormat:
    """Verify Anthropic tool-use schema generation."""

    def test_all_tools_convert(self):
        """All tools convert without error."""
        tools = get_anthropic_tools()
        assert len(tools) == len(AGENT_RAG_TOOLS)

    def test_anthropic_schema_structure(self):
        """Each converted tool has the Anthropic structure."""
        tools = get_anthropic_tools()
        for tool in tools:
            assert "name" in tool
            assert "description" in tool
            assert "input_schema" in tool
            assert tool["input_schema"]["type"] == "object"

    def test_serializable_to_json(self):
        """Anthropic schema is JSON-serializable."""
        tools = get_anthropic_tools()
        dumped = json.dumps(tools)
        assert len(dumped) > 0


# =============================================================================
# TOOL EXECUTION DISPATCH
# =============================================================================


class TestToolExecution:
    """Verify execute_tool dispatches to the correct API functions."""

    @pytest.fixture
    def mock_storage(self):
        """Create an InMemoryVectorStore for tests."""
        from semantiscan.adapters.standalone import InMemoryVectorStore

        return InMemoryVectorStore()

    @pytest.fixture
    def mock_embedder(self):
        """Create a SimpleEmbedder for tests."""
        from semantiscan.adapters.standalone import SimpleEmbedder

        return SimpleEmbedder(dim=8)

    @pytest.mark.asyncio
    async def test_rag_collections_empty(self, mock_storage):
        """rag_collections returns empty list on fresh storage."""
        result = await execute_tool("rag_collections", {}, storage=mock_storage)
        assert result.success is True
        data = json.loads(result.output)
        assert data["collections"] == []

    @pytest.mark.asyncio
    async def test_rag_collections_with_data(self, mock_storage):
        """rag_collections returns created collections."""
        await mock_storage.create_collection("test-coll")
        result = await execute_tool("rag_collections", {}, storage=mock_storage)
        assert result.success is True
        data = json.loads(result.output)
        assert "test-coll" in data["collections"]

    @pytest.mark.asyncio
    async def test_rag_status(self, mock_storage):
        """rag_status returns collection info including embedding model fields."""
        await mock_storage.create_collection("my-proj")
        result = await execute_tool(
            "rag_status",
            {"collection": "my-proj"},
            storage=mock_storage,
        )
        assert result.success is True
        data = json.loads(result.output)
        assert data["name"] == "my-proj"
        assert data["count"] == 0
        # Embedding model fields present (None when storage doesn't provide them)
        assert "embedding_model" in data
        assert "embedding_model_provider" in data

    @pytest.mark.asyncio
    async def test_rag_search_requires_embedder(self, mock_storage):
        """rag_search fails gracefully when embedder is None."""
        result = await execute_tool(
            "rag_search",
            {"query": "test", "collection": "proj"},
            storage=mock_storage,
            embedder=None,
        )
        assert result.success is False
        assert "embedder" in result.error

    @pytest.mark.asyncio
    async def test_rag_ask_requires_llm(self, mock_storage, mock_embedder):
        """rag_ask fails gracefully when llm is None."""
        result = await execute_tool(
            "rag_ask",
            {"question": "test?", "collection": "proj"},
            storage=mock_storage,
            embedder=mock_embedder,
            llm=None,
        )
        assert result.success is False
        assert "llm" in result.error

    @pytest.mark.asyncio
    async def test_rag_search_empty_collection(self, mock_storage, mock_embedder):
        """rag_search returns empty results for an empty collection."""
        await mock_storage.create_collection("empty")
        result = await execute_tool(
            "rag_search",
            {"query": "hello", "collection": "empty"},
            storage=mock_storage,
            embedder=mock_embedder,
        )
        assert result.success is True
        data = json.loads(result.output)
        assert data["count"] == 0

    @pytest.mark.asyncio
    async def test_unknown_tool(self, mock_storage):
        """Unknown tool names return a clear error."""
        result = await execute_tool("nonexistent_tool", {}, storage=mock_storage)
        assert result.success is False
        assert "Unknown tool" in result.error

    def test_tool_execution_result_dataclass(self):
        """ToolExecutionResult has expected fields."""
        r = ToolExecutionResult(tool_name="test", success=True, output='{"ok": true}')
        assert r.tool_name == "test"
        assert r.success is True
        assert r.error is None


# =============================================================================
# TOOL PARAMETER UNIT TESTS
# =============================================================================


class TestToolParameter:
    """Unit tests for ToolParameter."""

    def test_defaults(self):
        """Default values are correct."""
        p = ToolParameter(name="x", type="string", description="test")
        assert p.required is True
        assert p.default is None
        assert p.enum is None

    def test_frozen(self):
        """ToolParameter is immutable."""
        p = ToolParameter(name="x", type="string", description="test")
        with pytest.raises(AttributeError):
            p.name = "y"  # type: ignore[misc]


class TestToolsPackageImports:
    """Verify tools/__init__.py exports work."""

    def test_import_from_package(self):
        """All public symbols importable from semantiscan.tools."""
        from semantiscan.tools import (
            AGENT_RAG_TOOLS,
            ToolDefinition,
            ToolExecutionResult,
            ToolParameter,
            execute_tool,
            get_anthropic_tools,
            get_openai_tools,
        )

        assert len(AGENT_RAG_TOOLS) == 5
        assert callable(execute_tool)
        assert callable(get_openai_tools)
        assert callable(get_anthropic_tools)
