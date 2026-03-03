# tests/unit/test_tools/test_agent_memory_tools.py
"""
Tests for agent memory tool definitions and execution dispatch (§132).

Verifies:
- AGENT_MEMORY_TOOLS catalogue matches spec §132.3
- AGENT_ALL_TOOLS = AGENT_RAG_TOOLS + AGENT_MEMORY_TOOLS
- OpenAI/Anthropic format conversion for memory tools
- execute_tool dispatch for memory_search, memory_store, memory_link, memory_forget
- Graceful error handling when MemoryService is not configured

References:
    - Spec §132.3: Extended Tool Definitions
    - Spec §132.4: Tool Execution Extension
    - Task P8-06: Agent RAG tools
"""

from __future__ import annotations

import json
from unittest.mock import AsyncMock

import pytest

from semantiscan.tools.rag_tools import (
    AGENT_ALL_TOOLS,
    AGENT_MEMORY_TOOLS,
    AGENT_RAG_TOOLS,
    ToolDefinition,
    ToolExecutionResult,
    execute_tool,
    get_anthropic_all_tools,
    get_anthropic_tools,
    get_openai_all_tools,
    get_openai_tools,
)

# =============================================================================
# MEMORY TOOL DEFINITIONS (§132.3)
# =============================================================================


class TestMemoryToolDefinitions:
    """Verify the memory tool catalogue matches spec §132.3."""

    def test_memory_tools_defined(self):
        """All spec-required memory tools are defined."""
        names = {t.name for t in AGENT_MEMORY_TOOLS}
        expected = {"memory_search", "memory_store", "memory_link", "memory_forget"}
        assert names == expected

    def test_memory_tool_count(self):
        """Exactly 4 memory tools defined."""
        assert len(AGENT_MEMORY_TOOLS) == 4

    def test_all_tools_is_union(self):
        """AGENT_ALL_TOOLS = RAG + MEMORY."""
        assert len(AGENT_ALL_TOOLS) == len(AGENT_RAG_TOOLS) + len(AGENT_MEMORY_TOOLS)
        all_names = {t.name for t in AGENT_ALL_TOOLS}
        rag_names = {t.name for t in AGENT_RAG_TOOLS}
        mem_names = {t.name for t in AGENT_MEMORY_TOOLS}
        assert all_names == rag_names | mem_names

    def test_memory_tools_are_frozen(self):
        """All memory tool definitions are immutable."""
        for tool in AGENT_MEMORY_TOOLS:
            with pytest.raises(AttributeError):
                tool.name = "hacked"  # type: ignore[misc]


class TestMemorySearchToolSchema:
    """Verify memory_search tool parameters."""

    @pytest.fixture
    def tool(self):
        return next(t for t in AGENT_MEMORY_TOOLS if t.name == "memory_search")

    def test_has_query_param(self, tool):
        params = {p.name: p for p in tool.parameters}
        assert "query" in params
        assert params["query"].required is True
        assert params["query"].type == "string"

    def test_has_optional_kinds(self, tool):
        params = {p.name: p for p in tool.parameters}
        assert "kinds" in params
        assert params["kinds"].required is False

    def test_has_optional_tiers(self, tool):
        params = {p.name: p for p in tool.parameters}
        assert "tiers" in params
        assert params["tiers"].required is False

    def test_has_optional_limit(self, tool):
        params = {p.name: p for p in tool.parameters}
        assert "limit" in params
        assert params["limit"].required is False
        assert params["limit"].default == 10


class TestMemoryStoreToolSchema:
    """Verify memory_store tool parameters."""

    @pytest.fixture
    def tool(self):
        return next(t for t in AGENT_MEMORY_TOOLS if t.name == "memory_store")

    def test_has_content_param(self, tool):
        params = {p.name: p for p in tool.parameters}
        assert "content" in params
        assert params["content"].required is True

    def test_has_kind_with_enum(self, tool):
        params = {p.name: p for p in tool.parameters}
        assert "kind" in params
        assert params["kind"].required is False
        assert params["kind"].enum == ["ephemeral", "short_term", "long_term"]

    def test_has_tier_with_enum(self, tool):
        params = {p.name: p for p in tool.parameters}
        assert "tier" in params
        assert params["tier"].required is False
        assert params["tier"].enum == ["core", "episodic", "semantic"]

    def test_has_importance(self, tool):
        params = {p.name: p for p in tool.parameters}
        assert "importance" in params
        assert params["importance"].type == "number"

    def test_has_tags(self, tool):
        params = {p.name: p for p in tool.parameters}
        assert "tags" in params
        assert params["tags"].required is False


class TestMemoryLinkToolSchema:
    """Verify memory_link tool parameters."""

    @pytest.fixture
    def tool(self):
        return next(t for t in AGENT_MEMORY_TOOLS if t.name == "memory_link")

    def test_has_required_ids(self, tool):
        params = {p.name: p for p in tool.parameters}
        assert params["src_id"].required is True
        assert params["dst_id"].required is True

    def test_has_rel_type_enum(self, tool):
        params = {p.name: p for p in tool.parameters}
        assert params["rel_type"].required is True
        assert "SUPPORTS" in params["rel_type"].enum
        assert "CONTRADICTS" in params["rel_type"].enum

    def test_has_optional_confidence(self, tool):
        params = {p.name: p for p in tool.parameters}
        assert params["confidence"].required is False
        assert params["confidence"].default == 0.8


class TestMemoryForgetToolSchema:
    """Verify memory_forget tool parameters."""

    @pytest.fixture
    def tool(self):
        return next(t for t in AGENT_MEMORY_TOOLS if t.name == "memory_forget")

    def test_has_entity_id(self, tool):
        params = {p.name: p for p in tool.parameters}
        assert params["entity_id"].required is True

    def test_has_optional_hard(self, tool):
        params = {p.name: p for p in tool.parameters}
        assert params["hard"].required is False
        assert params["hard"].default is False


# =============================================================================
# FORMAT CONVERTERS — OpenAI & Anthropic (§132.3)
# =============================================================================


class TestAllToolsFormatConverters:
    """Verify format converters include memory tools."""

    def test_openai_rag_only_count(self):
        """get_openai_tools() returns only RAG tools (backward compat)."""
        tools = get_openai_tools()
        assert len(tools) == len(AGENT_RAG_TOOLS)

    def test_openai_all_tools_count(self):
        """get_openai_all_tools() returns RAG + memory tools."""
        tools = get_openai_all_tools()
        assert len(tools) == len(AGENT_ALL_TOOLS)

    def test_anthropic_rag_only_count(self):
        """get_anthropic_tools() returns only RAG tools (backward compat)."""
        tools = get_anthropic_tools()
        assert len(tools) == len(AGENT_RAG_TOOLS)

    def test_anthropic_all_tools_count(self):
        """get_anthropic_all_tools() returns RAG + memory tools."""
        tools = get_anthropic_all_tools()
        assert len(tools) == len(AGENT_ALL_TOOLS)

    def test_openai_all_tools_structure(self):
        """All-tools OpenAI schema has correct structure."""
        tools = get_openai_all_tools()
        for tool in tools:
            assert tool["type"] == "function"
            func = tool["function"]
            assert "name" in func
            assert "description" in func
            assert "parameters" in func

    def test_anthropic_all_tools_structure(self):
        """All-tools Anthropic schema has correct structure."""
        tools = get_anthropic_all_tools()
        for tool in tools:
            assert "name" in tool
            assert "description" in tool
            assert "input_schema" in tool

    def test_memory_tools_in_openai_all(self):
        """Memory tool names appear in OpenAI all-tools output."""
        tools = get_openai_all_tools()
        names = {t["function"]["name"] for t in tools}
        assert "memory_search" in names
        assert "memory_store" in names
        assert "memory_link" in names
        assert "memory_forget" in names

    def test_memory_tools_not_in_openai_rag_only(self):
        """Memory tools do NOT appear in legacy get_openai_tools()."""
        tools = get_openai_tools()
        names = {t["function"]["name"] for t in tools}
        assert "memory_search" not in names

    def test_all_tools_json_serializable(self):
        """All-tools schemas are JSON-serializable."""
        assert json.dumps(get_openai_all_tools())
        assert json.dumps(get_anthropic_all_tools())


# =============================================================================
# TOOL EXECUTION — Memory tools (§132.4)
# =============================================================================


class _MockMemoryService:
    """Minimal mock MemoryService for execute_tool tests."""

    def __init__(self):
        self.search = AsyncMock()
        self.add = AsyncMock()
        self.link = AsyncMock()
        self.forget = AsyncMock()


@pytest.fixture
def mock_memory_service():
    """Create a mock MemoryService."""
    return _MockMemoryService()


@pytest.fixture
def mock_storage():
    """InMemoryVectorStore for tool dispatch."""
    from semantiscan.adapters.standalone import InMemoryVectorStore

    return InMemoryVectorStore()


class TestMemoryToolExecution:
    """Verify execute_tool dispatches memory tools correctly."""

    @pytest.mark.asyncio
    async def test_memory_search_requires_service(self, mock_storage):
        """memory_search fails gracefully when MemoryService is None."""
        result = await execute_tool(
            "memory_search",
            {"query": "test"},
            storage=mock_storage,
            memory_service=None,
        )
        assert result.success is False
        assert "MemoryService" in result.error

    @pytest.mark.asyncio
    async def test_memory_search_dispatches(self, mock_storage, mock_memory_service):
        """memory_search delegates to MemoryService.search()."""
        from semantiscan.memory.models import MemoryQuery, MemorySearchResponse

        mock_memory_service.search.return_value = MemorySearchResponse(
            results=[],
            query=MemoryQuery(text="auth patterns"),
            total_candidates=0,
        )

        result = await execute_tool(
            "memory_search",
            {"query": "auth patterns", "limit": 5},
            storage=mock_storage,
            memory_service=mock_memory_service,
        )
        assert result.success is True
        data = json.loads(result.output)
        assert data["count"] == 0
        assert data["memories"] == []
        mock_memory_service.search.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_memory_store_requires_service(self, mock_storage):
        """memory_store fails gracefully when MemoryService is None."""
        result = await execute_tool(
            "memory_store",
            {"content": "test memory"},
            storage=mock_storage,
            memory_service=None,
        )
        assert result.success is False
        assert "MemoryService" in result.error

    @pytest.mark.asyncio
    async def test_memory_store_dispatches(self, mock_storage, mock_memory_service):
        """memory_store delegates to MemoryService.add()."""
        from semantiscan.memory.models import MemoryItem, MemoryKind, MemoryTier

        stored_item = MemoryItem(
            text="User prefers Python",
            kind=MemoryKind.LONG_TERM,
            tier=MemoryTier.CORE,
            importance=0.8,
        )
        mock_memory_service.add.return_value = stored_item

        result = await execute_tool(
            "memory_store",
            {
                "content": "User prefers Python",
                "kind": "long_term",
                "tier": "core",
                "importance": 0.8,
            },
            storage=mock_storage,
            memory_service=mock_memory_service,
        )
        assert result.success is True
        data = json.loads(result.output)
        assert data["text"] == "User prefers Python"
        assert data["tier"] == "core"
        assert data["kind"] == "long_term"
        assert data["importance"] == 0.8
        mock_memory_service.add.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_memory_store_defaults(self, mock_storage, mock_memory_service):
        """memory_store uses correct defaults for optional params."""
        from semantiscan.memory.models import MemoryItem, MemoryKind, MemoryTier

        stored_item = MemoryItem(
            text="A note",
            kind=MemoryKind.LONG_TERM,
            tier=MemoryTier.EPISODIC,
            importance=0.5,
        )
        mock_memory_service.add.return_value = stored_item

        result = await execute_tool(
            "memory_store",
            {"content": "A note"},
            storage=mock_storage,
            memory_service=mock_memory_service,
        )
        assert result.success is True
        # Verify defaults were applied in the MemoryItem construction
        call_args = mock_memory_service.add.call_args[0][0]
        assert call_args.kind.value == "long_term"
        assert call_args.tier.value == "episodic"
        assert call_args.importance == 0.5

    @pytest.mark.asyncio
    async def test_memory_link_requires_service(self, mock_storage):
        """memory_link fails gracefully when MemoryService is None."""
        result = await execute_tool(
            "memory_link",
            {"src_id": "a", "dst_id": "b", "rel_type": "SUPPORTS"},
            storage=mock_storage,
            memory_service=None,
        )
        assert result.success is False
        assert "MemoryService" in result.error

    @pytest.mark.asyncio
    async def test_memory_link_dispatches(self, mock_storage, mock_memory_service):
        """memory_link delegates to MemoryService.link()."""
        mock_memory_service.link.return_value = "edge-123"

        result = await execute_tool(
            "memory_link",
            {
                "src_id": "mem-a",
                "dst_id": "mem-b",
                "rel_type": "SUPPORTS",
                "confidence": 0.9,
            },
            storage=mock_storage,
            memory_service=mock_memory_service,
        )
        assert result.success is True
        data = json.loads(result.output)
        assert data["edge_id"] == "edge-123"
        assert data["rel_type"] == "SUPPORTS"
        mock_memory_service.link.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_memory_forget_requires_service(self, mock_storage):
        """memory_forget fails gracefully when MemoryService is None."""
        result = await execute_tool(
            "memory_forget",
            {"entity_id": "mem-123"},
            storage=mock_storage,
            memory_service=None,
        )
        assert result.success is False
        assert "MemoryService" in result.error

    @pytest.mark.asyncio
    async def test_memory_forget_dispatches(self, mock_storage, mock_memory_service):
        """memory_forget delegates to MemoryService.forget()."""
        mock_memory_service.forget.return_value = True

        result = await execute_tool(
            "memory_forget",
            {"entity_id": "mem-123", "hard": True},
            storage=mock_storage,
            memory_service=mock_memory_service,
        )
        assert result.success is True
        data = json.loads(result.output)
        assert data["forgotten"] is True
        assert data["hard"] is True
        mock_memory_service.forget.assert_awaited_once_with("mem-123", hard=True)

    @pytest.mark.asyncio
    async def test_memory_forget_soft_delete_default(self, mock_storage, mock_memory_service):
        """memory_forget defaults to soft delete (hard=False)."""
        mock_memory_service.forget.return_value = True

        result = await execute_tool(
            "memory_forget",
            {"entity_id": "mem-456"},
            storage=mock_storage,
            memory_service=mock_memory_service,
        )
        assert result.success is True
        data = json.loads(result.output)
        assert data["hard"] is False
        mock_memory_service.forget.assert_awaited_once_with("mem-456", hard=False)


class TestBackwardCompatibility:
    """Verify memory tools don't break existing RAG tool dispatch."""

    @pytest.mark.asyncio
    async def test_rag_tools_still_work_without_memory(self, mock_storage):
        """RAG tools work when memory_service is not provided."""
        result = await execute_tool(
            "rag_collections",
            {},
            storage=mock_storage,
        )
        assert result.success is True

    @pytest.mark.asyncio
    async def test_unknown_tool_still_returns_error(self, mock_storage):
        """Unknown tool names still return clear error."""
        result = await execute_tool(
            "nonexistent",
            {},
            storage=mock_storage,
        )
        assert result.success is False
        assert "Unknown tool" in result.error

    def test_package_imports_include_new_symbols(self):
        """Package __init__.py exports all new symbols."""
        from semantiscan.tools import (
            AGENT_ALL_TOOLS,
            AGENT_MEMORY_TOOLS,
            get_anthropic_all_tools,
            get_openai_all_tools,
        )

        assert len(AGENT_MEMORY_TOOLS) == 4
        assert len(AGENT_ALL_TOOLS) == 9  # 5 RAG + 4 memory
        assert callable(get_openai_all_tools)
        assert callable(get_anthropic_all_tools)

    def test_original_exports_unchanged(self):
        """Original package exports are still present and correct."""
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
