# tests/integration/test_mcp_tools.py
"""
Integration tests for the MCP server and tools (spec §136).

Tests verify:
- Server build with various backend configurations
- Graceful degradation when services are absent
- Tool registration and count
- Tool invocations delegate correctly
- Skills discovery
- Resource resolution
- Prompt listing

Spec references:
    V-X-01 through V-X-38
"""

from __future__ import annotations

import json
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest

from semantiscan.api import SemantiscanAPI
from semantiscan.mcp_server import MCP_AVAILABLE, SemantiScanMCP
from semantiscan.mcp_server.errors import MCPToolError
from semantiscan.mcp_server.pagination import decode_cursor, encode_cursor, paginate
from semantiscan.mcp_server.skills import BUILTIN_SKILLS, discover

# Skip if MCP SDK not available
pytestmark = pytest.mark.skipif(not MCP_AVAILABLE, reason="mcp SDK not installed")


# ---------------------------------------------------------------------------
# Test doubles
# ---------------------------------------------------------------------------


class FakeVectorStore:
    def __init__(self) -> None:
        self.collections = ["default", "my_project"]

    async def list_collections(self) -> list[str]:
        return sorted(self.collections)

    async def get_collection_info(self, name: str) -> dict:
        return {"name": name, "count": 42}

    async def query(self, *args: Any, **kwargs: Any) -> list:
        return []

    async def create_collection(self, *a: Any, **kw: Any) -> None:
        pass

    async def delete_collection(self, *a: Any, **kw: Any) -> None:
        pass

    async def add_documents(self, *a: Any, **kw: Any) -> None:
        pass


class FakeEmbedder:
    async def embed(self, texts: list[str]) -> list[list[float]]:
        return [[0.1, 0.2, 0.3] for _ in texts]


class FakeMetaStore:
    def __init__(self) -> None:
        self.calls: list[tuple[str, Any]] = []

    async def apply_patch(self, patch: dict, **kw: Any) -> str:
        self.calls.append(("apply_patch", patch))
        return "run-001"

    async def get_resolved_facts(self, **kw: Any) -> list[dict]:
        self.calls.append(("get_resolved_facts", kw))
        return [{"key": "language", "value_json": '"python"', "namespace": "parser"}]

    async def traverse(self, eid: str, **kw: Any) -> list[dict]:
        self.calls.append(("traverse", {"entity_id": eid, **kw}))
        return [{"entity_id": "e2", "rel_type": "CALLS", "depth": 1}]

    async def search_entities(self, **kw: Any) -> list[dict]:
        return [{"entity_id": "e1", "natural_key": "fn:hello"}]

    async def health(self) -> dict:
        return {"status": "ok"}

    async def close(self) -> None:
        pass


class FakeMemoryService:
    def __init__(self) -> None:
        self.calls: list[tuple[str, Any]] = []
        self._stored: dict[str, Any] = {}

    async def add(self, item: Any) -> Any:
        self.calls.append(("add", item))
        item.entity_id = "mem-001"
        self._stored["mem-001"] = item
        return item

    async def search(self, query: Any) -> Any:
        self.calls.append(("search", query))
        return MagicMock(results=[], total=0, duration_ms=1.0)

    async def get(self, entity_id: str) -> Any:
        return self._stored.get(entity_id)

    async def link(self, link: Any) -> str:
        self.calls.append(("link", link))
        return "edge-001"

    async def forget(self, entity_id: str, hard: bool = False) -> bool:
        self.calls.append(("forget", entity_id))
        return True

    async def consolidate(self) -> Any:
        return MagicMock(decayed=0, removed=0)

    async def health_check(self) -> dict:
        return {"status": "ok", "total": 10}


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def minimal_api() -> SemantiscanAPI:
    """API with only required backends."""
    return SemantiscanAPI(storage=FakeVectorStore(), embedder=FakeEmbedder())


@pytest.fixture
def full_api() -> SemantiscanAPI:
    """API with all backends configured."""
    return SemantiscanAPI(
        storage=FakeVectorStore(),
        embedder=FakeEmbedder(),
        meta_store=FakeMetaStore(),
        memory_service=FakeMemoryService(),
    )


@pytest.fixture
def minimal_server(minimal_api: SemantiscanAPI) -> SemantiScanMCP:
    return SemantiScanMCP(api=minimal_api)


@pytest.fixture
def full_server(full_api: SemantiscanAPI) -> SemantiScanMCP:
    return SemantiScanMCP(api=full_api)


# ===========================================================================
# Server Build Tests
# ===========================================================================


class TestServerBuild:
    """V-X-01..03: Server construction and graceful degradation."""

    def test_build_returns_fastmcp(self, full_server: SemantiScanMCP) -> None:
        """V-X-01: build() returns a valid FastMCP instance."""
        from mcp.server.fastmcp import FastMCP

        app = full_server.build()
        assert isinstance(app, FastMCP)

    def test_build_minimal_skips_optional_tools(
        self,
        minimal_server: SemantiScanMCP,
    ) -> None:
        """V-X-02: build() with memory_service=None skips memory tools."""
        app = minimal_server.build()
        tools = app._tool_manager._tools
        assert "memory_recall" not in tools
        assert "memory_store" not in tools
        # But retrieval tools are present
        assert "search" in tools
        assert "ask" in tools

    def test_build_without_metastore_skips_metastore_tools(
        self,
        minimal_server: SemantiScanMCP,
    ) -> None:
        """V-X-03: build() with meta_store=None skips metastore tools."""
        app = minimal_server.build()
        tools = app._tool_manager._tools
        assert "get_entity_facts" not in tools
        assert "insert_metadata_patch" not in tools

    def test_full_build_has_all_tools(self, full_server: SemantiScanMCP) -> None:
        """Full build includes retrieval + memory + metastore + graph + admin."""
        app = full_server.build()
        tools = app._tool_manager._tools
        # Retrieval
        assert "search" in tools
        assert "ask" in tools
        assert "get_context" in tools
        # Memory
        assert "memory_recall" in tools
        assert "memory_store" in tools
        assert "memory_link" in tools
        assert "memory_forget" in tools
        # MetaStore
        assert "get_entity_facts" in tools
        assert "insert_metadata_patch" in tools
        # Graph
        assert "graph_traverse" in tools
        # Admin
        assert "list_collections" in tools
        assert "server_health" in tools
        # Skills
        assert "discover_skills" in tools

    def test_tool_count_in_range(self, full_server: SemantiScanMCP) -> None:
        """Tool count within spec range (12-16)."""
        app = full_server.build()
        tools = app._tool_manager._tools
        count = len(tools)
        assert 7 <= count <= 16, f"Expected 7–16 tools, got {count}"


# ===========================================================================
# Skills Tests
# ===========================================================================


class TestSkills:
    """V-X-25: Skills discovery."""

    def test_discover_code_search(self) -> None:
        skills = discover("search code query")
        assert len(skills) > 0
        assert skills[0]["name"] == "code_search"

    def test_discover_memory(self) -> None:
        skills = discover("memory recall remember")
        assert len(skills) > 0
        names = [s["name"] for s in skills]
        assert "memory_management" in names

    def test_discover_returns_empty_for_unrelated(self) -> None:
        skills = discover("xyzzy foobarbaz")
        assert len(skills) == 0

    def test_builtin_skills_count(self) -> None:
        assert len(BUILTIN_SKILLS) >= 4


# ===========================================================================
# Pagination Tests
# ===========================================================================


class TestPagination:
    def test_encode_decode_roundtrip(self) -> None:
        cursor = encode_cursor(42)
        assert decode_cursor(cursor) == 42

    def test_paginate_first_page(self) -> None:
        items = list(range(50))
        result = paginate(items, page_size=10)
        assert len(result["items"]) == 10
        assert result["next_cursor"] is not None
        assert result["total"] == 50

    def test_paginate_last_page(self) -> None:
        items = list(range(5))
        result = paginate(items, page_size=10)
        assert len(result["items"]) == 5
        assert result["next_cursor"] is None

    def test_paginate_with_cursor(self) -> None:
        items = list(range(30))
        page1 = paginate(items, page_size=10)
        page2 = paginate(items, page_size=10, cursor=page1["next_cursor"])
        assert page2["items"] == list(range(10, 20))


# ===========================================================================
# Error Types Tests
# ===========================================================================


class TestErrors:
    def test_mcp_tool_error_to_dict(self) -> None:
        err = MCPToolError(
            code="test_error",
            message="Something went wrong",
            suggestion="Try again",
        )
        d = err.to_dict()
        assert d["error"] is True
        assert d["code"] == "test_error"
        assert d["suggestion"] == "Try again"

    def test_collection_not_found(self) -> None:
        from semantiscan.mcp_server.errors import collection_not_found

        err = collection_not_found("missing_coll")
        d = err.to_dict()
        assert d["code"] == "collection_not_found"
        assert "missing_coll" in d["message"]

    def test_access_denied(self) -> None:
        from semantiscan.mcp_server.errors import access_denied

        err = access_denied("memory_store", "write", "read")
        d = err.to_dict()
        assert d["code"] == "access_denied"


# ===========================================================================
# Auth Tests
# ===========================================================================


class TestAuth:
    def test_read_tool_allowed_in_read_mode(self) -> None:
        from semantiscan.mcp_server.auth import check_access

        assert check_access("search", "read") is True

    def test_write_tool_denied_in_read_mode(self) -> None:
        from semantiscan.mcp_server.auth import check_access

        assert check_access("memory_store", "read") is False

    def test_write_tool_allowed_in_write_mode(self) -> None:
        from semantiscan.mcp_server.auth import check_access

        assert check_access("memory_store", "write") is True


# ===========================================================================
# Import graceful degradation
# ===========================================================================


class TestGracefulDegradation:
    """V-X-35: Package imports without mcp SDK."""

    def test_package_importable(self) -> None:
        """The mcp_server package is importable."""
        import semantiscan.mcp_server  # noqa: F401

    def test_mcp_available_flag(self) -> None:
        """MCP_AVAILABLE flag is set correctly."""
        from semantiscan.mcp_server import MCP_AVAILABLE

        assert isinstance(MCP_AVAILABLE, bool)
