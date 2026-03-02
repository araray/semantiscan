# semantiscan/mcp_server/__init__.py
"""
MCP Server for Semantiscan — AI agent integration (spec Part X).

Exposes Semantiscan's retrieval, memory, graph, and code intelligence
capabilities as MCP tools, resources, and prompts consumable by any
MCP-compatible agent framework.

Quick start::

    from semantiscan.mcp_server import SemantiScanMCP, MCP_AVAILABLE

    if MCP_AVAILABLE:
        mcp_server = SemantiScanMCP(api=my_api)
        app = mcp_server.build()
        app.run(transport="stdio")

When ``mcp`` is not installed, this package imports successfully but
``SemantiScanMCP()`` raises ``MCPNotAvailableError``.

References:
    - Spec §119–136: MCP Server (Part X)
    - Spec §203: Phase 8 Task Table
"""

from __future__ import annotations

# Graceful degradation: importable without mcp SDK installed
try:
    import mcp  # noqa: F401

    MCP_AVAILABLE = True
except ImportError:
    MCP_AVAILABLE = False

from .server import MCPNotAvailableError, SemantiScanMCP

__all__ = [
    "SemantiScanMCP",
    "MCPNotAvailableError",
    "MCP_AVAILABLE",
]
