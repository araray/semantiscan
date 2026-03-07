# semantiscan/mcp_server/server.py
"""
SemantiScanMCP — Factory and lifecycle manager for the MCP server (spec §121).

Constructs a ``FastMCP`` instance with all tools, resources, and prompts
registered.  Delegates all business logic to the service layer — no
retrieval/memory/graph logic lives in the MCP layer.

Usage::

    from semantiscan.mcp_server.server import SemantiScanMCP

    mcp_server = SemantiScanMCP(
        api=my_semantiscan_api,
        config={"max_results_per_tool": 20},
    )
    app = mcp_server.build()       # Returns configured FastMCP instance
    app.run(transport="stdio")     # Or mount on ASGI

References:
    - Spec §119: MCP Server Overview
    - Spec §120: Package Architecture
    - Spec §121: Server Initialization & Lifecycle
    - Spec §122: Transport Configuration
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from mcp.server.fastmcp import FastMCP

    from ..api import SemantiscanAPI


class MCPNotAvailableError(ImportError):
    """Raised when the ``mcp`` package is not installed."""


class SemantiScanMCP:
    """Factory and lifecycle manager for the Semantiscan MCP server.

    Constructs a ``FastMCP`` instance with all tools, resources, and
    prompts registered.  Delegates all business logic to the service
    layer — no retrieval/memory/graph logic lives here.

    Args:
        api: Pre-initialised ``SemantiscanAPI`` facade.
        config: MCP-specific configuration dict (see spec §134).
        server_name: MCP server display name (default "SemantiScan").

    Raises:
        MCPNotAvailableError: If the ``mcp`` package is not installed.
    """

    def __init__(
        self,
        *,
        api: "SemantiscanAPI",
        config: dict[str, Any] | None = None,
        server_name: str = "SemantiScan",
    ) -> None:
        try:
            from mcp.server.fastmcp import FastMCP  # noqa: F401
        except ImportError as exc:
            raise MCPNotAvailableError(
                "MCP server requires the 'mcp' package. Install with: pip install semantiscan[mcp]"
            ) from exc

        self._api = api
        self._config = config or {}
        self._server_name = server_name
        self._mcp: FastMCP | None = None

    def build(self) -> "FastMCP":
        """Construct and return the configured FastMCP instance.

        Registers all tools, resources, and prompts based on the
        available service objects.  Tools for unavailable services
        (e.g., memory tools when MemoryService is ``None``) are
        skipped with a log warning.

        Returns:
            Configured ``FastMCP`` instance ready for transport binding.
        """
        from mcp.server.fastmcp import FastMCP

        self._mcp = FastMCP(self._server_name)

        # -- Register tool groups --
        self._register_retrieval_tools()
        self._register_admin_tools()

        if self._api._memory_service is not None:
            self._register_memory_tools()
        else:
            logger.info("MemoryService not configured — skipping memory tools")

        if self._api._meta_store is not None:
            self._register_metastore_tools()
        else:
            logger.info("MetaStore not configured — skipping metastore tools")

        if self._api._graph_store is not None or self._api._meta_store is not None:
            self._register_graph_tools()
        else:
            logger.info("Graph/MetaStore not configured — skipping graph tools")

        # -- Register resources, prompts, skills --
        self._register_resources()
        self._register_prompts()
        self._register_skills()

        # -- Emit startup event --
        try:
            from ..events import EventType, emit

            emit(
                EventType.PIPELINE_START,
                source="mcp_server",
                data={
                    "server_name": self._server_name,
                    "transport": self._config.get("transport", "stdio"),
                },
            )
        except Exception as exc:
            logger.debug("Event emission failed (fire-and-forget): %s", exc)

        logger.info(
            "SemantiScanMCP built: %d tools registered",
            len(self._mcp._tool_manager._tools) if hasattr(self._mcp, "_tool_manager") else -1,
        )

        return self._mcp

    def run(self, transport: str = "stdio", **kwargs: Any) -> None:
        """Start the MCP server with the specified transport.

        Args:
            transport: ``"stdio"`` or ``"http"``.
            **kwargs: Transport-specific options:
                - host (str): HTTP bind address (default "127.0.0.1").
                - port (int): HTTP bind port (default 8765).
        """
        if self._mcp is None:
            self._mcp = self.build()

        if transport == "stdio":
            self._mcp.run(transport="stdio")
        elif transport == "http":
            host = kwargs.get("host", "127.0.0.1")
            port = kwargs.get("port", 8765)
            self._mcp.run(transport="sse", host=host, port=port)
        else:
            raise ValueError(f"Unknown transport: {transport!r}. Use 'stdio' or 'http'.")

    # -- Private registration methods -----------------------------------------

    def _register_retrieval_tools(self) -> None:
        from .tools.retrieval import register_retrieval_tools

        register_retrieval_tools(self._mcp, self._api, self._config)

    def _register_memory_tools(self) -> None:
        from .tools.memory import register_memory_tools

        register_memory_tools(self._mcp, self._api, self._config)

    def _register_metastore_tools(self) -> None:
        from .tools.metastore import register_metastore_tools

        register_metastore_tools(self._mcp, self._api, self._config)

    def _register_graph_tools(self) -> None:
        from .tools.graph import register_graph_tools

        register_graph_tools(self._mcp, self._api, self._config)

    def _register_admin_tools(self) -> None:
        from .tools.admin import register_admin_tools

        register_admin_tools(self._mcp, self._api, self._config)

    def _register_resources(self) -> None:
        from .resources import register_resources

        register_resources(self._mcp, self._api, self._config)

    def _register_prompts(self) -> None:
        from .prompts import register_prompts

        register_prompts(self._mcp, self._config)

    def _register_skills(self) -> None:
        from .skills import register_skills

        register_skills(self._mcp, self._config)
