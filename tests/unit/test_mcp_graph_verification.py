# tests/unit/test_mcp_graph_verification.py
"""
MCP Graph Integration Verification (Phase 9C+).

Verifies that the SemantiScanMCP server correctly propagates
graph_store through the SemantiscanAPI to retrieval tools.

This is a **verification test** — the MCP wiring was already
correctly implemented.  These tests document and guard the contract:

1. SemantiscanAPI.retrieve() forwards self._graph_store.
2. SemantiscanAPI.ask() forwards self._graph_store.
3. SemantiscanAPI.get_context_for_query() forwards self._graph_store.
4. SemantiScanMCP.build() registers graph tools when graph_store is set.
5. SemantiScanMCP.build() skips graph tools when graph_store is None.
"""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from semantiscan.api import SemantiscanAPI

# ---------------------------------------------------------------------------
# SemantiscanAPI graph forwarding verification
# ---------------------------------------------------------------------------


class TestSemantiscanAPIGraphForwarding:
    """Verify SemantiscanAPI methods forward graph_store."""

    def _make_api(self, *, graph_store=None, meta_store=None):
        """Create a SemantiscanAPI with mock adapters."""
        return SemantiscanAPI(
            storage=MagicMock(),
            embedder=MagicMock(),
            llm=MagicMock(),
            tokenizer=MagicMock(),
            meta_store=meta_store,
            graph_store=graph_store,
        )

    @pytest.mark.asyncio
    async def test_retrieve_forwards_graph_store(self):
        """api.retrieve() should pass graph_store to module-level retrieve()."""
        mock_gs = MagicMock()
        mock_ms = MagicMock()
        api = self._make_api(graph_store=mock_gs, meta_store=mock_ms)

        with patch("semantiscan.api.retrieve", new_callable=AsyncMock) as mock_fn:
            mock_fn.return_value = MagicMock()
            await api.retrieve("test", collection="c")

            kwargs = mock_fn.call_args.kwargs
            assert kwargs["graph_store"] is mock_gs
            assert kwargs["metadata_store"] is mock_ms

    @pytest.mark.asyncio
    async def test_ask_forwards_graph_store(self):
        """api.ask() should pass graph_store to module-level ask()."""
        mock_gs = MagicMock()
        mock_ms = MagicMock()
        api = self._make_api(graph_store=mock_gs, meta_store=mock_ms)

        with patch("semantiscan.api.ask", new_callable=AsyncMock) as mock_fn:
            mock_fn.return_value = MagicMock()
            await api.ask("test?", collection="c")

            kwargs = mock_fn.call_args.kwargs
            assert kwargs["graph_store"] is mock_gs
            assert kwargs["metadata_store"] is mock_ms

    @pytest.mark.asyncio
    async def test_get_context_forwards_graph_store(self):
        """api.get_context_for_query() should pass graph_store."""
        mock_gs = MagicMock()
        mock_ms = MagicMock()
        api = self._make_api(graph_store=mock_gs, meta_store=mock_ms)

        with patch("semantiscan.api.get_context_for_query", new_callable=AsyncMock) as mock_fn:
            mock_fn.return_value = "context text"
            await api.get_context_for_query("test", collection="c")

            kwargs = mock_fn.call_args.kwargs
            assert kwargs["graph_store"] is mock_gs
            assert kwargs["metadata_store"] is mock_ms

    @pytest.mark.asyncio
    async def test_retrieve_none_graph_store_when_not_configured(self):
        """When graph_store is None, None should be forwarded."""
        api = self._make_api(graph_store=None, meta_store=None)

        with patch("semantiscan.api.retrieve", new_callable=AsyncMock) as mock_fn:
            mock_fn.return_value = MagicMock()
            await api.retrieve("test", collection="c")

            kwargs = mock_fn.call_args.kwargs
            assert kwargs["graph_store"] is None

    def test_from_llmcore_accepts_graph_store(self):
        """SemantiscanAPI.from_llmcore() should accept graph_store kwarg."""
        mock_gs = MagicMock()
        mock_ms = MagicMock()

        with patch(
            "semantiscan.adapters.llmcore_adapter.create_adapters_from_llmcore"
        ) as mock_create:
            mock_create.return_value = {
                "storage": MagicMock(),
                "embedder": MagicMock(),
                "llm": MagicMock(),
                "tokenizer": MagicMock(),
            }
            api = SemantiscanAPI.from_llmcore(
                MagicMock(),
                graph_store=mock_gs,
                meta_store=mock_ms,
            )

            assert api._graph_store is mock_gs
            assert api._meta_store is mock_ms


# ---------------------------------------------------------------------------
# MCP server graph tool registration verification
# ---------------------------------------------------------------------------


class TestMCPGraphToolRegistration:
    """Verify MCP server registers graph tools based on graph_store presence."""

    @pytest.fixture(autouse=True)
    def _require_mcp(self):
        """Skip these tests when the mcp package is not installed."""
        pytest.importorskip("mcp", reason="mcp package not installed")

    def test_graph_tools_registered_when_graph_store_set(self):
        """When graph_store is configured, graph tools should be registered."""
        from semantiscan.mcp_server.server import SemantiScanMCP

        api = MagicMock(spec=SemantiscanAPI)
        api._graph_store = MagicMock()  # graph store present
        api._meta_store = MagicMock()
        api._memory_service = None

        mcp_server = SemantiScanMCP(api=api, config={})

        with patch.object(mcp_server, "_register_retrieval_tools"):
            with patch.object(mcp_server, "_register_admin_tools"):
                with patch.object(mcp_server, "_register_metastore_tools"):
                    with patch.object(mcp_server, "_register_graph_tools") as mock_graph_reg:
                        with patch.object(mcp_server, "_register_resources"):
                            with patch.object(mcp_server, "_register_prompts"):
                                with patch.object(mcp_server, "_register_skills"):
                                    try:
                                        mcp_server.build()
                                    except Exception:
                                        pass  # FastMCP import may fail

                                    mock_graph_reg.assert_called_once()

    def test_graph_tools_skipped_when_no_graph_or_meta(self):
        """When both graph_store and meta_store are None, graph tools skipped."""
        from semantiscan.mcp_server.server import SemantiScanMCP

        api = MagicMock(spec=SemantiscanAPI)
        api._graph_store = None
        api._meta_store = None
        api._memory_service = None

        mcp_server = SemantiScanMCP(api=api, config={})

        with patch.object(mcp_server, "_register_retrieval_tools"):
            with patch.object(mcp_server, "_register_admin_tools"):
                with patch.object(mcp_server, "_register_graph_tools") as mock_graph_reg:
                    with patch.object(mcp_server, "_register_resources"):
                        with patch.object(mcp_server, "_register_prompts"):
                            with patch.object(mcp_server, "_register_skills"):
                                try:
                                    mcp_server.build()
                                except Exception:
                                    pass

                                mock_graph_reg.assert_not_called()
