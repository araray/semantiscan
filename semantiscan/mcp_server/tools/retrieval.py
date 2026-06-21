# semantiscan/mcp_server/tools/retrieval.py
"""
MCP retrieval tools — search, ask, get_context (spec §124.1).

Delegates to the SemantiscanAPI / functional API.  No business logic here.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

from llmcore.tokens import EstimateCounter

from ..errors import MCPToolError, collection_not_found
from ..pagination import paginate

if TYPE_CHECKING:
    from mcp.server.fastmcp import FastMCP

    from ...api import SemantiscanAPI

logger = logging.getLogger(__name__)
_estimate_counter = EstimateCounter()


def register_retrieval_tools(
    mcp: FastMCP,
    api: SemantiscanAPI,
    config: dict[str, Any],
) -> None:
    """Register retrieval tools on the MCP server."""

    max_results = config.get("max_results_per_tool", 20)

    @mcp.tool()
    async def search(
        query: str,
        collection: str = "default",
        top_k: int = 10,
        strategy: str = "hybrid",
        filters: dict | None = None,
        cursor: str | None = None,
        page_size: int | None = None,
    ) -> dict:
        """Search indexed documents using hybrid retrieval.

        Combines vector similarity and keyword matching to find
        the most relevant content for your query.

        Args:
            query: Natural language search query.
            collection: Collection to search (default: "default").
            top_k: Maximum number of results (1–50, default 10).
            strategy: Retrieval strategy — "vector", "hybrid",
                "hyde", or "multi_query".
            filters: Optional metadata filters.
            cursor: Pagination cursor from a previous response.
            page_size: Results per page (default: max_results_per_tool).

        Returns:
            Object with items (result list), next_cursor, and total.
        """
        top_k = min(top_k, max_results)
        effective_page_size = min(page_size or max_results, max_results)
        try:
            batch = await api.retrieve(
                query,
                collection=collection,
                top_k=top_k,
                strategy=strategy,
                filters=filters,
            )
        except Exception as exc:
            if "not found" in str(exc).lower():
                return collection_not_found(collection).to_dict()
            raise

        all_results = [
            {
                "source": r.source_file or "",
                "content": (r.content or "")[:500],
                "score": round(r.score, 4),
                "lines": (f"{r.start_line}-{r.end_line}" if r.start_line is not None else None),
                "strategy": batch.strategy,
            }
            for r in batch.results
        ]

        return paginate(all_results, page_size=effective_page_size, cursor=cursor)

    @mcp.tool()
    async def ask(
        question: str,
        collection: str = "default",
        top_k: int = 10,
        strategy: str = "hybrid",
        system_prompt: str | None = None,
    ) -> dict:
        """Ask a question and get an LLM-synthesised answer with sources.

        Combines retrieval with LLM generation.  The LLM receives
        retrieved context and produces a grounded answer.

        Args:
            question: Natural language question.
            collection: Collection to search.
            top_k: Number of context chunks.
            strategy: Retrieval strategy.
            system_prompt: Optional system prompt override.

        Returns:
            Object with answer, sources, and strategy used.
        """
        try:
            result = await api.ask(
                question,
                collection=collection,
                top_k=min(top_k, max_results),
                strategy=strategy,
                system_prompt=system_prompt,
            )
        except Exception as exc:
            error_msg = str(exc)
            if "not found" in error_msg.lower():
                return collection_not_found(collection).to_dict()
            if "requires an LLM" in error_msg:
                return MCPToolError(
                    code="llm_not_configured",
                    message="The ask tool requires an LLM backend.",
                    suggestion="Configure an LLM provider in semantiscan settings.",
                ).to_dict()
            raise

        return {
            "answer": result.answer,
            "sources": [
                {
                    "file": s.get("file_path", s.get("source", "")),
                    "lines": s.get("lines", ""),
                    "score": s.get("score", 0),
                }
                for s in (result.sources or [])
            ],
            "strategy": result.strategy_used,
            "duration_ms": result.duration_ms,
        }

    @mcp.tool()
    async def get_context(
        query: str,
        collection: str = "default",
        top_k: int = 10,
        strategy: str = "hybrid",
        max_tokens: int = 8000,
    ) -> dict:
        """Get formatted context for LLM prompt injection.

        Returns assembled context text ready for inclusion in your
        own prompt.  Use this when you want to control prompt assembly.

        Args:
            query: Search query.
            collection: Collection to search.
            top_k: Number of chunks to include.
            strategy: Retrieval strategy.
            max_tokens: Token budget (approximate).

        Returns:
            Object with context text and token estimate.
        """
        context = await api.get_context_for_query(
            query,
            collection=collection,
            top_k=min(top_k, max_results),
            strategy=strategy,
            max_tokens=max_tokens,
        )
        return {
            "context": context,
            "estimated_tokens": _estimate_counter.count(context),
            "collection": collection,
        }

    @mcp.tool()
    async def get_chunk_details(
        chunk_ids: list[str],
        collection: str = "default",
    ) -> dict:
        """Retrieve full details for specific chunks by their IDs.

        Use this to inspect a chunk's text content and metadata after
        finding it via the ``search`` tool.

        Args:
            chunk_ids: List of chunk IDs to retrieve (max 20).
            collection: Collection containing the chunks.

        Returns:
            Object with chunk details (id, text, metadata) for each
            found chunk.  Missing IDs are silently omitted.
        """
        if not chunk_ids:
            return {"chunks": [], "collection": collection}

        # Cap at max_results to prevent overload
        capped_ids = chunk_ids[:max_results]

        try:
            storage = api._storage
            if storage is None:
                raise MCPToolError("Storage backend not initialized")

            raw_results = await storage.get(collection, capped_ids)
            chunks = []
            for item in raw_results:
                chunks.append({
                    "id": item.get("id", ""),
                    "text": item.get("text", item.get("document", "")),
                    "metadata": item.get("metadata", {}),
                })
            return {
                "chunks": chunks,
                "collection": collection,
                "requested": len(capped_ids),
                "found": len(chunks),
            }
        except Exception as e:
            raise MCPToolError(f"Failed to retrieve chunk details: {e}") from e
