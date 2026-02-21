# semantiscan/tools/rag_tools.py
"""
Agent RAG tool definitions and execution dispatch (§53).

Provides standardised tool schemas for function-calling / MCP integration.
Tools wrap the public ``semantiscan.api`` functions so agents can invoke
retrieval, ingestion, and collection management through a uniform interface.

Design:
    - **Intermediate format**: ``ToolDefinition`` dataclass with typed parameters.
    - **Provider adapters**: ``get_openai_tools()``, ``get_anthropic_tools()``
      convert to provider-specific JSON schemas.
    - **Execution dispatch**: ``execute_tool()`` validates inputs and delegates
      to the corresponding ``api.*`` async function.
    - All tool executions honour the external-RAG pattern (``enable_rag=False``).

Usage::

    from semantiscan.tools import get_openai_tools, execute_tool

    # 1. Register tools with an LLM provider
    tools = get_openai_tools()
    #    → pass to OpenAI ``tools=`` parameter

    # 2. Execute a tool call from the LLM response
    result = await execute_tool(
        "rag_search",
        {"query": "authentication flow", "collection": "my-project"},
        storage=store, embedder=embedder,
    )
    print(result.output)  # JSON-encoded retrieval results

References:
    - SEMANTISCAN_SPECIFICATION.md Section 53 (Agent RAG Tools)
    - SEMANTISCAN_SPECIFICATION.md Section 49 (External RAG Pattern)
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from typing import Any

logger = logging.getLogger(__name__)

# =============================================================================
# TOOL PARAMETER SCHEMA
# =============================================================================


@dataclass(frozen=True)
class ToolParameter:
    """Schema for a single tool parameter.

    Attributes:
        name: Parameter name (must match the kwarg in the handler).
        type: JSON Schema type (``"string"``, ``"integer"``, ``"boolean"``).
        description: Human-readable description for the LLM.
        required: Whether the parameter is required.
        default: Default value if not provided by the caller.
        enum: Optional list of allowed values.
    """

    name: str
    type: str
    description: str
    required: bool = True
    default: Any = None
    enum: list[str] | None = None


# =============================================================================
# TOOL DEFINITION
# =============================================================================


@dataclass(frozen=True)
class ToolDefinition:
    """Intermediate tool definition, provider-agnostic.

    Attributes:
        name: Unique tool name (e.g., ``"rag_search"``).
        description: What the tool does (shown to the LLM).
        parameters: Ordered list of parameter schemas.
    """

    name: str
    description: str
    parameters: tuple[ToolParameter, ...] = ()

    # -- Provider-specific conversions ----------------------------------------

    def to_openai(self) -> dict[str, Any]:
        """Convert to OpenAI function-calling schema.

        Returns:
            Dict compatible with the ``tools`` parameter of
            ``openai.ChatCompletion.create()``.
        """
        properties: dict[str, Any] = {}
        required: list[str] = []

        for p in self.parameters:
            prop: dict[str, Any] = {"type": p.type, "description": p.description}
            if p.default is not None:
                prop["default"] = p.default
            if p.enum is not None:
                prop["enum"] = p.enum
            properties[p.name] = prop
            if p.required:
                required.append(p.name)

        schema: dict[str, Any] = {
            "type": "object",
            "properties": properties,
        }
        if required:
            schema["required"] = required

        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": schema,
            },
        }

    def to_anthropic(self) -> dict[str, Any]:
        """Convert to Anthropic tool-use schema.

        Returns:
            Dict compatible with the ``tools`` parameter of
            ``anthropic.Messages.create()``.
        """
        properties: dict[str, Any] = {}
        required: list[str] = []

        for p in self.parameters:
            prop: dict[str, Any] = {"type": p.type, "description": p.description}
            if p.default is not None:
                prop["default"] = p.default
            if p.enum is not None:
                prop["enum"] = p.enum
            properties[p.name] = prop
            if p.required:
                required.append(p.name)

        input_schema: dict[str, Any] = {
            "type": "object",
            "properties": properties,
        }
        if required:
            input_schema["required"] = required

        return {
            "name": self.name,
            "description": self.description,
            "input_schema": input_schema,
        }


# =============================================================================
# TOOL DEFINITIONS — per spec §53
# =============================================================================

AGENT_RAG_TOOLS: list[ToolDefinition] = [
    ToolDefinition(
        name="rag_search",
        description=(
            "Search indexed codebases for relevant code snippets. "
            "Returns ranked results with file paths, line numbers, and "
            "relevance scores.  Supports multiple retrieval strategies."
        ),
        parameters=(
            ToolParameter(
                name="query",
                type="string",
                description="Natural-language search query describing what to find.",
            ),
            ToolParameter(
                name="collection",
                type="string",
                description="Name of the indexed collection to search.",
            ),
            ToolParameter(
                name="top_k",
                type="integer",
                description="Maximum number of results to return.",
                required=False,
                default=5,
            ),
            ToolParameter(
                name="strategy",
                type="string",
                description="Retrieval strategy to use.",
                required=False,
                default="vector",
                enum=["vector", "hybrid", "hyde", "multi_query"],
            ),
        ),
    ),
    ToolDefinition(
        name="rag_ask",
        description=(
            "Ask a natural-language question about an indexed codebase. "
            "Retrieves relevant context and synthesises an LLM answer "
            "grounded in the code."
        ),
        parameters=(
            ToolParameter(
                name="question",
                type="string",
                description="Natural-language question about the codebase.",
            ),
            ToolParameter(
                name="collection",
                type="string",
                description="Name of the indexed collection to query.",
            ),
            ToolParameter(
                name="top_k",
                type="integer",
                description="Number of context chunks to retrieve.",
                required=False,
                default=5,
            ),
        ),
    ),
    ToolDefinition(
        name="rag_ingest",
        description=(
            "Index a directory into a collection for semantic search. "
            "Discovers source files, chunks them, generates embeddings, "
            "and stores them in the vector store."
        ),
        parameters=(
            ToolParameter(
                name="path",
                type="string",
                description="Directory path to index.",
            ),
            ToolParameter(
                name="collection",
                type="string",
                description="Target collection name.",
            ),
            ToolParameter(
                name="mode",
                type="string",
                description="Indexing mode.",
                required=False,
                default="snapshot",
                enum=["snapshot", "incremental"],
            ),
        ),
    ),
    ToolDefinition(
        name="rag_collections",
        description="List all available indexed collections.",
        parameters=(),
    ),
    ToolDefinition(
        name="rag_status",
        description="Get detailed status of a collection (document count, metadata).",
        parameters=(
            ToolParameter(
                name="collection",
                type="string",
                description="Collection name to inspect.",
            ),
        ),
    ),
]


# =============================================================================
# PROVIDER-FORMAT CONVERTERS
# =============================================================================


def get_openai_tools() -> list[dict[str, Any]]:
    """Return all RAG tools in OpenAI function-calling format.

    Returns:
        List of dicts suitable for the ``tools`` parameter of
        ``openai.ChatCompletion.create()`` or compatible APIs.
    """
    return [t.to_openai() for t in AGENT_RAG_TOOLS]


def get_anthropic_tools() -> list[dict[str, Any]]:
    """Return all RAG tools in Anthropic tool-use format.

    Returns:
        List of dicts suitable for the ``tools`` parameter of
        ``anthropic.Messages.create()``.
    """
    return [t.to_anthropic() for t in AGENT_RAG_TOOLS]


# =============================================================================
# TOOL EXECUTION
# =============================================================================


@dataclass
class ToolExecutionResult:
    """Result of executing an agent tool call.

    Attributes:
        tool_name: Name of the tool that was executed.
        success: Whether execution completed without error.
        output: JSON-serialisable output (stringified for LLM consumption).
        error: Error message if ``success`` is False.
    """

    tool_name: str
    success: bool
    output: str = ""
    error: str | None = None


async def execute_tool(
    tool_name: str,
    arguments: dict[str, Any],
    *,
    storage: Any,
    embedder: Any | None = None,
    llm: Any | None = None,
) -> ToolExecutionResult:
    """Dispatch a tool call to the corresponding semantiscan API function.

    This is the main entry point for agent tool execution.  The *storage*,
    *embedder*, and *llm* adapters must be pre-configured protocol
    implementations (e.g., from ``create_adapters_from_llmcore``).

    Args:
        tool_name: Name of the tool to execute (must match a defined tool).
        arguments: Dict of argument values from the LLM tool call.
        storage: A :class:`~semantiscan.protocols.VectorStoreProtocol` instance.
        embedder: A :class:`~semantiscan.protocols.EmbedderProtocol` instance
                  (required for ``rag_search``, ``rag_ask``, ``rag_ingest``).
        llm: A :class:`~semantiscan.protocols.LLMProtocol` instance
             (required for ``rag_ask``).

    Returns:
        :class:`ToolExecutionResult` with JSON output or error.

    Raises:
        Nothing — errors are captured in the result.
    """
    from ..api import (
        ask,
        collection_info,
        index_codebase,
        list_collections,
        retrieve,
    )

    logger.info("Executing tool %s with args: %s", tool_name, arguments)

    try:
        if tool_name == "rag_search":
            if embedder is None:
                return ToolExecutionResult(
                    tool_name=tool_name,
                    success=False,
                    error="embedder is required for rag_search",
                )
            batch = await retrieve(
                arguments["query"],
                collection=arguments["collection"],
                storage=storage,
                embedder=embedder,
                top_k=arguments.get("top_k", 5),
                strategy=arguments.get("strategy", "vector"),
            )
            output = json.dumps(
                {
                    "results": [
                        {
                            "file": r.source_file,
                            "lines": f"{r.start_line}-{r.end_line}",
                            "score": round(r.score, 4),
                            "content": r.content[:500],
                        }
                        for r in batch.results
                    ],
                    "count": len(batch.results),
                    "strategy": batch.strategy,
                },
                indent=2,
            )
            return ToolExecutionResult(tool_name=tool_name, success=True, output=output)

        elif tool_name == "rag_ask":
            if embedder is None or llm is None:
                return ToolExecutionResult(
                    tool_name=tool_name,
                    success=False,
                    error="embedder and llm are required for rag_ask",
                )
            result = await ask(
                arguments["question"],
                collection=arguments["collection"],
                storage=storage,
                embedder=embedder,
                llm=llm,
                top_k=arguments.get("top_k", 5),
            )
            output = json.dumps(
                {
                    "answer": result.answer,
                    "sources": result.sources,
                    "strategy": result.strategy_used,
                },
                indent=2,
            )
            return ToolExecutionResult(tool_name=tool_name, success=True, output=output)

        elif tool_name == "rag_ingest":
            if embedder is None:
                return ToolExecutionResult(
                    tool_name=tool_name,
                    success=False,
                    error="embedder is required for rag_ingest",
                )
            stats = await index_codebase(
                arguments["path"],
                collection=arguments["collection"],
                storage=storage,
                embedder=embedder,
                mode=arguments.get("mode", "snapshot"),
            )
            output = json.dumps(
                {
                    "files_processed": stats.files_processed,
                    "chunks_created": stats.chunks_created,
                    "duration_seconds": round(stats.duration_seconds, 2),
                },
                indent=2,
            )
            return ToolExecutionResult(tool_name=tool_name, success=True, output=output)

        elif tool_name == "rag_collections":
            collections = await list_collections(storage=storage)
            output = json.dumps({"collections": collections}, indent=2)
            return ToolExecutionResult(tool_name=tool_name, success=True, output=output)

        elif tool_name == "rag_status":
            info = await collection_info(arguments["collection"], storage=storage)
            output = json.dumps(
                {
                    "name": info.name,
                    "count": info.count,
                    "embedding_dimension": info.embedding_dimension,
                    "embedding_model": info.embedding_model,
                    "embedding_model_provider": info.embedding_model_provider,
                    "metadata": info.metadata,
                    "backend": info.backend,
                },
                indent=2,
            )
            return ToolExecutionResult(tool_name=tool_name, success=True, output=output)

        else:
            return ToolExecutionResult(
                tool_name=tool_name,
                success=False,
                error=f"Unknown tool: {tool_name}",
            )

    except Exception as e:
        logger.error("Tool execution failed: %s — %s", tool_name, e)
        return ToolExecutionResult(
            tool_name=tool_name,
            success=False,
            error=str(e),
        )
