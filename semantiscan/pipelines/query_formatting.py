# semantiscan/pipelines/query_formatting.py
"""
Response and context formatting for the Query Pipeline.

This module handles formatting of retrieved context, LLM responses,
and error messages in both text and JSON formats.
"""

import json
import logging
from typing import Any

logger = logging.getLogger(__name__)


def format_retrieved_context(
    chunks_with_metadata: list[dict[str, Any]], show_sources_in_text: bool = True
) -> str:
    """
    Formats retrieved chunks into a context string for the LLM.

    Args:
        chunks_with_metadata: List of chunk dictionaries containing 'content' and 'metadata'.
        show_sources_in_text: Whether to include source references in the formatted context.

    Returns:
        A formatted string containing all chunk contents with optional source annotations.

    Notes:
        The format includes:
        - Chunk content
        - Source file path
        - Line numbers (if available)
        - Similarity score (if available)
    """
    if not chunks_with_metadata:
        return "[No relevant context found]"

    context_parts = []

    for i, chunk_data in enumerate(chunks_with_metadata, 1):
        content = chunk_data.get("content", "")
        metadata = chunk_data.get("metadata", {})
        score = chunk_data.get("score")

        # Build the context entry
        context_entry = []

        if show_sources_in_text:
            # Add source header
            source_path = metadata.get("file_path", "Unknown")
            line_start = metadata.get("line_start")
            line_end = metadata.get("line_end")

            source_header = f"[Source {i}: {source_path}"
            if line_start is not None:
                if line_end is not None and line_end != line_start:
                    source_header += f" (lines {line_start}-{line_end})"
                else:
                    source_header += f" (line {line_start})"
            if score is not None:
                source_header += f", relevance: {score:.3f}"
            source_header += "]"

            context_entry.append(source_header)

        # Add the actual content
        context_entry.append(content)

        # Join with newline and add to parts
        context_parts.append("\n".join(context_entry))

    # Join all parts with double newlines for separation
    return "\n\n".join(context_parts)


def format_response_text(
    answer: str,
    query_original: str,
    query_rewritten: str | None,
    sources: list[dict[str, Any]],
    show_sources: bool = True,
) -> str:
    """
    Formats the complete response in plain text format.

    Args:
        answer: The LLM-generated answer.
        query_original: The original user query.
        query_rewritten: The rewritten query (if different from original).
        sources: List of source chunk metadata.
        show_sources: Whether to include source listings in the output.

    Returns:
        A formatted text string containing the answer and optional source information.
    """
    output_parts = []

    # Add query information if rewriting occurred
    if query_rewritten and query_rewritten != query_original:
        output_parts.append(f"Original Query: {query_original}")
        output_parts.append(f"Rewritten Query: {query_rewritten}")
        output_parts.append("")  # Blank line

    # Add the answer
    output_parts.append("Answer:")
    output_parts.append(answer)

    # Add sources if requested and available
    if show_sources and sources:
        output_parts.append("")  # Blank line
        output_parts.append("Sources:")
        for i, source in enumerate(sources, 1):
            metadata = source.get("metadata", {})
            score = source.get("score")

            source_path = metadata.get("file_path", "Unknown")
            line_start = metadata.get("line_start")
            line_end = metadata.get("line_end")

            source_line = f"  {i}. {source_path}"
            if line_start is not None:
                if line_end is not None and line_end != line_start:
                    source_line += f" (lines {line_start}-{line_end})"
                else:
                    source_line += f" (line {line_start})"
            if score is not None:
                source_line += f" [relevance: {score:.3f}]"

            output_parts.append(source_line)

    return "\n".join(output_parts)


def format_response_json(
    answer: str, query_original: str, query_rewritten: str | None, sources: list[dict[str, Any]]
) -> str:
    """
    Formats the complete response in JSON format.

    Args:
        answer: The LLM-generated answer.
        query_original: The original user query.
        query_rewritten: The rewritten query (if different from original).
        sources: List of source chunk data.

    Returns:
        A JSON string containing the structured response.
    """
    # Build the response structure
    response_data = {
        "answer": answer,
        "query_original": query_original,
    }

    # Only include query_rewritten if it's different from original
    if query_rewritten and query_rewritten != query_original:
        response_data["query_rewritten"] = query_rewritten
    else:
        response_data["query_rewritten"] = None

    # Format sources for JSON output
    formatted_sources = []
    for source in sources:
        metadata = source.get("metadata", {})
        formatted_source = {
            "file_path": metadata.get("file_path", "Unknown"),
            "line_start": metadata.get("line_start"),
            "line_end": metadata.get("line_end"),
            "chunk_type": metadata.get("chunk_type"),
            "score": source.get("score"),
            "content_preview": source.get("content", "")[:200],  # First 200 chars
        }
        formatted_sources.append(formatted_source)

    response_data["sources"] = formatted_sources

    # Serialize to JSON with indentation
    return json.dumps(response_data, indent=2)


def format_error_response(
    error_message: str, format: str, query_original: str, query_rewritten: str | None = None
) -> str:
    """
    Formats an error response in the requested format.

    Args:
        error_message: The description of the error that occurred.
        format: The desired output format ('text' or 'json').
        query_original: The original user query.
        query_rewritten: The query after potential rewriting.

    Returns:
        A formatted error string (plain text or JSON).
    """
    if format == "json":
        # Structure the error as JSON
        output_data = {
            "error": error_message,
            "answer": None,  # Indicate no answer was generated
            "query_original": query_original,
            "query_rewritten": query_rewritten if query_original != query_rewritten else None,
            "sources": [],  # No sources were successfully used
        }
        # Serialize to JSON string
        return json.dumps(output_data, indent=2)
    else:
        # Format as plain text, ensuring a leading newline for visibility
        return f"\nError: {error_message}"


def prepare_sources_for_output(chunks_with_metadata: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """
    Prepares source chunk data for inclusion in output.

    This function extracts and formats the relevant metadata from retrieved
    chunks for display to the user.

    Args:
        chunks_with_metadata: Raw chunk data from retrieval.

    Returns:
        List of formatted source dictionaries ready for output.
    """
    sources = []
    for chunk_data in chunks_with_metadata:
        source = {
            "content": chunk_data.get("content", ""),
            "score": chunk_data.get("score"),
            "metadata": chunk_data.get("metadata", {}),
        }
        sources.append(source)
    return sources


def truncate_context_to_token_limit(
    *,
    chunks_with_metadata: list[dict],
    token_estimator,
    token_limit: int = 4000,
    show_sources_in_text: bool = True,
    buffer_tokens: int = 200,
    strict_token_limit: bool = False,
) -> tuple[list[dict], str]:
    """
    Build a context string from retrieved chunks, truncating to fit token limit.

    Iteratively includes chunks (highest-scored first) until the token budget
    is exhausted.  Returns both the list of chunks actually used and the
    assembled context string.

    Args:
        chunks_with_metadata: Retrieved chunk dicts with 'content', 'metadata', 'score'.
        token_estimator: Callable(str) → int for token counting.
        token_limit: Maximum tokens available for context.
        show_sources_in_text: Include source file paths in the context string.
        buffer_tokens: Safety buffer subtracted from token_limit.
        strict_token_limit: When True, evaluate candidates against the full
            assembled context (including headers and separators). Over-cap
            blocks are skipped and iteration continues for later smaller blocks.

    Returns:
        Tuple of (used_chunks, context_string).
    """
    available = token_limit - buffer_tokens
    if available <= 0:
        return [], ""

    used_chunks: list[dict] = []
    parts: list[str] = []
    current_tokens = 0

    for chunk in chunks_with_metadata:
        content = chunk.get("content", "")
        metadata = chunk.get("metadata", {})

        # Build a chunk block
        if show_sources_in_text:
            file_path = metadata.get("file_path", "unknown")
            line_start = metadata.get("line_start", "")
            line_info = f":{line_start}" if line_start else ""
            block = f"--- {file_path}{line_info} ---\n{content}"
        else:
            block = content

        # Single estimate per candidate
        if strict_token_limit:
            estimator_input = "\n\n".join(parts + [block])
        else:
            estimator_input = block

        try:
            estimated_tokens = token_estimator(estimator_input)
        except Exception:
            from llmcore.tokens import count_tokens
            estimated_tokens = count_tokens(estimator_input)

        if strict_token_limit:
            if estimated_tokens > available:
                continue
        else:
            if current_tokens + estimated_tokens > available and used_chunks:
                logger.info(
                    f"Context truncated: using {len(used_chunks)} of "
                    f"{len(chunks_with_metadata)} chunks ({current_tokens} tokens)."
                )
                break
            current_tokens += estimated_tokens

        parts.append(block)
        used_chunks.append(chunk)
        if strict_token_limit:
            current_tokens = estimated_tokens

    context_string = "\n\n".join(parts)
    return used_chunks, context_string
