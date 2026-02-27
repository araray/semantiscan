# semantiscan/pipelines/ingest_processors.py
"""
File and commit processing logic for the Ingestion Pipeline.

This module contains the core processing functions for:
1. Processing individual files (chunking and preparing for embedding)
2. Processing commits (extracting metadata and managing file states)
3. Sub-chunking oversized chunks to fit embedding model limits
"""

from __future__ import annotations

import logging
import queue
from collections.abc import Callable
from pathlib import Path
from typing import Any

from semantiscan.core.chunking.engine import ChunkingEngine
from semantiscan.models.chunks import Chunk

try:
    from rich.progress import Progress, TaskID
except ImportError:
    Progress = None
    TaskID = None

logger = logging.getLogger(__name__)


def process_file_for_chunks(
    file_abs_path: Path,
    file_rel_path: str,
    chunking_engine: ChunkingEngine,
    commit_info: dict[str, Any] | None,
    repo_name: str,
    token_estimator: Callable[[str], int],
    max_embedding_request_tokens: int | None,
    sub_chunker,
) -> tuple[list[Chunk], int, int]:
    """
    Processes a single file to generate chunks ready for embedding.

    This function:
    1. Uses the chunking engine to generate initial chunks
    2. Checks each chunk's size against the embedding model's token limit
    3. Sub-chunks oversized chunks using the sub_chunker
    4. Prepares metadata for each chunk

    Args:
        file_abs_path: Absolute path to the file to process.
        file_rel_path: Relative path for metadata storage.
        chunking_engine: Engine for selecting and applying chunking strategies.
        commit_info: Optional commit metadata dictionary.
        repo_name: Name of the repository being processed.
        token_estimator: Function to estimate token counts.
        max_embedding_request_tokens: Maximum tokens allowed per chunk.
        sub_chunker: Splitter for oversized chunks.

    Returns:
        Tuple of (processed_chunks, initial_chunk_count, sub_chunked_count).

    Notes:
        - Returns empty list if chunking fails or produces no chunks
        - Logs warnings for oversized chunks
        - Preserves as much metadata as possible in sub-chunks
    """
    initial_chunk_count = 0
    sub_chunked_count = 0
    processed_chunks: list[Chunk] = []

    try:
        # Generate initial chunks using the chunking engine
        initial_chunks: list[Chunk] = chunking_engine.chunk_file(str(file_abs_path))
        initial_chunk_count = len(initial_chunks)

        if not initial_chunks:
            logger.debug(f"No initial chunks generated for {file_rel_path}. Skipping.")
            return [], 0, 0

        # Process each initial chunk
        for i, chunk in enumerate(initial_chunks):
            # Check if size checking is needed
            should_check_size = (
                max_embedding_request_tokens is not None and max_embedding_request_tokens > 0
            )

            is_oversized = False
            token_count = -1

            if should_check_size:
                try:
                    # Estimate token count
                    token_count = token_estimator(chunk.content)

                    # Check if it exceeds the limit
                    if token_count > max_embedding_request_tokens:
                        is_oversized = True
                except Exception as e:
                    logger.warning(f"Token estimation failed for chunk {i} in {file_rel_path}: {e}")

            # Handle oversized chunks
            if is_oversized:
                logger.warning(
                    f"Chunk {i} from {file_rel_path} ({token_count} tokens) exceeds "
                    f"limit ({max_embedding_request_tokens}). Applying sub-chunking."
                )
                sub_chunked_count += 1

                try:
                    # Split the oversized chunk
                    sub_chunk_texts = sub_chunker.split_text(chunk.content)

                    # Create new Chunk objects for each sub-chunk
                    for j, sub_text in enumerate(sub_chunk_texts):
                        if not sub_text.strip():
                            continue  # Skip empty sub-chunks

                        # Create sub-chunk with inherited metadata
                        sub_chunk = Chunk(
                            id=f"{chunk.id}_sub{j}" if chunk.id else None,
                            content=sub_text,
                            metadata={
                                **chunk.metadata,
                                "chunk_type": f"{chunk.metadata.get('chunk_type', 'unknown')}_subchunk",
                                "parent_chunk_id": chunk.id,
                                "subchunk_index": j,
                            },
                        )
                        processed_chunks.append(sub_chunk)

                except Exception as e:
                    logger.error(
                        f"Sub-chunking failed for chunk {i} in {file_rel_path}: {e}", exc_info=True
                    )
                    # Fall back to using the original chunk despite size
                    processed_chunks.append(chunk)
            else:
                # Chunk is fine as-is
                processed_chunks.append(chunk)

        return processed_chunks, initial_chunk_count, sub_chunked_count

    except Exception as e:
        logger.error(f"Error processing file {file_rel_path}: {e}", exc_info=True)
        return [], 0, 0


def prepare_chunk_metadata(
    chunk: Chunk, commit_info: dict[str, Any] | None, repo_name: str, commit_hash: str | None
) -> dict[str, Any]:
    """
    Prepares rich metadata for a chunk.

    Args:
        chunk: The chunk to prepare metadata for.
        commit_info: Optional commit information dictionary.
        repo_name: Repository name.
        commit_hash: Commit hash if available.

    Returns:
        Dictionary of rich metadata ready for storage.
    """
    # Start with core metadata from the chunk
    rich_metadata = {
        "chunk_id": chunk.id,
        "repo_name": repo_name,
        "file_path": chunk.metadata.get("file_path"),
        "chunk_type": chunk.metadata.get("chunk_type"),
        "line_start": chunk.metadata.get("line_start"),
        "line_end": chunk.metadata.get("line_end"),
    }

    # Add commit information if available
    if commit_info:
        rich_metadata.update(
            {
                "commit_hash": commit_hash or commit_info.get("hash"),
                "commit_message": commit_info.get("message"),
                "commit_author": commit_info.get("author"),
                "commit_date": commit_info.get("date"),
                "commit_analysis": commit_info.get("llm_analysis"),  # If LLM analysis was performed
            }
        )

    return rich_metadata


def queue_chunk_for_embedding(
    chunk: Chunk,
    rich_metadata: dict[str, Any],
    embedding_queue: queue.Queue,
    max_queue_size: int = 1000,
) -> bool:
    """
    Queues a chunk for embedding by a worker thread.

    Args:
        chunk: The chunk to queue.
        rich_metadata: Rich metadata for the chunk.
        embedding_queue: Queue to put the chunk onto.
        max_queue_size: Maximum queue size (for backpressure).

    Returns:
        True if successfully queued, False otherwise.
    """
    try:
        # Apply backpressure if queue is getting too full
        if embedding_queue.qsize() >= max_queue_size:
            logger.debug(
                f"Embedding queue full ({embedding_queue.qsize()}), "
                f"waiting before adding more chunks..."
            )
            # Block until space is available
            embedding_queue.put((chunk, rich_metadata), block=True, timeout=30)
        else:
            # Queue has space, add without blocking
            embedding_queue.put((chunk, rich_metadata), block=False)

        return True

    except queue.Full:
        logger.error(f"Failed to queue chunk {chunk.id} - queue full after timeout")
        return False

    except Exception as e:
        logger.error(f"Error queuing chunk {chunk.id} for embedding: {e}", exc_info=True)
        return False


def process_files_for_commit(
    repo_path: Path,
    files_to_process: list[str],
    commit_info: dict[str, Any] | None,
    commit_hash: str,
    repo_name: str,
    chunking_engine: ChunkingEngine,
    token_estimator: Callable[[str], int],
    max_embedding_request_tokens: int | None,
    sub_chunker,
    embedding_queue: queue.Queue,
    progress_context: Progress | None = None,
    file_task_id: TaskID | None = None,
) -> dict[str, int]:
    """
    Processes all files for a specific commit.

    Args:
        repo_path: Path to the repository root.
        files_to_process: List of file paths to process.
        commit_info: Commit metadata dictionary.
        commit_hash: Hash of the current commit.
        repo_name: Repository name.
        chunking_engine: Chunking engine instance.
        token_estimator: Token estimation function.
        max_embedding_request_tokens: Max tokens per chunk.
        sub_chunker: Sub-chunker for oversized chunks.
        embedding_queue: Queue for chunks awaiting embedding.
        progress_context: Optional progress context.
        file_task_id: Optional progress task ID.

    Returns:
        Dictionary with statistics:
        - processed_files: Number of files successfully processed
        - files_with_errors: Number of files that had errors
        - initial_chunks: Total initial chunks generated
        - sub_chunked: Number of chunks that were sub-chunked
        - queued_for_embedding: Number of chunks queued
    """
    stats = {
        "processed_files": 0,
        "files_with_errors": 0,
        "initial_chunks": 0,
        "sub_chunked": 0,
        "queued_for_embedding": 0,
    }

    for file_abs_path_str in files_to_process:
        file_abs_path = Path(file_abs_path_str)

        # Calculate relative path
        try:
            file_rel_path = file_abs_path.relative_to(repo_path).as_posix()
        except ValueError:
            logger.warning(
                f"Could not determine relative path for {file_abs_path} "
                f"within {repo_path}. Using absolute path."
            )
            file_rel_path = file_abs_path.as_posix()

        logger.debug(f"Processing file: {file_rel_path}")

        # Process the file
        processed_chunks, initial_count, sub_chunked_count = process_file_for_chunks(
            file_abs_path=file_abs_path,
            file_rel_path=file_rel_path,
            chunking_engine=chunking_engine,
            commit_info=commit_info,
            repo_name=repo_name,
            token_estimator=token_estimator,
            max_embedding_request_tokens=max_embedding_request_tokens,
            sub_chunker=sub_chunker,
        )

        # Update statistics
        stats["initial_chunks"] += initial_count
        stats["sub_chunked"] += sub_chunked_count

        if processed_chunks:
            # Queue each chunk for embedding
            for chunk in processed_chunks:
                # Prepare rich metadata
                rich_metadata = prepare_chunk_metadata(
                    chunk=chunk,
                    commit_info=commit_info,
                    repo_name=repo_name,
                    commit_hash=commit_hash,
                )

                # Queue for embedding
                if queue_chunk_for_embedding(chunk, rich_metadata, embedding_queue):
                    stats["queued_for_embedding"] += 1
                else:
                    logger.warning(f"Failed to queue chunk from {file_rel_path}")

            stats["processed_files"] += 1
        else:
            # No chunks generated (could be error or empty file)
            if initial_count == 0:
                logger.debug(f"No chunks generated for {file_rel_path}")
            else:
                stats["files_with_errors"] += 1

        # Update progress
        if progress_context and file_task_id:
            progress_context.update(file_task_id, advance=1)

    return stats


def analyze_commit_message(
    commit_hash: str,
    commit_message: str,
    llm_prompt_template: str | None,
    llm_chat_fn: Callable[[str], str | None] | None = None,
) -> str | None:
    """
    Analyzes a commit message using an LLM.

    Args:
        commit_hash: Hash of the commit.
        commit_message: The commit message text.
        llm_prompt_template: Optional prompt template for analysis.
            Should contain ``{commit_message}`` placeholder.
        llm_chat_fn: Optional callable ``(prompt) -> response_text``.
            When provided, the function sends the formatted prompt to
            the LLM and returns the response.  When ``None`` (default),
            analysis is skipped and ``None`` is returned.

    Returns:
        LLM analysis result, or None if disabled, no LLM is available,
        or the analysis fails.
    """
    if llm_chat_fn is None:
        logger.debug(
            "Commit LLM analysis skipped for %s — no llm_chat_fn provided.",
            commit_hash[:8],
        )
        return None

    template = llm_prompt_template or (
        "Analyze the following Git commit message and provide a brief "
        "summary of:\n"
        "1. The main changes made\n"
        "2. The purpose or goal of the commit\n"
        "3. Any notable technical details\n\n"
        "Commit Message:\n{commit_message}\n\nAnalysis:"
    )

    try:
        prompt = template.format(commit_message=commit_message)
        result = llm_chat_fn(prompt)
        if result:
            logger.debug("Commit analysis completed for %s", commit_hash[:8])
            return result.strip()
        return None
    except Exception as e:
        logger.error(
            "Commit message analysis failed for %s: %s",
            commit_hash[:8],
            e,
            exc_info=True,
        )
        return None


def extract_commit_metadata(
    commit_data: dict[str, Any],
    enable_llm_analysis: bool = False,
    llm_prompt_template: str | None = None,
    llm_chat_fn: Callable[[str], str | None] | None = None,
) -> dict[str, Any]:
    """
    Extracts and enriches commit metadata.

    Args:
        commit_data: Raw commit data from Git.
        enable_llm_analysis: Whether to perform LLM analysis.
        llm_prompt_template: Optional prompt template for LLM analysis.
        llm_chat_fn: Optional callable ``(prompt) -> response_text``.

    Returns:
        Dictionary of processed commit metadata.
    """
    commit_info = {
        "hash": commit_data.get("hash"),
        "message": commit_data.get("message"),
        "author": commit_data.get("author"),
        "date": commit_data.get("date"),
        "llm_analysis": None,
    }

    # Perform LLM analysis if enabled
    if enable_llm_analysis and commit_info["message"]:
        analysis = analyze_commit_message(
            commit_hash=commit_info["hash"],
            commit_message=commit_info["message"],
            llm_prompt_template=llm_prompt_template,
            llm_chat_fn=llm_chat_fn,
        )
        commit_info["llm_analysis"] = analysis

    return commit_info
