# semantiscan/core/chunking/strategies/agnostic_strategy.py
"""
Agnostic (language-independent) chunking strategies.

NOTE: This module requires langchain-text-splitters for RecursiveCharacterTextSplitter.
Install with: pip install langchain-text-splitters

For lightweight installation without langchain, use the adapters layer instead.
"""

import logging
from typing import Any, Dict, List

# --- Heavy Dependency: langchain-text-splitters ---
# Made conditional to support lightweight installation
try:
    from langchain_text_splitters import RecursiveCharacterTextSplitter, TextSplitter

    LANGCHAIN_SPLITTERS_AVAILABLE = True
except ImportError:
    RecursiveCharacterTextSplitter = None  # type: ignore
    TextSplitter = None  # type: ignore
    LANGCHAIN_SPLITTERS_AVAILABLE = False
    logging.debug(
        "langchain-text-splitters not installed. RecursiveCharacterTextSplitter will not be available. "
        "Install with: pip install langchain-text-splitters"
    )

# Import base data model
from semantiscan.data_models import Chunk

logger = logging.getLogger(__name__)

# --- Agnostic Chunking Strategies ---


def chunk_with_recursive_splitter(
    content: str, file_path: str, params: Dict[str, Any]
) -> List[Chunk]:
    """Chunks text using LangChain's RecursiveCharacterTextSplitter.

    Requires langchain-text-splitters to be installed.
    """
    if not LANGCHAIN_SPLITTERS_AVAILABLE:
        raise RuntimeError(
            "RecursiveCharacterTextSplitter requires 'langchain-text-splitters' to be installed. "
            "Install with: pip install langchain-text-splitters"
        )

    chunk_size = params.get("chunk_size", 1000)
    chunk_overlap = params.get("chunk_overlap", 150)
    # separators = params.get("separators", None) # Use Langchain defaults if None

    logger.debug(
        f"Applying RecursiveSplitter: size={chunk_size}, overlap={chunk_overlap} to {file_path}"
    )

    try:
        # splitter = RecursiveCharacterTextSplitter(
        #     chunk_size=chunk_size,
        #     chunk_overlap=chunk_overlap,
        #     length_function=len,
        #     is_separator_regex=False,
        #     separators=separators # Pass None to use defaults
        # )
        # Simpler Langchain init:
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size, chunk_overlap=chunk_overlap
        )

        split_texts = splitter.split_text(content)

        chunks = []
        for i, text_chunk in enumerate(split_texts):
            chunk_id = f"{file_path}::recursive:{i}"
            metadata = {
                "file_path": file_path,
                "chunk_index": i,
                "chunk_method": "RecursiveSplitter",
                # Could try to estimate start/end lines if needed, but complex
            }
            chunks.append(Chunk(id=chunk_id, content=text_chunk, metadata=metadata))

        logger.debug(f"Created {len(chunks)} chunks using RecursiveSplitter for {file_path}")
        return chunks
    except Exception as e:
        logger.error(f"Error chunking {file_path} with RecursiveSplitter: {e}", exc_info=True)
        return []


def chunk_with_line_splitter(content: str, file_path: str, params: Dict[str, Any]) -> List[Chunk]:
    """Chunks text based on a fixed number of lines."""
    lines_per_chunk = params.get("lines_per_chunk", 50)
    logger.debug(f"Applying LineSplitter: lines_per_chunk={lines_per_chunk} to {file_path}")

    try:
        lines = content.splitlines()  # Keepends=False by default
        chunks = []
        for i in range(0, len(lines), lines_per_chunk):
            chunk_lines = lines[i : i + lines_per_chunk]
            chunk_content = "\n".join(chunk_lines)
            if chunk_content.strip():  # Avoid empty chunks
                chunk_id = f"{file_path}::line:{i // lines_per_chunk}"
                metadata = {
                    "file_path": file_path,
                    "chunk_index": i // lines_per_chunk,
                    "start_line": i + 1,  # 1-based indexing for lines
                    "end_line": i + len(chunk_lines),
                    "chunk_method": "LineSplitter",
                }
                chunks.append(Chunk(id=chunk_id, content=chunk_content, metadata=metadata))

        logger.debug(f"Created {len(chunks)} chunks using LineSplitter for {file_path}")
        return chunks
    except Exception as e:
        logger.error(f"Error chunking {file_path} with LineSplitter: {e}", exc_info=True)
        return []


def chunk_as_whole_file(content: str, file_path: str, params: Dict[str, Any]) -> List[Chunk]:
    """Treats the entire file content as a single chunk."""
    logger.debug(f"Applying WholeFile strategy to {file_path}")
    if not content.strip():
        logger.debug(f"Skipping empty file: {file_path}")
        return []

    try:
        chunk_id = f"{file_path}::whole"
        metadata = {
            "file_path": file_path,
            "chunk_method": "WholeFile",
        }
        chunk = Chunk(id=chunk_id, content=content, metadata=metadata)
        logger.debug(f"Created 1 chunk using WholeFile for {file_path}")
        return [chunk]
    except Exception as e:
        logger.error(f"Error chunking {file_path} with WholeFile: {e}", exc_info=True)
        return []


# Mapping from method names in config to functions
agnostic_strategy_map = {
    "RecursiveSplitter": chunk_with_recursive_splitter,
    "LineSplitter": chunk_with_line_splitter,
    "WholeFile": chunk_as_whole_file,
}
