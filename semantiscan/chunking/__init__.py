# semantiscan/chunking/__init__.py
"""
Chunking strategy factory.

Provides:
    - ``get_chunker()`` — create chunker by strategy name
    - ``detect_language()`` — detect programming language from file extension

The language map is loaded from configuration when available, with a
sensible built-in default that can be overridden.

References:
    - SEMANTISCAN_SPECIFICATION.md Section 11.2 (Strategy Selection)
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List, Optional

from .base import ChunkerProtocol
from .text import TextChunker

logger = logging.getLogger(__name__)

__all__ = [
    "ChunkerProtocol",
    "TextChunker",
    "get_chunker",
    "detect_language",
    "configure_language_map",
    # Late chunking (§59)
    "LateChunkingConfig",
    "LateChunkingResult",
    "TokenLevelEmbedderProtocol",
    "SentenceTransformerTokenEmbedder",
    "late_chunk_document",
    "embed_chunks_with_late_chunking",
    "create_token_embedder",
]


def __getattr__(name: str):
    """Lazy-import late chunking symbols to avoid import-time deps."""
    _late_symbols = {
        "LateChunkingConfig",
        "LateChunkingResult",
        "TokenLevelEmbedderProtocol",
        "SentenceTransformerTokenEmbedder",
        "late_chunk_document",
        "embed_chunks_with_late_chunking",
        "create_token_embedder",
    }
    if name in _late_symbols:
        from . import late

        return getattr(late, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


# -----------------------------------------------------------------------
# Language map — populated from config or built-in defaults
# -----------------------------------------------------------------------

# Built-in defaults; overridable via configure_language_map()
_LANGUAGE_MAP: dict[str, str] | None = None


def _get_language_map() -> dict[str, str]:
    """Return extension→language mapping (lazy init from defaults)."""
    global _LANGUAGE_MAP
    if _LANGUAGE_MAP is None:
        # Sensible defaults — can be overridden at startup via config
        _LANGUAGE_MAP = {
            ".py": "python",
            ".pyw": "python",
            ".js": "javascript",
            ".jsx": "javascript",
            ".ts": "typescript",
            ".tsx": "typescript",
            ".rs": "rust",
            ".go": "go",
            ".java": "java",
            ".kt": "kotlin",
            ".cpp": "cpp",
            ".cc": "cpp",
            ".cxx": "cpp",
            ".c": "c",
            ".h": "c",
            ".hpp": "cpp",
            ".cs": "csharp",
            ".rb": "ruby",
            ".php": "php",
            ".swift": "swift",
            ".scala": "scala",
            ".md": "markdown",
            ".markdown": "markdown",
            ".rst": "rst",
            ".txt": "text",
            ".toml": "toml",
            ".yaml": "yaml",
            ".yml": "yaml",
            ".json": "json",
            ".xml": "xml",
            ".html": "html",
            ".css": "css",
            ".sql": "sql",
            ".sh": "shell",
            ".bash": "shell",
            ".zsh": "shell",
            ".lua": "lua",
            ".r": "r",
            ".R": "r",
            ".jl": "julia",
        }
    return _LANGUAGE_MAP


def configure_language_map(
    language_config: dict[str, dict],
) -> None:
    """Override the language map from configuration.

    Expected format (matches TOML ``[semantiscan.chunking.languages.*]``)::

        {
            "python": {"extensions": [".py", ".pyw"], ...},
            "typescript": {"extensions": [".ts", ".tsx"], ...},
        }

    Args:
        language_config: Language name → config dict with ``"extensions"`` key.
    """
    global _LANGUAGE_MAP
    new_map: dict[str, str] = {}
    for lang_name, cfg in language_config.items():
        for ext in cfg.get("extensions", []):
            new_map[ext] = lang_name
    _LANGUAGE_MAP = new_map
    logger.debug("Language map configured with %d extensions", len(new_map))


# -----------------------------------------------------------------------
# Public API
# -----------------------------------------------------------------------


def detect_language(file_path: Path) -> str | None:
    """Detect programming language from file extension.

    Args:
        file_path: Path to the file (only extension is inspected).

    Returns:
        Language name (e.g. ``"python"``) or ``None`` if unrecognised.
    """
    if isinstance(file_path, str):
        file_path = Path(file_path)
    ext = file_path.suffix.lower()
    return _get_language_map().get(ext)


def get_chunker(
    strategy: str,
    *,
    chunk_size: int = 1500,
    min_chunk_size: int = 50,
    overlap: int = 50,
    language_config: dict | None = None,
) -> ChunkerProtocol:
    """Factory function to create the appropriate chunker.

    Args:
        strategy: Chunking strategy name.
        chunk_size: Maximum chunk size in characters.
        min_chunk_size: Minimum viable chunk size.
        overlap: Overlap between consecutive chunks.
        language_config: Language-specific configuration (for tree-sitter).

    Returns:
        A chunker implementing ``ChunkerProtocol``.

    Raises:
        ValueError: If strategy is unknown.
    """
    if strategy in ("text", "recursive"):
        return TextChunker(
            chunk_size=chunk_size,
            overlap=overlap,
            min_chunk_size=min_chunk_size,
        )

    if strategy == "tree_sitter":
        # Try to load tree-sitter chunker; fall back to TextChunker
        try:
            from ..core.chunking.strategies.treesitter import (
                TSL_AVAILABLE,
                TreeSitterChunker,
            )

            if not TSL_AVAILABLE:
                logger.info(
                    "tree-sitter-languages not installed; falling back to TextChunker. "
                    "Install with: pip install semantiscan[tree-sitter]"
                )
                return TextChunker(
                    chunk_size=chunk_size,
                    overlap=overlap,
                    min_chunk_size=min_chunk_size,
                )

            # Build a thin adapter that satisfies ChunkerProtocol
            # by delegating to TreeSitterChunker.chunk_content() and
            # converting Chunk → ProcessedChunk.
            from ..models.chunks import ChunkMetadata, ProcessedChunk

            ts_chunker = TreeSitterChunker(
                max_chunk_size=chunk_size,
                min_chunk_size=min_chunk_size,
                chunk_overlap=overlap,
            )

            class _TreeSitterAdapter:
                """Adapter bridging TreeSitterChunker to ChunkerProtocol."""

                def __init__(self, inner: TreeSitterChunker) -> None:
                    self._inner = inner

                def chunk(
                    self,
                    content: str,
                    language: str,
                    file_path: str,
                ) -> list[ProcessedChunk]:
                    """Delegate to TreeSitterChunker and convert results."""
                    raw_chunks = self._inner.chunk_content(
                        content,
                        file_path,
                        language=language,
                    )
                    processed: list[ProcessedChunk] = []
                    total = len(raw_chunks)
                    for idx, c in enumerate(raw_chunks):
                        meta = ChunkMetadata(
                            file_path=file_path,
                            language=language,
                            chunk_index=idx,
                            total_chunks=total,
                            chunk_type=c.metadata.get("chunk_type", "code"),
                            name=c.metadata.get("name"),
                            start_line=c.metadata.get("start_line", 0),
                            end_line=c.metadata.get("end_line", 0),
                            parent_class=c.metadata.get("parent_class"),
                            docstring=c.metadata.get("docstring"),
                            signature=c.metadata.get("signature"),
                        )
                        processed.append(ProcessedChunk(id=c.id, content=c.content, metadata=meta))
                    return processed

            logger.info("Using tree-sitter chunker (adapter)")
            return _TreeSitterAdapter(ts_chunker)  # type: ignore[return-value]

        except ImportError:
            logger.info(
                "tree-sitter not available; falling back to TextChunker. "
                "Install with: pip install semantiscan[tree-sitter]"
            )
            return TextChunker(
                chunk_size=chunk_size,
                overlap=overlap,
                min_chunk_size=min_chunk_size,
            )

    if strategy == "markdown":
        # Markdown-aware splitting (uses double-newline as primary separator)
        return TextChunker(
            chunk_size=chunk_size,
            overlap=overlap,
            min_chunk_size=min_chunk_size,
            separators=["\n## ", "\n### ", "\n#### ", "\n\n", "\n", ". ", " ", ""],
        )

    if strategy == "markdown_header":
        # Header-level markdown chunker: keeps content within the same
        # heading section together, sub-chunks only when a section exceeds
        # the chunk budget.  This is the preferred strategy for markdown.
        from .markdown_header import MarkdownHeaderChunker

        return MarkdownHeaderChunker(
            chunk_size=chunk_size,
            overlap=overlap,
            min_chunk_size=min_chunk_size,
        )

    if strategy == "hybrid":
        # Hybrid dispatches per file type; for now delegate to TextChunker
        logger.debug("Hybrid chunker delegates to TextChunker for Phase 2")
        return TextChunker(
            chunk_size=chunk_size,
            overlap=overlap,
            min_chunk_size=min_chunk_size,
        )

    if strategy == "hierarchical":
        # Hierarchical chunking (§13): use tree-sitter with parent context
        # preservation, building HierarchicalChunk trees for context injection.
        try:
            from ..core.chunking.strategies.treesitter import (
                TSL_AVAILABLE,
                TreeSitterChunker,
            )

            if not TSL_AVAILABLE:
                logger.info(
                    "tree-sitter-languages not installed; hierarchical chunking "
                    "requires tree-sitter. Falling back to TextChunker. "
                    "Install with: pip install semantiscan[tree-sitter]"
                )
                return TextChunker(
                    chunk_size=chunk_size,
                    overlap=overlap,
                    min_chunk_size=min_chunk_size,
                )

            from ..models.chunks import ChunkMetadata, HierarchicalChunk, ProcessedChunk

            ts_chunker = TreeSitterChunker(
                max_chunk_size=chunk_size,
                min_chunk_size=min_chunk_size,
                chunk_overlap=overlap,
                preserve_class_context=True,
                create_hierarchical=True,
            )

            class _HierarchicalAdapter:
                """Adapter bridging TreeSitterChunker to ChunkerProtocol with hierarchy."""

                def __init__(self, inner: TreeSitterChunker) -> None:
                    self._inner = inner

                def chunk(
                    self,
                    content: str,
                    language: str,
                    file_path: str,
                ) -> list[ProcessedChunk]:
                    """Chunk with tree-sitter and build hierarchical structure."""
                    raw_chunks = self._inner.chunk_content(
                        content,
                        file_path,
                        language=language,
                    )
                    processed: list[ProcessedChunk] = []
                    total = len(raw_chunks)
                    for idx, c in enumerate(raw_chunks):
                        meta = ChunkMetadata(
                            file_path=file_path,
                            language=language,
                            chunk_index=idx,
                            total_chunks=total,
                            chunk_type=c.metadata.get("chunk_type", "code"),
                            name=c.metadata.get("name"),
                            start_line=c.metadata.get("start_line", 0),
                            end_line=c.metadata.get("end_line", 0),
                            parent_class=c.metadata.get("parent_class"),
                            docstring=c.metadata.get("docstring"),
                            signature=c.metadata.get("signature"),
                        )
                        processed.append(ProcessedChunk(id=c.id, content=c.content, metadata=meta))
                    return processed

            logger.info("Using hierarchical tree-sitter chunker (adapter)")
            return _HierarchicalAdapter(ts_chunker)  # type: ignore[return-value]

        except ImportError:
            logger.info(
                "tree-sitter not available; hierarchical chunking requires "
                "tree-sitter. Falling back to TextChunker. "
                "Install with: pip install semantiscan[tree-sitter]"
            )
            return TextChunker(
                chunk_size=chunk_size,
                overlap=overlap,
                min_chunk_size=min_chunk_size,
            )

    raise ValueError(
        f"Unknown chunking strategy: '{strategy}'. "
        f"Valid strategies: text, recursive, tree_sitter, markdown, "
        f"markdown_header, hybrid, hierarchical"
    )
