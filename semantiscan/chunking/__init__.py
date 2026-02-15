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
]

# -----------------------------------------------------------------------
# Language map — populated from config or built-in defaults
# -----------------------------------------------------------------------

# Built-in defaults; overridable via configure_language_map()
_LANGUAGE_MAP: Optional[Dict[str, str]] = None


def _get_language_map() -> Dict[str, str]:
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
    language_config: Dict[str, Dict],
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
    new_map: Dict[str, str] = {}
    for lang_name, cfg in language_config.items():
        for ext in cfg.get("extensions", []):
            new_map[ext] = lang_name
    _LANGUAGE_MAP = new_map
    logger.debug("Language map configured with %d extensions", len(new_map))


# -----------------------------------------------------------------------
# Public API
# -----------------------------------------------------------------------


def detect_language(file_path: Path) -> Optional[str]:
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
    language_config: Optional[Dict] = None,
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
    if strategy == "text":
        return TextChunker(
            chunk_size=chunk_size,
            overlap=overlap,
            min_chunk_size=min_chunk_size,
        )

    if strategy == "tree_sitter":
        # Try to load tree-sitter chunker; fall back to TextChunker
        try:
            from ..core.chunking.strategies.treesitter import TreeSitterStrategy

            # If available, wrap in a protocol-compatible adapter
            logger.info("Using tree-sitter chunker")
            # For now, fall back to TextChunker until we build the adapter
            # TODO(Phase 5): Implement TreeSitterChunker adapter
            logger.warning(
                "tree-sitter chunker adapter not yet complete; falling back to TextChunker"
            )
            return TextChunker(
                chunk_size=chunk_size,
                overlap=overlap,
                min_chunk_size=min_chunk_size,
            )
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

    if strategy == "hybrid":
        # Hybrid dispatches per file type; for now delegate to TextChunker
        logger.debug("Hybrid chunker delegates to TextChunker for Phase 2")
        return TextChunker(
            chunk_size=chunk_size,
            overlap=overlap,
            min_chunk_size=min_chunk_size,
        )

    raise ValueError(
        f"Unknown chunking strategy: '{strategy}'. "
        f"Valid strategies: text, tree_sitter, markdown, hybrid"
    )
