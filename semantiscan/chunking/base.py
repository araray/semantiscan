# semantiscan/chunking/base.py
"""
Base protocol for chunking strategies.

All chunking strategies implement ``ChunkerProtocol``: given raw text
content, a language, and a file path, produce a list of
``ProcessedChunk`` objects ready for embedding.

References:
    - SEMANTISCAN_SPECIFICATION.md Section 11.3 (Chunking Protocol)
"""

from __future__ import annotations

from typing import List, Protocol, runtime_checkable

from ..models.chunks import ProcessedChunk


@runtime_checkable
class ChunkerProtocol(Protocol):
    """Protocol that all chunkers must implement.

    Implementations:
        - ``TextChunker``        — recursive text splitting (§11)
        - ``MarkdownChunker``    — markdown-aware splitting (§11)
        - ``TreeSitterChunker``  — AST-aware splitting (§12)
        - ``HybridChunker``      — per-file-type dispatch (§11)
    """

    def chunk(
        self,
        content: str,
        language: str,
        file_path: str,
    ) -> List[ProcessedChunk]:
        """Chunk raw text content into embedding-ready pieces.

        Args:
            content: Raw file content (text).
            language: Programming language name (e.g. ``"python"``).
            file_path: Relative file path (used for chunk IDs and metadata).

        Returns:
            Ordered list of ``ProcessedChunk`` objects.
        """
        ...
