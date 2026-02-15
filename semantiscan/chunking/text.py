# semantiscan/chunking/text.py
"""
Recursive text chunking.

Splits text by progressively finer separators (double newline →
single newline → sentence → space) until chunks are within the
configured size limit.  Overlap is applied between consecutive
chunks.

This is the **fallback** chunker used when tree-sitter is not
available for a given language.

References:
    - SEMANTISCAN_SPECIFICATION.md Section 11 (Chunking System)
"""

from __future__ import annotations

import hashlib
import logging
from typing import List, Optional

from ..models.chunks import ChunkMetadata, ProcessedChunk

logger = logging.getLogger(__name__)

# Separator hierarchy: from coarsest to finest
_DEFAULT_SEPARATORS = ["\n\n", "\n", ". ", " ", ""]


class TextChunker:
    """Recursive text splitter.

    Args:
        chunk_size: Maximum chunk size in characters.
        overlap: Number of characters to overlap between consecutive chunks.
        min_chunk_size: Minimum viable chunk size (shorter chunks are merged).
        separators: Separator hierarchy for splitting.  Defaults to
            ``["\\n\\n", "\\n", ". ", " ", ""]``.

    Example::

        chunker = TextChunker(chunk_size=1500, overlap=100)
        chunks = chunker.chunk(content, "python", "src/main.py")
    """

    def __init__(
        self,
        chunk_size: int = 1500,
        overlap: int = 100,
        min_chunk_size: int = 50,
        separators: Optional[List[str]] = None,
    ) -> None:
        self.chunk_size = chunk_size
        self.overlap = overlap
        self.min_chunk_size = min_chunk_size
        self.separators = separators or list(_DEFAULT_SEPARATORS)

    # ------------------------------------------------------------------
    # ChunkerProtocol
    # ------------------------------------------------------------------

    def chunk(
        self,
        content: str,
        language: str,
        file_path: str,
    ) -> List[ProcessedChunk]:
        """Chunk text content using recursive splitting.

        Args:
            content: Raw text content.
            language: Language name (metadata only).
            file_path: Relative file path.

        Returns:
            List of ``ProcessedChunk`` with sequential IDs.
        """
        if not content or not content.strip():
            return []

        raw_chunks = self._split_recursive(content, self.separators)

        # Apply overlap
        merged = self._apply_overlap(raw_chunks)

        # Build ProcessedChunk objects
        result: List[ProcessedChunk] = []
        char_offset = 0

        for idx, text in enumerate(merged):
            # Estimate line numbers from content
            start_line = content[:char_offset].count("\n") + 1
            end_line = start_line + text.count("\n")

            chunk_id = f"{file_path}:{start_line}-{end_line}"
            content_hash = hashlib.sha256(text.encode()).hexdigest()[:16]

            metadata = ChunkMetadata(
                file_path=file_path,
                language=language,
                chunk_index=idx,
                total_chunks=len(merged),
                chunk_type="text",
                start_line=start_line,
                end_line=end_line,
            )

            result.append(
                ProcessedChunk(
                    id=chunk_id,
                    content=text,
                    metadata=metadata,
                    hash=content_hash,
                )
            )

            # Advance offset (accounting for overlap)
            if self.overlap > 0 and idx < len(merged) - 1:
                char_offset += len(text) - self.overlap
            else:
                char_offset += len(text)

        return result

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _split_recursive(
        self,
        text: str,
        separators: List[str],
    ) -> List[str]:
        """Recursively split text by separator hierarchy."""
        if not text:
            return []
        if len(text) <= self.chunk_size:
            return [text]

        # Find the first separator that appears in the text
        sep = ""
        for s in separators:
            if s == "":
                sep = s
                break
            if s in text:
                sep = s
                break

        # Split by separator
        if sep:
            parts = text.split(sep)
        else:
            # Last resort: character-level split
            parts = [text[i : i + self.chunk_size] for i in range(0, len(text), self.chunk_size)]

        # Merge small parts into chunk-sized groups
        chunks: List[str] = []
        current = ""
        for part in parts:
            candidate = current + sep + part if current else part
            if len(candidate) <= self.chunk_size:
                current = candidate
            else:
                if current:
                    chunks.append(current)
                # If part itself is too big, recurse with finer separators
                if len(part) > self.chunk_size:
                    remaining_seps = (
                        separators[separators.index(sep) + 1 :] if sep in separators else [""]
                    )
                    chunks.extend(self._split_recursive(part, remaining_seps))
                    current = ""
                else:
                    current = part

        if current:
            chunks.append(current)

        # Filter out empty/tiny chunks
        return [c for c in chunks if len(c.strip()) >= self.min_chunk_size]

    def _apply_overlap(self, chunks: List[str]) -> List[str]:
        """Apply character overlap between consecutive chunks."""
        if self.overlap <= 0 or len(chunks) <= 1:
            return chunks

        result: List[str] = [chunks[0]]
        for i in range(1, len(chunks)):
            # Prepend tail of previous chunk
            prev_tail = (
                chunks[i - 1][-self.overlap :]
                if len(chunks[i - 1]) > self.overlap
                else chunks[i - 1]
            )
            overlapped = prev_tail + chunks[i]
            # Trim if too long (shouldn't happen often)
            if len(overlapped) > self.chunk_size + self.overlap:
                overlapped = overlapped[: self.chunk_size + self.overlap]
            result.append(overlapped)

        return result
