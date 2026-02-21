# semantiscan/chunking/markdown_header.py
"""
Header-aware markdown chunker.

Splits markdown documents at **header boundaries**, keeping all content
within a section together in the same chunk whenever possible.

Algorithm:
    1. Parse document into sections at heading lines (``#`` through ``######``).
    2. Each section = heading line + all content until next same-or-higher-level
       heading.
    3. If section fits within ``chunk_size`` → single chunk.
    4. If section exceeds ``chunk_size`` → sub-chunk recursively, splitting at
       sub-headers first, then paragraph boundaries, then sentence boundaries.
    5. Each chunk's metadata includes the heading hierarchy path (e.g.
       ``"# Overview > ## Design > ### API"``).

Rationale:
    Markdown sections are the natural semantic units for documentation.
    Splitting mid-section destroys context that readers (and LLMs) need to
    interpret the content.  This chunker preserves that structure and only
    falls back to mechanical splitting when a single section is genuinely
    too large for the embedding model's context window.

References:
    - SEMANTISCAN_SPECIFICATION.md §11 (Chunking System)
    - Forensic audit finding F2 (tree-sitter/ANTLR never invoked)
"""

from __future__ import annotations

import hashlib
import logging
import re
from dataclasses import dataclass
from typing import Optional

from ..models.chunks import ChunkMetadata, ProcessedChunk

logger = logging.getLogger(__name__)

# Regex that matches markdown ATX headings (# through ######)
_HEADING_RE = re.compile(r"^(#{1,6})\s+(.*)", re.MULTILINE)


@dataclass
class _Section:
    """An internal representation of a markdown section."""

    level: int  # 1–6 for h1–h6, 0 for preamble (content before first heading)
    heading: str  # The heading text (without leading ``#`` symbols)
    content: str  # Full text of the section including the heading line
    start_line: int  # 1-based start line in the original document
    end_line: int  # 1-based end line (inclusive)


class MarkdownHeaderChunker:
    """Chunk markdown by heading boundaries with sub-chunking fallback.

    Args:
        chunk_size: Maximum chunk size in characters.  Sections that fit
            within this limit are kept whole.
        overlap: Character overlap between consecutive sub-chunks when a
            section must be split.
        min_chunk_size: Minimum viable chunk size (sub-chunks shorter than
            this are merged with their neighbour).
        sub_separators: Separator hierarchy for sub-chunking oversized
            sections.  Defaults to sub-headers → paragraphs → sentences.

    Example::

        chunker = MarkdownHeaderChunker(chunk_size=4000)
        chunks = chunker.chunk(md_content, "markdown", "docs/readme.md")
    """

    def __init__(
        self,
        chunk_size: int = 4000,
        overlap: int = 100,
        min_chunk_size: int = 50,
        sub_separators: list[str] | None = None,
    ) -> None:
        self.chunk_size = chunk_size
        self.overlap = overlap
        self.min_chunk_size = min_chunk_size
        # Sub-chunking separators: prefer sub-headers, then structural breaks
        self.sub_separators = sub_separators or [
            "\n### ",
            "\n#### ",
            "\n##### ",
            "\n###### ",
            "\n\n",  # paragraph boundary
            "\n- ",  # list items
            "\n* ",  # list items
            "\n",  # line boundary
            ". ",  # sentence boundary
            " ",  # word boundary
            "",  # character fallback
        ]

    # ------------------------------------------------------------------
    # ChunkerProtocol
    # ------------------------------------------------------------------

    def chunk(
        self,
        content: str,
        language: str,
        file_path: str,
    ) -> list[ProcessedChunk]:
        """Chunk markdown content by heading boundaries.

        Args:
            content: Raw markdown text.
            language: Language name (should be ``"markdown"``).
            file_path: Relative file path for chunk IDs and metadata.

        Returns:
            Ordered list of ``ProcessedChunk`` objects.
        """
        if not content or not content.strip():
            return []

        sections = self._parse_sections(content)

        # Build chunks from sections
        raw_chunks: list[tuple[str, _Section, str]] = []  # (text, section, heading_path)
        heading_stack: list[str] = []  # current heading hierarchy

        for section in sections:
            # Maintain heading hierarchy for metadata
            heading_path = self._update_heading_stack(heading_stack, section)

            if len(section.content) <= self.chunk_size:
                # Section fits → single chunk
                raw_chunks.append((section.content, section, heading_path))
            else:
                # Section too large → sub-chunk
                sub_texts = self._sub_chunk(section.content)
                for sub_idx, sub_text in enumerate(sub_texts):
                    # Create a synthetic section for each sub-chunk
                    sub_section = _Section(
                        level=section.level,
                        heading=section.heading,
                        content=sub_text,
                        start_line=section.start_line,
                        end_line=section.end_line,
                    )
                    sub_path = f"{heading_path} (part {sub_idx + 1}/{len(sub_texts)})"
                    raw_chunks.append((sub_text, sub_section, sub_path))

        # Convert to ProcessedChunk objects
        result: list[ProcessedChunk] = []
        total = len(raw_chunks)

        for idx, (text, section, heading_path) in enumerate(raw_chunks):
            chunk_id = f"{file_path}:md:{idx}"
            content_hash = hashlib.sha256(text.encode()).hexdigest()[:16]

            metadata = ChunkMetadata(
                file_path=file_path,
                language=language,
                chunk_index=idx,
                total_chunks=total,
                chunk_type="markdown_section",
                name=section.heading if section.heading else None,
                start_line=section.start_line,
                end_line=section.end_line,
                extra={
                    "heading_level": section.level,
                    "heading_path": heading_path,
                },
            )

            result.append(
                ProcessedChunk(
                    id=chunk_id,
                    content=text,
                    metadata=metadata,
                    hash=content_hash,
                )
            )

        return result

    # ------------------------------------------------------------------
    # Section parsing
    # ------------------------------------------------------------------

    def _parse_sections(self, content: str) -> list[_Section]:
        """Parse markdown into sections by heading boundaries.

        Each section contains a heading line and all content up to the
        next heading of the same or higher level.

        Args:
            content: Full markdown text.

        Returns:
            Ordered list of sections.
        """
        lines = content.split("\n")
        sections: list[_Section] = []

        # Find all heading positions
        heading_positions: list[tuple[int, int, str]] = []  # (line_idx, level, heading_text)

        for i, line in enumerate(lines):
            stripped = line.strip()
            match = _HEADING_RE.match(stripped)
            if match:
                level = len(match.group(1))
                heading_text = match.group(2).strip()
                heading_positions.append((i, level, heading_text))

        if not heading_positions:
            # No headings at all — entire doc is one section
            return [
                _Section(
                    level=0,
                    heading="",
                    content=content,
                    start_line=1,
                    end_line=len(lines),
                )
            ]

        # Handle preamble (content before first heading)
        first_heading_line = heading_positions[0][0]
        if first_heading_line > 0:
            preamble = "\n".join(lines[:first_heading_line]).strip()
            if preamble:
                sections.append(
                    _Section(
                        level=0,
                        heading="(preamble)",
                        content=preamble,
                        start_line=1,
                        end_line=first_heading_line,
                    )
                )

        # Build sections between headings
        for i, (line_idx, level, heading_text) in enumerate(heading_positions):
            # Section extends from this heading to the next heading (exclusive)
            if i + 1 < len(heading_positions):
                next_line_idx = heading_positions[i + 1][0]
            else:
                next_line_idx = len(lines)

            section_lines = lines[line_idx:next_line_idx]
            section_content = "\n".join(section_lines).rstrip()

            sections.append(
                _Section(
                    level=level,
                    heading=heading_text,
                    content=section_content,
                    start_line=line_idx + 1,  # 1-based
                    end_line=next_line_idx,
                )
            )

        return sections

    # ------------------------------------------------------------------
    # Sub-chunking for oversized sections
    # ------------------------------------------------------------------

    def _sub_chunk(self, text: str) -> list[str]:
        """Split an oversized section using the sub-separator hierarchy.

        Tries each separator in order, splitting with the first one that
        produces chunks under the size limit.  If no separator works,
        falls back to hard character splitting.

        Args:
            text: The section text to split.

        Returns:
            List of sub-chunk texts.
        """
        return self._split_recursive(text, list(self.sub_separators))

    def _split_recursive(self, text: str, separators: list[str]) -> list[str]:
        """Recursively split text using a separator hierarchy.

        Args:
            text: Text to split.
            separators: Remaining separators to try (consumed from front).

        Returns:
            List of text chunks, each ≤ ``self.chunk_size`` (best-effort).
        """
        if len(text) <= self.chunk_size:
            return [text]

        if not separators:
            # Hard split at chunk_size (last resort)
            chunks = []
            for i in range(0, len(text), self.chunk_size):
                chunks.append(text[i : i + self.chunk_size])
            return chunks

        sep = separators[0]
        remaining_seps = separators[1:]

        # Split on this separator
        if sep == "":
            # Empty separator = character-level split
            parts = [text[i : i + self.chunk_size] for i in range(0, len(text), self.chunk_size)]
        else:
            parts = text.split(sep)

        # Re-merge parts into chunks that fit within chunk_size
        merged: list[str] = []
        current = ""

        for part in parts:
            candidate = current + sep + part if current else part
            if len(candidate) <= self.chunk_size:
                current = candidate
            else:
                if current:
                    merged.append(current)
                current = part

        if current:
            merged.append(current)

        # If any merged chunk is still too large, recurse with remaining seps
        result: list[str] = []
        for chunk in merged:
            if len(chunk) <= self.chunk_size:
                result.append(chunk)
            else:
                result.extend(self._split_recursive(chunk, remaining_seps))

        # Filter out tiny chunks
        final: list[str] = []
        for chunk in result:
            stripped = chunk.strip()
            if not stripped:
                continue
            if len(stripped) < self.min_chunk_size and final:
                # Merge tiny chunk into previous
                final[-1] = final[-1] + "\n" + stripped
            else:
                final.append(stripped)

        return final if final else [text]

    # ------------------------------------------------------------------
    # Heading hierarchy
    # ------------------------------------------------------------------

    @staticmethod
    def _update_heading_stack(
        stack: list[str],
        section: _Section,
    ) -> str:
        """Maintain the heading hierarchy stack and return current path.

        When a heading of level N is encountered, pop all headings of
        level ≥ N from the stack, then push the new heading.  The
        resulting stack represents the current heading path.

        Args:
            stack: Mutable heading stack (modified in place).
            section: Current section being processed.

        Returns:
            Heading path string (e.g. ``"# Overview > ## Design"``).
        """
        if section.level == 0:
            return "(preamble)"

        prefix = "#" * section.level
        heading_entry = f"{prefix} {section.heading}"

        # Pop headings at same or deeper level
        while stack:
            existing_level = stack[-1].index(" ")  # count of '#' characters
            if existing_level >= section.level:
                stack.pop()
            else:
                break

        stack.append(heading_entry)
        return " > ".join(stack)
