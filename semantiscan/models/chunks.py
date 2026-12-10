# semantiscan/models/chunks.py
"""
Chunk data models for semantiscan.

This module is the single source of truth for chunk-related data models:

- :class:`Chunk`: Generic chunk of text with id/content/metadata (Pydantic).
  Used throughout the chunking and ingestion pipelines.
- :class:`ChunkMetadata`: Rich metadata for a processed chunk (dataclass).
- :class:`ProcessedChunk`: A chunk with full metadata and optional embedding
  (dataclass).  Primary output of tree-sitter based chunking.
- :class:`HierarchicalChunk`: Chunk with parent-child relationships
  (dataclass).

.. versionchanged:: 0.34.0
   ``Chunk`` was moved here from ``semantiscan.data_models`` (IP-AUDIT-0024).
   The old import path still works but emits a :class:`DeprecationWarning`.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field

# =========================================================================
# Chunk — generic chunk (Pydantic)
# =========================================================================


class Chunk(BaseModel):
    """
    A chunk of text extracted from a source file.

    This is the primary data structure for ingestion pipeline processing.
    Chunks are created by chunking strategies and stored in the vector database.

    .. versionchanged:: 0.34.0
       Moved from ``semantiscan.data_models`` to ``semantiscan.models.chunks``.
    """

    id: str = Field(
        ...,
        description="Unique identifier for the chunk (e.g., filepath:start_line:end_line or hash)",
    )

    content: str = Field(..., description="The actual text content of the chunk")

    metadata: dict[str, Any] = Field(
        default_factory=dict, description="Metadata associated with the chunk"
    )


# =========================================================================
# ChunkType, ChunkMetadata, ProcessedChunk, HierarchicalChunk — dataclasses
# =========================================================================


class ChunkType(str, Enum):
    """Types of code chunks recognized by tree-sitter chunker."""

    FUNCTION = "function"
    CLASS = "class"
    METHOD = "method"
    IMPORT = "import"
    STRUCT = "struct"
    IMPL = "impl"
    MODULE = "module"
    COMMENT = "comment"
    DOCSTRING = "docstring"
    FALLBACK = "fallback"
    FUNCTION_PART = "function_part"
    CLASS_PART = "class_part"


@dataclass
class ChunkMetadata:
    """
    Detailed metadata for a processed chunk.

    Provides comprehensive information about chunk source,
    location, and semantic context for retrieval and display.

    Attributes:
        file_path: Absolute path to source file
        language: Programming language (e.g., "python", "javascript")
        chunk_index: Index within file (0-based)
        total_chunks: Total chunks from this file
        chunk_type: Semantic type (function, class, etc.)
        name: Name of the semantic unit (function/class name)
        start_line: Starting line number (1-based)
        end_line: Ending line number (1-based)
        start_byte: Starting byte offset
        end_byte: Ending byte offset
        parent_class: Parent class name for methods
        docstring: Extracted docstring if present
        signature: Function/method signature
        imports_context: Relevant imports for this chunk
        part_number: If chunk is split, which part (1-based)
        total_parts: If chunk is split, total parts
        commit_sha: Git commit short hash (Phase 1 git wiring)
        commit_author: Git commit author name
        commit_date: Git commit date (ISO format string)
        commit_message: Git commit message (truncated to 200 chars)
        file_status: Git file change status (A/M/D/R)
        git_branch: Git branch name at time of ingestion
        git_repo_name: Repository name derived from remote/directory
        source_revision: SHA-256 of the raw file bytes read for a working-tree snapshot
    """

    file_path: str
    language: str = "unknown"
    chunk_index: int = 0
    total_chunks: int = 0
    chunk_type: str = ChunkType.FALLBACK.value
    name: str | None = None
    start_line: int = 0
    end_line: int = 0
    start_byte: int = 0
    end_byte: int = 0
    parent_class: str | None = None
    docstring: str | None = None
    signature: str | None = None
    imports_context: str | None = None
    part_number: int | None = None
    total_parts: int | None = None

    # Git metadata (Phase 1: git ingestion wiring)
    commit_sha: str | None = None
    commit_author: str | None = None
    commit_date: str | None = None
    commit_message: str | None = None
    file_status: str | None = None  # A=Added, M=Modified, D=Deleted, R=Renamed
    git_branch: str | None = None
    git_repo_name: str | None = None
    source_revision: str | None = None

    # Additional metadata for extensibility
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary, filtering None values."""
        result = asdict(self)
        return {k: v for k, v in result.items() if v is not None and k != "extra"}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ChunkMetadata":
        """Create from dictionary."""
        # Extract known fields
        known_fields = {f.name for f in cls.__dataclass_fields__.values() if f.name != "extra"}
        known_data = {k: v for k, v in data.items() if k in known_fields}
        extra_data = {k: v for k, v in data.items() if k not in known_fields}
        return cls(**known_data, extra=extra_data)

    def apply_git_context(self, git_context: Any) -> None:
        """Populate git metadata fields from a GitContext object.

        Mutates in-place for efficiency during bulk ingestion.

        Args:
            git_context: A ``GitContext`` dataclass instance (from
                ``semantiscan.core.git.context``).  If *None*, no-op.
        """
        if git_context is None:
            return
        self.commit_sha = getattr(git_context, "commit_sha", None)
        self.commit_author = getattr(git_context, "author", None)
        author_date = getattr(git_context, "author_date", None)
        if author_date is not None:
            self.commit_date = (
                author_date.isoformat() if hasattr(author_date, "isoformat") else str(author_date)
            )
        msg = getattr(git_context, "message", None)
        if msg is not None:
            self.commit_message = msg[:200] if len(msg) > 200 else msg
        self.file_status = getattr(git_context, "file_status", None)
        self.git_branch = getattr(git_context, "branch", None)
        self.git_repo_name = getattr(git_context, "repo_name", None)


@dataclass
class ProcessedChunk:
    """
    A processed chunk of code with full metadata.

    This is the primary output of tree-sitter based chunking,
    providing everything needed for embedding and storage.

    Attributes:
        id: Unique identifier (typically file:line_range or hash)
        content: The actual chunk text content
        metadata: Detailed metadata about the chunk
        embedding: Pre-computed embedding vector (optional)
        hash: Content hash for deduplication
    """

    id: str
    content: str
    metadata: ChunkMetadata
    embedding: list[float] | None = None
    hash: str | None = None

    def __post_init__(self):
        """Compute hash if not provided."""
        if self.hash is None:
            import hashlib

            self.hash = hashlib.sha256(self.content.encode()).hexdigest()[:16]

    @property
    def token_estimate(self) -> int:
        """Count tokens using LLMCore's shared primitive."""
        from llmcore.tokens import count_tokens

        return count_tokens(self.content)

    @property
    def line_count(self) -> int:
        """Number of lines in the chunk."""
        return self.content.count("\n") + 1

    def to_storage_dict(self) -> dict[str, Any]:
        """
        Convert to dictionary format for vector storage.

        Returns format compatible with ChromaDB/pgvector storage.
        """
        return {
            "id": self.id,
            "document": self.content,
            "metadata": self.metadata.to_dict(),
            "embedding": self.embedding,
        }

    @classmethod
    def from_storage_dict(cls, data: dict[str, Any]) -> "ProcessedChunk":
        """Create from storage dictionary."""
        return cls(
            id=data["id"],
            content=data.get("document", data.get("content", "")),
            metadata=ChunkMetadata.from_dict(data.get("metadata", {})),
            embedding=data.get("embedding"),
        )


@dataclass
class HierarchicalChunk:
    """
    A chunk with hierarchical parent-child relationships.

    Used for representing nested code structures like:
    - Classes containing methods
    - Modules containing classes
    - Namespaces containing functions

    Attributes:
        chunk: The processed chunk
        parent: Parent chunk reference (e.g., class for method)
        children: Child chunks (e.g., methods for class)
        depth: Nesting depth (0 = top-level)
    """

    chunk: ProcessedChunk
    parent: HierarchicalChunk | None = None
    children: list["HierarchicalChunk"] = field(default_factory=list)
    depth: int = 0

    @property
    def id(self) -> str:
        """Delegate to underlying chunk."""
        return self.chunk.id

    @property
    def content(self) -> str:
        """Delegate to underlying chunk."""
        return self.chunk.content

    @property
    def metadata(self) -> ChunkMetadata:
        """Delegate to underlying chunk."""
        return self.chunk.metadata

    def get_full_context(self, max_depth: int = 2) -> str:
        """
        Get chunk content with parent context.

        Args:
            max_depth: How many parent levels to include

        Returns:
            Content with parent context prepended
        """
        context_parts = []
        current = self
        depth = 0

        while current.parent and depth < max_depth:
            parent = current.parent
            # Add a summary of parent (name and signature)
            parent_summary = f"# Context: {parent.metadata.chunk_type}"
            if parent.metadata.name:
                parent_summary += f" {parent.metadata.name}"
            if parent.metadata.signature:
                parent_summary += f"\n# {parent.metadata.signature}"
            context_parts.insert(0, parent_summary)
            current = parent
            depth += 1

        context_parts.append(self.content)
        return "\n".join(context_parts)

    def flatten(self) -> list[ProcessedChunk]:
        """
        Flatten hierarchy into list of chunks.

        Returns:
            List of all chunks in pre-order traversal
        """
        result = [self.chunk]
        for child in self.children:
            result.extend(child.flatten())
        return result


# =========================================================================
# ContentType, RichChunk — rich document ingestion extensions (§17.2)
# =========================================================================


class ContentType(str, Enum):
    """Content types for rich document chunks.

    Used by :class:`RichChunk` to distinguish the modality of a chunk's
    content.  The ``content`` field always holds a textual representation
    (what gets embedded); the actual binary data is referenced via
    ``binary_ref``.

    .. versionadded:: 0.40.0
    """

    TEXT = "text"
    CODE = "code"
    IMAGE = "image"
    FORMULA = "formula"
    TABLE = "table"
    CHART = "chart"
    DIAGRAM = "diagram"
    CHEMICAL = "chemical"
    PAGE = "page"
    SECTION = "section"


@dataclass
class RichChunk(ProcessedChunk):
    """Extended chunk for rich document content.

    Inherits all :class:`ProcessedChunk` fields and adds multimodal
    support.  The ``content`` field always holds the textual representation
    (what gets embedded).  Binary data is referenced via ``binary_ref``.

    Attributes:
        content_type: Modality of this chunk's content.
        binary_ref: Blob store URI for binary data (images, etc.).
        language: BCP47 language tag.
        parent_section: Heading path (e.g., "Ch 3 > §3.2 > Signal Processing").
        alt_text: VLM-generated or HTML alt description.
        figure_index: Ordinal figure index within the document.
        page_start: Source page start (0-based).
        page_end: Source page end (0-based).
        provenance: Provenance metadata for traceability back to DocumentIR.

    .. versionadded:: 0.40.0
    """

    content_type: ContentType = ContentType.TEXT
    binary_ref: str | None = None
    language: str | None = None
    parent_section: str | None = None
    alt_text: str | None = None
    figure_index: int | None = None
    page_start: int | None = None
    page_end: int | None = None
    provenance: dict[str, Any] = field(default_factory=dict)

    def to_storage_dict(self) -> dict[str, Any]:
        """Convert to dictionary format for vector storage.

        Extends the base :meth:`ProcessedChunk.to_storage_dict` with
        rich-document-specific metadata fields.
        """
        base = super().to_storage_dict()
        rich_meta = {}
        if self.content_type != ContentType.TEXT:
            rich_meta["content_type"] = self.content_type.value
        if self.binary_ref:
            rich_meta["binary_ref"] = self.binary_ref
        if self.language:
            rich_meta["language"] = self.language
        if self.parent_section:
            rich_meta["parent_section"] = self.parent_section
        if self.alt_text:
            rich_meta["alt_text"] = self.alt_text
        if self.figure_index is not None:
            rich_meta["figure_index"] = self.figure_index
        if self.page_start is not None:
            rich_meta["page_start"] = self.page_start
        if self.page_end is not None:
            rich_meta["page_end"] = self.page_end
        if rich_meta:
            base["metadata"].update(rich_meta)
        return base
