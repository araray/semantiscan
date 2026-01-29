# semantiscan/models/chunks.py
"""
Chunk data models for Phase 5 advanced chunking.

These models provide enhanced metadata for tree-sitter based
chunking, including AST information, hierarchical relationships,
and detailed source location tracking.
"""

from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional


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
    """

    file_path: str
    language: str = "unknown"
    chunk_index: int = 0
    total_chunks: int = 0
    chunk_type: str = ChunkType.FALLBACK.value
    name: Optional[str] = None
    start_line: int = 0
    end_line: int = 0
    start_byte: int = 0
    end_byte: int = 0
    parent_class: Optional[str] = None
    docstring: Optional[str] = None
    signature: Optional[str] = None
    imports_context: Optional[str] = None
    part_number: Optional[int] = None
    total_parts: Optional[int] = None

    # Additional metadata for extensibility
    extra: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary, filtering None values."""
        result = asdict(self)
        return {k: v for k, v in result.items() if v is not None and k != "extra"}

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ChunkMetadata":
        """Create from dictionary."""
        # Extract known fields
        known_fields = {f.name for f in cls.__dataclass_fields__.values() if f.name != "extra"}
        known_data = {k: v for k, v in data.items() if k in known_fields}
        extra_data = {k: v for k, v in data.items() if k not in known_fields}
        return cls(**known_data, extra=extra_data)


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
    embedding: Optional[List[float]] = None
    hash: Optional[str] = None

    def __post_init__(self):
        """Compute hash if not provided."""
        if self.hash is None:
            import hashlib

            self.hash = hashlib.sha256(self.content.encode()).hexdigest()[:16]

    @property
    def token_estimate(self) -> int:
        """Estimate token count (~4 chars per token for code)."""
        return len(self.content) // 4

    @property
    def line_count(self) -> int:
        """Number of lines in the chunk."""
        return self.content.count("\n") + 1

    def to_storage_dict(self) -> Dict[str, Any]:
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
    def from_storage_dict(cls, data: Dict[str, Any]) -> "ProcessedChunk":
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
    parent: Optional["HierarchicalChunk"] = None
    children: List["HierarchicalChunk"] = field(default_factory=list)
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

    def flatten(self) -> List[ProcessedChunk]:
        """
        Flatten hierarchy into list of chunks.

        Returns:
            List of all chunks in pre-order traversal
        """
        result = [self.chunk]
        for child in self.children:
            result.extend(child.flatten())
        return result
