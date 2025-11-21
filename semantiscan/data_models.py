# semantiscan/data_models.py
"""
Data models for semantiscan.

This module defines the core data structures used throughout semantiscan:
- Chunk: Represents a chunk of text extracted from a source file
- RetrievedChunk: Represents a chunk retrieved from the vector database with metadata

Phase 4, Step 4.3: Added RetrievedChunk for query pipeline results.
"""

from pydantic import BaseModel, Field
from typing import Optional, Dict, Any, List


class Chunk(BaseModel):
    """
    Represents a chunk of text extracted from a source file.

    This is the primary data structure for ingestion pipeline processing.
    Chunks are created by chunking strategies and stored in the vector database.
    """

    id: str = Field(
        ...,
        description="Unique identifier for the chunk (e.g., filepath:start_line:end_line or hash)"
    )

    content: str = Field(
        ...,
        description="The actual text content of the chunk"
    )

    metadata: Dict[str, Any] = Field(
        default_factory=dict,
        description="Metadata associated with the chunk"
    )

    # Example metadata fields (can be extended):
    # - file_path: Optional[str] = None
    # - start_line: Optional[int] = None
    # - end_line: Optional[int] = None
    # - language: Optional[str] = None
    # - chunk_type: Optional[str] = None  # e.g., 'function', 'class', 'paragraph', 'yaml_doc'
    # - repo_name: Optional[str] = None
    # - commit_hash: Optional[str] = None


class RetrievedChunk(BaseModel):
    """
    Represents a chunk retrieved from the vector database during query processing.

    This data structure is designed for easy consumption by llmchat, allowing
    it to either:
    1. Concatenate chunks into a context_str
    2. Map chunks into explicitly_staged_items for llmcore.chat()

    Phase 4, Step 4.3: Added to provide stable contract between semantiscan
    and llmchat for RAG query results.
    """

    content: str = Field(
        ...,
        description="The chunk's text content"
    )

    file_path: str = Field(
        ...,
        description="Source file path for the chunk"
    )

    start_line: int = Field(
        default=0,
        description="Starting line number in the source file (0 if unavailable)"
    )

    end_line: int = Field(
        default=0,
        description="Ending line number in the source file (0 if unavailable)"
    )

    score: float = Field(
        default=0.0,
        description="Relevance/similarity score from retrieval (0.0-1.0 range typical)"
    )

    # Additional metadata that might be useful
    chunk_type: Optional[str] = Field(
        default=None,
        description="Type of chunk (e.g., 'function', 'class', 'text')"
    )

    language: Optional[str] = Field(
        default=None,
        description="Programming language of the chunk"
    )

    repo_name: Optional[str] = Field(
        default=None,
        description="Repository name if available"
    )

    commit_hash: Optional[str] = Field(
        default=None,
        description="Git commit hash if available"
    )

    def to_context_string(self, include_source_info: bool = True) -> str:
        """
        Convert this chunk to a formatted context string for LLM prompts.

        Args:
            include_source_info: Whether to include source file and line info

        Returns:
            Formatted string suitable for inclusion in LLM context

        Example output:
```
            [Source: auth.py:10-15, relevance: 0.95]
            def authenticate(user, password):
                return check_credentials(user, password)
```
        """
        parts = []

        if include_source_info:
            source_info = f"[Source: {self.file_path}"
            if self.start_line > 0:
                if self.end_line > self.start_line:
                    source_info += f":{self.start_line}-{self.end_line}"
                else:
                    source_info += f":{self.start_line}"
            if self.score > 0:
                source_info += f", relevance: {self.score:.2f}"
            source_info += "]"
            parts.append(source_info)

        parts.append(self.content)

        return "\n".join(parts)

    class Config:
        """Pydantic configuration."""
        json_schema_extra = {
            "example": {
                "content": "def authenticate(user, password):\n    return True",
                "file_path": "auth.py",
                "start_line": 10,
                "end_line": 11,
                "score": 0.95,
                "chunk_type": "function",
                "language": "python"
            }
        }
