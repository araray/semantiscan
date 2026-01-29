# semantiscan/models/retrieval.py
"""
Retrieval result data models for Phase 5.

Provides structured representations of retrieval results from
various strategies (dense, sparse, hybrid, HyDE, multi-query).
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional


class RetrievalMethod(str, Enum):
    """Retrieval strategy used to find the result."""

    DENSE = "dense"  # Pure vector similarity
    SPARSE = "sparse"  # BM25/keyword
    HYBRID = "hybrid"  # Dense + Sparse fusion
    HYDE = "hyde"  # Hypothetical Document Embeddings
    MULTIQUERY = "multiquery"  # Multiple query variations
    RERANKED = "reranked"  # Post-reranking result


@dataclass
class RetrievalResult:
    """
    A single retrieval result with score and metadata.

    Represents a document/chunk retrieved by any strategy,
    providing uniform interface for downstream processing.

    Attributes:
        id: Unique identifier of the chunk
        content: The chunk text content
        score: Relevance score (interpretation depends on method)
        metadata: Chunk metadata (file_path, line numbers, etc.)
        retrieval_method: Which strategy found this result
        distance: Raw distance metric (for dense retrieval)
        bm25_score: BM25 score (for sparse/hybrid)
        rerank_score: Reranking score if reranked
        explanation: Optional explanation of why this matched
    """

    id: str
    content: str
    score: float
    metadata: Dict[str, Any] = field(default_factory=dict)
    retrieval_method: str = RetrievalMethod.DENSE.value
    distance: Optional[float] = None
    bm25_score: Optional[float] = None
    rerank_score: Optional[float] = None
    explanation: Optional[str] = None

    @property
    def file_path(self) -> str:
        """Extract file path from metadata."""
        return self.metadata.get("file_path", "")

    @property
    def start_line(self) -> int:
        """Extract start line from metadata."""
        return self.metadata.get("start_line", 0)

    @property
    def end_line(self) -> int:
        """Extract end line from metadata."""
        return self.metadata.get("end_line", 0)

    @property
    def chunk_type(self) -> str:
        """Extract chunk type from metadata."""
        return self.metadata.get("chunk_type", "unknown")

    @property
    def language(self) -> str:
        """Extract language from metadata."""
        return self.metadata.get("language", "unknown")

    def to_context_string(self, include_source: bool = True) -> str:
        """
        Format as context string for LLM prompt.

        Args:
            include_source: Whether to include source information

        Returns:
            Formatted string for LLM context
        """
        parts = []

        if include_source:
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

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "id": self.id,
            "content": self.content,
            "score": self.score,
            "metadata": self.metadata,
            "retrieval_method": self.retrieval_method,
            "distance": self.distance,
            "bm25_score": self.bm25_score,
            "rerank_score": self.rerank_score,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "RetrievalResult":
        """Create from dictionary."""
        return cls(
            id=data["id"],
            content=data.get("content", data.get("document", "")),
            score=data.get("score", 0.0),
            metadata=data.get("metadata", {}),
            retrieval_method=data.get("retrieval_method", RetrievalMethod.DENSE.value),
            distance=data.get("distance"),
            bm25_score=data.get("bm25_score"),
            rerank_score=data.get("rerank_score"),
        )

    @classmethod
    def from_raw_result(
        cls,
        raw: Dict[str, Any],
        method: str = RetrievalMethod.DENSE.value,
    ) -> "RetrievalResult":
        """
        Create from raw vector storage result.

        Handles various result formats from different backends.
        """
        # Handle different field names
        content = raw.get("document", raw.get("content", raw.get("text", "")))
        score = raw.get("score", 0.0)
        distance = raw.get("distance")

        # Convert distance to score if needed (lower distance = higher score)
        if distance is not None and score == 0.0:
            # Normalize: cosine distance typically 0-2, convert to 0-1 score
            score = max(0.0, 1.0 - (distance / 2.0))

        return cls(
            id=raw.get("id", ""),
            content=content,
            score=score,
            metadata=raw.get("metadata", {}),
            retrieval_method=method,
            distance=distance,
        )


@dataclass
class RetrievalBatch:
    """
    A batch of retrieval results with aggregated metrics.

    Used to track retrieval quality and performance across
    multiple results from a single query.

    Attributes:
        query: The original query string
        results: List of retrieval results
        total_found: Total matches before top_k cutoff
        retrieval_method: Primary retrieval strategy used
        execution_time_ms: Time taken for retrieval
        hypotheticals: HyDE hypothetical documents (if used)
        expanded_queries: Multi-query expansions (if used)
    """

    query: str
    results: List[RetrievalResult]
    total_found: int = 0
    retrieval_method: str = RetrievalMethod.DENSE.value
    execution_time_ms: float = 0.0
    hypotheticals: Optional[List[str]] = None
    expanded_queries: Optional[List[str]] = None

    def __len__(self) -> int:
        """Number of results."""
        return len(self.results)

    def __iter__(self):
        """Iterate over results."""
        return iter(self.results)

    def __getitem__(self, idx: int) -> RetrievalResult:
        """Get result by index."""
        return self.results[idx]

    @property
    def top_result(self) -> Optional[RetrievalResult]:
        """Get highest-scoring result."""
        return self.results[0] if self.results else None

    @property
    def avg_score(self) -> float:
        """Average score across results."""
        if not self.results:
            return 0.0
        return sum(r.score for r in self.results) / len(self.results)

    @property
    def max_score(self) -> float:
        """Maximum score."""
        if not self.results:
            return 0.0
        return max(r.score for r in self.results)

    @property
    def min_score(self) -> float:
        """Minimum score."""
        if not self.results:
            return 0.0
        return min(r.score for r in self.results)

    def filter_by_score(self, min_score: float) -> "RetrievalBatch":
        """Return new batch with only results above threshold."""
        filtered = [r for r in self.results if r.score >= min_score]
        return RetrievalBatch(
            query=self.query,
            results=filtered,
            total_found=len(filtered),
            retrieval_method=self.retrieval_method,
            execution_time_ms=self.execution_time_ms,
            hypotheticals=self.hypotheticals,
            expanded_queries=self.expanded_queries,
        )

    def to_context_string(
        self,
        max_results: Optional[int] = None,
        include_sources: bool = True,
        separator: str = "\n\n---\n\n",
    ) -> str:
        """
        Format all results as context for LLM.

        Args:
            max_results: Maximum number of results to include
            include_sources: Whether to include source information
            separator: Separator between results

        Returns:
            Combined context string
        """
        results_to_use = self.results[:max_results] if max_results else self.results
        return separator.join(
            r.to_context_string(include_source=include_sources) for r in results_to_use
        )

    def deduplicate(self, by: str = "content") -> "RetrievalBatch":
        """
        Remove duplicate results.

        Args:
            by: Field to deduplicate by ("id", "content", or "hash")

        Returns:
            New batch with duplicates removed
        """
        seen = set()
        unique = []

        for result in self.results:
            if by == "id":
                key = result.id
            elif by == "content":
                import hashlib

                key = hashlib.md5(result.content.encode()).hexdigest()
            else:
                key = result.id

            if key not in seen:
                seen.add(key)
                unique.append(result)

        return RetrievalBatch(
            query=self.query,
            results=unique,
            total_found=self.total_found,
            retrieval_method=self.retrieval_method,
            execution_time_ms=self.execution_time_ms,
            hypotheticals=self.hypotheticals,
            expanded_queries=self.expanded_queries,
        )
