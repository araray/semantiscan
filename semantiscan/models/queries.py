# semantiscan/models/queries.py
"""
Query-related data models for semantiscan.

These models represent the output of retrieval and RAG query operations:
- RetrievalResult: A single chunk returned by a retrieval strategy
- RetrievalBatch: A batch of results with timing metadata
- QueryResult: Complete RAG answer with sources and diagnostics

These models are designed for both library consumers and CLI output
formatting. All models support serialization to dict/JSON.

References:
    - SEMANTISCAN_SPECIFICATION.md Appendix D (Data Models Reference)
    - SEMANTISCAN_SPECIFICATION.md Section 44 (Async-First API)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class RetrievalResult:
    """A single retrieval result from any strategy.

    Represents one chunk of text retrieved from the vector store,
    enriched with relevance scoring and strategy metadata.

    Attributes:
        chunk_id: Unique identifier for the retrieved chunk.
        content: The text content of the chunk.
        score: Relevance score (higher = more relevant). The scale
               depends on the strategy: cosine similarity [0,1],
               BM25 [0, ∞), RRF rank-based, etc.
        metadata: Metadata dict from the vector store (file_path,
                  start_line, end_line, language, symbol_name, etc.)
        strategy: Name of the retrieval strategy that produced this
                  result (e.g., "vector", "hybrid", "hyde").
    """

    chunk_id: str
    content: str
    score: float
    metadata: dict[str, Any] = field(default_factory=dict)
    strategy: str = "unknown"

    def to_dict(self) -> dict[str, Any]:
        """Serialize to dictionary.

        Returns:
            Dict with all fields.
        """
        return {
            "chunk_id": self.chunk_id,
            "content": self.content,
            "score": self.score,
            "metadata": self.metadata,
            "strategy": self.strategy,
        }

    @property
    def source_file(self) -> str:
        """Shortcut to metadata['file_path'] (or 'source_file' fallback) or 'unknown'.

        All chunking strategies store the file path under the ``file_path``
        metadata key.  Legacy data may use ``source_file``, so both are tried.
        """
        return self.metadata.get("file_path", self.metadata.get("source_file", "unknown"))

    @property
    def start_line(self) -> int:
        """Shortcut to metadata['start_line'] or 0."""
        return int(self.metadata.get("start_line", 0))

    @property
    def end_line(self) -> int:
        """Shortcut to metadata['end_line'] or 0."""
        return int(self.metadata.get("end_line", 0))

    @property
    def language(self) -> str:
        """Shortcut to metadata['language'] or 'unknown'."""
        return self.metadata.get("language", "unknown")

    @property
    def symbol_name(self) -> str | None:
        """Shortcut to metadata['symbol_name'] or None."""
        return self.metadata.get("symbol_name")


@dataclass
class RetrievalBatch:
    """A batch of retrieval results with timing metadata.

    This is the standard return type from retrieval strategies.
    It wraps the results list with metadata about the retrieval
    operation itself (timing, strategy used, query transformations).

    Attributes:
        results: Ordered list of RetrievalResult (most relevant first).
        query: The original query string.
        effective_query: The query actually used for retrieval
                        (may differ from query if rewriting was applied).
        strategy: Name of the strategy that produced these results.
        duration_ms: Time taken for the retrieval operation in milliseconds.
        metadata: Additional strategy-specific metadata (e.g., BM25
                  parameters, number of expanded queries, etc.)
    """

    results: list[RetrievalResult] = field(default_factory=list)
    query: str = ""
    effective_query: str = ""
    strategy: str = "unknown"
    duration_ms: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialize to dictionary.

        Returns:
            Dict with all fields, results serialized recursively.
        """
        return {
            "results": [r.to_dict() for r in self.results],
            "query": self.query,
            "effective_query": self.effective_query,
            "strategy": self.strategy,
            "duration_ms": self.duration_ms,
            "metadata": self.metadata,
        }

    def __len__(self) -> int:
        return len(self.results)

    def __bool__(self) -> bool:
        return len(self.results) > 0


@dataclass
class QueryResult:
    """Complete result from an ask/RAG query.

    This is the top-level result returned by the public ask() API.
    It contains the synthesized answer, source attributions,
    timing information, and optional session context.

    Attributes:
        answer: The LLM-generated answer text.
        sources: List of source attributions. Each dict contains
                 at minimum: source_file, start_line, end_line, score.
        query: The original user query.
        strategy_used: The retrieval strategy that was used.
        duration_ms: Total end-to-end pipeline time in milliseconds.
        session_id: Optional session ID for conversational follow-ups.
        retrieval_results: The raw RetrievalBatch (for advanced consumers
                          who want access to individual chunks).
        model_used: The LLM model that generated the answer.
        tokens_used: Approximate token count for the LLM call.
    """

    answer: str = ""
    sources: list[dict[str, Any]] = field(default_factory=list)
    query: str = ""
    strategy_used: str = "unknown"
    duration_ms: float = 0.0
    session_id: str | None = None
    retrieval_results: RetrievalBatch | None = None
    model_used: str | None = None
    tokens_used: int | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize to dictionary (suitable for JSON output).

        Returns:
            Dict with all fields. retrieval_results is excluded
            from the default serialization to keep output concise.
        """
        return {
            "answer": self.answer,
            "sources": self.sources,
            "query": self.query,
            "strategy_used": self.strategy_used,
            "duration_ms": self.duration_ms,
            "session_id": self.session_id,
            "model_used": self.model_used,
            "tokens_used": self.tokens_used,
        }

    @property
    def has_answer(self) -> bool:
        """Whether the result contains a non-empty answer."""
        return bool(self.answer and self.answer.strip())

    @property
    def source_count(self) -> int:
        """Number of source attributions."""
        return len(self.sources)
