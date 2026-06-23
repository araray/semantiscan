# semantiscan/models/queries.py
"""
Canonical query-related data models for semantiscan.

These models represent the output of retrieval and RAG query operations:

- :class:`RetrievalMethod`: Enum of supported retrieval strategies.
- :class:`RetrievalResult`: A single chunk returned by a retrieval strategy.
- :class:`RetrievalBatch`: A batch of results with timing and diagnostic metadata.
- :class:`QueryResult`: Complete RAG answer with sources and diagnostics.
- :class:`RetrievedChunk`: Legacy Pydantic model for query pipeline results.

This module is the single source of truth for retrieval data models.
``models/retrieval.py`` is a deprecated shim that re-exports from here.

All models support serialization to dict/JSON and are designed for both
library consumers and CLI output formatting.

.. versionchanged:: 0.34.0
   ``RetrievedChunk`` was moved here from ``semantiscan.data_models``
   (IP-AUDIT-0024).

References:
    - SEMANTISCAN_SPECIFICATION.md Appendix D (Data Models Reference)
    - SEMANTISCAN_SPECIFICATION.md Section 44 (Async-First API)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

# ---------------------------------------------------------------------------
# Retrieval method enum
# ---------------------------------------------------------------------------


class RetrievalMethod(StrEnum):
    """Retrieval strategy used to find a result.

    Members double as the canonical string values stored in
    :attr:`RetrievalResult.strategy`.
    """

    VECTOR = "vector"  # Pure dense / vector similarity
    DENSE = "dense"  # Alias for VECTOR (Phase 5 naming)
    SPARSE = "sparse"  # BM25 / keyword
    HYBRID = "hybrid"  # Dense + Sparse fusion
    HYDE = "hyde"  # Hypothetical Document Embeddings
    MULTI_QUERY = "multi_query"  # Multiple query variations
    RERANKED = "reranked"  # Post-reranking result
    UNKNOWN = "unknown"  # Default / unspecified


# ---------------------------------------------------------------------------
# Single retrieval result
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Citation:
    """Typed source attribution for a retrieval result.

    The MetaStore fields are optional because vector-only retrieval can still
    cite file/line provenance without a graph metadata plane.
    """

    source: str | None = None
    start_line: int | None = None
    end_line: int | None = None
    chunk_id: str | None = None
    document_id: str | None = None
    uri: str | None = None
    chunk_pid: str | None = None
    chunk_entity_id: str | None = None
    file_entity_id: str | None = None
    repo_entity_id: str | None = None
    run_id: str | None = None
    valid_from: str | None = None
    valid_to: str | None = None
    confidence: float | None = None
    namespace: str | None = None
    provenance: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_retrieval_result(cls, result: RetrievalResult) -> Citation | None:
        """Build a citation from a retrieval result's canonical metadata."""
        if result.citation is not None:
            return result.citation
        return cls.from_metadata(
            result.metadata,
            chunk_id=result.chunk_id,
            score=result.score,
            strategy=result.strategy,
        )

    @classmethod
    def from_metadata(
        cls,
        metadata: dict[str, Any],
        *,
        chunk_id: str | None = None,
        score: float | None = None,
        strategy: str | None = None,
    ) -> Citation | None:
        """Build a citation from legacy metadata keys when any are present."""
        provenance = metadata.get("provenance")
        if not isinstance(provenance, dict):
            provenance = {}

        source = _first_metadata(metadata, "file_path", "source_file", "source", "path", "uri", "url")
        start_line = _optional_int(metadata.get("start_line"))
        end_line = _optional_int(metadata.get("end_line"))
        citation_values = {
            "source": source,
            "start_line": start_line,
            "end_line": end_line,
            "chunk_id": chunk_id or _first_metadata(metadata, "chunk_id", "id"),
            "document_id": _first_metadata(metadata, "document_id", "doc_id", "repo_name"),
            "uri": _first_metadata(metadata, "uri", "url"),
            "chunk_pid": _first_metadata(metadata, "chunk_pid", "pid", "metastore_pid"),
            "chunk_entity_id": _first_metadata(
                metadata,
                "chunk_entity_id",
                "entity_id",
                "metastore_entity_id",
            ),
            "file_entity_id": _first_metadata(metadata, "file_entity_id"),
            "repo_entity_id": _first_metadata(metadata, "repo_entity_id"),
            "run_id": _first_metadata(metadata, "run_id", "source_run"),
            "valid_from": _first_metadata(metadata, "valid_from"),
            "valid_to": _first_metadata(metadata, "valid_to"),
            "confidence": _optional_float(metadata.get("confidence", score)),
            "namespace": _first_metadata(metadata, "namespace"),
        }
        provenance_fields = {
            key: value
            for key, value in citation_values.items()
            if key not in {"chunk_id", "confidence"} and value is not None
        }

        if not provenance_fields and not provenance:
            return None

        return cls(
            **citation_values,
            provenance=provenance,
            metadata={
                key: value
                for key, value in {
                    "strategy": strategy,
                    "language": metadata.get("language"),
                    "chunk_type": metadata.get("chunk_type"),
                    "symbol_name": metadata.get("symbol_name"),
                }.items()
                if value is not None
            },
        )

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> Citation | None:
        """Deserialize an optional citation dictionary."""
        if not data:
            return None
        return cls(
            source=data.get("source", data.get("source_file")),
            start_line=_optional_int(data.get("start_line")),
            end_line=_optional_int(data.get("end_line")),
            chunk_id=data.get("chunk_id"),
            document_id=data.get("document_id"),
            uri=data.get("uri"),
            chunk_pid=data.get("chunk_pid", data.get("metastore_pid")),
            chunk_entity_id=data.get("chunk_entity_id", data.get("metastore_entity_id")),
            file_entity_id=data.get("file_entity_id"),
            repo_entity_id=data.get("repo_entity_id"),
            run_id=data.get("run_id"),
            valid_from=data.get("valid_from"),
            valid_to=data.get("valid_to"),
            confidence=_optional_float(data.get("confidence", data.get("score"))),
            namespace=data.get("namespace"),
            provenance=data.get("provenance", {}) if isinstance(data.get("provenance"), dict) else {},
            metadata=data.get("metadata", {}) if isinstance(data.get("metadata"), dict) else {},
        )

    @property
    def source_file(self) -> str:
        """Backward-compatible source label for older consumers."""
        return self.source or "unknown"

    @property
    def metastore_entity_id(self) -> str | None:
        """Alias for llmcore's older adapter naming."""
        return self.chunk_entity_id

    @property
    def metastore_pid(self) -> str | None:
        """Alias for llmcore's older adapter naming."""
        return self.chunk_pid

    @property
    def score(self) -> float:
        """Backward-compatible alias for older citation consumers."""
        return self.confidence or 0.0

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON-compatible dictionary."""
        return {
            "source": self.source,
            "source_file": self.source_file,
            "start_line": self.start_line,
            "end_line": self.end_line,
            "chunk_id": self.chunk_id,
            "document_id": self.document_id,
            "uri": self.uri,
            "chunk_pid": self.chunk_pid,
            "chunk_entity_id": self.chunk_entity_id,
            "file_entity_id": self.file_entity_id,
            "repo_entity_id": self.repo_entity_id,
            "metastore_entity_id": self.metastore_entity_id,
            "metastore_pid": self.metastore_pid,
            "run_id": self.run_id,
            "valid_from": self.valid_from,
            "valid_to": self.valid_to,
            "confidence": self.confidence,
            "score": self.score,
            "namespace": self.namespace,
            "provenance": dict(self.provenance),
            "metadata": dict(self.metadata),
        }


def _first_metadata(metadata: dict[str, Any], *keys: str) -> str | None:
    """Return the first non-empty metadata value as a string."""
    for key in keys:
        value = metadata.get(key)
        if value is not None and value != "":
            return str(value)
    return None


def _optional_int(value: Any) -> int | None:
    if value is None or value == "":
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _optional_float(value: Any) -> float | None:
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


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
               BM25 [0, inf), RRF rank-based, etc.
        metadata: Metadata dict from the vector store (file_path,
                  start_line, end_line, language, symbol_name, etc.)
        strategy: Name of the retrieval strategy that produced this
                  result (e.g., "vector", "hybrid", "hyde").
        distance: Raw distance metric (for dense retrieval).
        bm25_score: BM25 score (for sparse/hybrid).
        rerank_score: Reranking score if reranked.
        explanation: Optional explanation of why this matched.
    """

    chunk_id: str
    content: str
    score: float
    metadata: dict[str, Any] = field(default_factory=dict)
    strategy: str = "unknown"
    distance: float | None = None
    bm25_score: float | None = None
    rerank_score: float | None = None
    explanation: str | None = None
    citation: Citation | None = None

    # -- Serialization -------------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        """Serialize to dictionary.

        Returns:
            Dict with all fields.  Optional scoring fields are only
            included when non-None.
        """
        d: dict[str, Any] = {
            "chunk_id": self.chunk_id,
            "content": self.content,
            "score": self.score,
            "metadata": self.metadata,
            "strategy": self.strategy,
        }
        if self.distance is not None:
            d["distance"] = self.distance
        if self.bm25_score is not None:
            d["bm25_score"] = self.bm25_score
        if self.rerank_score is not None:
            d["rerank_score"] = self.rerank_score
        if self.explanation is not None:
            d["explanation"] = self.explanation
        if self.citation is not None:
            d["citation"] = self.citation.to_dict()
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RetrievalResult:
        """Construct from a dictionary.

        Handles legacy field names (``id`` -> ``chunk_id``,
        ``retrieval_method`` -> ``strategy``, ``document`` -> ``content``).

        Args:
            data: Dict with at least ``chunk_id``/``id`` and ``content``.

        Returns:
            New :class:`RetrievalResult` instance.
        """
        return cls(
            chunk_id=data.get("chunk_id", data.get("id", "")),
            content=data.get("content", data.get("document", "")),
            score=data.get("score", 0.0),
            metadata=data.get("metadata", {}),
            strategy=data.get("strategy", data.get("retrieval_method", "unknown")),
            distance=data.get("distance"),
            bm25_score=data.get("bm25_score"),
            rerank_score=data.get("rerank_score"),
            explanation=data.get("explanation"),
            citation=Citation.from_dict(data.get("citation")),
        )

    @classmethod
    def from_raw_result(
        cls,
        raw: dict[str, Any],
        method: str = "dense",
    ) -> RetrievalResult:
        """Create from a raw vector-storage result.

        Handles various result formats from different backends
        (ChromaDB, pgvector, etc.) and normalises distance -> score.

        Args:
            raw: Raw dict from a backend query.
            method: Retrieval method label.

        Returns:
            New :class:`RetrievalResult` instance.
        """
        content = raw.get("document", raw.get("content", raw.get("text", "")))
        score = raw.get("score", 0.0)
        distance = raw.get("distance")

        # Convert distance to score if needed (lower distance = higher score)
        if distance is not None and score == 0.0:
            # Normalise: cosine distance typically 0-2, convert to 0-1 score
            score = max(0.0, 1.0 - (distance / 2.0))

        return cls(
            chunk_id=raw.get("chunk_id", raw.get("id", "")),
            content=content,
            score=score,
            metadata=raw.get("metadata", {}),
            strategy=method,
            distance=distance,
            citation=Citation.from_dict(raw.get("citation"))
            or Citation.from_metadata(
                raw.get("metadata", {}),
                chunk_id=raw.get("chunk_id", raw.get("id", "")),
                score=score,
                strategy=method,
            ),
        )

    # -- Context formatting ---------------------------------------------------

    def to_context_string(self, include_source: bool = True) -> str:
        """Format as a context string for LLM prompts.

        Args:
            include_source: Whether to include file/line annotations.

        Returns:
            Formatted string suitable for LLM context windows.
        """
        parts: list[str] = []

        if include_source:
            source_info = f"[Source: {self.source_file}"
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

    def to_citation(self) -> Citation | None:
        """Return a typed citation for this retrieval result."""
        return Citation.from_retrieval_result(self)

    # -- Metadata property shortcuts ------------------------------------------

    @property
    def source_file(self) -> str:
        """Shortcut to metadata['file_path'] (or 'source_file' fallback) or 'unknown'.

        All chunking strategies store the file path under the ``file_path``
        metadata key.  Legacy data may use ``source_file``, so both are tried.
        """
        if self.citation is not None and self.citation.source:
            return self.citation.source
        return self.metadata.get("file_path", self.metadata.get("source_file", "unknown"))

    @property
    def start_line(self) -> int:
        """Shortcut to metadata['start_line'] or 0."""
        if self.citation is not None and self.citation.start_line is not None:
            return self.citation.start_line
        return _optional_int(self.metadata.get("start_line")) or 0

    @property
    def end_line(self) -> int:
        """Shortcut to metadata['end_line'] or 0."""
        if self.citation is not None and self.citation.end_line is not None:
            return self.citation.end_line
        return _optional_int(self.metadata.get("end_line")) or 0

    @property
    def language(self) -> str:
        """Shortcut to metadata['language'] or 'unknown'."""
        return self.metadata.get("language", "unknown")

    @property
    def symbol_name(self) -> str | None:
        """Shortcut to metadata['symbol_name'] or None."""
        return self.metadata.get("symbol_name")

    @property
    def chunk_type(self) -> str:
        """Shortcut to metadata['chunk_type'] or 'unknown'."""
        return self.metadata.get("chunk_type", "unknown")


# ---------------------------------------------------------------------------
# Batch of retrieval results
# ---------------------------------------------------------------------------


@dataclass
class RetrievalBatch:
    """A batch of retrieval results with timing and diagnostic metadata.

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
        total_found: Total matches before top_k cutoff.
        hypotheticals: HyDE hypothetical documents (if used).
        expanded_queries: Multi-query expansions (if used).
    """

    results: list[RetrievalResult] = field(default_factory=list)
    query: str = ""
    effective_query: str = ""
    strategy: str = "unknown"
    duration_ms: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)
    total_found: int = 0
    hypotheticals: list[str] | None = None
    expanded_queries: list[str] | None = None

    # -- Serialization -------------------------------------------------------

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
            "total_found": self.total_found,
        }

    # -- Container protocol ---------------------------------------------------

    def __len__(self) -> int:
        return len(self.results)

    def __bool__(self) -> bool:
        return len(self.results) > 0

    def __iter__(self):
        return iter(self.results)

    def __getitem__(self, idx: int) -> RetrievalResult:
        return self.results[idx]

    # -- Aggregate properties -------------------------------------------------

    @property
    def top_result(self) -> RetrievalResult | None:
        """Highest-scoring result, or ``None`` if empty."""
        return self.results[0] if self.results else None

    @property
    def avg_score(self) -> float:
        """Average score across results."""
        if not self.results:
            return 0.0
        return sum(r.score for r in self.results) / len(self.results)

    @property
    def max_score(self) -> float:
        """Maximum score across results."""
        if not self.results:
            return 0.0
        return max(r.score for r in self.results)

    @property
    def min_score(self) -> float:
        """Minimum score across results."""
        if not self.results:
            return 0.0
        return min(r.score for r in self.results)

    # -- Batch operations -----------------------------------------------------

    def filter_by_score(self, min_score: float) -> RetrievalBatch:
        """Return new batch with only results at or above *min_score*.

        Args:
            min_score: Minimum relevance score threshold.

        Returns:
            New :class:`RetrievalBatch` with filtered results.
        """
        filtered = [r for r in self.results if r.score >= min_score]
        return RetrievalBatch(
            results=filtered,
            query=self.query,
            effective_query=self.effective_query,
            strategy=self.strategy,
            duration_ms=self.duration_ms,
            metadata=self.metadata,
            total_found=len(filtered),
            hypotheticals=self.hypotheticals,
            expanded_queries=self.expanded_queries,
        )

    def deduplicate(self, by: str = "content") -> RetrievalBatch:
        """Remove duplicate results.

        Args:
            by: Field to deduplicate by -- ``"chunk_id"``, ``"content"``,
                or ``"hash"`` (MD5 of content).  ``"content"`` and
                ``"hash"`` are equivalent.

        Returns:
            New :class:`RetrievalBatch` with duplicates removed.
        """
        import hashlib

        seen: set[str] = set()
        unique: list[RetrievalResult] = []

        for result in self.results:
            if by == "chunk_id":
                key = result.chunk_id
            else:  # "content" or "hash"
                key = hashlib.md5(result.content.encode(), usedforsecurity=False).hexdigest()

            if key not in seen:
                seen.add(key)
                unique.append(result)

        return RetrievalBatch(
            results=unique,
            query=self.query,
            effective_query=self.effective_query,
            strategy=self.strategy,
            duration_ms=self.duration_ms,
            metadata=self.metadata,
            total_found=self.total_found,
            hypotheticals=self.hypotheticals,
            expanded_queries=self.expanded_queries,
        )

    def to_context_string(
        self,
        max_results: int | None = None,
        include_sources: bool = True,
        separator: str = "\n\n---\n\n",
    ) -> str:
        """Format all results as a combined context string for LLM prompts.

        Args:
            max_results: Maximum number of results to include.
            include_sources: Whether to include source annotations.
            separator: Separator between individual result blocks.

        Returns:
            Combined context string.
        """
        results_to_use = self.results[:max_results] if max_results else self.results
        return separator.join(
            r.to_context_string(include_source=include_sources) for r in results_to_use
        )


# ---------------------------------------------------------------------------
# RAG query result
# ---------------------------------------------------------------------------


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


# ---------------------------------------------------------------------------
# RetrievedChunk — Pydantic model for query pipeline results
# ---------------------------------------------------------------------------


class RetrievedChunk(BaseModel):
    """
    A chunk retrieved from the vector database during query processing.

    This data structure is designed for easy consumption by llmchat, allowing
    it to either:

    1. Concatenate chunks into a context_str
    2. Map chunks into explicitly_staged_items for llmcore.chat()

    .. versionchanged:: 0.34.0
       Moved from ``semantiscan.data_models`` to ``semantiscan.models.queries``.
    """

    content: str = Field(..., description="The chunk's text content")

    file_path: str = Field(..., description="Source file path for the chunk")

    start_line: int = Field(
        default=0, description="Starting line number in the source file (0 if unavailable)"
    )

    end_line: int = Field(
        default=0, description="Ending line number in the source file (0 if unavailable)"
    )

    score: float = Field(
        default=0.0, description="Relevance/similarity score from retrieval (0.0-1.0 range typical)"
    )

    # Additional metadata that might be useful
    chunk_type: str | None = Field(
        default=None, description="Type of chunk (e.g., 'function', 'class', 'text')"
    )

    language: str | None = Field(default=None, description="Programming language of the chunk")

    repo_name: str | None = Field(default=None, description="Repository name if available")

    commit_hash: str | None = Field(default=None, description="Git commit hash if available")

    citation: dict[str, Any] | None = Field(
        default=None,
        description="Optional typed source citation preserved from canonical retrieval results",
    )

    def to_context_string(self, include_source_info: bool = True) -> str:
        """
        Convert this chunk to a formatted context string for LLM prompts.

        Args:
            include_source_info: Whether to include source file and line info

        Returns:
            Formatted string suitable for inclusion in LLM context

        Example output::

            [Source: auth.py:10-15, relevance: 0.95]
            def authenticate(user, password):
                return check_credentials(user, password)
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

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "content": "def authenticate(user, password):\n    return True",
                "file_path": "auth.py",
                "start_line": 10,
                "end_line": 11,
                "score": 0.95,
                "chunk_type": "function",
                "language": "python",
            }
        }
    )
