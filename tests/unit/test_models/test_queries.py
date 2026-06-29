# tests/unit/test_models/test_queries.py
"""
Tests for semantiscan query-related data models.

Verifies:
- RetrievalResult serialization and property shortcuts
- RetrievalBatch container behavior
- QueryResult end-to-end serialization
"""

from semantiscan.models.queries import Citation, QueryResult, RetrievalBatch, RetrievalResult


class TestRetrievalResult:
    """Tests for RetrievalResult dataclass."""

    def test_basic_construction(self):
        """Can construct with all required fields."""
        result = RetrievalResult(
            chunk_id="chunk_001",
            content="def hello(): pass",
            score=0.95,
            metadata={"source_file": "main.py", "start_line": 1, "end_line": 1},
            strategy="vector",
        )
        assert result.chunk_id == "chunk_001"
        assert result.score == 0.95
        assert result.strategy == "vector"

    def test_default_strategy(self):
        """Strategy defaults to 'unknown'."""
        result = RetrievalResult(chunk_id="x", content="y", score=0.5)
        assert result.strategy == "unknown"

    def test_to_dict_roundtrip(self):
        """to_dict() produces a complete serializable dict."""
        result = RetrievalResult(
            chunk_id="c1",
            content="code",
            score=0.8,
            metadata={"language": "python"},
            strategy="hybrid",
        )
        d = result.to_dict()
        assert d["chunk_id"] == "c1"
        assert d["score"] == 0.8
        assert d["metadata"]["language"] == "python"
        assert d["strategy"] == "hybrid"

    def test_property_shortcuts(self):
        """Metadata shortcuts return correct values or defaults."""
        result = RetrievalResult(
            chunk_id="c1",
            content="code",
            score=0.5,
            metadata={
                "source_file": "auth.py",
                "start_line": 10,
                "end_line": 20,
                "language": "python",
                "symbol_name": "authenticate",
            },
        )
        assert result.source_file == "auth.py"
        assert result.start_line == 10
        assert result.end_line == 20
        assert result.language == "python"
        assert result.symbol_name == "authenticate"

    def test_property_defaults_for_missing_metadata(self):
        """Shortcuts return safe defaults when metadata keys are absent."""
        result = RetrievalResult(chunk_id="c1", content="code", score=0.5)
        assert result.source_file == "unknown"
        assert result.start_line == 0
        assert result.end_line == 0
        assert result.language == "unknown"
        assert result.symbol_name is None

    def test_source_file_from_file_path_key(self):
        """source_file reads from 'file_path' metadata (chunking strategies use this key)."""
        result = RetrievalResult(
            chunk_id="c1",
            content="code",
            score=0.5,
            metadata={"file_path": "src/main.py", "start_line": 1, "end_line": 10},
        )
        assert result.source_file == "src/main.py"

    def test_source_file_prefers_file_path_over_source_file(self):
        """When both keys exist, file_path takes priority."""
        result = RetrievalResult(
            chunk_id="c1",
            content="code",
            score=0.5,
            metadata={"file_path": "new.py", "source_file": "legacy.py"},
        )
        assert result.source_file == "new.py"

    def test_citation_field_is_optional_and_omitted_when_absent(self):
        """Plain retrieval results do not synthesize citation during serialization."""
        result = RetrievalResult(
            chunk_id="chunk-plain",
            content="code",
            score=0.7,
            metadata={"file_path": "plain.py", "start_line": 2},
        )

        assert result.citation is None
        assert "citation" not in result.to_dict()

    def test_source_file_prefers_typed_citation(self):
        """Typed citation fields override legacy metadata shortcuts."""
        result = RetrievalResult(
            chunk_id="chunk-1",
            content="code",
            score=0.9,
            metadata={"file_path": "legacy.py", "start_line": 1, "end_line": 2},
            citation=Citation(source="typed.py", start_line=10, end_line=12),
        )

        assert result.source_file == "typed.py"
        assert result.start_line == 10
        assert result.end_line == 12

    def test_typed_citation_includes_metastore_provenance(self):
        """Retrieval results can build typed citation metadata on demand."""
        result = RetrievalResult(
            chunk_id="chunk-1",
            content="code",
            score=0.91,
            metadata={
                "file_path": "src/main.py",
                "start_line": "7",
                "end_line": 12,
                "chunk_entity_id": "entity-1",
                "chunk_pid": "pid-1",
                "run_id": "run-1",
                "valid_from": "2026-06-01T00:00:00Z",
                "valid_to": "2026-06-18T00:00:00Z",
                "namespace": "repo:main",
                "provenance": {"namespace": "parser"},
                "language": "python",
                "chunk_type": "function",
                "symbol_name": "main",
            },
            strategy="hybrid",
        )

        citation = result.to_citation()

        assert isinstance(citation, Citation)
        assert citation.chunk_id == "chunk-1"
        assert citation.source_file == "src/main.py"
        assert citation.start_line == 7
        assert citation.end_line == 12
        assert citation.metastore_entity_id == "entity-1"
        assert citation.metastore_pid == "pid-1"
        assert citation.run_id == "run-1"
        assert citation.valid_from == "2026-06-01T00:00:00Z"
        assert citation.valid_to == "2026-06-18T00:00:00Z"
        assert citation.confidence == 0.91
        assert citation.score == 0.91
        assert citation.namespace == "repo:main"
        assert citation.provenance == {"namespace": "parser"}
        assert citation.metadata == {
            "strategy": "hybrid",
            "language": "python",
            "chunk_type": "function",
            "symbol_name": "main",
        }

    def test_citation_roundtrip(self):
        """Explicit citation objects are serialized and restored."""
        original = RetrievalResult(
            chunk_id="chunk-1",
            content="code",
            score=0.8,
            metadata={"file_path": "legacy.py"},
            citation=Citation(
                source="src/main.py",
                start_line=3,
                end_line=9,
                chunk_pid="pid-1",
                chunk_entity_id="entity-1",
                file_entity_id="file-1",
                repo_entity_id="repo-1",
                confidence=0.8,
                namespace="repo:main",
            ),
        )

        restored = RetrievalResult.from_dict(original.to_dict())

        assert restored.citation is not None
        assert restored.citation.source == "src/main.py"
        assert restored.citation.start_line == 3
        assert restored.citation.end_line == 9
        assert restored.citation.chunk_pid == "pid-1"
        assert restored.citation.chunk_entity_id == "entity-1"
        assert restored.citation.file_entity_id == "file-1"
        assert restored.citation.repo_entity_id == "repo-1"
        assert restored.citation.confidence == 0.8
        assert restored.citation.namespace == "repo:main"

    def test_from_raw_result_populates_citation_from_metadata(self):
        """Raw backend results expose typed citation when metadata has provenance."""
        result = RetrievalResult.from_raw_result(
            {
                "id": "chunk-raw",
                "document": "code",
                "score": 0.88,
                "metadata": {
                    "file_path": "raw.py",
                    "start_line": "4",
                    "end_line": "6",
                    "metastore_entity_id": "entity-raw",
                    "metastore_pid": "pid-raw",
                },
            },
            method="dense",
        )

        assert result.citation is not None
        assert result.citation.source == "raw.py"
        assert result.citation.start_line == 4
        assert result.citation.end_line == 6
        assert result.citation.chunk_entity_id == "entity-raw"
        assert result.citation.chunk_pid == "pid-raw"
        assert result.citation.confidence == 0.88


class TestRetrievalBatch:
    """Tests for RetrievalBatch container."""

    def test_empty_batch(self):
        """Empty batch has correct defaults."""
        batch = RetrievalBatch()
        assert len(batch) == 0
        assert not batch  # falsy when empty
        assert batch.strategy == "unknown"
        assert batch.duration_ms == 0.0

    def test_batch_with_results(self):
        """Batch with results is truthy and countable."""
        results = [
            RetrievalResult(chunk_id="c1", content="a", score=0.9),
            RetrievalResult(chunk_id="c2", content="b", score=0.8),
        ]
        batch = RetrievalBatch(
            results=results,
            query="test query",
            effective_query="test query expanded",
            strategy="hybrid",
            duration_ms=42.5,
        )
        assert len(batch) == 2
        assert batch  # truthy when non-empty
        assert batch.strategy == "hybrid"

    def test_to_dict(self):
        """to_dict() serializes nested results."""
        batch = RetrievalBatch(
            results=[
                RetrievalResult(chunk_id="c1", content="a", score=0.9),
            ],
            query="q",
            strategy="vector",
            duration_ms=10.0,
        )
        d = batch.to_dict()
        assert len(d["results"]) == 1
        assert d["results"][0]["chunk_id"] == "c1"
        assert d["strategy"] == "vector"
        assert d["duration_ms"] == 10.0


class TestQueryResult:
    """Tests for QueryResult (RAG answer)."""

    def test_basic_construction(self):
        """Can construct with all fields."""
        result = QueryResult(
            answer="Auth uses JWT tokens.",
            sources=[{"source_file": "auth.py", "score": 0.9}],
            query="How does auth work?",
            strategy_used="hybrid",
            duration_ms=150.0,
            model_used="gpt-4o-mini",
        )
        assert result.has_answer is True
        assert result.source_count == 1

    def test_empty_answer(self):
        """has_answer is False for empty/whitespace answer."""
        result = QueryResult(answer="")
        assert result.has_answer is False

        result2 = QueryResult(answer="   ")
        assert result2.has_answer is False

    def test_to_dict_excludes_retrieval_batch(self):
        """to_dict() does not include the raw retrieval_results."""
        batch = RetrievalBatch(results=[])
        result = QueryResult(
            answer="test",
            query="q",
            retrieval_results=batch,
        )
        d = result.to_dict()
        assert "retrieval_results" not in d
        assert d["answer"] == "test"

    def test_to_dict_includes_all_fields(self):
        """to_dict() includes all serializable fields."""
        result = QueryResult(
            answer="answer",
            sources=[{"file": "a.py"}],
            query="q",
            strategy_used="vector",
            duration_ms=50.0,
            session_id="sess_1",
            model_used="gpt-4o",
            tokens_used=500,
        )
        d = result.to_dict()
        assert d["session_id"] == "sess_1"
        assert d["model_used"] == "gpt-4o"
        assert d["tokens_used"] == 500
