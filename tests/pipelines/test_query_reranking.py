# tests/pipelines/test_query_reranking.py
"""
Tests for reranker integration in the QueryPipeline shim.

After P0-1 consolidation, reranking is handled by api.retrieve() via the
``rerank`` parameter — QueryPipeline passes it through from its config.

Verifies that:
- QueryPipeline.retrieve() passes rerank=True to api.retrieve_sync when enabled
- QueryPipeline.retrieve() passes rerank=False when disabled (default)
- RetrievalConfig accepts and validates rerank fields
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from semantiscan.data_models import RetrievedChunk

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_retrieved_chunk(
    content: str = "def foo(): pass",
    file_path: str = "src/test.py",
    score: float = 0.8,
    start_line: int = 1,
    end_line: int = 5,
) -> RetrievedChunk:
    """Create a RetrievedChunk for testing."""
    return RetrievedChunk(
        content=content,
        file_path=file_path,
        start_line=start_line,
        end_line=end_line,
        score=score,
        chunk_type="function",
        language="python",
    )


@dataclass
class _FakeResult:
    content: str = "def foo(): pass"
    score: float = 0.8
    chunk_id: str = "chunk-0"
    metadata: dict = field(default_factory=lambda: {"file_path": "test.py"})


@dataclass
class _FakeBatch:
    results: list = field(default_factory=list)
    query: str = "test"
    effective_query: str = "test"
    strategy: str = "vector"
    duration_ms: float = 5.0


# ---------------------------------------------------------------------------
# Patched __init__ (same as in test_query_pipeline_llmcore_integration.py)
# ---------------------------------------------------------------------------


def _patched_init(self, config, llmcore_instance):
    """Replacement __init__ that doesn't need real backends."""
    import warnings

    from semantiscan.config_models import AppConfig

    if llmcore_instance is None:
        raise TypeError("llmcore_instance cannot be None")

    warnings.warn("QueryPipeline is deprecated.", DeprecationWarning, stacklevel=2)
    self.config = AppConfig.model_validate(config)
    self._embedder = MagicMock()
    self._storage = MagicMock()
    self._llm = MagicMock()
    self._collection = self.config.database.collection_name
    self.llmcore_instance = llmcore_instance


def _minimal_config(rerank: bool = False, rerank_model: str | None = None) -> dict:
    """Minimal AppConfig dict with rerank settings."""
    return {
        "database": {"type": "chromadb", "path": ":memory:", "collection_name": "test"},
        "metadata_store": {
            "enable": False,
            "type": "sqlite",
            "path": ":memory:",
            "table_name": "t",
            "ingestion_log_table_name": "l",
            "file_history_table_name": "h",
        },
        "embeddings": {
            "default_model": "m",
            "models": {
                "m": {
                    "provider": "sentence-transformers",
                    "model_name": "all-MiniLM-L6-v2",
                    "device": "cpu",
                    "max_request_tokens": 8000,
                    "tokenizer_name": "",
                    "uses_doc_query_prefixes": False,
                }
            },
        },
        "chunking": {
            "default_strategy": "RecursiveSplitter",
            "strategies": {},
            "parameters": {"RecursiveSplitter": {"chunk_size": 500, "chunk_overlap": 50}},
        },
        "retrieval": {
            "top_k": 5,
            "strategy": "dense",
            "rerank": rerank,
            "rerank_model": rerank_model,
        },
        "llm": {
            "default_provider": "test",
            "providers": {
                "test": {
                    "provider": "ollama",
                    "model_name": "test-model",
                    "base_url": "http://localhost:11434",
                    "parameters": {},
                },
            },
        },
        "logging": {
            "log_level_console": "ERROR",
            "log_file_enabled": False,
            "log_directory": "/tmp",
            "log_filename_template": "t.log",
            "log_level_file": "ERROR",
            "log_format": "%(message)s",
        },
        "discovery": {"use_gitignore": False, "excluded_dirs": [], "excluded_files": []},
        "ingestion": {
            "embedding_workers": 1,
            "batch_size": 10,
            "git": {"enabled": False, "default_ref": "HEAD", "ingestion_mode": "snapshot"},
        },
    }


# ---------------------------------------------------------------------------
# Test: retrieve() passes rerank to api.retrieve_sync
# ---------------------------------------------------------------------------


class TestRetrieveReranking:
    """Verify the shim correctly passes rerank/rerank_model through to api."""

    @patch("semantiscan.pipelines.query.QueryPipeline.__init__", _patched_init)
    @patch("semantiscan.api.retrieve_sync")
    def test_rerank_true_passed_to_api(self, mock_retrieve):
        """When config.retrieval.rerank=True, retrieve_sync gets rerank=True."""
        from semantiscan.pipelines.query import QueryPipeline

        mock_retrieve.return_value = _FakeBatch(results=[_FakeResult(content="chunk 1", score=0.9)])

        pipeline = QueryPipeline(
            config=_minimal_config(rerank=True, rerank_model="my-model"),
            llmcore_instance=MagicMock(),
        )
        pipeline.retrieve("test query")

        call_kw = mock_retrieve.call_args[1]
        assert call_kw["rerank"] is True
        assert call_kw["rerank_model"] == "my-model"

    @patch("semantiscan.pipelines.query.QueryPipeline.__init__", _patched_init)
    @patch("semantiscan.api.retrieve_sync")
    def test_rerank_false_passed_to_api(self, mock_retrieve):
        """When config.retrieval.rerank=False (default), rerank=False is passed."""
        from semantiscan.pipelines.query import QueryPipeline

        mock_retrieve.return_value = _FakeBatch(results=[])

        pipeline = QueryPipeline(
            config=_minimal_config(rerank=False),
            llmcore_instance=MagicMock(),
        )
        pipeline.retrieve("test query")

        call_kw = mock_retrieve.call_args[1]
        assert call_kw["rerank"] is False

    @patch("semantiscan.pipelines.query.QueryPipeline.__init__", _patched_init)
    @patch("semantiscan.api.retrieve_sync")
    def test_retrieve_converts_results_to_chunks(self, mock_retrieve):
        """Results from api.retrieve_sync are converted to RetrievedChunk."""
        from semantiscan.pipelines.query import QueryPipeline

        mock_retrieve.return_value = _FakeBatch(
            results=[
                _FakeResult(content="chunk A", score=0.95),
                _FakeResult(content="chunk B", score=0.85),
            ]
        )

        pipeline = QueryPipeline(
            config=_minimal_config(rerank=True),
            llmcore_instance=MagicMock(),
        )
        chunks = pipeline.retrieve("test query")

        assert len(chunks) == 2
        assert all(isinstance(c, RetrievedChunk) for c in chunks), (
            f"Expected RetrievedChunk, got types: {[type(c).__qualname__ for c in chunks]}"
        )
        assert chunks[0].content == "chunk A"
        assert chunks[0].score == 0.95

    @patch("semantiscan.pipelines.query.QueryPipeline.__init__", _patched_init)
    @patch("semantiscan.api.retrieve_sync")
    def test_retrieve_empty_when_api_fails(self, mock_retrieve):
        """retrieve() returns [] on error, not crash."""
        from semantiscan.pipelines.query import QueryPipeline

        mock_retrieve.side_effect = RuntimeError("backend down")

        pipeline = QueryPipeline(
            config=_minimal_config(rerank=True),
            llmcore_instance=MagicMock(),
        )
        result = pipeline.retrieve("query")

        assert result == []


# ---------------------------------------------------------------------------
# Test: RetrievalConfig rerank fields
# ---------------------------------------------------------------------------


class TestRetrievalConfigRerankFields:
    """Verify that RetrievalConfig accepts and validates rerank fields."""

    def test_rerank_defaults_false(self):
        """rerank defaults to False."""
        from semantiscan.config_models import RetrievalConfig

        config = RetrievalConfig()
        assert config.rerank is False
        assert config.rerank_model is None

    def test_rerank_can_be_enabled(self):
        """rerank can be set to True via constructor."""
        from semantiscan.config_models import RetrievalConfig

        config = RetrievalConfig(rerank=True, rerank_model="cross-encoder/ms-marco-MiniLM-L-6-v2")
        assert config.rerank is True
        assert config.rerank_model == "cross-encoder/ms-marco-MiniLM-L-6-v2"

    def test_rerank_model_optional(self):
        """rerank_model can be None (auto-select)."""
        from semantiscan.config_models import RetrievalConfig

        config = RetrievalConfig(rerank=True)
        assert config.rerank is True
        assert config.rerank_model is None
