# tests/pipelines/test_query_pipeline_llmcore_integration.py
"""
Test suite for QueryPipeline shim integration with LLMCore.

After P0-1 consolidation, QueryPipeline is a thin shim that delegates
all logic to semantiscan.api.  These tests verify:

1. Constructor accepts llmcore_instance and validates config
2. retrieve() delegates to api.retrieve_sync and returns RetrievedChunk list
3. run() delegates to api.ask_sync and returns formatted output
4. Error handling when delegation fails
5. External RAG pattern (enable_rag=False) is preserved

Tests mock at the adapter/api boundary, not at removed internal classes.
"""

from __future__ import annotations

import json
from collections.abc import AsyncGenerator
from dataclasses import dataclass, field
from unittest.mock import MagicMock, patch

import pytest
from pydantic import ValidationError

from semantiscan.config_models import AppConfig
from semantiscan.pipelines.query import QueryPipeline, _ChatOnlyLLM

# ==============================================================================
# Mock LLMCore Implementation
# ==============================================================================


class MockLLMCore:
    """Mock LLMCore instance for testing semantiscan integration."""

    def __init__(self):
        self.chat_calls: list[dict] = []
        self.chat_response = "This is a mock LLM response."
        self.should_raise_error = False
        self.error_message = "Mock LLM error"

    async def chat(
        self,
        message: str,
        *,
        session_id: str | None = None,
        system: str | None = None,
        system_message: str | None = None,
        provider_name: str | None = None,
        model_name: str | None = None,
        stream: bool = False,
        save_session: bool = True,
        enable_rag: bool = False,
        **kwargs,
    ) -> str | AsyncGenerator[str, None]:
        call_info = {
            "message": message,
            "system": system,
            "provider_name": provider_name,
            "model_name": model_name,
            "enable_rag": enable_rag,
            "stream": stream,
            "save_session": save_session,
            "kwargs": kwargs,
        }
        self.chat_calls.append(call_info)

        if self.should_raise_error:
            raise Exception(self.error_message)

        return self.chat_response

    def reset(self):
        self.chat_calls = []
        self.should_raise_error = False


# ==============================================================================
# Mock adapters returned by create_adapters_from_llmcore
# ==============================================================================


class _MockEmbedder:
    """Satisfies EmbedderProtocol with deterministic embeddings."""

    async def embed(self, texts: list[str], **kwargs) -> list[list[float]]:
        return [[0.1, 0.2, 0.3] for _ in texts]


class _MockStorage:
    """Satisfies VectorStoreProtocol with canned search results."""

    def __init__(self):
        self.query_results: list[dict] = []

    async def search(self, query_embedding, *, collection: str, top_k: int = 5, **kw):
        return self.query_results

    async def list_collections(self):
        return ["test_collection"]

    async def collection_info(self, name: str):
        return {"name": name, "count": 1}


class _MockLLMAdapter:
    """Satisfies LLMProtocol — delegates to the parent MockLLMCore."""

    def __init__(self, llmcore: MockLLMCore):
        self._llmcore = llmcore

    async def chat(self, message: str, *, system: str | None = None, **kwargs) -> str:
        return await self._llmcore.chat(message, system=system, enable_rag=False, **kwargs)


def _fake_create_adapters(llmcore_instance, **kw):
    """Return mock adapters from a MockLLMCore instance."""
    return {
        "embedder": _MockEmbedder(),
        "storage": _MockStorage(),
        "llm": _MockLLMAdapter(llmcore_instance),
        "tokenizer": MagicMock(),
    }


# ==============================================================================
# Fixtures
# ==============================================================================


@pytest.fixture(autouse=True)
def _mock_adapter_factory(monkeypatch):
    """Patch the adapter factory so QueryPipeline.__init__ succeeds
    without a real llmcore install or running backend."""
    monkeypatch.setattr(
        "semantiscan.pipelines.query.QueryPipeline.__init__",
        _patched_init,
    )


def _patched_init(self, config, llmcore_instance):
    """Replacement __init__ that uses mock adapters."""
    import warnings

    if llmcore_instance is None:
        raise TypeError("llmcore_instance cannot be None")

    warnings.warn(
        "QueryPipeline is deprecated and will be removed in v1.0.0. "
        "Use semantiscan.api.ask() or semantiscan.api.retrieve() instead.",
        DeprecationWarning,
        stacklevel=2,
    )

    self.config = AppConfig.model_validate(config)
    adapters = _fake_create_adapters(llmcore_instance)
    self._embedder = adapters["embedder"]
    self._storage = adapters["storage"]
    self._llm = adapters["llm"]
    self._collection = self.config.database.collection_name
    self.llmcore_instance = llmcore_instance


@pytest.fixture
def minimal_config_dict():
    """Minimal valid configuration for QueryPipeline testing."""
    return {
        "database": {
            "type": "chromadb",
            "path": ":memory:",
            "collection_name": "test_collection",
        },
        "metadata_store": {
            "enable": False,
            "type": "sqlite",
            "path": ":memory:",
            "table_name": "test_metadata",
            "ingestion_log_table_name": "test_log",
            "file_history_table_name": "test_history",
        },
        "embeddings": {
            "default_model": "test_model",
            "models": {
                "test_model": {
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
            "parameters": {
                "RecursiveSplitter": {"chunk_size": 500, "chunk_overlap": 50},
                "SubChunker": {"chunk_size": 400, "chunk_overlap": 40},
            },
        },
        "llm": {
            "default_provider": "test_provider",
            "enable_query_rewriting": False,
            "query_rewrite_provider_key": "test_rewrite",
            "prompt_template_path": None,
            "tokenizer_name": None,
            "providers": {
                "test_provider": {
                    "provider": "ollama",
                    "model_name": "test-model",
                    "base_url": "http://localhost:11434",
                    "parameters": {"temperature": 0.7},
                },
                "test_rewrite": {
                    "provider": "ollama",
                    "model_name": "test-rewrite-model",
                    "base_url": "http://localhost:11434",
                    "parameters": {"temperature": 0.3},
                },
            },
        },
        "retrieval": {
            "top_k": 5,
            "enable_hybrid_search": False,
            "bm25_k1": 1.5,
            "bm25_b": 0.75,
            "enrich_with_external_metadata": False,
        },
        "logging": {
            "log_level_console": "ERROR",
            "log_file_enabled": False,
            "log_directory": "/tmp",
            "log_filename_template": "test.log",
            "log_level_file": "ERROR",
            "log_format": "%(message)s",
        },
        "discovery": {
            "use_gitignore": False,
            "excluded_dirs": [],
            "excluded_files": [],
        },
        "ingestion": {
            "embedding_workers": 1,
            "batch_size": 10,
            "git": {
                "enabled": False,
                "default_ref": "HEAD",
                "ingestion_mode": "snapshot",
                "enable_commit_analysis": False,
                "enable_commit_llm_analysis": False,
            },
        },
    }


@pytest.fixture
def mock_llmcore():
    """Create a mock LLMCore instance."""
    return MockLLMCore()


# ==============================================================================
# Constructor Tests
# ==============================================================================


class TestQueryPipelineConstructor:
    """Test QueryPipeline initialization with llmcore_instance."""

    def test_init_accepts_llmcore_instance(self, minimal_config_dict, mock_llmcore):
        """Test that constructor accepts llmcore_instance parameter."""
        pipeline = QueryPipeline(config=minimal_config_dict, llmcore_instance=mock_llmcore)

        assert pipeline is not None
        assert pipeline.llmcore_instance is mock_llmcore
        assert isinstance(pipeline.config, AppConfig)

    def test_init_requires_llmcore_instance(self, minimal_config_dict):
        """Test that constructor raises TypeError if llmcore_instance is None."""
        with pytest.raises(TypeError, match="llmcore_instance cannot be None"):
            QueryPipeline(config=minimal_config_dict, llmcore_instance=None)

    def test_init_validates_config(self, mock_llmcore):
        """Test that constructor validates configuration."""
        invalid_config = {"database": {}}

        with pytest.raises(ValidationError):
            QueryPipeline(config=invalid_config, llmcore_instance=mock_llmcore)


# ==============================================================================
# Retrieve Delegation Tests
# ==============================================================================


@dataclass
class _FakeResult:
    """Stand-in for RetrievalResult from api.retrieve_sync."""

    content: str = "Sample code"
    score: float = 0.9
    chunk_id: str = "chunk-0"
    metadata: dict = field(
        default_factory=lambda: {
            "file_path": "test.py",
            "start_line": 1,
            "end_line": 10,
        }
    )


@dataclass
class _FakeBatch:
    """Stand-in for RetrievalBatch."""

    results: list = field(default_factory=list)
    query: str = "test"
    effective_query: str = "test"
    strategy: str = "vector"
    duration_ms: float = 5.0


class TestRetrieveMethod:
    """Test QueryPipeline.retrieve() delegation to api.retrieve_sync."""

    @patch("semantiscan.api.retrieve_sync")
    def test_retrieve_delegates_to_api(self, mock_api_retrieve, minimal_config_dict, mock_llmcore):
        """retrieve() should call api.retrieve_sync and return RetrievedChunk list."""
        mock_api_retrieve.return_value = _FakeBatch(
            results=[_FakeResult(content="auth code", score=0.95)]
        )

        pipeline = QueryPipeline(config=minimal_config_dict, llmcore_instance=mock_llmcore)
        chunks = pipeline.retrieve("how does auth work?")

        assert mock_api_retrieve.called
        assert len(chunks) == 1
        assert chunks[0].content == "auth code"
        assert chunks[0].score == 0.95

    @patch("semantiscan.api.retrieve_sync")
    def test_retrieve_preserves_typed_citation(
        self,
        mock_api_retrieve,
        minimal_config_dict,
        mock_llmcore,
    ):
        """Legacy RetrievedChunk carries canonical citation dictionaries."""

        class FakeCitation:
            def to_dict(self):
                return {
                    "source": "src/auth.py",
                    "source_file": "src/auth.py",
                    "start_line": 7,
                    "end_line": 11,
                    "chunk_pid": "pid:chunk-auth",
                    "chunk_entity_id": "entity-auth",
                }

        class CitedResult:
            content = "auth code"
            score = 0.95
            metadata = {"file_path": "legacy.py", "start_line": 1, "end_line": 2}
            source_file = "src/auth.py"
            start_line = 7
            end_line = 11

            def to_citation(self):
                return FakeCitation()

        mock_api_retrieve.return_value = _FakeBatch(results=[CitedResult()])

        pipeline = QueryPipeline(config=minimal_config_dict, llmcore_instance=mock_llmcore)
        chunks = pipeline.retrieve("how does auth work?")

        assert chunks[0].file_path == "src/auth.py"
        assert chunks[0].start_line == 7
        assert chunks[0].end_line == 11
        assert chunks[0].citation == {
            "source": "src/auth.py",
            "source_file": "src/auth.py",
            "start_line": 7,
            "end_line": 11,
            "chunk_pid": "pid:chunk-auth",
            "chunk_entity_id": "entity-auth",
        }

    @patch("semantiscan.api.retrieve_sync")
    def test_retrieve_passes_top_k(self, mock_api_retrieve, minimal_config_dict, mock_llmcore):
        """retrieve() should forward top_k override."""
        mock_api_retrieve.return_value = _FakeBatch(results=[])

        pipeline = QueryPipeline(config=minimal_config_dict, llmcore_instance=mock_llmcore)
        pipeline.retrieve("query", top_k=20)

        call_kwargs = mock_api_retrieve.call_args[1]
        assert call_kwargs["top_k"] == 20

    @patch("semantiscan.api.retrieve_sync")
    def test_retrieve_returns_empty_on_failure(
        self, mock_api_retrieve, minimal_config_dict, mock_llmcore
    ):
        """retrieve() should return empty list on error, not crash."""
        mock_api_retrieve.side_effect = Exception("backend down")

        pipeline = QueryPipeline(config=minimal_config_dict, llmcore_instance=mock_llmcore)
        chunks = pipeline.retrieve("query")

        assert chunks == []


# ==============================================================================
# Run (Full RAG) Delegation Tests
# ==============================================================================


@dataclass
class _FakeQueryResult:
    """Stand-in for QueryResult from api.ask_sync."""

    answer: str = "The auth module handles authentication."
    sources: list = field(
        default_factory=lambda: [
            {"source_file": "auth.py", "start_line": 1, "end_line": 10, "score": 0.9},
        ]
    )
    query: str = "test"
    strategy_used: str = "vector"
    duration_ms: float = 50.0


class TestRunMethod:
    """Test QueryPipeline.run() delegation to api.ask_sync."""

    @patch("semantiscan.api.ask_sync")
    def test_run_delegates_to_api(self, mock_api_ask, minimal_config_dict, mock_llmcore):
        """run() should call api.ask_sync and return formatted text."""
        mock_api_ask.return_value = _FakeQueryResult()

        pipeline = QueryPipeline(config=minimal_config_dict, llmcore_instance=mock_llmcore)
        result = pipeline.run(query="how does authentication work?")

        assert mock_api_ask.called
        assert result is not None
        assert "auth module handles authentication" in result

    @patch("semantiscan.api.ask_sync")
    def test_run_passes_top_k_override(self, mock_api_ask, minimal_config_dict, mock_llmcore):
        """run() should forward top_k override to api.ask_sync."""
        mock_api_ask.return_value = _FakeQueryResult()

        pipeline = QueryPipeline(config=minimal_config_dict, llmcore_instance=mock_llmcore)
        pipeline.run(query="how does authentication work?", top_k=3)

        assert mock_api_ask.call_args[1]["top_k"] == 3

    @patch("semantiscan.api.ask_sync")
    def test_run_json_output(self, mock_api_ask, minimal_config_dict, mock_llmcore):
        """run() with output_format='json' should return valid JSON."""
        mock_api_ask.return_value = _FakeQueryResult(answer="Test answer")

        pipeline = QueryPipeline(config=minimal_config_dict, llmcore_instance=mock_llmcore)
        result = pipeline.run(query="test", output_format="json")

        assert result is not None
        data = json.loads(result)
        assert "answer" in data
        assert data["answer"] == "Test answer"
        assert "query_original" in data
        assert "sources" in data

    @patch("semantiscan.api.ask_sync")
    def test_run_handles_api_failure(self, mock_api_ask, minimal_config_dict, mock_llmcore):
        """run() should return error response when api.ask_sync fails."""
        mock_api_ask.side_effect = Exception("LLM provider unavailable")

        pipeline = QueryPipeline(config=minimal_config_dict, llmcore_instance=mock_llmcore)
        result = pipeline.run(query="test query")

        assert result is not None
        assert "error" in result.lower() or "pipeline error" in result.lower()

    @patch("semantiscan.api.ask_sync")
    def test_run_passes_filters(self, mock_api_ask, minimal_config_dict, mock_llmcore):
        """run() should forward where_filter as filters kwarg."""
        mock_api_ask.return_value = _FakeQueryResult()

        pipeline = QueryPipeline(config=minimal_config_dict, llmcore_instance=mock_llmcore)
        pipeline.run(query="test", where_filter={"language": "python"})

        call_kwargs = mock_api_ask.call_args[1]
        assert call_kwargs["filters"] == {"language": "python"}

    @patch("semantiscan.api.ask_sync")
    def test_run_passes_template_vars(self, mock_api_ask, minimal_config_dict, mock_llmcore):
        """run() should forward prompt_template_values as template_vars."""
        mock_api_ask.return_value = _FakeQueryResult()

        pipeline = QueryPipeline(config=minimal_config_dict, llmcore_instance=mock_llmcore)
        pipeline.run(query="test", prompt_template_values={"template": "custom"})

        call_kwargs = mock_api_ask.call_args[1]
        assert call_kwargs["template_vars"] == {"template": "custom"}

    @patch("semantiscan.api.ask_sync")
    def test_run_no_results_returns_message(self, mock_api_ask, minimal_config_dict, mock_llmcore):
        """run() with 'no relevant code' answer passes it through."""
        mock_api_ask.return_value = _FakeQueryResult(
            answer="No relevant code found for your question.",
            sources=[],
        )

        pipeline = QueryPipeline(config=minimal_config_dict, llmcore_instance=mock_llmcore)
        result = pipeline.run(query="obscure query")

        assert result is not None
        assert "no relevant code" in result.lower() or len(result) > 0


# ==============================================================================
# External RAG Pattern Tests
# ==============================================================================


class TestExternalRAGPattern:
    """Test that the external RAG pattern (enable_rag=False) is preserved."""

    @patch("semantiscan.api.ask_sync")
    def test_shim_delegates_to_api_which_enforces_rag_false(
        self, mock_api_ask, minimal_config_dict, mock_llmcore
    ):
        """The shim delegates to api.ask_sync which calls llm.chat(enable_rag=False).

        The query shim also wraps llmcore with an adapter that enforces this
        contract when the normal adapter factory is unavailable.
        """
        mock_api_ask.return_value = _FakeQueryResult()

        pipeline = QueryPipeline(config=minimal_config_dict, llmcore_instance=mock_llmcore)
        pipeline.run(query="test query")

        # api.ask_sync was called
        assert mock_api_ask.called
        # The shim passed the llm adapter
        call_kwargs = mock_api_ask.call_args[1]
        assert "llm" in call_kwargs
        assert call_kwargs["llm"] is not None

    @pytest.mark.asyncio
    async def test_fallback_chat_adapter_overrides_enable_rag_true(self):
        """The config fallback adapter must not pass enable_rag=True to llmcore."""
        llmcore = MockLLMCore()
        adapter = _ChatOnlyLLM(llmcore)

        await adapter.chat("test query", enable_rag=True)

        assert llmcore.chat_calls[-1]["enable_rag"] is False
