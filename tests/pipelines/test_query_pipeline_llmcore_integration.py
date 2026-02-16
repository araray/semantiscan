# tests/pipelines/test_query_pipeline_llmcore_integration.py
"""
Test suite for QueryPipeline integration with LLMCore.

This test suite validates that QueryPipeline correctly integrates with llmcore
by testing:
1. Constructor accepts llmcore_instance parameter
2. Query rewriting delegates to llmcore.chat()
3. Answer generation delegates to llmcore.chat() with enable_rag=False
4. Complete end-to-end query pipeline with mock llmcore
5. Error handling when llmcore operations fail

These tests use a mock LLMCore instance to avoid external dependencies.
"""

from collections.abc import AsyncGenerator

import pytest

from semantiscan.config_models import AppConfig
from semantiscan.pipelines.query import QueryPipeline

# ==============================================================================
# Mock LLMCore Implementation
# ==============================================================================


class MockLLMCore:
    """Mock LLMCore instance for testing semantiscan integration."""

    def __init__(self):
        """Initialize mock with call tracking."""
        self.chat_calls = []
        self.chat_response = "This is a mock LLM response."
        self.should_raise_error = False
        self.error_message = "Mock LLM error"

    async def chat(
        self,
        message: str,
        *,
        session_id: str | None = None,
        system_message: str | None = None,
        provider_name: str | None = None,
        model_name: str | None = None,
        stream: bool = False,
        save_session: bool = True,
        enable_rag: bool = False,
        **kwargs,
    ) -> str | AsyncGenerator[str, None]:
        """Mock chat method that records calls and returns configurable responses."""
        # Record the call for inspection
        call_info = {
            "message": message,
            "provider_name": provider_name,
            "model_name": model_name,
            "enable_rag": enable_rag,
            "stream": stream,
            "save_session": save_session,
            "kwargs": kwargs,
        }
        self.chat_calls.append(call_info)

        # Simulate error if configured
        if self.should_raise_error:
            raise Exception(self.error_message)

        # Return mock response
        return self.chat_response

    def reset(self):
        """Reset call tracking."""
        self.chat_calls = []
        self.should_raise_error = False


# ==============================================================================
# Fixtures
# ==============================================================================


@pytest.fixture(autouse=True)
def _mock_pipeline_internals(monkeypatch):
    """Mock heavy components so tests focus on llmcore interaction."""
    from unittest.mock import MagicMock

    mock_emb = MagicMock(name="EmbeddingManager")
    mock_emb.return_value = MagicMock(name="EmbeddingManager()")
    monkeypatch.setattr("semantiscan.pipelines.query.EmbeddingManager", mock_emb)

    mock_vc = MagicMock(name="create_vector_client")
    monkeypatch.setattr("semantiscan.pipelines.query.create_vector_client", mock_vc)

    mock_retriever_cls = MagicMock(name="Retriever")
    mock_retriever_cls.return_value = MagicMock(name="Retriever()")
    monkeypatch.setattr("semantiscan.pipelines.query.Retriever", mock_retriever_cls)

    monkeypatch.setattr(
        "semantiscan.pipelines.query.get_tokenizer",
        lambda *a, **kw: lambda text: len(text.split()),
    )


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
        """Test that QueryPipeline constructor accepts llmcore_instance parameter."""
        # This should not raise any errors
        pipeline = QueryPipeline(config=minimal_config_dict, llmcore_instance=mock_llmcore)

        assert pipeline is not None
        assert pipeline.llmcore_instance is mock_llmcore
        assert isinstance(pipeline.config, AppConfig)

    def test_init_requires_llmcore_instance(self, minimal_config_dict):
        """Test that QueryPipeline raises TypeError if llmcore_instance is None."""
        with pytest.raises(TypeError, match="llmcore_instance cannot be None"):
            QueryPipeline(config=minimal_config_dict, llmcore_instance=None)

    def test_init_validates_config(self, mock_llmcore):
        """Test that QueryPipeline validates configuration on initialization."""
        invalid_config = {
            "database": {},  # Missing required fields
            # Missing other required sections
        }

        with pytest.raises(Exception):  # Should raise validation error
            QueryPipeline(config=invalid_config, llmcore_instance=mock_llmcore)


# ==============================================================================
# Query Rewriting Tests
# ==============================================================================


class TestQueryRewriting:
    """Test query rewriting integration with llmcore."""

    @pytest.fixture
    def pipeline_with_rewriting(self, minimal_config_dict, mock_llmcore):
        """Create pipeline with query rewriting enabled."""
        config = minimal_config_dict.copy()
        config["llm"]["enable_query_rewriting"] = True
        return QueryPipeline(config=config, llmcore_instance=mock_llmcore)

    def test_rewriting_calls_llmcore(self, pipeline_with_rewriting, mock_llmcore):
        """Test that query rewriting calls llmcore.chat()."""
        # Configure mocks
        pipeline_with_rewriting.retriever.retrieve.return_value = []
        mock_llmcore.chat_response = "rewritten query keywords"

        # Run pipeline
        pipeline_with_rewriting.run(query="how does auth work?")

        # Verify llmcore.chat() was called for rewriting
        assert len(mock_llmcore.chat_calls) > 0

        # Find the rewriting call (should mention "rewrite" in prompt)
        rewrite_calls = [
            call for call in mock_llmcore.chat_calls if "rewrite" in call["message"].lower()
        ]
        assert len(rewrite_calls) == 1

        rewrite_call = rewrite_calls[0]
        assert rewrite_call["enable_rag"] is False
        assert rewrite_call["save_session"] is False
        assert "how does auth work?" in rewrite_call["message"]

    def test_rewriting_uses_configured_provider(self, pipeline_with_rewriting, mock_llmcore):
        """Test that query rewriting uses the configured provider and model."""
        # Configure mocks
        pipeline_with_rewriting.retriever.retrieve.return_value = []

        # Run pipeline
        pipeline_with_rewriting.run(query="test query")

        # Find the rewriting call
        rewrite_calls = [
            call for call in mock_llmcore.chat_calls if "rewrite" in call["message"].lower()
        ]

        rewrite_call = rewrite_calls[0]
        assert rewrite_call["provider_name"] == "ollama"
        assert rewrite_call["model_name"] == "test-rewrite-model"

    def test_rewriting_failure_uses_original_query(self, pipeline_with_rewriting, mock_llmcore):
        """Test that pipeline uses original query if rewriting fails."""
        # Configure mocks to simulate failure
        pipeline_with_rewriting.retriever.retrieve.return_value = []
        mock_llmcore.should_raise_error = True
        mock_llmcore.error_message = "Rewriting failed"

        # Run pipeline - should not crash, should use original query
        pipeline_with_rewriting.run(query="original query")

        # Pipeline should have attempted rewriting but continued with original
        assert len(mock_llmcore.chat_calls) > 0


# ==============================================================================
# Answer Generation Tests
# ==============================================================================


class TestAnswerGeneration:
    """Test answer generation integration with llmcore."""

    @pytest.fixture
    def pipeline(self, minimal_config_dict, mock_llmcore):
        """Create pipeline instance."""
        return QueryPipeline(config=minimal_config_dict, llmcore_instance=mock_llmcore)

    def test_answer_generation_calls_llmcore(self, pipeline, mock_llmcore):
        """Test that answer generation calls llmcore.chat()."""
        # Configure mocks
        pipeline.retriever.retrieve.return_value = [
            {
                "content": "Sample code chunk",
                "metadata": {"file_path": "test.py"},
                "score": 0.95,
            }
        ]
        mock_llmcore.chat_response = "Based on the context, auth works by..."

        # Run pipeline
        pipeline.run(query="how does auth work?")

        # Verify llmcore.chat() was called for answer generation
        assert len(mock_llmcore.chat_calls) > 0

        # The last call should be for answer generation
        answer_call = mock_llmcore.chat_calls[-1]

        # Verify critical parameters
        assert answer_call["enable_rag"] is False  # CRITICAL!
        assert answer_call["save_session"] is False

        # Verify prompt includes context and query
        assert "Sample code chunk" in answer_call["message"]
        assert "how does auth work?" in answer_call["message"]

    def test_answer_generation_uses_default_provider(self, pipeline, mock_llmcore):
        """Test that answer generation uses the default configured provider."""
        # Configure mocks
        pipeline.retriever.retrieve.return_value = [
            {
                "content": "Sample code",
                "metadata": {"file_path": "test.py"},
                "score": 0.9,
            }
        ]

        # Run pipeline
        pipeline.run(query="test query")

        # Check the answer generation call
        answer_call = mock_llmcore.chat_calls[-1]
        assert answer_call["provider_name"] == "ollama"
        assert answer_call["model_name"] == "test-model"

    def test_answer_generation_includes_retrieved_context(self, pipeline, mock_llmcore):
        """Test that answer generation prompt includes retrieved context."""
        # Configure mocks with specific content
        test_chunks = [
            {
                "content": "def authenticate(user, password):\n    return True",
                "metadata": {"file_path": "auth.py", "line_start": 10, "line_end": 11},
                "score": 0.95,
            },
            {
                "content": "class User:\n    def __init__(self, name):\n        self.name = name",
                "metadata": {"file_path": "models.py", "line_start": 5, "line_end": 7},
                "score": 0.88,
            },
        ]
        pipeline.retriever.retrieve.return_value = test_chunks

        # Run pipeline
        pipeline.run(query="how does authentication work?")

        # Check that answer generation prompt includes the chunks
        answer_call = mock_llmcore.chat_calls[-1]
        prompt = answer_call["message"]

        assert "def authenticate(user, password):" in prompt
        assert "class User:" in prompt
        assert "auth.py" in prompt
        assert "models.py" in prompt


# ==============================================================================
# End-to-End Integration Tests
# ==============================================================================


class TestEndToEndIntegration:
    """Test complete query pipeline with llmcore integration."""

    def test_complete_query_flow(self, minimal_config_dict, mock_llmcore):
        """Test complete query pipeline from query to formatted response."""
        mock_llmcore.chat_response = "Authentication is handled by the auth module."

        # Create pipeline
        pipeline = QueryPipeline(config=minimal_config_dict, llmcore_instance=mock_llmcore)

        # Configure retriever mock after pipeline creation
        pipeline.retriever.retrieve.return_value = [
            {
                "content": "Authentication code here",
                "metadata": {"file_path": "auth.py", "line_start": 1},
                "score": 0.9,
            }
        ]

        # Run query
        result = pipeline.run(query="how does authentication work?")

        # Verify we got a response
        assert result is not None
        assert "Authentication is handled by the auth module." in result

        # Verify llmcore was called
        assert len(mock_llmcore.chat_calls) > 0

    def test_json_output_format(self, minimal_config_dict, mock_llmcore):
        """Test query pipeline with JSON output format."""
        mock_llmcore.chat_response = "Test answer"

        # Create pipeline and run with JSON output
        pipeline = QueryPipeline(config=minimal_config_dict, llmcore_instance=mock_llmcore)

        # Configure retriever mock after pipeline creation
        pipeline.retriever.retrieve.return_value = [
            {
                "content": "Sample code",
                "metadata": {"file_path": "test.py"},
                "score": 0.9,
            }
        ]
        result = pipeline.run(query="test", output_format="json")

        # Verify JSON response
        assert result is not None
        import json

        response_data = json.loads(result)

        assert "answer" in response_data
        assert "query_original" in response_data
        assert "sources" in response_data
        assert response_data["answer"] == "Test answer"


# ==============================================================================
# Error Handling Tests
# ==============================================================================


class TestErrorHandling:
    """Test error handling in llmcore integration."""

    def test_handles_llmcore_chat_failure(self, minimal_config_dict, mock_llmcore):
        """Test that pipeline handles llmcore.chat() failures gracefully."""
        mock_llmcore.should_raise_error = True
        mock_llmcore.error_message = "LLM provider unavailable"

        # Create pipeline
        pipeline = QueryPipeline(config=minimal_config_dict, llmcore_instance=mock_llmcore)

        # Configure retriever mock after pipeline creation
        pipeline.retriever.retrieve.return_value = [
            {
                "content": "Sample code",
                "metadata": {"file_path": "test.py"},
                "score": 0.9,
            }
        ]

        # Run query - should not crash
        result = pipeline.run(query="test query")

        # Should return error response
        assert result is not None
        assert "ERROR" in result or "error" in result.lower()

    def test_handles_no_retrieval_results(self, minimal_config_dict, mock_llmcore):
        """Test that pipeline handles case when no chunks are retrieved."""
        # Create pipeline
        pipeline = QueryPipeline(config=minimal_config_dict, llmcore_instance=mock_llmcore)

        # Configure mock to return no results
        pipeline.retriever.retrieve.return_value = []

        # Run query
        result = pipeline.run(query="test query")

        # Should return informative message
        assert result is not None
        assert "no relevant context" in result.lower() or "could not find" in result.lower()


# ==============================================================================
# Parameter Passing Tests
# ==============================================================================


class TestParameterPassing:
    """Test that parameters are correctly passed to llmcore.chat()."""

    def test_passes_provider_parameters(self, minimal_config_dict, mock_llmcore):
        """Test that provider-specific parameters are passed through."""
        # Create pipeline
        pipeline = QueryPipeline(config=minimal_config_dict, llmcore_instance=mock_llmcore)

        # Configure retriever mock after pipeline creation
        pipeline.retriever.retrieve.return_value = [
            {
                "content": "Sample code",
                "metadata": {"file_path": "test.py"},
                "score": 0.9,
            }
        ]

        # Run query
        pipeline.run(query="test")

        # Check that provider parameters were passed
        answer_call = mock_llmcore.chat_calls[-1]
        assert "temperature" in answer_call["kwargs"]
        assert answer_call["kwargs"]["temperature"] == 0.7


# ==============================================================================
# Integration Pattern Tests
# ==============================================================================


class TestExternalRAGPattern:
    """Test that semantiscan follows external RAG integration pattern."""

    def test_three_step_pattern(self, minimal_config_dict, mock_llmcore):
        """
        Test that semantiscan follows the three-step external RAG pattern:
        1. Retrieve documents using semantiscan logic
        2. Construct full prompt (context + query)
        3. Generate response using llmcore with enable_rag=False
        """
        # Create pipeline
        pipeline = QueryPipeline(config=minimal_config_dict, llmcore_instance=mock_llmcore)

        # Step 1: Configure retrieval (after pipeline creation)
        pipeline.retriever.retrieve.return_value = [
            {
                "content": "Retrieved context",
                "metadata": {"file_path": "test.py"},
                "score": 0.9,
            }
        ]

        # Run query
        pipeline.run(query="test query")

        # Step 2: Verify retrieval happened
        assert pipeline.retriever.retrieve.called

        # Step 3: Verify llmcore.chat() was called with constructed prompt
        assert len(mock_llmcore.chat_calls) > 0
        answer_call = mock_llmcore.chat_calls[-1]

        # Verify the pattern:
        # - Prompt includes retrieved context
        assert "Retrieved context" in answer_call["message"]
        # - enable_rag is False (CRITICAL!)
        assert answer_call["enable_rag"] is False
        # - Session not saved (internal semantiscan operation)
        assert answer_call["save_session"] is False
