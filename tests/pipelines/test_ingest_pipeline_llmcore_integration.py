# semantiscan/tests/pipelines/test_ingest_pipeline_llmcore_integration.py
"""
Test suite for IngestionPipeline integration with LLMCore.

This test suite validates that IngestionPipeline correctly integrates with llmcore
by testing:
1. Constructor accepts llmcore_instance parameter
2. Commit analysis delegates to llmcore.chat() when enabled
3. LLM analysis calls use correct parameters (enable_rag=False)
4. Error handling when llmcore operations fail
5. Analysis is skipped when disabled in configuration

These tests use a mock LLMCore instance to avoid external dependencies.
"""

import pytest
import asyncio
from typing import Dict, Any, Optional, Union, AsyncGenerator
from unittest.mock import AsyncMock, Mock, patch
from pathlib import Path

from semantiscan.pipelines.ingest import IngestionPipeline
from semantiscan.config_models import AppConfig


# ==============================================================================
# Mock LLMCore Implementation
# ==============================================================================

class MockLLMCore:
    """Mock LLMCore instance for testing semantiscan integration."""

    def __init__(self):
        """Initialize mock with call tracking."""
        self.chat_calls = []
        self.chat_response = "This commit implements authentication feature. Main changes: added auth module."
        self.should_raise_error = False
        self.error_message = "Mock LLM error"

    async def chat(
        self,
        message: str,
        *,
        session_id: Optional[str] = None,
        system_message: Optional[str] = None,
        provider_name: Optional[str] = None,
        model_name: Optional[str] = None,
        stream: bool = False,
        save_session: bool = True,
        enable_rag: bool = False,
        **kwargs
    ) -> Union[str, AsyncGenerator[str, None]]:
        """Mock chat method that records calls and returns configurable responses."""
        # Record the call for inspection
        call_info = {
            "message": message,
            "provider_name": provider_name,
            "model_name": model_name,
            "enable_rag": enable_rag,
            "stream": stream,
            "save_session": save_session,
            "kwargs": kwargs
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

@pytest.fixture
def minimal_config_dict():
    """Minimal valid configuration for IngestionPipeline testing."""
    return {
        "database": {
            "type": "chromadb",
            "path": ":memory:",
            "collection_name": "test_collection"
        },
        "metadata_store": {
            "enable": False,
            "type": "sqlite",
            "path": ":memory:",
            "table_name": "test_metadata",
            "ingestion_log_table_name": "test_log",
            "file_history_table_name": "test_history"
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
                    "uses_doc_query_prefixes": False
                }
            }
        },
        "chunking": {
            "default_strategy": "RecursiveSplitter",
            "strategies": {},
            "parameters": {
                "RecursiveSplitter": {
                    "chunk_size": 500,
                    "chunk_overlap": 50
                },
                "SubChunker": {
                    "chunk_size": 400,
                    "chunk_overlap": 40
                }
            }
        },
        "llm": {
            "default_provider": "test_provider",
            "enable_query_rewriting": False,
            "query_rewrite_provider_key": None,
            "prompt_template_path": None,
            "tokenizer_name": None,
            "providers": {
                "test_provider": {
                    "provider": "ollama",
                    "model_name": "test-model",
                    "base_url": "http://localhost:11434",
                    "parameters": {
                        "temperature": 0.7
                    }
                },
                "commit_analyzer": {
                    "provider": "ollama",
                    "model_name": "commit-analyzer-model",
                    "base_url": "http://localhost:11434",
                    "parameters": {
                        "temperature": 0.3
                    }
                }
            }
        },
        "retrieval": {
            "top_k": 5,
            "enable_hybrid_search": False,
            "bm25_k1": 1.5,
            "bm25_b": 0.75,
            "enrich_with_external_metadata": False
        },
        "logging": {
            "log_level_console": "ERROR",
            "log_file_enabled": False,
            "log_directory": "/tmp",
            "log_filename_template": "test.log",
            "log_level_file": "ERROR",
            "log_format": "%(message)s"
        },
        "discovery": {
            "use_gitignore": False,
            "excluded_dirs": [],
            "excluded_files": []
        },
        "ingestion": {
            "embedding_workers": 1,
            "batch_size": 10,
            "git": {
                "enabled": True,
                "default_ref": "main",
                "ingestion_mode": "snapshot",
                "enable_commit_analysis": True,
                "enable_commit_llm_analysis": False,
                "commit_llm_provider_key": None,
                "commit_llm_prompt_template": None,
                "commit_message_filter_regex": []
            }
        }
    }


@pytest.fixture
def config_with_llm_analysis(minimal_config_dict):
    """Configuration with LLM commit analysis enabled."""
    config = minimal_config_dict.copy()
    config["ingestion"]["git"]["enable_commit_llm_analysis"] = True
    config["ingestion"]["git"]["commit_llm_provider_key"] = "commit_analyzer"
    return config


@pytest.fixture
def mock_llmcore():
    """Create a mock LLMCore instance."""
    return MockLLMCore()


# ==============================================================================
# Constructor Tests
# ==============================================================================

class TestIngestionPipelineConstructor:
    """Test IngestionPipeline initialization with llmcore_instance."""

    def test_init_accepts_llmcore_instance(self, minimal_config_dict, mock_llmcore):
        """Test that IngestionPipeline constructor accepts llmcore_instance parameter."""
        # This should not raise any errors
        pipeline = IngestionPipeline(
            config=minimal_config_dict,
            llmcore_instance=mock_llmcore
        )

        assert pipeline is not None
        assert pipeline.llmcore_instance is mock_llmcore
        assert isinstance(pipeline.config, AppConfig)

    def test_init_requires_llmcore_instance(self, minimal_config_dict):
        """Test that IngestionPipeline raises TypeError if llmcore_instance is None."""
        with pytest.raises(TypeError, match="llmcore_instance cannot be None"):
            IngestionPipeline(
                config=minimal_config_dict,
                llmcore_instance=None
            )

    def test_init_validates_config(self, mock_llmcore):
        """Test that IngestionPipeline validates configuration on initialization."""
        invalid_config = {
            "database": {},  # Missing required fields
            # Missing other required sections
        }

        with pytest.raises(Exception):  # Should raise validation error
            IngestionPipeline(
                config=invalid_config,
                llmcore_instance=mock_llmcore
            )


# ==============================================================================
# Commit Analysis Tests
# ==============================================================================

class TestCommitAnalysis:
    """Test commit message analysis integration with llmcore."""

    def test_commit_analysis_calls_llmcore(self, config_with_llm_analysis, mock_llmcore):
        """Test that commit analysis calls llmcore.chat() when enabled."""
        # Create pipeline
        pipeline = IngestionPipeline(
            config=config_with_llm_analysis,
            llmcore_instance=mock_llmcore
        )

        # Call the sync wrapper for commit analysis
        result = pipeline._analyze_commit_message_sync(
            commit_hash="abc123",
            commit_message="Implement authentication feature"
        )

        # Verify llmcore.chat() was called
        assert len(mock_llmcore.chat_calls) == 1

        call_info = mock_llmcore.chat_calls[0]

        # Verify critical parameters
        assert call_info["enable_rag"] is False  # CRITICAL!
        assert call_info["save_session"] is False

        # Verify commit message is in the prompt
        assert "Implement authentication feature" in call_info["message"]

        # Verify result
        assert result is not None
        assert "authentication" in result.lower()

    def test_commit_analysis_uses_configured_provider(
        self,
        config_with_llm_analysis,
        mock_llmcore
    ):
        """Test that commit analysis uses the configured provider and model."""
        # Create pipeline
        pipeline = IngestionPipeline(
            config=config_with_llm_analysis,
            llmcore_instance=mock_llmcore
        )

        # Perform analysis
        pipeline._analyze_commit_message_sync(
            commit_hash="abc123",
            commit_message="Test commit"
        )

        # Verify provider and model
        call_info = mock_llmcore.chat_calls[0]
        assert call_info["provider_name"] == "ollama"
        assert call_info["model_name"] == "commit-analyzer-model"

    def test_commit_analysis_skipped_when_disabled(
        self,
        minimal_config_dict,
        mock_llmcore
    ):
        """Test that commit analysis is skipped when disabled in config."""
        # Create pipeline with analysis disabled
        pipeline = IngestionPipeline(
            config=minimal_config_dict,
            llmcore_instance=mock_llmcore
        )

        # Call analysis
        result = pipeline._analyze_commit_message_sync(
            commit_hash="abc123",
            commit_message="Test commit"
        )

        # Should return None without calling llmcore
        assert result is None
        assert len(mock_llmcore.chat_calls) == 0

    def test_commit_analysis_with_custom_prompt_template(
        self,
        config_with_llm_analysis,
        mock_llmcore
    ):
        """Test that commit analysis uses custom prompt template if provided."""
        # Add custom template to config
        config = config_with_llm_analysis.copy()
        config["ingestion"]["git"]["commit_llm_prompt_template"] = (
            "Analyze this commit: {commit_message}\n\nProvide: 1) Summary 2) Impact"
        )

        # Create pipeline
        pipeline = IngestionPipeline(
            config=config,
            llmcore_instance=mock_llmcore
        )

        # Perform analysis
        pipeline._analyze_commit_message_sync(
            commit_hash="abc123",
            commit_message="Fix bug in parser"
        )

        # Verify custom template was used
        call_info = mock_llmcore.chat_calls[0]
        assert "Analyze this commit:" in call_info["message"]
        assert "Fix bug in parser" in call_info["message"]
        assert "Impact" in call_info["message"]


# ==============================================================================
# Error Handling Tests
# ==============================================================================

class TestErrorHandling:
    """Test error handling in llmcore integration."""

    def test_handles_llmcore_chat_failure(
        self,
        config_with_llm_analysis,
        mock_llmcore
    ):
        """Test that pipeline handles llmcore.chat() failures gracefully."""
        # Configure mock to raise error
        mock_llmcore.should_raise_error = True
        mock_llmcore.error_message = "LLM provider unavailable"

        # Create pipeline
        pipeline = IngestionPipeline(
            config=config_with_llm_analysis,
            llmcore_instance=mock_llmcore
        )

        # Call analysis - should not crash
        result = pipeline._analyze_commit_message_sync(
            commit_hash="abc123",
            commit_message="Test commit"
        )

        # Should return None on error
        assert result is None

    def test_handles_missing_provider_config(
        self,
        config_with_llm_analysis,
        mock_llmcore
    ):
        """Test that pipeline handles missing provider configuration gracefully."""
        # Configure with invalid provider key
        config = config_with_llm_analysis.copy()
        config["ingestion"]["git"]["commit_llm_provider_key"] = "nonexistent_provider"

        # Create pipeline
        pipeline = IngestionPipeline(
            config=config,
            llmcore_instance=mock_llmcore
        )

        # Call analysis - should not crash
        result = pipeline._analyze_commit_message_sync(
            commit_hash="abc123",
            commit_message="Test commit"
        )

        # Should return None and not call llmcore
        assert result is None
        assert len(mock_llmcore.chat_calls) == 0


# ==============================================================================
# Integration Pattern Tests
# ==============================================================================

class TestCommitAnalysisPattern:
    """Test that commit analysis follows correct integration pattern."""

    def test_analysis_uses_enable_rag_false(
        self,
        config_with_llm_analysis,
        mock_llmcore
    ):
        """
        Test that commit analysis uses enable_rag=False.

        Commit analysis is a simple text processing task that doesn't
        require RAG capabilities.
        """
        # Create pipeline
        pipeline = IngestionPipeline(
            config=config_with_llm_analysis,
            llmcore_instance=mock_llmcore
        )

        # Perform analysis
        pipeline._analyze_commit_message_sync(
            commit_hash="abc123",
            commit_message="Test commit message"
        )

        # Verify enable_rag=False
        call_info = mock_llmcore.chat_calls[0]
        assert call_info["enable_rag"] is False

    def test_analysis_does_not_save_session(
        self,
        config_with_llm_analysis,
        mock_llmcore
    ):
        """
        Test that commit analysis doesn't save to session.

        Internal semantiscan operations shouldn't pollute user sessions.
        """
        # Create pipeline
        pipeline = IngestionPipeline(
            config=config_with_llm_analysis,
            llmcore_instance=mock_llmcore
        )

        # Perform analysis
        pipeline._analyze_commit_message_sync(
            commit_hash="abc123",
            commit_message="Test commit"
        )

        # Verify save_session=False
        call_info = mock_llmcore.chat_calls[0]
        assert call_info["save_session"] is False

    def test_analysis_passes_provider_parameters(
        self,
        config_with_llm_analysis,
        mock_llmcore
    ):
        """Test that provider-specific parameters are passed through."""
        # Create pipeline
        pipeline = IngestionPipeline(
            config=config_with_llm_analysis,
            llmcore_instance=mock_llmcore
        )

        # Perform analysis
        pipeline._analyze_commit_message_sync(
            commit_hash="abc123",
            commit_message="Test commit"
        )

        # Verify provider parameters were passed
        call_info = mock_llmcore.chat_calls[0]
        assert "temperature" in call_info["kwargs"]
        assert call_info["kwargs"]["temperature"] == 0.3


# ==============================================================================
# Configuration Validation Tests
# ==============================================================================

class TestConfigurationValidation:
    """Test configuration validation for LLM analysis."""

    def test_requires_provider_key_when_analysis_enabled(self, minimal_config_dict):
        """Test that provider key is required when LLM analysis is enabled."""
        # Enable analysis without provider key
        config = minimal_config_dict.copy()
        config["ingestion"]["git"]["enable_commit_llm_analysis"] = True
        config["ingestion"]["git"]["commit_llm_provider_key"] = None

        # Should raise validation error
        with pytest.raises(ValueError, match="commit_llm_provider_key"):
            AppConfig.model_validate(config)

    def test_allows_missing_provider_key_when_analysis_disabled(
        self,
        minimal_config_dict
    ):
        """Test that provider key is optional when LLM analysis is disabled."""
        # Disable analysis, no provider key needed
        config = minimal_config_dict.copy()
        config["ingestion"]["git"]["enable_commit_llm_analysis"] = False
        config["ingestion"]["git"]["commit_llm_provider_key"] = None

        # Should not raise error
        validated_config = AppConfig.model_validate(config)
        assert validated_config is not None


# ==============================================================================
# Async/Sync Wrapper Tests
# ==============================================================================

class TestAsyncSyncWrappers:
    """Test that async/sync wrappers work correctly."""

    def test_sync_wrapper_calls_async_method(
        self,
        config_with_llm_analysis,
        mock_llmcore
    ):
        """Test that sync wrapper correctly calls async method."""
        # Create pipeline
        pipeline = IngestionPipeline(
            config=config_with_llm_analysis,
            llmcore_instance=mock_llmcore
        )

        # Call sync wrapper
        result = pipeline._analyze_commit_message_sync(
            commit_hash="abc123",
            commit_message="Test"
        )

        # Verify it called the async method (via llmcore.chat())
        assert len(mock_llmcore.chat_calls) == 1
        assert result is not None

    def test_sync_wrapper_handles_async_exceptions(
        self,
        config_with_llm_analysis,
        mock_llmcore
    ):
        """Test that sync wrapper handles exceptions from async method."""
        # Configure mock to raise error
        mock_llmcore.should_raise_error = True

        # Create pipeline
        pipeline = IngestionPipeline(
            config=config_with_llm_analysis,
            llmcore_instance=mock_llmcore
        )

        # Call sync wrapper - should not crash
        result = pipeline._analyze_commit_message_sync(
            commit_hash="abc123",
            commit_message="Test"
        )

        # Should return None on error
        assert result is None


# ==============================================================================
# Complete Integration Tests
# ==============================================================================

class TestCompleteIngestionFlow:
    """Test complete ingestion flow with commit analysis."""

    @patch('semantiscan.pipelines.ingest.IngestionPipeline._extract_basic_commit_data')
    def test_get_commit_info_includes_llm_analysis(
        self,
        mock_extract,
        config_with_llm_analysis,
        mock_llmcore
    ):
        """Test that _get_commit_info includes LLM analysis when enabled."""
        # Configure mock
        mock_extract.return_value = {
            "hash": "abc123",
            "message": "Implement feature X",
            "author": "Test Author",
            "date": "2025-01-01"
        }

        # Create pipeline
        pipeline = IngestionPipeline(
            config=config_with_llm_analysis,
            llmcore_instance=mock_llmcore
        )

        # Get commit info
        commit_info = pipeline._get_commit_info(
            repo_path=Path("/test/repo"),
            git_ref="main"
        )

        # Verify commit info includes LLM analysis
        assert commit_info is not None
        assert "llm_analysis" in commit_info
        assert commit_info["llm_analysis"] is not None

        # Verify llmcore was called
        assert len(mock_llmcore.chat_calls) == 1
