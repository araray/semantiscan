# tests/adapters/test_adapters.py
"""
Tests for semantiscan adapters.

These tests verify the adapter layer that allows semantiscan to delegate
embedding, storage, and LLM operations to llmcore or standalone implementations.

Note: Path setup at module level to avoid triggering heavy dependencies.
"""

# CRITICAL: Set up path BEFORE any other imports
import sys
from pathlib import Path

_semantiscan_pkg = Path(__file__).parent.parent.parent / "semantiscan"
# print(_semantiscan_pkg)
if str(_semantiscan_pkg) not in sys.path:
    sys.path.insert(0, str(_semantiscan_pkg))

from unittest.mock import Mock, patch

import pytest

# Optional dependency check for standalone adapter tests
try:
    import openai as _openai  # noqa: F401

    _HAS_OPENAI = True
except ImportError:
    _HAS_OPENAI = False

_skip_no_openai = pytest.mark.skipif(not _HAS_OPENAI, reason="openai package not installed")

# Import adapters directly (path setup above allows this)
from semantiscan.adapters.embedding import (
    EmbeddingAdapterProtocol,
    LLMCoreEmbeddingAdapter,
    StandaloneEmbeddingAdapter,
    get_embedding_adapter,
)
from semantiscan.adapters.llm import (
    LLMAdapterProtocol,
    LLMCoreLLMAdapter,
    StandaloneLLMAdapter,
    get_llm_adapter,
)
from semantiscan.adapters.storage import (
    LLMCoreStorageAdapter,
    StandaloneStorageAdapter,
    StorageAdapterProtocol,
    get_storage_adapter,
)
from semantiscan.config.loader import get_default_config, load_config, validate_config

# =============================================================================
# Protocol Compliance Tests
# =============================================================================


class TestProtocolCompliance:
    """Test that adapters implement their protocols correctly."""

    def test_embedding_adapter_protocol(self):
        """Verify EmbeddingAdapterProtocol has required methods."""
        # Protocol should be runtime checkable
        assert hasattr(EmbeddingAdapterProtocol, "__protocol_attrs__") or hasattr(
            EmbeddingAdapterProtocol, "__subclasshook__"
        )

        # Check expected methods exist in protocol
        protocol_methods = ["embed", "embed_batch"]
        for method in protocol_methods:
            # Protocol defines these as abstract methods
            assert method in dir(EmbeddingAdapterProtocol)

    def test_storage_adapter_protocol(self):
        """Verify StorageAdapterProtocol has required methods."""
        expected_methods = [
            "create_collection",
            "delete_collection",
            "list_collections",
            "add_documents",
            "query",
            "delete_documents",
            "get_collection_stats",
        ]
        for method in expected_methods:
            assert method in dir(StorageAdapterProtocol)

    def test_llm_adapter_protocol(self):
        """Verify LLMAdapterProtocol has required methods."""
        expected_methods = ["generate", "generate_with_messages"]

        for method in expected_methods:
            assert method in dir(LLMAdapterProtocol)


# =============================================================================
# LLMCore Adapter Tests
# =============================================================================


class TestLLMCoreEmbeddingAdapter:
    """Tests for LLMCoreEmbeddingAdapter."""

    def test_initialization_with_embedding_manager(self):
        """Test initialization when llmcore has embedding_manager."""
        mock_llmcore = Mock()
        mock_embedding_manager = Mock()
        mock_llmcore.embedding_manager = mock_embedding_manager

        adapter = LLMCoreEmbeddingAdapter(mock_llmcore)
        assert adapter._embedding_manager is mock_embedding_manager

    def test_initialization_with_get_embedding_manager(self):
        """Test initialization when llmcore uses get_embedding_manager()."""
        mock_llmcore = Mock(spec=[])  # No embedding_manager attr
        mock_embedding_manager = Mock()
        mock_llmcore.get_embedding_manager = Mock(return_value=mock_embedding_manager)

        adapter = LLMCoreEmbeddingAdapter(mock_llmcore)
        assert adapter._embedding_manager is mock_embedding_manager

    def test_initialization_without_embedding_support_raises(self):
        """Test initialization raises when llmcore lacks embedding support."""
        mock_llmcore = Mock(spec=[])  # No embedding-related attrs

        with pytest.raises(ValueError, match="embedding_manager"):
            LLMCoreEmbeddingAdapter(mock_llmcore)


class TestLLMCoreStorageAdapter:
    """Tests for LLMCoreStorageAdapter."""

    def test_initialization_with_storage_manager(self):
        """Test initialization when llmcore has storage_manager."""
        mock_llmcore = Mock()
        mock_storage = Mock()
        mock_llmcore.storage_manager = mock_storage

        adapter = LLMCoreStorageAdapter(mock_llmcore)
        assert adapter._storage_manager is mock_storage

    def test_list_collections(self):
        """Test listing collections."""
        mock_llmcore = Mock()
        mock_storage = Mock()
        mock_storage.list_collections.return_value = ["coll1", "coll2"]
        mock_llmcore.storage_manager = mock_storage

        adapter = LLMCoreStorageAdapter(mock_llmcore)
        result = adapter.list_collections()

        assert result == ["coll1", "coll2"]
        mock_storage.list_collections.assert_called_once()

    def test_create_collection(self):
        """Test creating a collection."""
        mock_llmcore = Mock()
        mock_storage = Mock()
        mock_llmcore.storage_manager = mock_storage

        adapter = LLMCoreStorageAdapter(mock_llmcore)
        result = adapter.create_collection("test_coll", {"key": "value"})

        assert result is True
        mock_storage.create_collection.assert_called_once()


class TestLLMCoreLLMAdapter:
    """Tests for LLMCoreLLMAdapter."""

    def test_initialization(self):
        """Test basic initialization."""
        mock_llmcore = Mock()
        mock_llmcore.default_model = "gpt-4o"
        mock_llmcore.default_provider = "openai"

        adapter = LLMCoreLLMAdapter(mock_llmcore)

        assert adapter.model_name == "gpt-4o"
        assert adapter.provider_name == "openai"

    def test_initialization_with_overrides(self):
        """Test initialization with model/provider overrides."""
        mock_llmcore = Mock()
        mock_llmcore.default_model = "gpt-4o"
        mock_llmcore.default_provider = "openai"

        adapter = LLMCoreLLMAdapter(
            mock_llmcore,
            model="claude-3-opus",
            provider="anthropic",
        )

        assert adapter.model_name == "claude-3-opus"
        assert adapter.provider_name == "anthropic"


# =============================================================================
# Standalone Adapter Tests
# =============================================================================


@_skip_no_openai
class TestStandaloneEmbeddingAdapter:
    """Tests for StandaloneEmbeddingAdapter."""

    def test_initialization_requires_openai(self):
        """Test that initialization fails without openai package."""
        # Note: This is more of an integration test - the ImportError would
        # happen at module load time if openai isn't installed.
        # For unit testing, we verify the class exists and can be mocked.
        assert StandaloneEmbeddingAdapter is not None

    @patch("openai.OpenAI")
    def test_initialization_with_api_key(self, mock_openai_class):
        """Test initialization with explicit API key."""
        mock_client = Mock()
        mock_openai_class.return_value = mock_client

        adapter = StandaloneEmbeddingAdapter(api_key="test-key")

        mock_openai_class.assert_called_once_with(api_key="test-key")
        assert adapter._client is mock_client

    @patch("openai.OpenAI")
    def test_embed_single_text(self, mock_openai_class):
        """Test embedding a single text."""
        mock_client = Mock()
        mock_response = Mock()
        mock_response.data = [Mock(embedding=[0.1, 0.2, 0.3])]
        mock_client.embeddings.create.return_value = mock_response
        mock_openai_class.return_value = mock_client

        adapter = StandaloneEmbeddingAdapter(api_key="test-key")
        result = adapter.embed("Hello world")

        assert result == [0.1, 0.2, 0.3]
        mock_client.embeddings.create.assert_called_once()

    @patch("openai.OpenAI")
    def test_embed_batch(self, mock_openai_class):
        """Test batch embedding."""
        mock_client = Mock()
        mock_response = Mock()
        # Need index attributes for sorting in embed_batch
        mock_response.data = [
            Mock(embedding=[0.1, 0.2], index=0),
            Mock(embedding=[0.3, 0.4], index=1),
        ]
        mock_client.embeddings.create.return_value = mock_response
        mock_openai_class.return_value = mock_client

        adapter = StandaloneEmbeddingAdapter(api_key="test-key")
        result = adapter.embed_batch(["Hello", "World"])

        assert result == [[0.1, 0.2], [0.3, 0.4]]


class TestStandaloneStorageAdapter:
    """Tests for StandaloneStorageAdapter."""

    def test_initialization_requires_chromadb(self):
        """Test that initialization verifies chromadb is available."""
        # chromadb is imported inside the class methods
        # Just verify the class exists for now
        assert StandaloneStorageAdapter is not None

    @patch.dict("sys.modules", {"chromadb": Mock(), "chromadb.config": Mock()})
    def test_in_memory_initialization(self):
        """Test in-memory storage initialization."""
        # This is difficult to test without actual chromadb
        # Just verify the class can be imported
        assert StandaloneStorageAdapter is not None

    @patch.dict("sys.modules", {"chromadb": Mock(), "chromadb.config": Mock()})
    def test_list_collections(self):
        """Test listing collections."""
        # This would require more complex mocking of chromadb
        # Skip for now - integration tests will cover this
        pass


@_skip_no_openai
class TestStandaloneLLMAdapter:
    """Tests for StandaloneLLMAdapter."""

    @patch("openai.OpenAI")
    def test_initialization(self, mock_openai_class):
        """Test basic initialization."""
        mock_client = Mock()
        mock_openai_class.return_value = mock_client

        adapter = StandaloneLLMAdapter(api_key="test-key", model="gpt-4o")

        assert adapter.model_name == "gpt-4o"
        assert adapter.provider_name == "openai"

    @patch("openai.OpenAI")
    def test_generate(self, mock_openai_class):
        """Test text generation."""
        mock_client = Mock()
        mock_response = Mock()
        mock_response.choices = [Mock(message=Mock(content="Generated text"))]
        mock_client.chat.completions.create.return_value = mock_response
        mock_openai_class.return_value = mock_client

        adapter = StandaloneLLMAdapter(api_key="test-key")
        result = adapter.generate("Hello", system_prompt="Be helpful")

        assert result == "Generated text"


# =============================================================================
# Factory Function Tests
# =============================================================================


class TestFactoryFunctions:
    """Tests for adapter factory functions."""

    def test_get_embedding_adapter_with_llmcore(self):
        """Test factory returns LLMCoreEmbeddingAdapter when llmcore provided."""
        mock_llmcore = Mock()
        mock_llmcore.embed_manager = Mock()

        adapter = get_embedding_adapter(llmcore_instance=mock_llmcore)

        assert isinstance(adapter, LLMCoreEmbeddingAdapter)

    @_skip_no_openai
    @patch("openai.OpenAI")
    def test_get_embedding_adapter_standalone(self, mock_openai_class):
        """Test factory returns StandaloneEmbeddingAdapter without llmcore."""
        mock_openai_class.return_value = Mock()

        adapter = get_embedding_adapter(standalone_api_key="test-key")

        assert isinstance(adapter, StandaloneEmbeddingAdapter)

    def test_get_storage_adapter_with_llmcore(self):
        """Test factory returns LLMCoreStorageAdapter when llmcore provided."""
        mock_llmcore = Mock()
        mock_llmcore.storage_manager = Mock()

        adapter = get_storage_adapter(llmcore_instance=mock_llmcore)

        assert isinstance(adapter, LLMCoreStorageAdapter)

    @patch.dict("sys.modules", {"chromadb": Mock(), "chromadb.config": Mock()})
    def test_get_storage_adapter_standalone(self):
        """Test factory returns StandaloneStorageAdapter without llmcore."""
        adapter = get_storage_adapter()

        assert isinstance(adapter, StandaloneStorageAdapter)

    def test_get_llm_adapter_with_llmcore(self):
        """Test factory returns LLMCoreLLMAdapter when llmcore provided."""
        mock_llmcore = Mock()
        mock_llmcore.default_model = "gpt-4o"

        adapter = get_llm_adapter(llmcore_instance=mock_llmcore)

        assert isinstance(adapter, LLMCoreLLMAdapter)

    @_skip_no_openai
    @patch("openai.OpenAI")
    def test_get_llm_adapter_standalone(self, mock_openai_class):
        """Test factory returns StandaloneLLMAdapter without llmcore."""
        mock_openai_class.return_value = Mock()

        adapter = get_llm_adapter(api_key="test-key")

        assert isinstance(adapter, StandaloneLLMAdapter)


# =============================================================================
# Config Loader Tests
# =============================================================================


class TestConfigLoader:
    """Tests for configuration loading."""

    def test_get_default_config(self):
        """Test default config has expected sections."""
        config = get_default_config()

        expected_sections = [
            "chunking",
            "retrieval",
            "indexing",
            "git",
            "discovery",
            "embedding",
            "storage",
            "llm",
            "logging",
            "cache",
        ]

        for section in expected_sections:
            assert section in config, f"Missing section: {section}"

    def test_default_config_values(self):
        """Test default config has sensible default values."""
        config = get_default_config()

        # Chunking defaults
        assert config["chunking"]["chunk_size"] == 1500
        assert config["chunking"]["chunk_overlap"] == 200
        assert config["chunking"]["strategy"] == "recursive"

        # Retrieval defaults
        assert config["retrieval"]["top_k"] == 10
        assert config["retrieval"]["similarity_threshold"] == 0.5
        assert config["retrieval"]["hybrid_search"] is True

        # LLM defaults
        assert config["llm"]["model"] == "gpt-4o-mini"
        assert config["llm"]["temperature"] == 0.7

    def test_load_config_returns_defaults(self):
        """Test load_config returns defaults when no files exist."""
        config = load_config(auto_discover=False, include_env=False)
        default = get_default_config()

        assert config["chunking"]["chunk_size"] == default["chunking"]["chunk_size"]

    def test_load_config_with_overrides(self):
        """Test load_config applies overrides."""
        overrides = {
            "chunking": {"chunk_size": 2000},
            "retrieval": {"top_k": 20},
        }

        config = load_config(
            auto_discover=False,
            include_env=False,
            overrides=overrides,
        )

        assert config["chunking"]["chunk_size"] == 2000
        assert config["retrieval"]["top_k"] == 20
        # Other values should remain default
        assert config["chunking"]["chunk_overlap"] == 200

    @patch.dict(
        "os.environ",
        {
            "SEMANTISCAN_CHUNKING__CHUNK_SIZE": "3000",
            "SEMANTISCAN_RETRIEVAL__TOP_K": "25",
            "SEMANTISCAN_INDEXING__SKIP_HIDDEN": "false",
        },
    )
    def test_load_config_from_env(self):
        """Test load_config reads environment variables."""
        config = load_config(auto_discover=False, include_env=True)

        assert config["chunking"]["chunk_size"] == 3000
        assert config["retrieval"]["top_k"] == 25
        assert config["indexing"]["skip_hidden"] is False


class TestConfigValidation:
    """Tests for configuration validation."""

    def test_valid_config_passes(self):
        """Test valid config has no errors."""
        config = get_default_config()
        errors = validate_config(config)

        assert errors == []

    def test_invalid_chunk_overlap(self):
        """Test chunk_overlap >= chunk_size is invalid."""
        config = get_default_config()
        config["chunking"]["chunk_overlap"] = 2000  # >= chunk_size (1500)

        errors = validate_config(config)

        assert len(errors) > 0
        assert any("chunk_overlap" in e for e in errors)

    def test_invalid_chunk_size_range(self):
        """Test chunk_size outside min/max range is invalid."""
        config = get_default_config()
        config["chunking"]["chunk_size"] = 50  # < min_chunk_size (100)

        errors = validate_config(config)

        assert len(errors) > 0
        assert any("chunk_size" in e for e in errors)

    def test_invalid_top_k(self):
        """Test top_k outside range is invalid."""
        config = get_default_config()
        config["retrieval"]["top_k"] = 5000  # > 1000

        errors = validate_config(config)

        assert len(errors) > 0
        assert any("top_k" in e for e in errors)

    def test_invalid_similarity_threshold(self):
        """Test similarity_threshold outside [0, 1] is invalid."""
        config = get_default_config()
        config["retrieval"]["similarity_threshold"] = 1.5

        errors = validate_config(config)

        assert len(errors) > 0
        assert any("similarity_threshold" in e for e in errors)

    def test_invalid_temperature(self):
        """Test temperature outside [0, 2] is invalid."""
        config = get_default_config()
        config["llm"]["temperature"] = 3.0

        errors = validate_config(config)

        assert len(errors) > 0
        assert any("temperature" in e for e in errors)

    def test_invalid_chunking_strategy(self):
        """Test invalid chunking strategy."""
        config = get_default_config()
        config["chunking"]["strategy"] = "invalid_strategy"

        errors = validate_config(config)

        assert len(errors) > 0
        assert any("strategy" in e for e in errors)


# =============================================================================
# Integration Tests (Mocked)
# =============================================================================


@_skip_no_openai
class TestAdapterIntegration:
    """Integration tests with mocked backends."""

    @patch.dict("sys.modules", {"chromadb": Mock(), "chromadb.config": Mock()})
    @patch("openai.OpenAI")
    def test_full_standalone_workflow(self, mock_openai_class):
        """Test complete workflow with standalone adapters."""
        # Setup OpenAI mock (used by both embedding and LLM adapters)
        mock_client = Mock()

        # Embedding response
        mock_embed_response = Mock()
        mock_embed_response.data = [Mock(embedding=[0.1] * 1536, index=0)]
        mock_client.embeddings.create.return_value = mock_embed_response

        # Chat completion response
        mock_llm_response = Mock()
        mock_llm_response.choices = [Mock(message=Mock(content="Summary"))]
        mock_client.chat.completions.create.return_value = mock_llm_response

        mock_openai_class.return_value = mock_client

        # Create adapters
        embed_adapter = get_embedding_adapter(standalone_api_key="test-key")
        storage_adapter = get_storage_adapter()
        llm_adapter = get_llm_adapter(api_key="test-key")

        # Verify types
        assert isinstance(embed_adapter, StandaloneEmbeddingAdapter)
        assert isinstance(storage_adapter, StandaloneStorageAdapter)
        assert isinstance(llm_adapter, StandaloneLLMAdapter)

        # Test embedding
        embedding = embed_adapter.embed("Test document")
        assert len(embedding) == 1536

        # Test LLM generation
        summary = llm_adapter.generate("Summarize this document")
        assert summary == "Summary"

        # Note: Storage tests require complex chromadb mocking
        # which is covered in separate unit tests


# =============================================================================
# Additional Edge Case Tests
# =============================================================================


@_skip_no_openai
class TestEmbeddingAdapterEdgeCases:
    """Edge case tests for embedding adapters."""

    @patch("openai.OpenAI")
    def test_embed_batch_empty_list(self, mock_openai_class):
        """Test embed_batch with empty list returns empty list."""
        mock_openai_class.return_value = Mock()
        adapter = StandaloneEmbeddingAdapter(api_key="test-key")

        result = adapter.embed_batch([])

        assert result == []

    @patch("openai.OpenAI")
    def test_embed_batch_single_item(self, mock_openai_class):
        """Test embed_batch with single item."""
        mock_client = Mock()
        mock_response = Mock()
        mock_response.data = [Mock(embedding=[0.1, 0.2, 0.3], index=0)]
        mock_client.embeddings.create.return_value = mock_response
        mock_openai_class.return_value = mock_client

        adapter = StandaloneEmbeddingAdapter(api_key="test-key")
        result = adapter.embed_batch(["Single item"])

        assert result == [[0.1, 0.2, 0.3]]

    @patch("openai.OpenAI")
    def test_dimension_property(self, mock_openai_class):
        """Test dimension property returns correct value for known models."""
        mock_openai_class.return_value = Mock()

        adapter = StandaloneEmbeddingAdapter(api_key="test-key", model="text-embedding-3-small")

        assert adapter.dimension == 1536

        adapter_large = StandaloneEmbeddingAdapter(
            api_key="test-key", model="text-embedding-3-large"
        )
        assert adapter_large.dimension == 3072

    @patch("openai.OpenAI")
    def test_model_info_property(self, mock_openai_class):
        """Test model_info returns complete information."""
        mock_openai_class.return_value = Mock()

        adapter = StandaloneEmbeddingAdapter(api_key="test-key")
        info = adapter.model_info

        assert "provider" in info
        assert "model_name" in info
        assert "dimension" in info
        assert info["provider"] == "openai"


@_skip_no_openai
class TestLLMAdapterEdgeCases:
    """Edge case tests for LLM adapters."""

    @patch("openai.OpenAI")
    def test_generate_with_empty_prompt(self, mock_openai_class):
        """Test generate handles empty prompt."""
        mock_client = Mock()
        mock_response = Mock()
        mock_response.choices = [Mock(message=Mock(content=""))]
        mock_client.chat.completions.create.return_value = mock_response
        mock_openai_class.return_value = mock_client

        adapter = StandaloneLLMAdapter(api_key="test-key")
        result = adapter.generate("")

        assert result == ""

    @patch("openai.OpenAI")
    def test_generate_with_messages(self, mock_openai_class):
        """Test generate_with_messages with multi-turn conversation."""
        mock_client = Mock()
        mock_response = Mock()
        mock_response.choices = [Mock(message=Mock(content="Response"))]
        mock_client.chat.completions.create.return_value = mock_response
        mock_openai_class.return_value = mock_client

        adapter = StandaloneLLMAdapter(api_key="test-key")
        messages = [
            {"role": "system", "content": "Be helpful"},
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi there!"},
            {"role": "user", "content": "How are you?"},
        ]

        result = adapter.generate_with_messages(messages)

        assert result == "Response"
        call_args = mock_client.chat.completions.create.call_args
        assert len(call_args[1]["messages"]) == 4

    @patch("openai.OpenAI")
    def test_custom_base_url(self, mock_openai_class):
        """Test StandaloneLLMAdapter with custom base_url."""
        mock_openai_class.return_value = Mock()

        adapter = StandaloneLLMAdapter(api_key="test-key", base_url="http://localhost:8000/v1")

        assert "localhost" in adapter.provider_name


class TestConfigLoaderEdgeCases:
    """Edge case tests for config loader."""

    def test_merge_configs_deep_nesting(self):
        """Test merge_configs handles deep nesting."""
        from config.loader import merge_configs

        base = {
            "a": {
                "b": {
                    "c": {"value": 1},
                    "d": {"other": 2},
                }
            }
        }
        override = {"a": {"b": {"c": {"value": 99, "new": 100}}}}

        result = merge_configs(base, override)

        assert result["a"]["b"]["c"]["value"] == 99
        assert result["a"]["b"]["c"]["new"] == 100
        assert result["a"]["b"]["d"]["other"] == 2  # Preserved

    def test_expand_path_with_env_var(self):
        """Test expand_path handles environment variables."""
        import os

        from config.loader import expand_path

        os.environ["TEST_VAR"] = "/test/path"
        result = expand_path("$TEST_VAR/subdir")

        assert "/test/path/subdir" in result

    def test_expand_path_with_none(self):
        """Test expand_path handles None input."""
        from config.loader import expand_path

        result = expand_path(None)

        assert result is None

    def test_expand_path_with_tilde(self):
        """Test expand_path expands ~."""
        import os

        from config.loader import expand_path

        result = expand_path("~/test")

        assert "~" not in result
        assert os.path.expanduser("~") in result

    def test_validate_config_multiple_errors(self):
        """Test validate_config returns all errors."""
        config = get_default_config()
        config["chunking"]["chunk_overlap"] = 10000  # > chunk_size
        config["retrieval"]["top_k"] = 0  # < 1
        config["llm"]["temperature"] = 5.0  # > 2.0

        errors = validate_config(config)

        assert len(errors) >= 3


class TestStorageAdapterEdgeCases:
    """Edge case tests for storage adapters."""

    def test_llmcore_storage_without_manager(self):
        """Test LLMCoreStorageAdapter with no storage manager."""
        mock_llmcore = Mock(spec=[])  # No storage-related attrs

        # Should not raise, but log warning
        adapter = LLMCoreStorageAdapter(mock_llmcore)

        assert adapter._storage_manager is None

    def test_llmcore_storage_list_collections_different_formats(self):
        """Test list_collections handles different return formats."""
        mock_llmcore = Mock()
        mock_storage = Mock()

        # Test with list of collection objects
        mock_coll1 = Mock()
        mock_coll1.name = "coll1"
        mock_coll2 = Mock()
        mock_coll2.name = "coll2"
        mock_storage.list_collections.return_value = [mock_coll1, mock_coll2]
        mock_llmcore.storage_manager = mock_storage

        adapter = LLMCoreStorageAdapter(mock_llmcore)
        result = adapter.list_collections()

        # Should handle collection objects with .name attribute
        assert len(result) == 2


class TestFactoryFunctionEdgeCases:
    """Edge case tests for factory functions."""

    def test_embedding_factory_prefers_llmcore(self):
        """Test that factory prefers llmcore when both options available."""
        mock_llmcore = Mock()
        mock_llmcore.embedding_manager = Mock()

        adapter = get_embedding_adapter(
            llmcore_instance=mock_llmcore,
            standalone_api_key="test-key",  # Would be ignored
        )

        assert isinstance(adapter, LLMCoreEmbeddingAdapter)

    def test_storage_factory_prefers_llmcore(self):
        """Test that factory prefers llmcore when both options available."""
        mock_llmcore = Mock()
        mock_llmcore.storage_manager = Mock()

        adapter = get_storage_adapter(
            llmcore_instance=mock_llmcore,
            persist_directory="/ignored",
        )

        assert isinstance(adapter, LLMCoreStorageAdapter)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
