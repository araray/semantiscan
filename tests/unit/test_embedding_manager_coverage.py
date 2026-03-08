# tests/unit/test_embedding_manager_coverage.py
"""Coverage tests for core/embedding/manager.py.

Target: 0% → ~60% coverage (mock-heavy, covering init paths and get_embedding paths).
"""

import sys
from unittest.mock import MagicMock, patch

import pytest

from semantiscan.config_models import EmbeddingModelConfig

# ────────────────────────────────────────────────────────────────
# Helpers
# ────────────────────────────────────────────────────────────────


def _make_config(**overrides) -> EmbeddingModelConfig:
    defaults = dict(
        provider="sentence-transformers",
        model_name="test-model",
        device="cpu",
    )
    defaults.update(overrides)
    return EmbeddingModelConfig(**defaults)


# ────────────────────────────────────────────────────────────────
# Init / _load_model tests
# ────────────────────────────────────────────────────────────────


class TestEmbeddingManagerInit:
    """Test __init__ and _load_model for various providers."""

    @patch("semantiscan.core.embedding.manager.SENTENCE_TRANSFORMERS_AVAILABLE", True)
    @patch("semantiscan.core.embedding.manager.SentenceTransformer")
    def test_sentence_transformer_init(self, mock_st):
        from semantiscan.core.embedding.manager import EmbeddingManager

        mock_st.return_value = MagicMock()
        config = _make_config(provider="sentence-transformers")
        mgr = EmbeddingManager(config)
        assert mgr.model is not None
        mock_st.assert_called_once_with(model_name_or_path="test-model", device="cpu")

    @patch("semantiscan.core.embedding.manager.SENTENCE_TRANSFORMERS_AVAILABLE", False)
    def test_sentence_transformer_not_available(self):
        from semantiscan.core.embedding.manager import EmbeddingManager

        config = _make_config(provider="sentence-transformers")
        with pytest.raises(RuntimeError, match="sentence-transformers"):
            EmbeddingManager(config)

    @patch("semantiscan.core.embedding.manager.SENTENCE_TRANSFORMERS_AVAILABLE", True)
    @patch("semantiscan.core.embedding.manager.SentenceTransformer")
    def test_sentence_transformer_load_failure(self, mock_st):
        from semantiscan.core.embedding.manager import EmbeddingManager

        mock_st.side_effect = Exception("Model not found")
        config = _make_config(provider="sentence-transformers")
        with pytest.raises(RuntimeError, match="Could not load"):
            EmbeddingManager(config)

    @patch("semantiscan.core.embedding.manager.OpenAI")
    @patch.dict("os.environ", {"TEST_API_KEY": "sk-test123"})
    def test_openai_init(self, mock_openai_cls):
        from semantiscan.core.embedding.manager import EmbeddingManager

        mock_openai_cls.return_value = MagicMock()
        config = _make_config(
            provider="openai", model_name="text-embedding-3-small", api_key_env="TEST_API_KEY"
        )
        mgr = EmbeddingManager(config)
        assert mgr.openai_client is not None

    @patch("semantiscan.core.embedding.manager.OpenAI")
    def test_openai_no_api_key_env(self, mock_openai_cls):
        from semantiscan.core.embedding.manager import EmbeddingManager

        config = _make_config(provider="openai", model_name="text-embedding-3-small")
        with pytest.raises(ValueError, match="api_key_env"):
            EmbeddingManager(config)

    @patch("semantiscan.core.embedding.manager.OpenAI")
    def test_openai_missing_env_var(self, mock_openai_cls):
        from semantiscan.core.embedding.manager import EmbeddingManager

        config = _make_config(
            provider="openai", model_name="text-embedding-3-small", api_key_env="MISSING_KEY_XYZ"
        )
        with pytest.raises(ValueError, match="MISSING_KEY_XYZ"):
            EmbeddingManager(config)

    def test_unsupported_provider(self):
        from semantiscan.core.embedding.manager import EmbeddingManager

        # Provider validation happens in Pydantic, so constructing
        # an invalid config raises ValidationError
        with pytest.raises(Exception):
            _make_config(provider="unsupported_provider")


# ────────────────────────────────────────────────────────────────
# get_embedding tests
# ────────────────────────────────────────────────────────────────


class TestGetEmbedding:
    """Test get_embedding with mocked backends."""

    @patch("semantiscan.core.embedding.manager.SENTENCE_TRANSFORMERS_AVAILABLE", True)
    @patch("semantiscan.core.embedding.manager.SentenceTransformer")
    def test_sentence_transformer_embedding(self, mock_st):
        from semantiscan.core.embedding.manager import EmbeddingManager

        mock_model = MagicMock()
        mock_model.encode.return_value = [0.1, 0.2, 0.3]
        mock_st.return_value = mock_model

        config = _make_config()
        mgr = EmbeddingManager(config)
        result = mgr.get_embedding("test text")
        assert result == [0.1, 0.2, 0.3]

    @patch("semantiscan.core.embedding.manager.SENTENCE_TRANSFORMERS_AVAILABLE", True)
    @patch("semantiscan.core.embedding.manager.SentenceTransformer")
    def test_sentence_transformer_embedding_failure(self, mock_st):
        from semantiscan.core.embedding.manager import EmbeddingManager

        mock_model = MagicMock()
        mock_model.encode.side_effect = Exception("GPU error")
        mock_st.return_value = mock_model

        config = _make_config()
        mgr = EmbeddingManager(config)
        result = mgr.get_embedding("test text")
        assert result == []

    @patch("semantiscan.core.embedding.manager.SENTENCE_TRANSFORMERS_AVAILABLE", True)
    @patch("semantiscan.core.embedding.manager.SentenceTransformer")
    def test_no_model_loaded(self, mock_st):
        from semantiscan.core.embedding.manager import EmbeddingManager

        mock_st.return_value = MagicMock()
        config = _make_config()
        mgr = EmbeddingManager(config)
        # Force no model
        mgr.model = None
        mgr.openai_client = None
        mgr.ollama_client = None
        result = mgr.get_embedding("test")
        assert result == []

    @patch("semantiscan.core.embedding.manager.SENTENCE_TRANSFORMERS_AVAILABLE", True)
    @patch("semantiscan.core.embedding.manager.SentenceTransformer")
    def test_query_prefix_applied(self, mock_st):
        from semantiscan.core.embedding.manager import EmbeddingManager

        mock_model = MagicMock()
        mock_model.encode.return_value = [0.1]
        mock_st.return_value = mock_model

        config = _make_config(uses_doc_query_prefixes=True, query_prefix="query: ")
        mgr = EmbeddingManager(config)
        mgr.get_embedding("test")
        call_args = mock_model.encode.call_args[0][0]
        assert call_args.startswith("query: ")


# ────────────────────────────────────────────────────────────────
# get_token_estimator tests
# ────────────────────────────────────────────────────────────────


class TestGetTokenEstimator:
    """Test token estimator loading."""

    @patch("semantiscan.core.embedding.manager.SENTENCE_TRANSFORMERS_AVAILABLE", True)
    @patch("semantiscan.core.embedding.manager.SentenceTransformer")
    def test_fallback_estimator(self, mock_st):
        from semantiscan.core.embedding.manager import EmbeddingManager

        mock_st.return_value = MagicMock()
        config = _make_config()
        mgr = EmbeddingManager(config)
        estimator = mgr.get_token_estimator()
        # Fallback is char_count / 4
        result = estimator("hello world")
        assert isinstance(result, int)
        assert result > 0


# ────────────────────────────────────────────────────────────────
# SUPPORTED_PROVIDERS constant
# ────────────────────────────────────────────────────────────────


class TestConstants:
    def test_supported_providers(self):
        from semantiscan.core.embedding.manager import SUPPORTED_PROVIDERS

        assert "sentence-transformers" in SUPPORTED_PROVIDERS
        assert "openai" in SUPPORTED_PROVIDERS
        assert "ollama" in SUPPORTED_PROVIDERS
