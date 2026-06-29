# tests/unit/test_protocols.py
"""
Tests for semantiscan protocol definitions and compliance.

Verifies:
1. Protocol classes are properly defined and runtime_checkable
2. Standalone adapters satisfy their respective protocols
3. Protocol method signatures match the spec

References:
    - SEMANTISCAN_SPECIFICATION.md Section 3.2 (Integration Contracts)
"""

import pytest

from semantiscan.adapters.standalone import (
    InMemoryVectorStore,
    SimpleEmbedder,
    SimpleTokenizer,
)
from semantiscan.protocols import (
    EmbedderProtocol,
    LLMProtocol,
    TokenizerProtocol,
    VectorStoreProtocol,
)


class TestProtocolDefinitions:
    """Test that protocols are properly defined."""

    def test_embedder_protocol_is_runtime_checkable(self):
        """EmbedderProtocol must support isinstance checks."""
        assert hasattr(EmbedderProtocol, "__protocol_attrs__") or hasattr(
            EmbedderProtocol, "__abstractmethods__"
        )
        # Protocol itself is a class
        assert isinstance(EmbedderProtocol, type)

    def test_vector_store_protocol_is_runtime_checkable(self):
        """VectorStoreProtocol must support isinstance checks."""
        assert isinstance(VectorStoreProtocol, type)

    def test_llm_protocol_is_runtime_checkable(self):
        """LLMProtocol must support isinstance checks."""
        assert isinstance(LLMProtocol, type)

    def test_tokenizer_protocol_is_runtime_checkable(self):
        """TokenizerProtocol must support isinstance checks."""
        assert isinstance(TokenizerProtocol, type)


class TestProtocolCompliance:
    """Test that standalone adapters satisfy their protocols."""

    def test_in_memory_store_satisfies_vector_protocol(self):
        """InMemoryVectorStore must implement VectorStoreProtocol."""
        store = InMemoryVectorStore()
        assert isinstance(store, VectorStoreProtocol)

    def test_simple_embedder_satisfies_embedder_protocol(self):
        """SimpleEmbedder must implement EmbedderProtocol."""
        embedder = SimpleEmbedder(dim=128)
        assert isinstance(embedder, EmbedderProtocol)

    def test_simple_tokenizer_satisfies_tokenizer_protocol(self):
        """SimpleTokenizer must implement TokenizerProtocol."""
        tokenizer = SimpleTokenizer()
        assert isinstance(tokenizer, TokenizerProtocol)


class TestProtocolMethodSignatures:
    """Verify protocol methods exist with correct signatures."""

    def test_embedder_has_embed_method(self):
        """EmbedderProtocol must define embed()."""
        import inspect

        sig = inspect.signature(EmbedderProtocol.embed)
        params = list(sig.parameters.keys())
        assert "self" in params
        assert "texts" in params
        assert "model" in params

    def test_embedder_has_dimension_property(self):
        """EmbedderProtocol must define dimension property."""
        # Protocols define it; check it's accessible on implementations
        embedder = SimpleEmbedder(dim=256)
        assert embedder.dimension == 256

    def test_embedder_has_warm_up_method(self):
        """EmbedderProtocol must define optional warm_up()."""
        import inspect

        sig = inspect.signature(EmbedderProtocol.warm_up)
        assert "self" in sig.parameters

    @pytest.mark.asyncio
    async def test_simple_embedder_warm_up_is_noop(self):
        """SimpleEmbedder exposes a no-op warm-up hook."""
        embedder = SimpleEmbedder(dim=256)

        assert await embedder.warm_up() is None

    def test_vector_store_has_all_methods(self):
        """VectorStoreProtocol must define all CRUD methods."""
        expected_methods = [
            "add",
            "query",
            "delete",
            "get",
            "count",
            "list_collections",
            "create_collection",
            "delete_collection",
            "collection_info",
        ]
        store = InMemoryVectorStore()
        for method_name in expected_methods:
            assert hasattr(store, method_name), f"Missing method: {method_name}"
            assert callable(getattr(store, method_name)), f"Not callable: {method_name}"

    def test_tokenizer_has_count_tokens(self):
        """TokenizerProtocol must define count_tokens()."""
        tokenizer = SimpleTokenizer()
        assert hasattr(tokenizer, "count_tokens")
        result = tokenizer.count_tokens("hello world")
        assert isinstance(result, int)
        assert result > 0
