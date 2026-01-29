# semantiscan/adapters/__init__.py
"""
SemantiScan Adapters Package.

This package provides adapter classes that decouple semantiscan from
specific backend implementations. Adapters allow semantiscan to use
llmcore's services when available, or fall back to standalone implementations.

Adapter Types:
- Embedding: Generate text embeddings via llmcore or direct OpenAI API
- Storage: Manage vector storage via llmcore or direct ChromaDB
- LLM: Generate text via llmcore's provider system or direct API calls

Usage:
    from semantiscan.adapters import get_embedding_adapter, get_storage_adapter, get_llm_adapter

    # With llmcore (recommended)
    embedding_adapter = get_embedding_adapter(llmcore_instance=my_llmcore)
    storage_adapter = get_storage_adapter(llmcore_instance=my_llmcore)
    llm_adapter = get_llm_adapter(llmcore_instance=my_llmcore)

    # Standalone mode
    embedding_adapter = get_embedding_adapter()
    storage_adapter = get_storage_adapter()
    llm_adapter = get_llm_adapter()
"""

from .embedding import (
    EmbeddingAdapterProtocol,
    LLMCoreEmbeddingAdapter,
    StandaloneEmbeddingAdapter,
    get_embedding_adapter,
)
from .llm import (
    LLMAdapterProtocol,
    LLMCoreLLMAdapter,
    StandaloneLLMAdapter,
    get_llm_adapter,
)
from .storage import (
    LLMCoreStorageAdapter,
    StandaloneStorageAdapter,
    StorageAdapterProtocol,
    get_storage_adapter,
)

__all__ = [
    # Embedding
    "EmbeddingAdapterProtocol",
    "LLMCoreEmbeddingAdapter",
    "StandaloneEmbeddingAdapter",
    "get_embedding_adapter",
    # Storage
    "StorageAdapterProtocol",
    "LLMCoreStorageAdapter",
    "StandaloneStorageAdapter",
    "get_storage_adapter",
    # LLM
    "LLMAdapterProtocol",
    "LLMCoreLLMAdapter",
    "StandaloneLLMAdapter",
    "get_llm_adapter",
]
