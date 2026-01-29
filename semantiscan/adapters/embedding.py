# semantiscan/adapters/embedding.py
"""
Embedding adapter for llmcore integration.

This module provides adapter classes that allow semantiscan to use embedding
services without tight coupling to specific implementations:

1. LLMCoreEmbeddingAdapter - Wraps llmcore's async embedding API with sync methods
2. StandaloneEmbeddingAdapter - Direct OpenAI API calls for standalone mode

The adapters implement EmbeddingAdapterProtocol to ensure consistent interfaces.

Usage:
    # With llmcore (recommended)
    from semantiscan.adapters import get_embedding_adapter
    adapter = get_embedding_adapter(llmcore_instance=my_llmcore)
    embedding = adapter.embed("Hello world")

    # Standalone mode (requires openai package)
    adapter = get_embedding_adapter()  # Uses OPENAI_API_KEY from env
    embedding = adapter.embed("Hello world")
"""

from __future__ import annotations

import asyncio
import logging
import os
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List, Optional, Protocol, runtime_checkable

logger = logging.getLogger(__name__)


@runtime_checkable
class EmbeddingAdapterProtocol(Protocol):
    """Protocol defining the embedding adapter interface.

    All embedding adapters must implement these methods to ensure
    consistent usage across different backends.

    Note: Phase 5 retrieval strategies use generate_embeddings/generate_embeddings_async
    which are aliases for embed_batch. Both interfaces are supported.
    """

    def embed(self, text: str) -> List[float]:
        """Generate embedding for a single text.

        Args:
            text: The text to embed.

        Returns:
            List of floats representing the embedding vector.
        """
        ...

    def embed_batch(self, texts: List[str], batch_size: int = 100) -> List[List[float]]:
        """Generate embeddings for multiple texts.

        Args:
            texts: List of texts to embed.
            batch_size: Number of texts to process in each API call.

        Returns:
            List of embedding vectors, one per input text.
        """
        ...

    def generate_embeddings(self, texts: List[str]) -> List[List[float]]:
        """Alias for embed_batch (Phase 5 compatibility).

        Args:
            texts: List of texts to embed.

        Returns:
            List of embedding vectors, one per input text.
        """
        ...

    async def generate_embeddings_async(self, texts: List[str]) -> List[List[float]]:
        """Async version of generate_embeddings (Phase 5 compatibility).

        Args:
            texts: List of texts to embed.

        Returns:
            List of embedding vectors, one per input text.
        """
        ...

    @property
    def dimension(self) -> int:
        """Get the embedding dimension for the configured model."""
        ...

    @property
    def model_info(self) -> Dict[str, Any]:
        """Get information about the embedding model.

        Returns:
            Dictionary with at least: provider, model_name, dimension
        """
        ...


class LLMCoreEmbeddingAdapter:
    """
    Embedding adapter using llmcore's EmbeddingManager.

    This adapter wraps llmcore's async embedding API to provide synchronous
    methods suitable for use in semantiscan's synchronous code paths.

    Thread-safety:
        The adapter uses ThreadPoolExecutor to run async operations from
        sync code, making it safe to use from multiple threads.

    Args:
        llmcore_instance: An initialized llmcore.LLMCore instance with
            an embedding_manager configured.

    Raises:
        ValueError: If llmcore_instance doesn't have an embedding_manager.

    Example:
        from llmcore import LLMCore
        core = LLMCore.from_config(config_path)
        adapter = LLMCoreEmbeddingAdapter(core)
        embedding = adapter.embed("Hello world")
    """

    def __init__(self, llmcore_instance: Any) -> None:
        """Initialize with an llmcore instance.

        Args:
            llmcore_instance: An initialized llmcore.LLMCore instance.
        """
        self._llmcore = llmcore_instance

        # Get the embedding manager from llmcore
        # It might be available as embedding_manager or via get_embedding_manager()
        if hasattr(llmcore_instance, "embedding_manager"):
            self._embedding_manager = llmcore_instance.embedding_manager
        elif hasattr(llmcore_instance, "get_embedding_manager"):
            self._embedding_manager = llmcore_instance.get_embedding_manager()
        else:
            raise ValueError(
                "llmcore_instance must have an embedding_manager attribute "
                "or get_embedding_manager() method"
            )

        # Cache for model info
        self._model_info_cache: Optional[Dict[str, Any]] = None

        # Thread pool for async-to-sync bridging
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="embedding_adapter")

        logger.debug("Initialized LLMCoreEmbeddingAdapter")

    def _run_async(self, coro) -> Any:
        """Run an async coroutine synchronously.

        This method handles the complexity of running async code from sync
        context, including the case where we're already in an event loop.

        Args:
            coro: The coroutine to run.

        Returns:
            The result of the coroutine.
        """
        try:
            # Check if there's already a running event loop
            loop = asyncio.get_running_loop()
            # We're in an async context, run in a separate thread
            future = self._executor.submit(asyncio.run, coro)
            return future.result(timeout=300)  # 5 minute timeout
        except RuntimeError:
            # No running event loop, we can use asyncio.run directly
            return asyncio.run(coro)

    def embed(self, text: str) -> List[float]:
        """Generate embedding for a single text.

        Args:
            text: The text to embed.

        Returns:
            List of floats representing the embedding vector.
        """

        async def _embed_async():
            return await self._embedding_manager.generate_embedding(text)

        return self._run_async(_embed_async())

    def embed_batch(self, texts: List[str], batch_size: int = 100) -> List[List[float]]:
        """Generate embeddings for multiple texts.

        Args:
            texts: List of texts to embed.
            batch_size: Batch size for API calls.

        Returns:
            List of embedding vectors, one per input text.
        """

        async def _embed_batch_async():
            return await self._embedding_manager.generate_embeddings(texts, batch_size=batch_size)

        return self._run_async(_embed_batch_async())

    # -------------------------------------------------------------------------
    # Phase 5 Compatibility Methods
    # -------------------------------------------------------------------------

    def generate_embeddings(self, texts: List[str]) -> List[List[float]]:
        """Alias for embed_batch (Phase 5 compatibility).

        Args:
            texts: List of texts to embed.

        Returns:
            List of embedding vectors, one per input text.
        """
        return self.embed_batch(texts)

    async def generate_embeddings_async(self, texts: List[str]) -> List[List[float]]:
        """Async version of generate_embeddings (Phase 5 compatibility).

        Args:
            texts: List of texts to embed.

        Returns:
            List of embedding vectors, one per input text.
        """
        return await self._embedding_manager.generate_embeddings(texts)

    @property
    def dimension(self) -> int:
        """Get embedding dimension for the configured model."""
        return self._embedding_manager.get_dimension()

    @property
    def model_info(self) -> Dict[str, Any]:
        """Get model information with caching."""
        if self._model_info_cache is None:
            info = self._embedding_manager.get_model_info()
            self._model_info_cache = {
                "provider": info.get("provider", "unknown"),
                "model_name": info.get("model", "unknown"),
                "dimension": self.dimension,
            }
        return self._model_info_cache

    def __del__(self) -> None:
        """Cleanup thread pool on destruction."""
        if hasattr(self, "_executor"):
            self._executor.shutdown(wait=False)


class StandaloneEmbeddingAdapter:
    """
    Embedding adapter for standalone mode (without llmcore).

    Uses OpenAI's embedding API directly via the openai package.
    This is useful for simple use cases or when llmcore is not available.

    Requires the 'standalone' optional dependency:
        pip install semantiscan[standalone]

    Args:
        api_key: OpenAI API key. If not provided, reads from OPENAI_API_KEY env var.
        model: Embedding model name. Defaults to "text-embedding-3-small".

    Raises:
        ImportError: If openai package is not installed.
        ValueError: If no API key is provided or found in environment.

    Example:
        adapter = StandaloneEmbeddingAdapter()  # Uses env var
        adapter = StandaloneEmbeddingAdapter(api_key="sk-...", model="text-embedding-3-large")
    """

    # Known model dimensions for common OpenAI embedding models
    KNOWN_DIMENSIONS: Dict[str, int] = {
        "text-embedding-3-small": 1536,
        "text-embedding-3-large": 3072,
        "text-embedding-ada-002": 1536,
    }

    def __init__(
        self, api_key: Optional[str] = None, model: str = "text-embedding-3-small"
    ) -> None:
        """Initialize standalone adapter.

        Args:
            api_key: OpenAI API key (defaults to OPENAI_API_KEY env var).
            model: Embedding model name.
        """
        try:
            import openai
        except ImportError:
            raise ImportError(
                "OpenAI package required for standalone mode. "
                "Install with: pip install semantiscan[standalone]"
            )

        self._api_key = api_key or os.environ.get("OPENAI_API_KEY")
        if not self._api_key:
            raise ValueError(
                "OpenAI API key required for standalone mode. "
                "Set OPENAI_API_KEY environment variable or pass api_key parameter."
            )

        self._client = openai.OpenAI(api_key=self._api_key)
        self._model = model

        logger.debug(f"Initialized StandaloneEmbeddingAdapter with model={model}")

    def embed(self, text: str) -> List[float]:
        """Generate embedding for a single text.

        Args:
            text: The text to embed.

        Returns:
            List of floats representing the embedding vector.
        """
        response = self._client.embeddings.create(input=text, model=self._model)
        return response.data[0].embedding

    def embed_batch(self, texts: List[str], batch_size: int = 100) -> List[List[float]]:
        """Generate embeddings for multiple texts.

        Processes texts in batches to respect API limits.

        Args:
            texts: List of texts to embed.
            batch_size: Number of texts per API call.

        Returns:
            List of embedding vectors, one per input text.
        """
        all_embeddings: List[List[float]] = []

        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            response = self._client.embeddings.create(input=batch, model=self._model)
            # Sort by index to ensure correct order (API may return out of order)
            sorted_data = sorted(response.data, key=lambda x: x.index)
            all_embeddings.extend([d.embedding for d in sorted_data])

        return all_embeddings

    # -------------------------------------------------------------------------
    # Phase 5 Compatibility Methods
    # -------------------------------------------------------------------------

    def generate_embeddings(self, texts: List[str]) -> List[List[float]]:
        """Alias for embed_batch (Phase 5 compatibility).

        Args:
            texts: List of texts to embed.

        Returns:
            List of embedding vectors, one per input text.
        """
        return self.embed_batch(texts)

    async def generate_embeddings_async(self, texts: List[str]) -> List[List[float]]:
        """Async version of generate_embeddings (Phase 5 compatibility).

        Note: This runs synchronously under the hood since the OpenAI client
        used in standalone mode is synchronous. For true async, use llmcore.

        Args:
            texts: List of texts to embed.

        Returns:
            List of embedding vectors, one per input text.
        """
        # Run sync method - standalone mode doesn't have true async
        return self.embed_batch(texts)

    @property
    def dimension(self) -> int:
        """Get embedding dimension for the configured model."""
        return self.KNOWN_DIMENSIONS.get(self._model, 1536)

    @property
    def model_info(self) -> Dict[str, Any]:
        """Get model information."""
        return {
            "provider": "openai",
            "model_name": self._model,
            "dimension": self.dimension,
        }


# Type alias for the adapter interface
EmbeddingAdapter = EmbeddingAdapterProtocol


def get_embedding_adapter(
    llmcore_instance: Optional[Any] = None,
    standalone_api_key: Optional[str] = None,
    standalone_model: str = "text-embedding-3-small",
) -> EmbeddingAdapter:
    """
    Factory function to get an embedding adapter instance.

    If llmcore_instance is provided, uses LLMCoreEmbeddingAdapter which
    leverages llmcore's embedding infrastructure including caching and
    cost tracking.

    Otherwise, falls back to StandaloneEmbeddingAdapter which uses
    OpenAI's API directly.

    Args:
        llmcore_instance: Optional llmcore.LLMCore instance. If provided,
            uses llmcore's embedding manager.
        standalone_api_key: API key for standalone mode. If not provided,
            reads from OPENAI_API_KEY environment variable.
        standalone_model: Embedding model for standalone mode.

    Returns:
        An embedding adapter implementing EmbeddingAdapterProtocol.

    Example:
        # With llmcore (recommended for production)
        from llmcore import LLMCore
        core = LLMCore.from_config("config.toml")
        adapter = get_embedding_adapter(llmcore_instance=core)

        # Standalone mode
        adapter = get_embedding_adapter()  # Uses env vars

        # Explicit standalone configuration
        adapter = get_embedding_adapter(
            standalone_api_key="sk-...",
            standalone_model="text-embedding-3-large"
        )
    """
    if llmcore_instance is not None:
        logger.info("Using llmcore embedding adapter")
        return LLMCoreEmbeddingAdapter(llmcore_instance)
    else:
        logger.info("Using standalone embedding adapter (OpenAI direct)")
        return StandaloneEmbeddingAdapter(api_key=standalone_api_key, model=standalone_model)
