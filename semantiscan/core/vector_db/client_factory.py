# semantiscan/core/vector_db/client_factory.py
"""
Vector Database Client Factory.

Phase 3 (SYMBIOSIS): This module provides a factory for creating vector database
clients based on configuration. It enables seamless switching between:

- Direct ChromaDB: SemantiScan manages its own ChromaDB instance
- LLMCore Delegation: SemantiScan delegates all vector ops to LLMCore

Usage:
    from semantiscan.core.vector_db.client_factory import create_vector_client

    # From configuration
    client = create_vector_client(config, llmcore_instance=llmcore)

    # Or with explicit backend selection
    client = create_vector_client_by_backend(
        backend="llmcore",
        collection_name="my_collection",
        llmcore_instance=llmcore,
    )
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, Optional, Protocol, runtime_checkable

if TYPE_CHECKING:
    from llmcore.api import LLMCore

    from semantiscan.config_models import DatabaseConfig

logger = logging.getLogger(__name__)


# =============================================================================
# PROTOCOL DEFINITION
# =============================================================================


@runtime_checkable
class VectorClientProtocol(Protocol):
    """
    Protocol defining the minimal vector client interface.

    Both ChromaDBClient and LLMCoreVectorClient implement this protocol,
    enabling seamless backend switching.
    """

    def add_chunks(
        self,
        chunks: list,
        embeddings: list[list[float]],
    ) -> None:
        """Add chunks and their embeddings to the vector store."""
        ...

    def query(
        self,
        query_embedding: list[float],
        top_k: int = 5,
        where_filter: Optional[Dict[str, Any]] = None,
    ) -> list[Dict[str, Any]]:
        """Query the vector store for similar chunks."""
        ...


# =============================================================================
# FACTORY FUNCTIONS
# =============================================================================


def create_vector_client(
    config: "DatabaseConfig",
    llmcore_instance: Optional["LLMCore"] = None,
) -> VectorClientProtocol:
    """
    Create a vector database client based on configuration.

    This factory function selects the appropriate client implementation
    based on the `vector_backend` setting in the configuration:

    - "chromadb": Direct ChromaDB client (current/default)
    - "llmcore": Delegate to LLMCore's storage layer

    Args:
        config: Database configuration with path, collection_name, vector_backend.
        llmcore_instance: LLMCore instance (required if vector_backend="llmcore").

    Returns:
        Vector client implementing VectorClientProtocol.

    Raises:
        ValueError: If configuration is invalid.
        RuntimeError: If required dependencies are missing.
    """
    # Get backend from config (default to chromadb for backward compatibility)
    backend = getattr(config, "vector_backend", "chromadb")

    if backend == "llmcore":
        return _create_llmcore_client(config, llmcore_instance)
    elif backend == "chromadb":
        return _create_chromadb_client(config)
    else:
        raise ValueError(
            f"Unknown vector_backend: {backend}. Valid options: 'chromadb', 'llmcore'"
        )


def _create_chromadb_client(config: "DatabaseConfig") -> VectorClientProtocol:
    """
    Create a ChromaDB client (existing implementation).

    Args:
        config: Database configuration.

    Returns:
        ChromaDBClient instance.
    """
    from semantiscan.core.vector_db.chromadb_client import ChromaDBClient

    path = Path(config.path)
    collection_name = config.collection_name

    logger.info(
        f"Creating ChromaDB client: path='{path}', collection='{collection_name}'"
    )

    return ChromaDBClient(path=path, collection_name=collection_name)


def _create_llmcore_client(
    config: "DatabaseConfig",
    llmcore_instance: Optional["LLMCore"],
) -> VectorClientProtocol:
    """
    Create an LLMCore vector client.

    Args:
        config: Database configuration.
        llmcore_instance: Required LLMCore instance.

    Returns:
        LLMCoreVectorClient instance.

    Raises:
        ValueError: If llmcore_instance is not provided.
        ImportError: If llmcore integration module is not available.
    """
    if llmcore_instance is None:
        raise ValueError(
            "llmcore_instance is required when vector_backend='llmcore'. "
            "Pass an initialized LLMCore instance to create_vector_client()."
        )

    try:
        from llmcore.integration import (
            LLMCoreVectorClient,
            LLMCoreVectorClientConfig,
        )
    except ImportError as e:
        raise ImportError(
            "Failed to import LLMCore integration module. "
            "Ensure llmcore >= 0.27.0 is installed. "
            f"Error: {e}"
        ) from e

    # Build client config from database config
    collection_name = config.collection_name

    # Extract additional options if present
    user_id = getattr(config, "user_id", None)
    namespace = getattr(config, "namespace", None)
    batch_size = getattr(config, "batch_size", 100)
    enable_hybrid = getattr(config, "enable_hybrid_search", False)

    client_config = LLMCoreVectorClientConfig(
        collection_name=collection_name,
        user_id=user_id,
        namespace=namespace,
        batch_size=batch_size,
        enable_hybrid_search=enable_hybrid,
    )

    logger.info(
        f"Creating LLMCore vector client: collection='{collection_name}', "
        f"user_id={user_id}, hybrid={enable_hybrid}"
    )

    # Note: LLMCoreVectorClient.create() is async, but the current SemantiScan
    # codebase uses sync initialization. We handle this via sync wrapper.
    import asyncio

    try:
        loop = asyncio.get_running_loop()
        # We're in an async context
        future = asyncio.ensure_future(
            LLMCoreVectorClient.create(llmcore_instance, client_config)
        )
        # This won't work directly in sync code, caller needs to await
        raise RuntimeError(
            "create_vector_client() called from async context. "
            "Use 'await create_vector_client_async()' instead."
        )
    except RuntimeError:
        # No running loop - safe to use asyncio.run()
        client = asyncio.run(
            LLMCoreVectorClient.create(llmcore_instance, client_config)
        )

    return client


async def create_vector_client_async(
    config: "DatabaseConfig",
    llmcore_instance: Optional["LLMCore"] = None,
) -> VectorClientProtocol:
    """
    Create a vector database client asynchronously.

    Use this method when calling from an async context.

    Args:
        config: Database configuration.
        llmcore_instance: LLMCore instance (required if vector_backend="llmcore").

    Returns:
        Vector client implementing VectorClientProtocol.
    """
    backend = getattr(config, "vector_backend", "chromadb")

    if backend == "llmcore":
        if llmcore_instance is None:
            raise ValueError(
                "llmcore_instance is required when vector_backend='llmcore'"
            )

        from llmcore.integration import (
            LLMCoreVectorClient,
            LLMCoreVectorClientConfig,
        )

        collection_name = config.collection_name
        user_id = getattr(config, "user_id", None)
        namespace = getattr(config, "namespace", None)
        batch_size = getattr(config, "batch_size", 100)
        enable_hybrid = getattr(config, "enable_hybrid_search", False)

        client_config = LLMCoreVectorClientConfig(
            collection_name=collection_name,
            user_id=user_id,
            namespace=namespace,
            batch_size=batch_size,
            enable_hybrid_search=enable_hybrid,
        )

        return await LLMCoreVectorClient.create(llmcore_instance, client_config)

    elif backend == "chromadb":
        return _create_chromadb_client(config)

    else:
        raise ValueError(f"Unknown vector_backend: {backend}")


# =============================================================================
# CONVENIENCE FUNCTIONS
# =============================================================================


def create_vector_client_by_backend(
    backend: str,
    collection_name: str,
    path: Optional[str] = None,
    llmcore_instance: Optional["LLMCore"] = None,
    **kwargs,
) -> VectorClientProtocol:
    """
    Create a vector client by explicit backend selection.

    This is a convenience function for cases where you don't have
    a full DatabaseConfig object.

    Args:
        backend: Backend type ('chromadb' or 'llmcore').
        collection_name: Name of the collection.
        path: Path for ChromaDB (required if backend='chromadb').
        llmcore_instance: LLMCore instance (required if backend='llmcore').
        **kwargs: Additional options (user_id, namespace, etc.).

    Returns:
        Vector client implementing VectorClientProtocol.
    """
    from dataclasses import dataclass, field

    @dataclass
    class _Config:
        """Minimal config for factory function."""

        collection_name: str
        path: str = "./semantiscan_db"
        vector_backend: str = "chromadb"
        user_id: Optional[str] = None
        namespace: Optional[str] = None
        batch_size: int = 100
        enable_hybrid_search: bool = False

    config = _Config(
        collection_name=collection_name,
        path=path or "./semantiscan_db",
        vector_backend=backend,
        **kwargs,
    )

    return create_vector_client(config, llmcore_instance)


def is_llmcore_backend_available() -> bool:
    """
    Check if LLMCore backend is available.

    Returns:
        True if llmcore.integration module can be imported.
    """
    try:
        from llmcore.integration import LLMCoreVectorClient

        return True
    except ImportError:
        return False


def get_available_backends() -> list[str]:
    """
    Get list of available vector backends.

    Returns:
        List of backend names.
    """
    backends = ["chromadb"]  # Always available

    if is_llmcore_backend_available():
        backends.append("llmcore")

    return backends
