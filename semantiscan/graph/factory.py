# semantiscan/graph/factory.py
"""
Graph store factory — backend selection and instantiation.

Creates the appropriate ``GraphStoreProtocol`` implementation based
on configuration.  Handles the MetaStore → ArangoDB fallback chain:

    1. If ``graph.backend = "arangodb"`` and python-arango is installed,
       create an ``ArangoDBAdapter``.
    2. If ``graph.backend = "metadata_store"`` (default), wrap the
       existing MetaStore in a ``MetaStoreGraphAdapter``.
    3. If graph is disabled (``graph.enabled = false``), return ``None``.

References:
    - Spec §94:  GraphStoreProtocol
    - Spec §96:  MetaStore Graph Backend (Default)
    - Spec §97:  ArangoDB Graph Backend (Optional)
    - Spec §105: Backend Parity for Graph Operations
"""

from __future__ import annotations

import logging
from typing import Any

from .metastore_adapter import MetaStoreGraphAdapter

logger = logging.getLogger(__name__)


class GraphStoreFactory:
    """Factory for creating graph store backends.

    Reads ``graph.*`` configuration keys to select and configure
    the appropriate backend.

    Example::

        factory = GraphStoreFactory()
        graph_store = factory.create(
            config={"graph": {"enabled": True, "backend": "metadata_store"}},
            meta_store=my_meta_store,
        )
    """

    @staticmethod
    def create(
        *,
        config: dict[str, Any],
        meta_store: Any | None = None,
    ) -> Any | None:
        """Create a graph store from configuration.

        Args:
            config:     Full app config dict.  Reads ``config["graph"]``.
            meta_store: MetaStoreProtocol implementation (required for
                        ``metadata_store`` backend; ignored for ``arangodb``).

        Returns:
            A ``GraphStoreProtocol`` implementation, or ``None`` if
            graph features are disabled.

        Raises:
            ImportError: If ``arangodb`` backend is selected but
                ``python-arango`` is not installed.
            ValueError: If ``metadata_store`` backend is selected but
                ``meta_store`` is ``None``.
        """
        graph_config = config.get("graph", {})

        # Gate: graph disabled
        if not graph_config.get("enabled", False):
            logger.debug("Graph features disabled (graph.enabled=false)")
            return None

        backend = graph_config.get("backend", "metadata_store")

        if backend == "metadata_store":
            return GraphStoreFactory._create_metastore_backend(
                meta_store=meta_store,
            )
        elif backend == "arangodb":
            return GraphStoreFactory._create_arangodb_backend(
                graph_config=graph_config,
            )
        else:
            logger.warning(
                "Unknown graph backend '%s'; falling back to metadata_store",
                backend,
            )
            return GraphStoreFactory._create_metastore_backend(
                meta_store=meta_store,
            )

    @staticmethod
    def _create_metastore_backend(
        *,
        meta_store: Any | None,
    ) -> MetaStoreGraphAdapter:
        """Create the MetaStore graph backend.

        Args:
            meta_store: Required MetaStoreProtocol implementation.

        Returns:
            Configured MetaStoreGraphAdapter.

        Raises:
            ValueError: If meta_store is None.
        """
        if meta_store is None:
            raise ValueError(
                "MetaStore graph backend requires a MetaStoreProtocol "
                "implementation.  Provide meta_store= to the factory."
            )
        logger.info("Creating MetaStore graph backend")
        return MetaStoreGraphAdapter(meta_store)

    @staticmethod
    def _create_arangodb_backend(
        *,
        graph_config: dict[str, Any],
    ) -> Any:
        """Create the ArangoDB graph backend.

        Lazily imports ``ArangoDBAdapter`` from the adapters package.
        If ``python-arango`` is not installed, the adapter's module-level
        ``_ensure_arango()`` will raise ``ImportError`` with guidance.

        Args:
            graph_config: The ``graph.*`` config section.

        Returns:
            An ``ArangoDBAdapter`` instance (not yet initialized —
            caller must ``await adapter.initialize()``).

        Raises:
            ImportError: If ``python-arango`` is not installed.
            ValueError:  If ``arangodb_url`` is missing.
        """
        from ..adapters.arangodb_adapter import ArangoDBAdapter

        url = graph_config.get("arangodb_url", "")
        if not url:
            raise ValueError(
                "graph.backend = 'arangodb' requires graph.arangodb_url "
                "to be set (e.g., 'http://localhost:8529')."
            )

        database = graph_config.get("arangodb_database", "semantiscan")

        logger.info(
            "Creating ArangoDB graph backend: %s/%s",
            url,
            database,
        )
        return ArangoDBAdapter(
            url=url,
            database=database,
        )
