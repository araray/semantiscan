# semantiscan/memory/factory.py
"""
Canonical MemoryService construction (§83).

This module is the single place that knows how to turn a raw config
dict into a working :class:`~semantiscan.memory.MemoryService`.  Both
the CLI (``semantiscan memory ...``) and the API facade
(``SemantiscanAPI.from_llmcore(auto_memory=True)``) delegate here so
that defaults (MetaStore backend, sqlite path, memory tuning knobs)
stay consistent across entry points.

Config layout (either top-level or nested under ``semantiscan``)::

    {
        "metastore": {
            "backend": "sqlite",              # or "postgres"
            "sqlite_path": "~/.llmcore/metastore.db",
            "postgres_url": "postgresql://...",
        },
        "memory": {
            "working_memory_size": 50,
            ...
        },
    }

References:
    - Spec §83: MemoryService orchestrator
    - Spec §141: Memory CLI commands
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from ..exceptions import ConfigurationError
from .models import MemoryQuery, MemorySearchResponse
from .service import MemoryService

logger = logging.getLogger(__name__)

#: Default SQLite path shared with the ecosystem's llmcore home directory.
DEFAULT_SQLITE_PATH = "~/.llmcore/metastore.db"


def _config_section(config: dict[str, Any], key: str) -> dict[str, Any]:
    """Read ``config[key]`` with a ``semantiscan.``-nested fallback.

    Args:
        config: Raw configuration dict.
        key: Section name (e.g. ``"metastore"``, ``"memory"``).

    Returns:
        The section as a dict; ``{}`` when absent or not a dict.
    """
    nested = config.get("semantiscan", {})
    if not isinstance(nested, dict):
        nested = {}
    section = config.get(key, nested.get(key, {}))
    return section if isinstance(section, dict) else {}


async def build_meta_store(metastore_cfg: dict[str, Any]) -> Any:
    """Build and schema-initialize a MetaStore from a config section.

    Args:
        metastore_cfg: The ``metastore`` config section (may be empty —
            defaults to SQLite at :data:`DEFAULT_SQLITE_PATH`).

    Returns:
        An initialized MetaStore (schema ensured).

    Raises:
        ConfigurationError: On unknown backend, missing PostgreSQL
            driver, or missing PostgreSQL URL.
        ImportError: If the SQLite driver (aiosqlite) is unavailable.
    """
    backend = metastore_cfg.get("backend", "sqlite")
    if backend == "sqlite":
        from ..metastore import SqliteMetaStore

        db_path = str(metastore_cfg.get("sqlite_path", DEFAULT_SQLITE_PATH))
        if db_path != ":memory:":
            db_path = str(Path(db_path).expanduser())
            Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        meta_store = SqliteMetaStore(db_path)
    elif backend == "postgres":
        from ..metastore import PostgresMetaStore

        if PostgresMetaStore is None:
            raise ConfigurationError(
                "PostgreSQL backend requires 'asyncpg'. Install with: pip install asyncpg",
                code="MEMORY_PG_DRIVER_MISSING",
            )
        pg_url = metastore_cfg.get("postgres_url")
        if not pg_url:
            raise ConfigurationError(
                "PostgreSQL URL not configured (metastore.postgres_url)",
                code="MEMORY_PG_URL_MISSING",
            )
        meta_store = PostgresMetaStore(pg_url)
    else:
        raise ConfigurationError(
            f"Unknown MetaStore backend: {backend}",
            code="MEMORY_UNKNOWN_BACKEND",
        )

    await meta_store.ensure_schema()
    return meta_store


async def build_memory_service(
    config: dict[str, Any] | None = None,
    *,
    meta_store: Any | None = None,
    embedder: Any | None = None,
    vector_store: Any | None = None,
    llm: Any | None = None,
) -> MemoryService:
    """Build a MemoryService from config plus optional injected backends.

    This is the canonical construction path.  An explicitly provided
    ``meta_store`` is used as-is (assumed schema-ready); otherwise one
    is built from the ``metastore`` config section via
    :func:`build_meta_store`.  A factory-built store is *owned* by the
    returned service: ``MemoryService.close()`` releases its
    connection/pool (injected stores are never closed by the service).

    Args:
        config: Raw configuration dict (``metastore`` / ``memory``
            sections, either top-level or under ``semantiscan``).
        meta_store: Pre-built MetaStore to reuse (optional).
        embedder: EmbedderProtocol for the vector plane (optional).
        vector_store: VectorStoreProtocol for semantic search (optional).
        llm: LLM adapter for scoring/summarization (optional).

    Returns:
        An initialized :class:`MemoryService`.

    Raises:
        ConfigurationError: If the MetaStore cannot be configured.
        ImportError: If a required driver is unavailable.
    """
    config = config if isinstance(config, dict) else {}
    owns_meta_store = meta_store is None
    if meta_store is None:
        meta_store = await build_meta_store(_config_section(config, "metastore"))

    return MemoryService(
        meta_store=meta_store,
        embedder=embedder,
        vector_store=vector_store,
        llm=llm,
        config=_config_section(config, "memory"),
        owns_meta_store=owns_meta_store,
    )


async def preview_sqlite_memory(
    query: MemoryQuery, config: dict[str, Any] | None = None,
) -> MemorySearchResponse:
    """Rank an existing local SQLite snapshot without initializing any backend."""
    from ..metastore import SqliteMetaStore

    config = config or {}
    metastore = _config_section(config, "metastore")
    db_path = str(metastore.get("sqlite_path", DEFAULT_SQLITE_PATH))
    if metastore.get("backend", "sqlite") != "sqlite" or db_path == ":memory:":
        raise ConfigurationError(
            "Local memory preview requires a persistent SQLite MetaStore", code="MEMORY_PREVIEW_UNAVAILABLE",
        )
    path = Path(db_path).expanduser()
    if not path.is_file():
        raise ConfigurationError(
            "The local memory database does not exist", code="MEMORY_PREVIEW_UNAVAILABLE",
        )
    store = SqliteMetaStore(path, read_only=True)
    try:
        service = await build_memory_service(config, meta_store=store)
        return await service.preview_search(query)
    finally:
        await store.close()
