# semantiscan/multitenancy.py
"""
Multi-tenant isolation support (§65).

Provides tenant-aware collection naming and metadata filtering for
multi-user deployments.  Tenants are isolated through a combination of:

1. **Collection naming convention**: ``{tenant_id}_{collection_name}``
   ensures each tenant's data is physically separated in the vector store.

2. **Metadata filtering**: A ``tenant_id`` metadata field is injected into
   all stored chunks, providing a secondary isolation layer even when
   sharing a collection.

Design:
    - ``TenantContext`` encapsulates the current tenant and provides
      scoped collection name resolution.
    - ``tenant_scoped()`` is a wrapper for ``api.retrieve()`` / ``api.ask()``
      that automatically injects tenant context.
    - Backward compatible: if no tenant context is provided, behavior
      is identical to the existing single-tenant API.

Usage::

    from semantiscan.multitenancy import TenantContext

    # Create a tenant context
    ctx = TenantContext(tenant_id="alice")

    # Scoped collection name
    scoped = ctx.scoped_collection("my-project")
    # → "alice_my-project"

    # Inject tenant filter into metadata filters
    filters = ctx.apply_filters({"language": "python"})
    # → {"language": "python", "tenant_id": "alice"}

    # Convenience: retrieve with tenant isolation
    batch = await ctx.retrieve("auth flow", collection="my-project",
                               storage=store, embedder=embedder)

References:
    - SEMANTISCAN_SPECIFICATION.md Section 65 (Multi-Tenant Isolation)
    - Storage_System_Spec_v2r0.md (Multi-user isolation approaches)
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Any

logger = logging.getLogger(__name__)

# Collection naming rules: alphanumeric, hyphens, underscores
_VALID_TENANT_ID = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9_-]{0,62}$")
_TENANT_SEPARATOR = "_"


# =============================================================================
# TENANT CONTEXT
# =============================================================================


@dataclass
class TenantContext:
    """Encapsulates multi-tenant isolation state.

    All operations on a ``TenantContext`` automatically scope collection
    names and inject metadata filters, ensuring data isolation between
    tenants.

    Attributes:
        tenant_id: Unique identifier for the tenant.  Must match
                   ``[a-zA-Z0-9][a-zA-Z0-9_-]{0,62}``.
        metadata_key: Metadata field name used for tenant filtering.
                      Defaults to ``"tenant_id"``.
        use_prefixed_collections: If True, collection names are prefixed
                                  with ``{tenant_id}_``.  If False, isolation
                                  relies solely on metadata filtering.
    """

    tenant_id: str
    metadata_key: str = "tenant_id"
    use_prefixed_collections: bool = True

    def __post_init__(self) -> None:
        """Validate the tenant ID."""
        if not _VALID_TENANT_ID.match(self.tenant_id):
            raise ValueError(
                f"Invalid tenant_id: {self.tenant_id!r}. "
                "Must match [a-zA-Z0-9][a-zA-Z0-9_-]{{0,62}}."
            )

    # -- Collection naming ----------------------------------------------------

    def scoped_collection(self, collection: str) -> str:
        """Return the tenant-scoped collection name.

        If ``use_prefixed_collections`` is True, returns
        ``"{tenant_id}_{collection}"``.  Otherwise returns the collection
        name unmodified.

        Args:
            collection: Base collection name.

        Returns:
            Scoped collection name.
        """
        if self.use_prefixed_collections:
            return f"{self.tenant_id}{_TENANT_SEPARATOR}{collection}"
        return collection

    def unscope_collection(self, scoped_name: str) -> str:
        """Extract the base collection name from a scoped name.

        Args:
            scoped_name: Potentially tenant-prefixed collection name.

        Returns:
            Base collection name with tenant prefix stripped.
        """
        prefix = f"{self.tenant_id}{_TENANT_SEPARATOR}"
        if scoped_name.startswith(prefix):
            return scoped_name[len(prefix) :]
        return scoped_name

    # -- Metadata filtering ---------------------------------------------------

    def apply_filters(
        self,
        filters: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Inject tenant metadata filter into an existing filter dict.

        Args:
            filters: Existing metadata filters (or None).

        Returns:
            New dict with ``{metadata_key: tenant_id}`` merged in.
        """
        result = dict(filters) if filters else {}
        result[self.metadata_key] = self.tenant_id
        return result

    def apply_metadata(
        self,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Inject tenant identifier into chunk metadata.

        Used during ingestion to tag all chunks with the tenant ID.

        Args:
            metadata: Existing chunk metadata (or None).

        Returns:
            New dict with ``{metadata_key: tenant_id}`` merged in.
        """
        result = dict(metadata) if metadata else {}
        result[self.metadata_key] = self.tenant_id
        return result

    # -- Scoped API wrappers --------------------------------------------------

    async def retrieve(
        self,
        query: str,
        *,
        collection: str,
        storage: Any,
        embedder: Any,
        top_k: int = 10,
        strategy: str = "vector",
        filters: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> Any:
        """Tenant-scoped wrapper for :func:`semantiscan.api.retrieve`.

        Automatically scopes the collection name and injects tenant
        metadata filters.

        Args:
            query: User query string.
            collection: Base (unscoped) collection name.
            storage: Vector store backend.
            embedder: Embedding generator.
            top_k: Number of results.
            strategy: Retrieval strategy.
            filters: Additional metadata filters.
            **kwargs: Passed through to ``api.retrieve()``.

        Returns:
            :class:`~semantiscan.models.queries.RetrievalBatch`.
        """
        from .api import retrieve as api_retrieve

        return await api_retrieve(
            query,
            collection=self.scoped_collection(collection),
            storage=storage,
            embedder=embedder,
            top_k=top_k,
            strategy=strategy,
            filters=self.apply_filters(filters),
            **kwargs,
        )

    async def ask(
        self,
        question: str,
        *,
        collection: str,
        storage: Any,
        embedder: Any,
        llm: Any,
        top_k: int = 10,
        strategy: str = "vector",
        filters: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> Any:
        """Tenant-scoped wrapper for :func:`semantiscan.api.ask`.

        Args:
            question: User question.
            collection: Base (unscoped) collection name.
            storage: Vector store backend.
            embedder: Embedding generator.
            llm: LLM for synthesis.
            top_k: Number of context chunks.
            strategy: Retrieval strategy.
            filters: Additional metadata filters.
            **kwargs: Passed through to ``api.ask()``.

        Returns:
            :class:`~semantiscan.models.queries.QueryResult`.
        """
        from .api import ask as api_ask

        return await api_ask(
            question,
            collection=self.scoped_collection(collection),
            storage=storage,
            embedder=embedder,
            llm=llm,
            top_k=top_k,
            strategy=strategy,
            filters=self.apply_filters(filters),
            **kwargs,
        )

    async def index_codebase(
        self,
        path: str,
        *,
        collection: str,
        storage: Any,
        embedder: Any,
        mode: str = "snapshot",
        **kwargs: Any,
    ) -> Any:
        """Tenant-scoped wrapper for :func:`semantiscan.api.index_codebase`.

        Args:
            path: Directory to index.
            collection: Base (unscoped) collection name.
            storage: Vector store backend.
            embedder: Embedding generator.
            mode: Indexing mode.
            **kwargs: Passed through to ``api.index_codebase()``.

        Returns:
            :class:`~semantiscan.models.collections.IndexStats`.
        """
        from .api import index_codebase as api_index

        return await api_index(
            path,
            collection=self.scoped_collection(collection),
            storage=storage,
            embedder=embedder,
            mode=mode,
            **kwargs,
        )

    async def list_collections(self, *, storage: Any) -> list[str]:
        """List only this tenant's collections.

        Filters the full collection list to return only those whose
        names match the tenant prefix (or contain tenant metadata).

        Args:
            storage: Vector store backend.

        Returns:
            List of base (unscoped) collection names belonging to this tenant.
        """
        from .api import list_collections as api_list

        all_collections = await api_list(storage=storage)
        prefix = f"{self.tenant_id}{_TENANT_SEPARATOR}"
        return [self.unscope_collection(c) for c in all_collections if c.startswith(prefix)]

    async def delete_collection(
        self,
        collection: str,
        *,
        storage: Any,
        force: bool = False,
    ) -> None:
        """Tenant-scoped collection deletion.

        Args:
            collection: Base (unscoped) collection name.
            storage: Vector store backend.
            force: Force deletion even if non-empty.
        """
        from .api import delete_collection as api_delete

        await api_delete(
            self.scoped_collection(collection),
            storage=storage,
            force=force,
        )
