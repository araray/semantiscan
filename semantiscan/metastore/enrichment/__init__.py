# semantiscan/metastore/enrichment/__init__.py
"""
Enrichment Framework — event-driven metadata enrichment (§70–72).

The enrichment framework orchestrates enrichers that consume MetaStore
events and produce entities, facts, and edges to enrich the knowledge
graph.

Quick start::

    from semantiscan.metastore.enrichment import (
        EnrichmentManager,
        EnrichmentConfig,
        EnrichmentResult,
    )
    from semantiscan.metastore.enrichment.enrichers import (
        ParserEnricher,
        GitAnnotatorEnricher,
        LLMSummarizerEnricher,
    )

    manager = EnrichmentManager(meta_store, EnrichmentConfig())
    manager.register(ParserEnricher())
    manager.register(GitAnnotatorEnricher())
    await manager.initialize()
    stats = await manager.run_once()

Architecture:
    - **EnricherProtocol**: Contract for enrichers.
    - **EnrichmentResult**: Output of a single enricher processing one event.
    - **EnrichmentManager**: Orchestrator (register, dispatch, checkpoint,
      dead letters, concurrency).
    - **Built-in enrichers**: ``ParserEnricher`` (§71.2),
      ``GitAnnotatorEnricher`` (§71.3), ``LLMSummarizerEnricher`` (§71.4).

References:
    - Spec §70: Enrichment Framework Architecture
    - Spec §71: Built-in Enrichers
    - Spec §72: Enricher Lifecycle & Orchestration
"""

from __future__ import annotations

from typing import Any

from .config import EnrichmentConfig
from .manager import EnrichmentManager
from .models import EnrichmentError, EnrichmentResult, EnrichmentRunStats
from .protocol import EnricherProtocol


def create_default_enrichment_manager(
    meta_store: Any,
    *,
    config: EnrichmentConfig | None = None,
    include_llm: bool = False,
    llm_client: Any | None = None,
) -> EnrichmentManager:
    """Create an ``EnrichmentManager`` with the default built-in enrichers.

    Registers inline-eligible enrichers (``ParserEnricher``,
    ``GitAnnotatorEnricher``) by default.  Optionally registers
    ``LLMSummarizerEnricher`` when an LLM client is provided.

    This is a convenience factory for the common case — callers
    needing custom enricher sets should construct the manager directly.

    Args:
        meta_store: A ``MetaStoreProtocol`` implementation.
        config: Optional ``EnrichmentConfig`` (uses defaults otherwise).
        include_llm: Whether to register the LLM summarizer enricher.
        llm_client: LLM client object (required when *include_llm* is
            ``True``).  Must have ``async chat(message, ...,
            enable_rag=False)`` method.

    Returns:
        A configured ``EnrichmentManager`` with enrichers registered
        (but **not** initialised — the manager initialises lazily on
        first ``run_once`` / ``run_inline``).

    Example::

        from semantiscan.metastore.enrichment import (
            create_default_enrichment_manager,
        )

        manager = create_default_enrichment_manager(meta_store)
        # manager is ready for use with IndexManager

    References:
        - Spec §72.2: Inline Enrichment (Fast Path)
        - Spec §71.2–71.4: Built-in Enrichers

    .. versionadded:: 0.40.0
    """
    from .enrichers import GitAnnotatorEnricher, ParserEnricher

    manager = EnrichmentManager(meta_store, config or EnrichmentConfig())
    manager.register(ParserEnricher())
    manager.register(GitAnnotatorEnricher())

    if include_llm and llm_client is not None:
        from .enrichers import LLMSummarizerEnricher

        manager.register(LLMSummarizerEnricher(llm_client=llm_client))

    return manager


__all__ = [
    # Core
    "EnrichmentManager",
    "EnrichmentConfig",
    # Protocol
    "EnricherProtocol",
    # Models
    "EnrichmentResult",
    "EnrichmentRunStats",
    "EnrichmentError",
    # Factory
    "create_default_enrichment_manager",
]
