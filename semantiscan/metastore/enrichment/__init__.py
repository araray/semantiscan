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

from .config import EnrichmentConfig
from .manager import EnrichmentManager
from .models import EnrichmentError, EnrichmentResult, EnrichmentRunStats
from .protocol import EnricherProtocol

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
]
