# semantiscan/graph/__init__.py
"""
Graph-enhanced retrieval subsystem.

Provides the ``GraphStoreProtocol`` adapter layer, entity URI addressing,
graph-aware query classification, and factory for backend selection.

Quick start::

    from semantiscan.graph import MetaStoreGraphAdapter, GraphStoreFactory

    # Option 1: Direct adapter creation
    adapter = MetaStoreGraphAdapter(my_meta_store)
    neighbors = await adapter.traverse("entity-uuid")

    # Option 2: Factory from config
    graph_store = GraphStoreFactory.create(
        config=app_config,
        meta_store=my_meta_store,
    )

Package layout::

    graph/
    ├── __init__.py              # This file — public exports
    ├── models.py                # GraphNeighbor, CommunityInfo, SubgraphResult, GraphStats
    ├── uri.py                   # Entity URI builder/parser
    ├── metastore_adapter.py     # MetaStore → GraphStoreProtocol adapter
    ├── factory.py               # Backend selection factory
    ├── query_classifier.py      # Graph-aware query classification
    └── sync_enricher.py         # MetaStore → ArangoDB event sync

References:
    - Spec Part VIII: Graph-Enhanced Retrieval (§§93–105)
    - Spec §94:       GraphStoreProtocol
    - Spec §95.3:     URI-Based Entity Addressing
    - Spec §96:       MetaStore Graph Backend (Default)
"""

from .communities import (
    detect_communities,
    get_community_summary,
    search_communities_by_query,
)
from .factory import GraphStoreFactory
from .metastore_adapter import MetaStoreGraphAdapter
from .models import (
    CommunityInfo,
    GraphNeighbor,
    GraphQueryClassification,
    GraphStats,
    SubgraphResult,
)
from .query_classifier import classify_query_for_graph
from .sync_enricher import GraphSyncEnricher
from .uri import (
    ParsedEntityURI,
    build_entity_uri,
    entity_uri_from_natural_key,
    parse_entity_uri,
)

__all__ = [
    # Adapters
    "MetaStoreGraphAdapter",
    # Factory
    "GraphStoreFactory",
    # Models
    "GraphNeighbor",
    "SubgraphResult",
    "CommunityInfo",
    "GraphStats",
    "GraphQueryClassification",
    # URI
    "ParsedEntityURI",
    "build_entity_uri",
    "parse_entity_uri",
    "entity_uri_from_natural_key",
    # Query classification
    "classify_query_for_graph",
    # Sync
    "GraphSyncEnricher",
    # Communities (Phase 9C stub)
    "detect_communities",
    "get_community_summary",
    "search_communities_by_query",
]
