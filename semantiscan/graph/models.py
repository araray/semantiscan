# semantiscan/graph/models.py
"""
Graph data models for the graph-enhanced retrieval subsystem.

Defines the canonical Pydantic models exchanged between graph backends
(MetaStore, ArangoDB) and graph consumers (retrieval engine, MCP tools,
CLI).  All ``GraphStoreProtocol`` implementations return instances of
these models (or their ``.model_dump()`` dicts).

Design Principles (§94.2):
    - Backend-agnostic: No SQL/AQL types leak into models.
    - Serialization-ready: All fields are JSON-compatible.
    - Immutable results: Models are frozen where possible.

References:
    - Spec §94.2: Data Models
    - Spec §95:   Unified Polymorphic Entity Model
    - Spec §100:  GraphRAG Retrieval Patterns
    - Spec §101:  Community Detection & Hierarchical Retrieval
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

# =============================================================================
# GRAPH NEIGHBOR
# =============================================================================


class GraphNeighbor(BaseModel):
    """A neighbor discovered during graph traversal.

    Returned by ``GraphStoreProtocol.traverse()``.  Each instance
    represents one vertex reachable from the seed entity through
    the traversed edges.

    Attributes:
        entity_id:    Unique identifier of the neighbor vertex.
        natural_key:  Human-readable key (e.g., ``repo:myrepo/file:auth.py``).
        entity_type:  Vertex type discriminator (function, class, concept, …).
        display_name: Short display label (defaults to natural_key).
        rel_type:     Edge type connecting this neighbor to the traversal path.
        direction:    ``"outgoing"`` or ``"incoming"`` relative to the seed.
        depth:        Hop count from the seed vertex (1 = direct neighbor).
        confidence:   Edge confidence score in [0.0, 1.0].
        properties:   Merged vertex + edge properties.
        content:      Full content of the neighbor (may be large).
        content_preview: Truncated preview (first ~200 chars).
    """

    entity_id: str
    natural_key: str = ""
    entity_type: str = ""
    display_name: str = ""
    rel_type: str = ""
    direction: str = "outgoing"  # "outgoing" | "incoming"
    depth: int = 1
    confidence: float = 1.0
    properties: dict[str, Any] = Field(default_factory=dict)
    content: str = ""
    content_preview: str = ""


# =============================================================================
# SUBGRAPH RESULT
# =============================================================================


class SubgraphResult(BaseModel):
    """Result of a subgraph extraction around seed entities.

    Returned by ``GraphStoreProtocol.get_subgraph()``.
    Contains all vertices and edges within the extraction radius.

    Attributes:
        vertices:     List of vertex dicts (entity fields).
        edges:        List of edge dicts (source, target, rel_type, …).
        seed_ids:     The original seed entity IDs.
        vertex_count: Number of vertices in the subgraph.
        edge_count:   Number of edges in the subgraph.
    """

    vertices: list[dict[str, Any]] = Field(default_factory=list)
    edges: list[dict[str, Any]] = Field(default_factory=list)
    seed_ids: list[str] = Field(default_factory=list)
    vertex_count: int = 0
    edge_count: int = 0


# =============================================================================
# COMMUNITY INFO
# =============================================================================


class CommunityInfo(BaseModel):
    """A detected graph community with its LLM-generated summary.

    Communities are densely-connected subgraphs identified by
    the Leiden algorithm (or label propagation).  Each community
    has an optional LLM-generated summary for hierarchical retrieval.

    Attributes:
        community_id:             Unique identifier for this community.
        level:                    Hierarchy level (0 = leaf, higher = coarser).
        member_count:             Number of member entities.
        member_ids:               Entity IDs of members.
        summary:                  LLM-generated thematic summary.
        summary_embedding:        Embedding of the summary (for vector search).
        title:                    Short LLM-generated title.
        representative_entities:  Most central members.
        parent_community_id:      Parent in hierarchy (None for top-level).
        metadata:                 Additional community-level metadata.
    """

    community_id: str
    level: int = 0
    member_count: int = 0
    member_ids: list[str] = Field(default_factory=list)
    summary: str = ""
    summary_embedding: list[float] | None = None
    title: str = ""
    representative_entities: list[str] = Field(default_factory=list)
    parent_community_id: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


# =============================================================================
# GRAPH STATS
# =============================================================================


class GraphStats(BaseModel):
    """Aggregate statistics from a graph backend.

    Returned by ``GraphStoreProtocol.stats()``.

    Attributes:
        vertex_count:  Total number of vertices.
        edge_count:    Total number of edges.
        entity_types:  Count per entity_type.
        edge_types:    Count per rel_type.
        backend:       Backend name (``"metadata_store"`` or ``"arangodb"``).
    """

    vertex_count: int = 0
    edge_count: int = 0
    entity_types: dict[str, int] = Field(default_factory=dict)
    edge_types: dict[str, int] = Field(default_factory=dict)
    backend: str = ""


# =============================================================================
# QUERY CLASSIFICATION RESULT
# =============================================================================


class GraphQueryClassification(BaseModel):
    """Result of classifying a query for graph routing (§102).

    Determines whether a query would benefit from graph-enhanced
    retrieval and which graph pattern to apply.

    Attributes:
        needs_graph:       Whether graph retrieval adds value.
        query_type:        Classification label.
        confidence:        Classifier confidence [0.0, 1.0].
        recommended_pattern: Which GraphRAG pattern to use.
        reasoning:         Short explanation (for debugging).
    """

    needs_graph: bool = False
    query_type: str = "general"  # "structural" | "dependency" | "sensemaking" | "general"
    confidence: float = 0.0
    recommended_pattern: str = "vector"  # "graph_enhanced" | "parallel_fusion" | "vector"
    reasoning: str = ""
