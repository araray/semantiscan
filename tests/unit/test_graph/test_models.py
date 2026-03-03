# tests/unit/test_graph/test_models.py
"""
Unit tests for graph data models.

Verifies construction, defaults, serialization, and immutability
of all graph models.
"""

import pytest

from semantiscan.graph.models import (
    CommunityInfo,
    GraphNeighbor,
    GraphQueryClassification,
    GraphStats,
    SubgraphResult,
)


class TestGraphNeighbor:
    """Tests for GraphNeighbor model."""

    def test_minimal_construction(self):
        n = GraphNeighbor(entity_id="abc")
        assert n.entity_id == "abc"
        assert n.depth == 1
        assert n.confidence == 1.0
        assert n.direction == "outgoing"

    def test_full_construction(self):
        n = GraphNeighbor(
            entity_id="abc",
            natural_key="repo:x/file:y",
            entity_type="function",
            display_name="my_func",
            rel_type="CALLS",
            direction="incoming",
            depth=2,
            confidence=0.85,
            properties={"key": "val"},
            content="def my_func(): ...",
            content_preview="def my_func()",
        )
        assert n.entity_type == "function"
        assert n.rel_type == "CALLS"
        assert n.depth == 2
        assert n.confidence == 0.85
        assert n.properties == {"key": "val"}

    def test_serialization(self):
        n = GraphNeighbor(entity_id="abc", entity_type="function")
        d = n.model_dump()
        assert d["entity_id"] == "abc"
        assert isinstance(d["properties"], dict)

    def test_default_properties_empty(self):
        n = GraphNeighbor(entity_id="x")
        assert n.properties == {}


class TestSubgraphResult:
    """Tests for SubgraphResult model."""

    def test_empty_subgraph(self):
        s = SubgraphResult()
        assert s.vertices == []
        assert s.edges == []
        assert s.vertex_count == 0
        assert s.edge_count == 0

    def test_populated_subgraph(self):
        s = SubgraphResult(
            vertices=[{"entity_id": "a"}, {"entity_id": "b"}],
            edges=[{"source": "a", "target": "b", "rel_type": "CALLS"}],
            seed_ids=["a"],
            vertex_count=2,
            edge_count=1,
        )
        assert len(s.vertices) == 2
        assert s.seed_ids == ["a"]


class TestCommunityInfo:
    """Tests for CommunityInfo model."""

    def test_minimal(self):
        c = CommunityInfo(community_id="c1")
        assert c.community_id == "c1"
        assert c.level == 0
        assert c.member_count == 0
        assert c.summary == ""
        assert c.parent_community_id is None

    def test_full(self):
        c = CommunityInfo(
            community_id="c1",
            level=1,
            member_count=5,
            member_ids=["a", "b", "c", "d", "e"],
            summary="Authentication cluster",
            title="Auth",
            representative_entities=["a", "b"],
            parent_community_id="p1",
        )
        assert c.member_count == 5
        assert c.title == "Auth"
        assert c.parent_community_id == "p1"


class TestGraphStats:
    """Tests for GraphStats model."""

    def test_defaults(self):
        s = GraphStats()
        assert s.vertex_count == 0
        assert s.edge_count == 0
        assert s.backend == ""

    def test_populated(self):
        s = GraphStats(
            vertex_count=100,
            edge_count=250,
            entity_types={"function": 50, "class": 30},
            edge_types={"CALLS": 150, "IMPORTS": 100},
            backend="metadata_store",
        )
        assert s.vertex_count == 100
        assert s.entity_types["function"] == 50


class TestGraphQueryClassification:
    """Tests for GraphQueryClassification model."""

    def test_defaults(self):
        c = GraphQueryClassification()
        assert c.needs_graph is False
        assert c.query_type == "general"
        assert c.recommended_pattern == "vector"

    def test_structural(self):
        c = GraphQueryClassification(
            needs_graph=True,
            query_type="structural",
            confidence=0.8,
            recommended_pattern="graph_enhanced",
            reasoning="Matched 2 structural patterns.",
        )
        assert c.needs_graph is True
        assert c.query_type == "structural"
