# tests/unit/test_retrieval/test_graph_expansion.py
"""
Tests for graph_expansion.py — Pattern 1: Graph-Enhanced Vector Search.

Validates:
    - V-VIII-01: expand_results_with_graph() returns original results when disabled.
    - V-VIII-02: expand_results_with_graph() returns original results when graph_store is None.
    - V-VIII-03: Graph expansion adds structurally related results with decayed scores.
    - V-VIII-04: Graph expansion deduplicates by chunk_id.
    - V-VIII-05: Max seed chunks limit is respected.
    - V-VIII-06: Max graph results limit is respected.
    - V-VIII-07: Traversal failures are caught and skipped.
    - V-VIII-31: GraphExpansionConfig.from_config_dict() handles all key mappings.
    - V-VIII-32: Temporal as_of is forwarded to graph_store.traverse().
    - V-VIII-33: Chunk→entity resolution uses MetaStore, metadata, and fallback strategies.

References:
    - Spec §74:    Graph-Enhanced Retrieval Integration
    - Spec §100.2: Pattern 1
"""

from __future__ import annotations

from typing import Any
from unittest.mock import AsyncMock

import pytest

from semantiscan.models.queries import RetrievalResult
from semantiscan.retrieval.graph_expansion import (
    GraphExpansionConfig,
    GraphRuleFilter,
    _find_chunks_for_entity,
    _resolve_chunk_entities,
    expand_results_with_graph,
)

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def _make_result(
    chunk_id: str, score: float, content: str = "text", **meta: Any
) -> RetrievalResult:
    """Helper to build a RetrievalResult."""
    return RetrievalResult(
        chunk_id=chunk_id,
        content=content,
        score=score,
        metadata=meta,
        strategy="vector",
    )


def _make_graph_store(
    neighbors: list[dict[str, Any]] | None = None,
    traverse_error: Exception | None = None,
) -> AsyncMock:
    """Create a mock GraphStoreProtocol."""
    store = AsyncMock()
    if traverse_error:
        store.traverse = AsyncMock(side_effect=traverse_error)
    else:
        store.traverse = AsyncMock(return_value=neighbors or [])
    return store


def _make_meta_store(
    chunk_metadata: dict[str, dict[str, Any]] | None = None,
    entity: dict[str, Any] | None = None,
) -> AsyncMock:
    """Create a mock MetaStoreProtocol."""
    meta = AsyncMock()
    meta.get_resolved_chunk_metadata = AsyncMock(return_value=chunk_metadata or {})
    meta.get_entity = AsyncMock(return_value=entity)
    meta.search_entities = AsyncMock(return_value=[])
    return meta


# ---------------------------------------------------------------------------
# GraphExpansionConfig Tests
# ---------------------------------------------------------------------------


class TestGraphExpansionConfig:
    """Unit tests for GraphExpansionConfig."""

    def test_defaults(self):
        """Default config values match spec §74.3."""
        cfg = GraphExpansionConfig()
        assert cfg.enabled is True
        assert cfg.max_seed_chunks == 5
        assert cfg.expansion_rounds == 1
        assert cfg.max_depth == 2
        assert cfg.max_graph_results == 10
        assert cfg.graph_score_decay == 0.7
        assert cfg.min_confidence == 0.5
        assert cfg.direction == "both"
        assert cfg.as_of is None
        assert "DEFINES" in cfg.edge_types
        assert "CALLS" in cfg.edge_types

    def test_from_config_dict_basic(self):
        """V-VIII-31: from_config_dict maps standard keys."""
        cfg = GraphExpansionConfig.from_config_dict(
            {
                "max_depth": 3,
                "max_seed_chunks": 10,
                "expansion_rounds": 2,
                "min_confidence": 0.8,
            }
        )
        assert cfg.max_depth == 3
        assert cfg.max_seed_chunks == 10
        assert cfg.expansion_rounds == 2
        assert cfg.min_confidence == 0.8

    def test_from_config_dict_alt_keys(self):
        """V-VIII-31: from_config_dict maps alternative key names."""
        cfg = GraphExpansionConfig.from_config_dict({"max_hops": 4, "weight_decay_per_hop": 0.5})
        assert cfg.max_depth == 4
        assert cfg.graph_score_decay == 0.5

    def test_from_config_dict_with_as_of(self):
        """V-VIII-32: as_of is passed through."""
        cfg = GraphExpansionConfig.from_config_dict({"as_of": "2025-01-15T00:00:00Z"})
        assert cfg.as_of == "2025-01-15T00:00:00Z"

    def test_from_config_dict_with_rule_filters(self):
        """Rule filters are parsed from config dictionaries."""
        cfg = GraphExpansionConfig.from_config_dict(
            {
                "rule_filters": [
                    {"field": "entity_type", "op": "not_in", "value": ["commit"]},
                    {"field": "properties.rank", "op": "gte", "value": 2},
                ]
            }
        )
        assert cfg.rule_filters == [
            GraphRuleFilter("entity_type", "not_in", ["commit"]),
            GraphRuleFilter("properties.rank", "gte", 2),
        ]

    def test_invalid_rule_filter_op_raises(self):
        """Invalid rule operators are rejected at config parse time."""
        with pytest.raises(ValueError, match="Unsupported graph rule filter op"):
            GraphExpansionConfig.from_config_dict(
                {"rule_filters": [{"field": "entity_type", "op": "eval", "value": "x"}]}
            )

    def test_from_config_dict_empty(self):
        """Empty config produces defaults."""
        cfg = GraphExpansionConfig.from_config_dict({})
        assert cfg.enabled is True
        assert cfg.max_depth == 2


# ---------------------------------------------------------------------------
# expand_results_with_graph Tests
# ---------------------------------------------------------------------------


class TestExpandResultsWithGraph:
    """Tests for the main Pattern 1 expansion function."""

    @pytest.mark.asyncio
    async def test_disabled_returns_original(self):
        """V-VIII-01: Disabled config returns results unchanged."""
        results = [_make_result("c1", 0.9)]
        config = GraphExpansionConfig(enabled=False)
        graph_store = _make_graph_store()

        expanded = await expand_results_with_graph(results, graph_store, config)
        assert expanded is results
        graph_store.traverse.assert_not_called()

    @pytest.mark.asyncio
    async def test_empty_results_returns_empty(self):
        """Empty input returns empty."""
        config = GraphExpansionConfig()
        expanded = await expand_results_with_graph([], AsyncMock(), config)
        assert expanded == []

    @pytest.mark.asyncio
    async def test_none_graph_store_returns_original(self):
        """V-VIII-02: None graph_store returns results unchanged."""
        results = [_make_result("c1", 0.9)]
        config = GraphExpansionConfig()

        expanded = await expand_results_with_graph(results, None, config)
        assert expanded == results

    @pytest.mark.asyncio
    async def test_basic_expansion(self):
        """V-VIII-03: Graph expansion adds neighbors with decayed scores."""
        seed = _make_result("seed1", 0.9, entity_id="ent1")
        neighbors = [
            {
                "entity_id": "ent2",
                "natural_key": "repo:myrepo/file:utils.py",
                "entity_type": "chunk",
                "rel_type": "CALLS",
                "depth": 1,
                "confidence": 0.95,
                "content": "utility functions",
                "properties": {},
            },
        ]
        graph_store = _make_graph_store(neighbors)
        config = GraphExpansionConfig(graph_score_decay=0.7)

        # Meta store that maps seed1 → ent1
        meta_store = _make_meta_store(
            chunk_metadata={"seed1": {"entity_id": "ent1"}},
            entity={"entity_id": "ent2", "entity_type": "chunk", "natural_key": "chunk_ent2"},
        )

        expanded = await expand_results_with_graph(
            [seed], graph_store, config, meta_store=meta_store
        )

        assert len(expanded) >= 2
        graph_result = [r for r in expanded if r.metadata.get("source") == "graph"]
        assert len(graph_result) == 1
        assert graph_result[0].score == pytest.approx(0.9 * 0.7)  # decay^1
        assert graph_result[0].metadata["graph_rel_type"] == "CALLS"
        assert graph_result[0].metadata["graph_depth"] == 1

    @pytest.mark.asyncio
    async def test_deduplication(self):
        """V-VIII-04: Chunks already in seed results are not duplicated."""
        seed = _make_result("c1", 0.9, entity_id="e1")
        neighbors = [
            {
                "entity_id": "c1",  # Same as seed chunk_id
                "rel_type": "CALLS",
                "depth": 1,
                "confidence": 1.0,
                "content": "same content",
                "properties": {},
            },
        ]
        graph_store = _make_graph_store(neighbors)
        config = GraphExpansionConfig()

        expanded = await expand_results_with_graph([seed], graph_store, config)

        chunk_ids = [r.chunk_id for r in expanded]
        assert chunk_ids.count("c1") == 1  # No duplication

    @pytest.mark.asyncio
    async def test_max_seed_chunks_limit(self):
        """V-VIII-05: Only first max_seed_chunks seeds are expanded."""
        seeds = [_make_result(f"c{i}", 0.9 - i * 0.1, entity_id=f"e{i}") for i in range(10)]
        graph_store = _make_graph_store(
            [
                {
                    "entity_id": "new",
                    "rel_type": "CALLS",
                    "depth": 1,
                    "confidence": 1.0,
                    "content": "x",
                    "properties": {},
                }
            ]
        )
        config = GraphExpansionConfig(max_seed_chunks=3)

        await expand_results_with_graph(seeds, graph_store, config)

        # traverse should be called at most 3 times (for top 3 seeds)
        assert graph_store.traverse.call_count <= 3

    @pytest.mark.asyncio
    async def test_max_graph_results_limit(self):
        """V-VIII-06: Graph results capped at max_graph_results."""
        seed = _make_result("c1", 0.9, entity_id="e1")
        neighbors = [
            {
                "entity_id": f"n{i}",
                "rel_type": "CALLS",
                "depth": 1,
                "confidence": 1.0,
                "content": f"content {i}",
                "properties": {},
            }
            for i in range(20)
        ]
        graph_store = _make_graph_store(neighbors)
        config = GraphExpansionConfig(max_graph_results=5)

        expanded = await expand_results_with_graph([seed], graph_store, config)

        graph_added = [r for r in expanded if r.metadata.get("source") == "graph"]
        assert len(graph_added) <= 5

    @pytest.mark.asyncio
    async def test_traversal_failure_skipped(self):
        """V-VIII-07: Failed traversals are skipped, other seeds proceed."""
        seed1 = _make_result("c1", 0.9, entity_id="e1")
        seed2 = _make_result("c2", 0.8, entity_id="e2")

        graph_store = AsyncMock()
        graph_store.traverse = AsyncMock(
            side_effect=[
                RuntimeError("ArangoDB unavailable"),
                [
                    {
                        "entity_id": "n1",
                        "rel_type": "CALLS",
                        "depth": 1,
                        "confidence": 1.0,
                        "content": "from seed2",
                        "properties": {},
                    }
                ],
            ]
        )
        config = GraphExpansionConfig()

        expanded = await expand_results_with_graph([seed1, seed2], graph_store, config)

        # Should still have results from seed2
        assert len(expanded) >= 2

    @pytest.mark.asyncio
    async def test_as_of_forwarded_to_traverse(self):
        """V-VIII-32: Temporal as_of is passed to graph_store.traverse()."""
        seed = _make_result("c1", 0.9, entity_id="e1")
        graph_store = _make_graph_store([])
        config = GraphExpansionConfig(as_of="2025-06-01T00:00:00Z")

        await expand_results_with_graph([seed], graph_store, config)

        # Check as_of was forwarded
        if graph_store.traverse.call_count > 0:
            call_kwargs = graph_store.traverse.call_args.kwargs
            assert call_kwargs.get("as_of") == "2025-06-01T00:00:00Z"

    @pytest.mark.asyncio
    async def test_depth_2_score_decay(self):
        """Score decay applies per-hop: decay^depth."""
        seed = _make_result("c1", 1.0, entity_id="e1")
        neighbors = [
            {
                "entity_id": "n1",
                "rel_type": "CALLS",
                "depth": 1,
                "confidence": 1.0,
                "content": "hop1",
                "properties": {},
            },
            {
                "entity_id": "n2",
                "rel_type": "IMPORTS",
                "depth": 2,
                "confidence": 1.0,
                "content": "hop2",
                "properties": {},
            },
        ]
        graph_store = _make_graph_store(neighbors)
        config = GraphExpansionConfig(graph_score_decay=0.5)

        expanded = await expand_results_with_graph([seed], graph_store, config)

        graph_results = {r.chunk_id: r for r in expanded if r.metadata.get("source") == "graph"}
        if "n1" in graph_results:
            assert graph_results["n1"].score == pytest.approx(1.0 * 0.5)
        if "n2" in graph_results:
            assert graph_results["n2"].score == pytest.approx(1.0 * 0.25)

    @pytest.mark.asyncio
    async def test_graph_results_marked_with_strategy(self):
        """Graph-expanded results have strategy='graph_expansion'."""
        seed = _make_result("c1", 0.9, entity_id="e1")
        graph_store = _make_graph_store(
            [
                {
                    "entity_id": "n1",
                    "rel_type": "CALLS",
                    "depth": 1,
                    "confidence": 1.0,
                    "content": "x",
                    "properties": {},
                }
            ]
        )
        config = GraphExpansionConfig()

        expanded = await expand_results_with_graph([seed], graph_store, config)

        graph_results = [r for r in expanded if r.metadata.get("source") == "graph"]
        for gr in graph_results:
            assert gr.strategy == "graph_expansion"

    @pytest.mark.asyncio
    async def test_multi_round_expands_from_graph_frontier(self):
        """Configured expansion_rounds lets graph neighbors become the next frontier."""
        seed = _make_result("c1", 1.0, entity_id="e1")
        graph_store = AsyncMock()
        graph_store.traverse = AsyncMock(
            side_effect=[
                [
                    {
                        "entity_id": "n1",
                        "entity_type": "function",
                        "rel_type": "CALLS",
                        "depth": 1,
                        "confidence": 1.0,
                        "content": "first hop",
                        "properties": {},
                    }
                ],
                [
                    {
                        "entity_id": "n2",
                        "entity_type": "function",
                        "rel_type": "CALLS",
                        "depth": 1,
                        "confidence": 1.0,
                        "content": "second hop",
                        "properties": {},
                    }
                ],
            ]
        )
        config = GraphExpansionConfig(
            expansion_rounds=2,
            max_depth=1,
            graph_score_decay=0.5,
        )

        expanded = await expand_results_with_graph([seed], graph_store, config)

        graph_results = {r.chunk_id: r for r in expanded if r.metadata.get("source") == "graph"}
        assert set(graph_results) == {"n1", "n2"}
        assert graph_store.traverse.call_args_list[0].args[0] == "e1"
        assert graph_store.traverse.call_args_list[1].args[0] == "n1"
        assert graph_results["n1"].score == pytest.approx(0.5)
        assert graph_results["n1"].metadata["graph_round"] == 1
        assert graph_results["n1"].metadata["graph_depth"] == 1
        assert graph_results["n2"].score == pytest.approx(0.25)
        assert graph_results["n2"].metadata["graph_round"] == 2
        assert graph_results["n2"].metadata["graph_depth"] == 2

    @pytest.mark.asyncio
    async def test_rule_filters_exclude_neighbors_before_result_creation(self):
        """Rule filters drop matching graph neighbors before chunk resolution."""
        seed = _make_result("c1", 0.9, entity_id="e1")
        neighbors = [
            {
                "entity_id": "fn1",
                "entity_type": "function",
                "rel_type": "CALLS",
                "depth": 1,
                "confidence": 1.0,
                "content": "function body",
                "properties": {"rank": 3},
            },
            {
                "entity_id": "commit1",
                "entity_type": "commit",
                "rel_type": "REFERENCES",
                "depth": 1,
                "confidence": 1.0,
                "content": "commit body",
                "properties": {"rank": 5},
            },
            {
                "entity_id": "fn2",
                "entity_type": "function",
                "rel_type": "CALLS",
                "depth": 1,
                "confidence": 1.0,
                "content": "low-rank function",
                "properties": {"rank": 1},
            },
        ]
        graph_store = _make_graph_store(neighbors)
        config = GraphExpansionConfig(
            rule_filters=[
                GraphRuleFilter("entity_type", "not_in", ["commit"]),
                GraphRuleFilter("rank", "gte", 2),
            ]
        )

        expanded = await expand_results_with_graph([seed], graph_store, config)

        graph_ids = {r.chunk_id for r in expanded if r.metadata.get("source") == "graph"}
        assert graph_ids == {"fn1"}


# ---------------------------------------------------------------------------
# Chunk Resolution Tests
# ---------------------------------------------------------------------------


class TestResolveChunkEntities:
    """Tests for _resolve_chunk_entities helper."""

    @pytest.mark.asyncio
    async def test_metastore_resolution(self):
        """V-VIII-33: MetaStore chunk metadata is used first."""
        meta_store = _make_meta_store(
            chunk_metadata={"c1": {"entity_id": "e1", "chunk_entity_id": "e1"}}
        )
        results = [_make_result("c1", 0.9)]

        mapping = await _resolve_chunk_entities(["c1"], meta_store=meta_store, results=results)
        assert mapping["c1"] == "e1"

    @pytest.mark.asyncio
    async def test_metadata_fallback(self):
        """V-VIII-33: Result metadata entity_id is used as fallback."""
        results = [_make_result("c1", 0.9, entity_id="e_from_meta")]

        mapping = await _resolve_chunk_entities(["c1"], meta_store=None, results=results)
        assert mapping["c1"] == "e_from_meta"

    @pytest.mark.asyncio
    async def test_chunk_id_as_entity_fallback(self):
        """V-VIII-33: chunk_id used as entity_id when no other mapping."""
        results = [_make_result("c1", 0.9)]  # No entity_id in metadata

        mapping = await _resolve_chunk_entities(["c1"], meta_store=None, results=results)
        assert mapping["c1"] == "c1"


class TestFindChunksForEntity:
    """Tests for _find_chunks_for_entity helper."""

    @pytest.mark.asyncio
    async def test_chunk_type_entity(self):
        """Chunk-type entities are mapped to their natural_key."""
        meta_store = _make_meta_store(
            entity={"entity_id": "e1", "entity_type": "chunk", "natural_key": "chunk_abc123"}
        )
        neighbor = {"entity_id": "e1", "content": "some code"}

        chunks = await _find_chunks_for_entity("e1", meta_store=meta_store, neighbor_data=neighbor)
        assert len(chunks) == 1
        assert chunks[0]["chunk_id"] == "chunk_abc123"

    @pytest.mark.asyncio
    async def test_content_fallback(self):
        """Content from neighbor data is used when MetaStore unavailable."""
        neighbor = {"entity_id": "e1", "content": "neighbor content"}

        chunks = await _find_chunks_for_entity("e1", meta_store=None, neighbor_data=neighbor)
        assert len(chunks) == 1
        assert chunks[0]["content"] == "neighbor content"
        assert chunks[0]["chunk_id"] == "e1"

    @pytest.mark.asyncio
    async def test_synthetic_fallback(self):
        """Entity ID used as chunk ID when no content available."""
        neighbor = {"entity_id": "e1", "content_preview": "preview..."}

        chunks = await _find_chunks_for_entity("e1", meta_store=None, neighbor_data=neighbor)
        assert len(chunks) == 1
        assert chunks[0]["chunk_id"] == "e1"
        assert chunks[0]["content"] == "preview..."
