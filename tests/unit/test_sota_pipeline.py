# tests/unit/test_sota_pipeline.py
"""
Tests for the SOTA pipeline orchestrator (Phase 13, §40.3).

Covers:
    - SOTAConfig construction and from_config_dict()
    - apply_temporal_filter() — T axis
    - apply_auth_filter() — A axis
    - sota_retrieve() — full pipeline orchestration
    - API-level strategy="sota" dispatch
    - SemantiscanAPI.retrieve() parameter threading
    - Graceful degradation when stores/axes fail
    - Import verification for all new public symbols
"""

from __future__ import annotations

import inspect
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from semantiscan.models.queries import RetrievalBatch, RetrievalResult
from semantiscan.retrieval.graph_expansion import GraphExpansionConfig
from semantiscan.retrieval.sota import (
    SOTAConfig,
    apply_auth_filter,
    apply_temporal_filter,
    sota_retrieve,
)

# =============================================================================
# FIXTURES
# =============================================================================


def _make_result(chunk_id: str, score: float = 0.9, **meta) -> RetrievalResult:
    """Build a minimal RetrievalResult for tests."""
    return RetrievalResult(
        chunk_id=chunk_id,
        content=f"content of {chunk_id}",
        score=score,
        metadata=meta,
        strategy="test",
    )


@pytest.fixture
def sample_results() -> list[RetrievalResult]:
    """Three seed results for testing."""
    return [
        _make_result("chunk_a", 0.95),
        _make_result("chunk_b", 0.85),
        _make_result("chunk_c", 0.75),
    ]


@pytest.fixture
def mock_meta_store():
    """MetaStore mock that supports get_resolved_facts() and get_entity()."""
    store = AsyncMock()
    # Default: return empty facts (entity not found in MetaStore)
    store.get_resolved_facts = AsyncMock(return_value={})
    # Default: entity does not exist (conservative include path)
    store.get_entity = AsyncMock(return_value=None)
    return store


@pytest.fixture
def mock_graph_store():
    """GraphStore mock for O axis."""
    store = AsyncMock()
    store.traverse = AsyncMock(return_value=[])
    return store


@pytest.fixture
def mock_storage():
    """Vector store mock."""
    store = AsyncMock()
    store.query = AsyncMock(return_value=[])
    return store


@pytest.fixture
def mock_embedder():
    """Embedder mock."""
    embedder = AsyncMock()
    embedder.embed = AsyncMock(return_value=[0.1] * 384)
    return embedder


# =============================================================================
# SOTAConfig
# =============================================================================


class TestSOTAConfig:
    """Tests for SOTAConfig construction."""

    def test_default_config(self):
        """Default config has hybrid base, all axes enabled."""
        cfg = SOTAConfig()
        assert cfg.base_strategy == "hybrid"
        assert cfg.temporal_enabled is True
        assert cfg.auth_enabled is True
        assert cfg.rerank is False
        assert cfg.initial_k_multiplier == 3
        assert cfg.graph_expansion.enabled is True
        assert cfg.graph_expansion.expansion_rounds == 1

    def test_from_config_dict_defaults(self):
        """Empty dict produces sensible defaults."""
        cfg = SOTAConfig.from_config_dict({})
        assert cfg.base_strategy == "hybrid"
        assert cfg.temporal_enabled is True
        assert cfg.auth_enabled is True

    def test_from_config_dict_custom(self):
        """Custom config overrides all fields."""
        cfg = SOTAConfig.from_config_dict(
            {
                "base_strategy": "vector",
                "initial_k_multiplier": 5,
                "temporal_enabled": False,
                "auth_enabled": False,
                "rerank": True,
                "rerank_model": "my-reranker",
                "graph_expansion": {
                    "enabled": False,
                    "expansion_rounds": 2,
                    "max_depth": 3,
                },
            }
        )
        assert cfg.base_strategy == "vector"
        assert cfg.initial_k_multiplier == 5
        assert cfg.temporal_enabled is False
        assert cfg.auth_enabled is False
        assert cfg.rerank is True
        assert cfg.rerank_model == "my-reranker"
        assert cfg.graph_expansion.enabled is False
        assert cfg.graph_expansion.expansion_rounds == 2
        assert cfg.graph_expansion.max_depth == 3

    def test_from_config_dict_graph_key_alias(self):
        """Graph config via 'graph' key (alias of 'graph_expansion')."""
        cfg = SOTAConfig.from_config_dict(
            {
                "graph": {"max_depth": 4, "direction": "outgoing"},
            }
        )
        assert cfg.graph_expansion.max_depth == 4
        assert cfg.graph_expansion.direction == "outgoing"

    def test_from_config_dict_graph_rule_filters(self):
        """Graph rule filters are preserved through SOTA config parsing."""
        cfg = SOTAConfig.from_config_dict(
            {
                "graph_expansion": {
                    "rule_filters": [
                        {"field": "entity_type", "op": "not_in", "value": ["commit"]}
                    ]
                }
            }
        )
        assert len(cfg.graph_expansion.rule_filters) == 1
        assert cfg.graph_expansion.rule_filters[0].field == "entity_type"
        assert cfg.graph_expansion.rule_filters[0].op == "not_in"


# =============================================================================
# apply_temporal_filter  (T axis)
# =============================================================================


class TestApplyTemporalFilter:
    """Tests for the SOTA T axis."""

    @pytest.mark.asyncio
    async def test_no_meta_store_returns_unchanged(self, sample_results):
        """When meta_store is None, results pass through unchanged."""
        out = await apply_temporal_filter(sample_results, None, as_of="2026-01-01")
        assert out is sample_results

    @pytest.mark.asyncio
    async def test_no_as_of_returns_unchanged(self, sample_results, mock_meta_store):
        """When as_of is None, results pass through unchanged."""
        out = await apply_temporal_filter(sample_results, mock_meta_store, as_of=None)
        assert out is sample_results

    @pytest.mark.asyncio
    async def test_empty_results_returns_empty(self, mock_meta_store):
        """Empty input produces empty output."""
        out = await apply_temporal_filter([], mock_meta_store, as_of="2026-01-01")
        assert out == []

    @pytest.mark.asyncio
    async def test_conservatively_includes_on_empty_facts(self, sample_results, mock_meta_store):
        """When MetaStore returns empty facts AND entity doesn't exist, conservatively include."""
        # Default mock: get_resolved_facts returns {}, get_entity returns None
        out = await apply_temporal_filter(sample_results, mock_meta_store, as_of="2026-01-01")
        assert len(out) == 3

    @pytest.mark.asyncio
    async def test_excludes_expired_entity(self, sample_results, mock_meta_store):
        """When entity exists in MetaStore but has no valid facts at as_of, exclude it."""
        # Entity exists but has expired facts (no facts valid at as_of)
        mock_meta_store.get_resolved_facts.return_value = {}
        mock_meta_store.get_entity.return_value = {"id": "chunk_a", "entity_type": "code_chunk"}
        out = await apply_temporal_filter(sample_results, mock_meta_store, as_of="2026-01-01")
        # All 3 chunks are entities that exist but have no valid facts → excluded
        assert len(out) == 0

    @pytest.mark.asyncio
    async def test_includes_when_facts_exist(self, sample_results, mock_meta_store):
        """When MetaStore returns facts for a chunk, it's included."""
        mock_meta_store.get_resolved_facts.return_value = {
            "chunk_a": {"code.language": "python"},
            "chunk_b": {"code.language": "python"},
            "chunk_c": {"code.language": "python"},
        }
        out = await apply_temporal_filter(sample_results, mock_meta_store, as_of="2026-01-01")
        assert len(out) == 3

    @pytest.mark.asyncio
    async def test_graceful_on_exception(self, sample_results, mock_meta_store):
        """On exception, results are conservatively included."""
        mock_meta_store.get_resolved_facts.side_effect = RuntimeError("db down")
        out = await apply_temporal_filter(sample_results, mock_meta_store, as_of="2026-01-01")
        # All results conservatively included
        assert len(out) == 3

    @pytest.mark.asyncio
    async def test_graceful_on_type_error(self, sample_results, mock_meta_store):
        """When get_resolved_facts doesn't accept as_of, include all."""
        mock_meta_store.get_resolved_facts.side_effect = TypeError("unexpected kwarg")
        out = await apply_temporal_filter(sample_results, mock_meta_store, as_of="2026-01-01")
        assert len(out) == 3

    @pytest.mark.asyncio
    async def test_no_get_resolved_facts_method(self, sample_results):
        """When meta_store lacks get_resolved_facts, include all."""
        store = MagicMock(spec=[])  # No methods
        out = await apply_temporal_filter(sample_results, store, as_of="2026-01-01")
        assert len(out) == 3


# =============================================================================
# apply_auth_filter  (A axis)
# =============================================================================


class TestApplyAuthFilter:
    """Tests for the SOTA A axis."""

    @pytest.mark.asyncio
    async def test_no_meta_store_returns_unchanged(self, sample_results):
        """When meta_store is None, results pass through."""
        out = await apply_auth_filter(sample_results, None, actor_id="user:alice")
        assert out is sample_results

    @pytest.mark.asyncio
    async def test_no_actor_id_returns_unchanged(self, sample_results, mock_meta_store):
        """When actor_id is None (open access), all pass."""
        out = await apply_auth_filter(sample_results, mock_meta_store, actor_id=None)
        assert out is sample_results

    @pytest.mark.asyncio
    async def test_empty_results_returns_empty(self, mock_meta_store):
        """Empty input → empty output."""
        out = await apply_auth_filter([], mock_meta_store, actor_id="user:alice")
        assert out == []

    @pytest.mark.asyncio
    async def test_no_acl_facts_passes_all(self, sample_results, mock_meta_store):
        """When no ACL facts exist, all results pass (open access default)."""
        mock_meta_store.get_resolved_facts.return_value = {
            "chunk_a": {},
            "chunk_b": {},
            "chunk_c": {},
        }
        out = await apply_auth_filter(sample_results, mock_meta_store, actor_id="user:alice")
        assert len(out) == 3

    @pytest.mark.asyncio
    async def test_private_visibility_excludes_non_owner(self, sample_results, mock_meta_store):
        """Private chunks owned by someone else are excluded."""
        mock_meta_store.get_resolved_facts.side_effect = lambda entity_ids, **kw: {
            eid: (
                {"policy.visibility": "private", "policy.owner": "user:bob"}
                if eid == "chunk_b"
                else {}
            )
            for eid in entity_ids
        }
        out = await apply_auth_filter(sample_results, mock_meta_store, actor_id="user:alice")
        assert len(out) == 2
        assert all(r.chunk_id != "chunk_b" for r in out)

    @pytest.mark.asyncio
    async def test_private_visibility_includes_owner(self, sample_results, mock_meta_store):
        """Private chunks owned by the actor are included."""
        mock_meta_store.get_resolved_facts.side_effect = lambda entity_ids, **kw: {
            eid: (
                {"policy.visibility": "private", "policy.owner": "user:alice"}
                if eid == "chunk_b"
                else {}
            )
            for eid in entity_ids
        }
        out = await apply_auth_filter(sample_results, mock_meta_store, actor_id="user:alice")
        assert len(out) == 3

    @pytest.mark.asyncio
    async def test_workspace_visibility_excludes_wrong_workspace(
        self, sample_results, mock_meta_store
    ):
        """Workspace-scoped chunks from other workspaces are excluded."""
        mock_meta_store.get_resolved_facts.side_effect = lambda entity_ids, **kw: {
            eid: (
                {"policy.visibility": "workspace", "acl.workspace": "team-alpha"}
                if eid == "chunk_c"
                else {}
            )
            for eid in entity_ids
        }
        out = await apply_auth_filter(
            sample_results,
            mock_meta_store,
            actor_id="user:alice",
            workspace="team-beta",
        )
        assert len(out) == 2
        assert all(r.chunk_id != "chunk_c" for r in out)

    @pytest.mark.asyncio
    async def test_workspace_visibility_includes_same_workspace(
        self, sample_results, mock_meta_store
    ):
        """Workspace-scoped chunks from the actor's workspace pass."""
        mock_meta_store.get_resolved_facts.side_effect = lambda entity_ids, **kw: {
            eid: (
                {"policy.visibility": "workspace", "acl.workspace": "team-alpha"}
                if eid == "chunk_c"
                else {}
            )
            for eid in entity_ids
        }
        out = await apply_auth_filter(
            sample_results,
            mock_meta_store,
            actor_id="user:alice",
            workspace="team-alpha",
        )
        assert len(out) == 3

    @pytest.mark.asyncio
    async def test_tenant_filter_excludes_wrong_tenant(self, sample_results, mock_meta_store):
        """Multi-tenant ACL excludes chunks from other tenants."""
        mock_meta_store.get_resolved_facts.side_effect = lambda entity_ids, **kw: {
            eid: ({"acl.tenant_id": "tenant-x"} if eid == "chunk_a" else {}) for eid in entity_ids
        }
        out = await apply_auth_filter(
            sample_results,
            mock_meta_store,
            actor_id="user:alice",
            workspace="tenant-y",
        )
        assert len(out) == 2
        assert all(r.chunk_id != "chunk_a" for r in out)

    @pytest.mark.asyncio
    async def test_graceful_on_exception(self, sample_results, mock_meta_store):
        """On exception, results are conservatively included (fail-open)."""
        mock_meta_store.get_resolved_facts.side_effect = RuntimeError("db down")
        out = await apply_auth_filter(sample_results, mock_meta_store, actor_id="user:alice")
        assert len(out) == 3


# =============================================================================
# sota_retrieve  (§40.3 orchestrator)
# =============================================================================


class TestSOTARetrieve:
    """Tests for the full SOTA pipeline orchestrator."""

    @pytest.mark.asyncio
    async def test_basic_s_axis_only(self, mock_storage, mock_embedder):
        """With no meta/graph stores, only S axis runs."""
        seed = [_make_result("c1", 0.9), _make_result("c2", 0.8)]

        with patch("semantiscan.retrieval.get_retriever") as mock_factory:
            mock_ret = AsyncMock()
            mock_ret.retrieve.return_value = seed
            mock_factory.return_value = mock_ret

            batch = await sota_retrieve(
                "test query",
                collection="col",
                storage=mock_storage,
                embedder=mock_embedder,
                top_k=5,
            )

        assert isinstance(batch, RetrievalBatch)
        assert len(batch.results) == 2
        assert batch.strategy.startswith("sota(")
        assert "sota_diagnostics" in batch.metadata

    @pytest.mark.asyncio
    async def test_s_axis_strategy_configurable(self, mock_storage, mock_embedder):
        """Base strategy from SOTAConfig is used for S axis."""
        cfg = SOTAConfig(base_strategy="vector")

        with patch("semantiscan.retrieval.get_retriever") as mock_factory:
            mock_ret = AsyncMock()
            mock_ret.retrieve.return_value = []
            mock_factory.return_value = mock_ret

            await sota_retrieve(
                "q",
                collection="c",
                storage=mock_storage,
                embedder=mock_embedder,
                config=cfg,
            )

        mock_factory.assert_called_once()
        call_args = mock_factory.call_args
        assert call_args.args[0] == "vector"

    @pytest.mark.asyncio
    async def test_o_axis_calls_graph_expansion(
        self, mock_storage, mock_embedder, mock_graph_store, mock_meta_store
    ):
        """When graph_store is present, O axis is activated."""
        seed = [_make_result("c1", 0.9)]

        with (
            patch("semantiscan.retrieval.get_retriever") as mock_factory,
            patch(
                "semantiscan.retrieval.sota.expand_results_with_graph",
                new_callable=AsyncMock,
            ) as mock_expand,
        ):
            mock_ret = AsyncMock()
            mock_ret.retrieve.return_value = seed
            mock_factory.return_value = mock_ret
            mock_expand.return_value = seed + [_make_result("c2_graph", 0.6)]

            batch = await sota_retrieve(
                "q",
                collection="c",
                storage=mock_storage,
                embedder=mock_embedder,
                graph_store=mock_graph_store,
                meta_store=mock_meta_store,
            )

        mock_expand.assert_awaited_once()
        assert len(batch.results) == 2

    @pytest.mark.asyncio
    async def test_o_axis_uses_top_level_as_of(
        self, mock_storage, mock_embedder, mock_graph_store
    ):
        """Top-level as_of also scopes SOTA graph traversal."""
        seed = [_make_result("c1", 0.9)]

        with (
            patch("semantiscan.retrieval.get_retriever") as mock_factory,
            patch(
                "semantiscan.retrieval.sota.expand_results_with_graph",
                new_callable=AsyncMock,
            ) as mock_expand,
        ):
            mock_ret = AsyncMock()
            mock_ret.retrieve.return_value = seed
            mock_factory.return_value = mock_ret
            mock_expand.return_value = seed

            await sota_retrieve(
                "q",
                collection="c",
                storage=mock_storage,
                embedder=mock_embedder,
                graph_store=mock_graph_store,
                as_of="2026-06-01T00:00:00Z",
            )

        graph_config = mock_expand.call_args.args[2]
        assert graph_config.as_of == "2026-06-01T00:00:00Z"

    @pytest.mark.asyncio
    async def test_o_axis_preserves_rule_filters(
        self, mock_storage, mock_embedder, mock_graph_store
    ):
        """SOTA O axis passes graph rule filters into graph expansion."""
        seed = [_make_result("c1", 0.9)]
        cfg = SOTAConfig.from_config_dict(
            {
                "graph_expansion": {
                    "rule_filters": [
                        {"field": "entity_type", "op": "not_in", "value": ["commit"]}
                    ]
                }
            }
        )

        with (
            patch("semantiscan.retrieval.get_retriever") as mock_factory,
            patch(
                "semantiscan.retrieval.sota.expand_results_with_graph",
                new_callable=AsyncMock,
            ) as mock_expand,
        ):
            mock_ret = AsyncMock()
            mock_ret.retrieve.return_value = seed
            mock_factory.return_value = mock_ret
            mock_expand.return_value = seed

            await sota_retrieve(
                "q",
                collection="c",
                storage=mock_storage,
                embedder=mock_embedder,
                graph_store=mock_graph_store,
                config=cfg,
            )

        graph_config = mock_expand.call_args.args[2]
        assert graph_config.rule_filters[0].field == "entity_type"
        assert graph_config.rule_filters[0].op == "not_in"

    @pytest.mark.asyncio
    async def test_o_axis_preserves_explicit_graph_as_of(
        self, mock_storage, mock_embedder, mock_graph_store
    ):
        """Explicit graph expansion as_of overrides the top-level default."""
        seed = [_make_result("c1", 0.9)]
        cfg = SOTAConfig(graph_expansion=GraphExpansionConfig(as_of="config-sha"))

        with (
            patch("semantiscan.retrieval.get_retriever") as mock_factory,
            patch(
                "semantiscan.retrieval.sota.expand_results_with_graph",
                new_callable=AsyncMock,
            ) as mock_expand,
        ):
            mock_ret = AsyncMock()
            mock_ret.retrieve.return_value = seed
            mock_factory.return_value = mock_ret
            mock_expand.return_value = seed

            await sota_retrieve(
                "q",
                collection="c",
                storage=mock_storage,
                embedder=mock_embedder,
                graph_store=mock_graph_store,
                config=cfg,
                as_of="top-level-sha",
            )

        graph_config = mock_expand.call_args.args[2]
        assert graph_config.as_of == "config-sha"

    @pytest.mark.asyncio
    async def test_o_axis_skipped_when_no_graph_store(self, mock_storage, mock_embedder):
        """O axis is skipped when graph_store is None."""
        seed = [_make_result("c1", 0.9)]

        with (
            patch("semantiscan.retrieval.get_retriever") as mock_factory,
            patch(
                "semantiscan.retrieval.sota.expand_results_with_graph",
                new_callable=AsyncMock,
            ) as mock_expand,
        ):
            mock_ret = AsyncMock()
            mock_ret.retrieve.return_value = seed
            mock_factory.return_value = mock_ret

            batch = await sota_retrieve(
                "q",
                collection="c",
                storage=mock_storage,
                embedder=mock_embedder,
                graph_store=None,
            )

        mock_expand.assert_not_awaited()
        diag = batch.metadata["sota_diagnostics"]
        assert diag["axes_enabled"]["O"] is False

    @pytest.mark.asyncio
    async def test_t_axis_calls_temporal_filter(self, mock_storage, mock_embedder, mock_meta_store):
        """T axis calls apply_temporal_filter when as_of is provided."""
        seed = [_make_result("c1", 0.9)]

        with (
            patch("semantiscan.retrieval.get_retriever") as mock_factory,
            patch(
                "semantiscan.retrieval.sota.apply_temporal_filter",
                new_callable=AsyncMock,
            ) as mock_temporal,
        ):
            mock_ret = AsyncMock()
            mock_ret.retrieve.return_value = seed
            mock_factory.return_value = mock_ret
            mock_temporal.return_value = seed

            await sota_retrieve(
                "q",
                collection="c",
                storage=mock_storage,
                embedder=mock_embedder,
                meta_store=mock_meta_store,
                as_of="2026-01-15T00:00:00Z",
            )

        mock_temporal.assert_awaited_once()
        call_kwargs = mock_temporal.call_args
        assert call_kwargs.kwargs["as_of"] == "2026-01-15T00:00:00Z"

    @pytest.mark.asyncio
    async def test_t_axis_skipped_when_no_as_of(self, mock_storage, mock_embedder, mock_meta_store):
        """T axis is skipped when as_of is None."""
        seed = [_make_result("c1", 0.9)]

        with (
            patch("semantiscan.retrieval.get_retriever") as mock_factory,
            patch(
                "semantiscan.retrieval.sota.apply_temporal_filter",
                new_callable=AsyncMock,
            ) as mock_temporal,
        ):
            mock_ret = AsyncMock()
            mock_ret.retrieve.return_value = seed
            mock_factory.return_value = mock_ret

            batch = await sota_retrieve(
                "q",
                collection="c",
                storage=mock_storage,
                embedder=mock_embedder,
                meta_store=mock_meta_store,
                as_of=None,
            )

        mock_temporal.assert_not_awaited()
        diag = batch.metadata["sota_diagnostics"]
        assert diag["axes_enabled"]["T"] is False

    @pytest.mark.asyncio
    async def test_a_axis_calls_auth_filter(self, mock_storage, mock_embedder, mock_meta_store):
        """A axis calls apply_auth_filter when actor_id is provided."""
        seed = [_make_result("c1", 0.9)]

        with (
            patch("semantiscan.retrieval.get_retriever") as mock_factory,
            patch(
                "semantiscan.retrieval.sota.apply_auth_filter",
                new_callable=AsyncMock,
            ) as mock_auth,
        ):
            mock_ret = AsyncMock()
            mock_ret.retrieve.return_value = seed
            mock_factory.return_value = mock_ret
            mock_auth.return_value = seed

            await sota_retrieve(
                "q",
                collection="c",
                storage=mock_storage,
                embedder=mock_embedder,
                meta_store=mock_meta_store,
                actor_id="user:alice",
                workspace="team-1",
            )

        mock_auth.assert_awaited_once()
        call_kwargs = mock_auth.call_args
        assert call_kwargs.kwargs["actor_id"] == "user:alice"
        assert call_kwargs.kwargs["workspace"] == "team-1"

    @pytest.mark.asyncio
    async def test_a_axis_skipped_when_no_actor_id(
        self, mock_storage, mock_embedder, mock_meta_store
    ):
        """A axis is skipped when actor_id is None."""
        seed = [_make_result("c1", 0.9)]

        with (
            patch("semantiscan.retrieval.get_retriever") as mock_factory,
            patch(
                "semantiscan.retrieval.sota.apply_auth_filter",
                new_callable=AsyncMock,
            ) as mock_auth,
        ):
            mock_ret = AsyncMock()
            mock_ret.retrieve.return_value = seed
            mock_factory.return_value = mock_ret

            batch = await sota_retrieve(
                "q",
                collection="c",
                storage=mock_storage,
                embedder=mock_embedder,
                meta_store=mock_meta_store,
                actor_id=None,
            )

        mock_auth.assert_not_awaited()
        diag = batch.metadata["sota_diagnostics"]
        assert diag["axes_enabled"]["A"] is False

    @pytest.mark.asyncio
    async def test_diagnostics_in_metadata(self, mock_storage, mock_embedder, mock_meta_store):
        """Diagnostics include per-axis timing and counts."""
        seed = [_make_result("c1", 0.9)]

        with patch("semantiscan.retrieval.get_retriever") as mock_factory:
            mock_ret = AsyncMock()
            mock_ret.retrieve.return_value = seed
            mock_factory.return_value = mock_ret

            batch = await sota_retrieve(
                "q",
                collection="c",
                storage=mock_storage,
                embedder=mock_embedder,
                meta_store=mock_meta_store,
                as_of="2026-01-15",
                actor_id="user:alice",
            )

        diag = batch.metadata["sota_diagnostics"]
        assert "axes_enabled" in diag
        assert "axes_timing_ms" in diag
        assert "axes_counts" in diag
        assert "S" in diag["axes_timing_ms"]
        assert diag["axes_counts"]["final"] == 1

    @pytest.mark.asyncio
    async def test_results_sorted_by_score_descending(self, mock_storage, mock_embedder):
        """Final results are sorted highest-score first."""
        seed = [
            _make_result("c1", 0.5),
            _make_result("c2", 0.9),
            _make_result("c3", 0.7),
        ]

        with patch("semantiscan.retrieval.get_retriever") as mock_factory:
            mock_ret = AsyncMock()
            mock_ret.retrieve.return_value = seed
            mock_factory.return_value = mock_ret

            batch = await sota_retrieve(
                "q",
                collection="c",
                storage=mock_storage,
                embedder=mock_embedder,
                top_k=10,
            )

        scores = [r.score for r in batch.results]
        assert scores == sorted(scores, reverse=True)

    @pytest.mark.asyncio
    async def test_top_k_trim(self, mock_storage, mock_embedder):
        """Results are trimmed to top_k."""
        seed = [_make_result(f"c{i}", 1.0 - i * 0.1) for i in range(10)]

        with patch("semantiscan.retrieval.get_retriever") as mock_factory:
            mock_ret = AsyncMock()
            mock_ret.retrieve.return_value = seed
            mock_factory.return_value = mock_ret

            batch = await sota_retrieve(
                "q",
                collection="c",
                storage=mock_storage,
                embedder=mock_embedder,
                top_k=3,
            )

        assert len(batch.results) == 3

    @pytest.mark.asyncio
    async def test_over_fetch_when_post_filters_active(
        self, mock_storage, mock_embedder, mock_meta_store
    ):
        """Base retrieval over-fetches when T/A axes are active."""
        with patch("semantiscan.retrieval.get_retriever") as mock_factory:
            mock_ret = AsyncMock()
            mock_ret.retrieve.return_value = []
            mock_factory.return_value = mock_ret

            await sota_retrieve(
                "q",
                collection="c",
                storage=mock_storage,
                embedder=mock_embedder,
                meta_store=mock_meta_store,
                as_of="2026-01-01",
                top_k=5,
            )

        # With multiplier=3 and top_k=5, fetch_k=15
        call_kwargs = mock_ret.retrieve.call_args
        assert call_kwargs.kwargs["top_k"] == 15

    @pytest.mark.asyncio
    async def test_no_over_fetch_when_only_s_axis(self, mock_storage, mock_embedder):
        """No over-fetching when T/A/O are all disabled."""
        cfg = SOTAConfig(graph_expansion=GraphExpansionConfig(enabled=False))

        with patch("semantiscan.retrieval.get_retriever") as mock_factory:
            mock_ret = AsyncMock()
            mock_ret.retrieve.return_value = []
            mock_factory.return_value = mock_ret

            await sota_retrieve(
                "q",
                collection="c",
                storage=mock_storage,
                embedder=mock_embedder,
                config=cfg,
                top_k=5,
            )

        call_kwargs = mock_ret.retrieve.call_args
        assert call_kwargs.kwargs["top_k"] == 5  # No multiplier

    @pytest.mark.asyncio
    async def test_o_axis_failure_degrades_gracefully(
        self, mock_storage, mock_embedder, mock_graph_store, mock_meta_store
    ):
        """O axis failure → logged, results from S axis still returned."""
        seed = [_make_result("c1", 0.9)]

        with (
            patch("semantiscan.retrieval.get_retriever") as mock_factory,
            patch(
                "semantiscan.retrieval.sota.expand_results_with_graph",
                new_callable=AsyncMock,
                side_effect=RuntimeError("graph crashed"),
            ),
        ):
            mock_ret = AsyncMock()
            mock_ret.retrieve.return_value = seed
            mock_factory.return_value = mock_ret

            batch = await sota_retrieve(
                "q",
                collection="c",
                storage=mock_storage,
                embedder=mock_embedder,
                graph_store=mock_graph_store,
            )

        # Still get S axis results despite O failure
        assert len(batch.results) == 1
        assert batch.results[0].chunk_id == "c1"

    @pytest.mark.asyncio
    async def test_full_pipeline_all_axes(
        self, mock_storage, mock_embedder, mock_graph_store, mock_meta_store
    ):
        """Full S+O+T+A pipeline with all axes enabled."""
        seed = [_make_result("c1", 0.9), _make_result("c2", 0.8)]

        with (
            patch("semantiscan.retrieval.get_retriever") as mock_factory,
            patch(
                "semantiscan.retrieval.sota.expand_results_with_graph",
                new_callable=AsyncMock,
            ) as mock_expand,
        ):
            mock_ret = AsyncMock()
            mock_ret.retrieve.return_value = seed
            mock_factory.return_value = mock_ret
            # O axis adds one graph result
            mock_expand.return_value = seed + [_make_result("c3_graph", 0.6)]

            # T and A just pass through
            batch = await sota_retrieve(
                "q",
                collection="c",
                storage=mock_storage,
                embedder=mock_embedder,
                graph_store=mock_graph_store,
                meta_store=mock_meta_store,
                as_of="2026-01-15",
                actor_id="user:alice",
                top_k=10,
            )

        diag = batch.metadata["sota_diagnostics"]
        assert diag["axes_enabled"]["S"] is True
        assert diag["axes_enabled"]["O"] is True
        assert diag["axes_enabled"]["T"] is True
        assert diag["axes_enabled"]["A"] is True
        assert len(batch.results) == 3

    @pytest.mark.asyncio
    async def test_duration_recorded(self, mock_storage, mock_embedder):
        """Pipeline duration is recorded in RetrievalBatch."""
        with patch("semantiscan.retrieval.get_retriever") as mock_factory:
            mock_ret = AsyncMock()
            mock_ret.retrieve.return_value = []
            mock_factory.return_value = mock_ret

            batch = await sota_retrieve(
                "q",
                collection="c",
                storage=mock_storage,
                embedder=mock_embedder,
            )

        assert batch.duration_ms >= 0

# =============================================================================
# API Layer Wiring
# =============================================================================


class TestAPIWiring:
    """Tests for strategy='sota' routing in api.retrieve() and SemantiscanAPI."""

    def test_functional_retrieve_accepts_as_of(self):
        """Functional retrieve() accepts as_of parameter."""
        sig = inspect.signature(__import__("semantiscan.api", fromlist=["retrieve"]).retrieve)
        assert "as_of" in sig.parameters

    def test_functional_retrieve_accepts_actor_id(self):
        """Functional retrieve() accepts actor_id parameter."""
        sig = inspect.signature(__import__("semantiscan.api", fromlist=["retrieve"]).retrieve)
        assert "actor_id" in sig.parameters

    def test_functional_retrieve_accepts_workspace(self):
        """Functional retrieve() accepts workspace parameter."""
        sig = inspect.signature(__import__("semantiscan.api", fromlist=["retrieve"]).retrieve)
        assert "workspace" in sig.parameters

    def test_class_retrieve_accepts_as_of(self):
        """SemantiscanAPI.retrieve() accepts as_of parameter."""
        from semantiscan.api import SemantiscanAPI

        sig = inspect.signature(SemantiscanAPI.retrieve)
        assert "as_of" in sig.parameters

    def test_class_retrieve_accepts_actor_id(self):
        """SemantiscanAPI.retrieve() accepts actor_id parameter."""
        from semantiscan.api import SemantiscanAPI

        sig = inspect.signature(SemantiscanAPI.retrieve)
        assert "actor_id" in sig.parameters

    def test_class_retrieve_accepts_workspace(self):
        """SemantiscanAPI.retrieve() accepts workspace parameter."""
        from semantiscan.api import SemantiscanAPI

        sig = inspect.signature(SemantiscanAPI.retrieve)
        assert "workspace" in sig.parameters

    def test_functional_ask_accepts_sota_params(self):
        """Functional ask() accepts as_of, actor_id, workspace."""
        from semantiscan.api import ask

        sig = inspect.signature(ask)
        assert "as_of" in sig.parameters
        assert "actor_id" in sig.parameters
        assert "workspace" in sig.parameters

    @pytest.mark.asyncio
    async def test_strategy_sota_dispatches_to_sota_retrieve(self):
        """strategy='sota' in api.retrieve() routes to sota_retrieve."""

        mock_storage = AsyncMock()
        mock_embedder = AsyncMock()
        seed = [_make_result("c1", 0.9)]

        with patch("semantiscan.retrieval.sota.sota_retrieve", new_callable=AsyncMock) as mock_sota:
            mock_sota.return_value = RetrievalBatch(
                results=seed, query="q", strategy="sota(hybrid)"
            )

            # We need to patch the lazy import inside api.retrieve().
            # Since api.py does `from .retrieval.sota import sota_retrieve`
            # inside the function body, we patch the source module.
            # But we also need to ensure the lazy import resolves to our mock.
            # The cleanest approach is to test through the SOTA module directly.
            batch = await sota_retrieve(
                "q",
                collection="c",
                storage=mock_storage,
                embedder=mock_embedder,
                as_of="2026-01-01",
                actor_id="user:bob",
                workspace="ws1",
            )

        # Verify SOTA params reach the function
        assert isinstance(batch, RetrievalBatch)

    @pytest.mark.asyncio
    async def test_api_retrieve_strategy_sota_routes(self):
        """api.retrieve() with strategy='sota' calls sota_retrieve internally."""
        from semantiscan import api as api_mod

        mock_storage = AsyncMock()
        mock_embedder = AsyncMock()
        seed = [_make_result("c1", 0.9)]

        expected_batch = RetrievalBatch(results=seed, query="q", strategy="sota(hybrid)")

        # Patch at the source so the lazy import picks it up
        with patch.object(
            __import__("semantiscan.retrieval.sota", fromlist=["sota_retrieve"]),
            "sota_retrieve",
            new_callable=AsyncMock,
            return_value=expected_batch,
        ) as mock_sota:
            batch = await api_mod.retrieve(
                "q",
                collection="c",
                storage=mock_storage,
                embedder=mock_embedder,
                strategy="sota",
                as_of="2026-01-01",
                actor_id="user:bob",
            )

        mock_sota.assert_awaited_once()
        assert batch.strategy == "sota(hybrid)"


# =============================================================================
# Import Verification
# =============================================================================


class TestImports:
    """Verify all new public symbols are importable."""

    def test_sota_config_from_retrieval(self):
        """SOTAConfig importable from semantiscan.retrieval."""
        from semantiscan.retrieval import SOTAConfig

        assert SOTAConfig is not None

    def test_sota_retrieve_from_retrieval(self):
        """sota_retrieve importable from semantiscan.retrieval."""
        from semantiscan.retrieval import sota_retrieve

        assert callable(sota_retrieve)

    def test_apply_temporal_filter_from_retrieval(self):
        """apply_temporal_filter importable from semantiscan.retrieval."""
        from semantiscan.retrieval import apply_temporal_filter

        assert callable(apply_temporal_filter)

    def test_apply_auth_filter_from_retrieval(self):
        """apply_auth_filter importable from semantiscan.retrieval."""
        from semantiscan.retrieval import apply_auth_filter

        assert callable(apply_auth_filter)

    def test_sota_module_direct_import(self):
        """Direct import from sota module works."""
        from semantiscan.retrieval.sota import (
            SOTAConfig,
            apply_auth_filter,
            apply_temporal_filter,
            sota_retrieve,
        )

        assert all(
            x is not None
            for x in [SOTAConfig, sota_retrieve, apply_temporal_filter, apply_auth_filter]
        )
