# tests/unit/test_hooks/test_phase9_hooks.py
"""
Verification tests for Phase 9 architectural hooks.

These tests validate that all hooks specified in §204.3 exist in the
codebase, even though their full implementations are deferred to later
sub-phases.  A green test suite here means future phases can build on
these hooks without structural refactoring.

Hook inventory:
    P2-04: graph_enhanced strategy stub in retrieval router + factory
    P3-01: GraphStoreProtocol in protocols.py
    P4-01: TUI CLI entry point stub
    P6-01: otel_export_enabled config key
    P7-01: CONSOLIDATION_* event types in events.py
    P9-NEW: GraphConfig in config_models.py
    P9-NEW: GRAPH_* event types in events.py
    P9-NEW: MEMORY_* event types in events.py
"""

import pytest

# Minimal valid embeddings config for AppConfig construction.
# EmbeddingsConfig.default_model is required (no default).
_MINIMAL_EMBEDDINGS = {
    "default_model": "test",
    "models": {
        "test": {
            "provider": "sentence-transformers",
            "model_name": "all-MiniLM-L6-v2",
        }
    },
}

# Minimal valid LLM config — LLMConfig.default_provider is required.
_MINIMAL_LLM = {
    "default_provider": "test",
    "providers": {
        "test": {
            "provider": "openai",
            "model_name": "gpt-4o-mini",
        }
    },
}


def _make_app_config(**overrides):
    """Build an AppConfig with minimal required fields + overrides."""
    from semantiscan.config_models import AppConfig

    defaults = {"embeddings": _MINIMAL_EMBEDDINGS, "llm": _MINIMAL_LLM}
    defaults.update(overrides)
    return AppConfig(**defaults)


# =========================================================================
# P3-01: GraphStoreProtocol exists in protocols.py
# =========================================================================


class TestGraphStoreProtocolHook:
    """P3-01: GraphStoreProtocol is importable and runtime_checkable."""

    def test_import(self):
        from semantiscan.protocols import GraphStoreProtocol

        assert GraphStoreProtocol is not None

    def test_runtime_checkable(self):
        from semantiscan.protocols import GraphStoreProtocol

        # runtime_checkable protocols support isinstance()
        assert (
            hasattr(GraphStoreProtocol, "__protocol_attrs__")
            or hasattr(GraphStoreProtocol, "__abstractmethods__")
            or callable(getattr(GraphStoreProtocol, "__instancecheck__", None))
        )

    def test_has_traverse_method(self):
        from semantiscan.protocols import GraphStoreProtocol

        assert hasattr(GraphStoreProtocol, "traverse")

    def test_has_find_paths_method(self):
        from semantiscan.protocols import GraphStoreProtocol

        assert hasattr(GraphStoreProtocol, "find_paths")

    def test_has_get_entity_method(self):
        from semantiscan.protocols import GraphStoreProtocol

        assert hasattr(GraphStoreProtocol, "get_entity")

    def test_has_stats_method(self):
        from semantiscan.protocols import GraphStoreProtocol

        assert hasattr(GraphStoreProtocol, "stats")

    def test_has_health_method(self):
        from semantiscan.protocols import GraphStoreProtocol

        assert hasattr(GraphStoreProtocol, "health")


# =========================================================================
# P7-01: CONSOLIDATION_* event types exist
# =========================================================================


class TestConsolidationEventHooks:
    """P7-01: CONSOLIDATION_* events exist in EventType enum."""

    def test_consolidation_started(self):
        from semantiscan.events import EventType

        assert hasattr(EventType, "CONSOLIDATION_STARTED")
        assert EventType.CONSOLIDATION_STARTED.value == "consolidation_started"

    def test_consolidation_completed(self):
        from semantiscan.events import EventType

        assert hasattr(EventType, "CONSOLIDATION_COMPLETED")
        assert EventType.CONSOLIDATION_COMPLETED.value == "consolidation_completed"

    def test_consolidation_failed(self):
        from semantiscan.events import EventType

        assert hasattr(EventType, "CONSOLIDATION_FAILED")
        assert EventType.CONSOLIDATION_FAILED.value == "consolidation_failed"


# =========================================================================
# P9-NEW: GRAPH_* event types exist
# =========================================================================


class TestGraphEventHooks:
    """GRAPH_* events exist in EventType enum."""

    def test_graph_traverse_completed(self):
        from semantiscan.events import EventType

        assert EventType.GRAPH_TRAVERSE_COMPLETED.value == "graph_traverse_completed"

    def test_graph_fallback_activated(self):
        from semantiscan.events import EventType

        assert EventType.GRAPH_FALLBACK_ACTIVATED.value == "graph_fallback_activated"

    def test_graph_unavailable(self):
        from semantiscan.events import EventType

        assert EventType.GRAPH_UNAVAILABLE.value == "graph_unavailable"

    def test_graph_communities_unavailable(self):
        from semantiscan.events import EventType

        assert EventType.GRAPH_COMMUNITIES_UNAVAILABLE.value == "graph_communities_unavailable"

    def test_graph_sync_completed(self):
        from semantiscan.events import EventType

        assert EventType.GRAPH_SYNC_COMPLETED.value == "graph_sync_completed"


# =========================================================================
# P9-NEW: MEMORY_* event types exist
# =========================================================================


class TestMemoryEventHooks:
    """MEMORY_* events exist in EventType enum."""

    def test_memory_added(self):
        from semantiscan.events import EventType

        assert EventType.MEMORY_ADDED.value == "memory_added"

    def test_memory_forgotten(self):
        from semantiscan.events import EventType

        assert EventType.MEMORY_FORGOTTEN.value == "memory_forgotten"

    def test_memory_consolidated(self):
        from semantiscan.events import EventType

        assert EventType.MEMORY_CONSOLIDATED.value == "memory_consolidated"


# =========================================================================
# P9-NEW: CACHE_INVALIDATED event type
# =========================================================================


class TestCacheEventHook:
    """CACHE_INVALIDATED event exists."""

    def test_cache_invalidated(self):
        from semantiscan.events import EventType

        assert EventType.CACHE_INVALIDATED.value == "cache_invalidated"


# =========================================================================
# P6-01: otel_export_enabled config key
# =========================================================================


class TestObservabilityConfigHook:
    """P6-01: ObservabilityConfig with otel_export_enabled exists."""

    def test_import(self):
        from semantiscan.config_models import ObservabilityConfig

        assert ObservabilityConfig is not None

    def test_default_disabled(self):
        from semantiscan.config_models import ObservabilityConfig

        cfg = ObservabilityConfig()
        assert cfg.otel_export_enabled is False

    def test_can_enable(self):
        from semantiscan.config_models import ObservabilityConfig

        cfg = ObservabilityConfig(otel_export_enabled=True)
        assert cfg.otel_export_enabled is True

    def test_in_app_config(self):
        from semantiscan.config_models import AppConfig

        cfg = _make_app_config()
        assert hasattr(cfg, "observability")
        assert cfg.observability.otel_export_enabled is False


# =========================================================================
# P9-NEW: GraphConfig in config_models.py
# =========================================================================


class TestGraphConfigHook:
    """GraphConfig exists in AppConfig with correct defaults."""

    def test_import(self):
        from semantiscan.config_models import GraphConfig

        assert GraphConfig is not None

    def test_default_disabled(self):
        from semantiscan.config_models import GraphConfig

        cfg = GraphConfig()
        assert cfg.enabled is False
        assert cfg.backend == "metadata_store"

    def test_in_app_config(self):
        from semantiscan.config_models import AppConfig

        cfg = _make_app_config()
        assert hasattr(cfg, "graph")
        assert cfg.graph.enabled is False

    def test_traversal_sub_config(self):
        from semantiscan.config_models import GraphConfig

        cfg = GraphConfig()
        assert cfg.traversal.max_depth == 2
        assert cfg.traversal.expansion_limit == 50

    def test_community_sub_config(self):
        from semantiscan.config_models import GraphConfig

        cfg = GraphConfig()
        assert cfg.communities.enabled is False
        assert cfg.communities.algorithm == "leiden"

    def test_sync_sub_config(self):
        from semantiscan.config_models import GraphConfig

        cfg = GraphConfig()
        assert cfg.sync.mode == "event_driven"


# =========================================================================
# V-CFG-11: graph.backend='arangodb' requires graph.arangodb_url
# =========================================================================


class TestGraphConfigValidation:
    """V-CFG-11: ArangoDB backend requires URL."""

    def test_arangodb_without_url_raises(self):
        with pytest.raises(ValueError, match="arangodb_url"):
            _make_app_config(graph={"enabled": True, "backend": "arangodb"})

    def test_arangodb_with_url_passes(self):
        cfg = _make_app_config(
            graph={
                "enabled": True,
                "backend": "arangodb",
                "arangodb_url": "http://localhost:8529",
            },
        )
        assert cfg.graph.arangodb_url == "http://localhost:8529"

    def test_metadata_store_no_url_needed(self):
        cfg = _make_app_config(
            graph={"enabled": True, "backend": "metadata_store"},
        )
        assert cfg.graph.backend == "metadata_store"


# =========================================================================
# P2-04: graph_enhanced strategy stub in retrieval
# =========================================================================


class TestGraphEnhancedStrategyHook:
    """P2-04: graph_enhanced strategy is accepted by the retrieval factory."""

    def test_router_accepts_graph_enabled(self):
        from semantiscan.retrieval.router import route_query

        result = route_query(
            "what calls the login function?",
            graph_enabled=True,
        )
        assert result == "graph_enhanced"

    def test_router_graph_disabled_skips(self):
        from semantiscan.retrieval.router import route_query

        result = route_query(
            "what calls the login function?",
            graph_enabled=False,
        )
        # Should NOT be graph_enhanced when disabled
        assert result != "graph_enhanced"

    def test_factory_accepts_graph_enhanced(self):
        """get_retriever('graph_enhanced') creates GraphEnhancedRetriever."""
        from semantiscan.retrieval import get_retriever
        from semantiscan.retrieval.graph_enhanced import GraphEnhancedRetriever

        class _Emb:
            async def embed(self, texts, *, model=None):
                return [[0.0]] * len(texts)

        class _Store:
            async def query(self, collection, query_embedding, top_k=10, filters=None):
                return []

        retriever = get_retriever(
            "graph_enhanced",
            embedder=_Emb(),
            storage=_Store(),
            collection="test",
        )
        assert isinstance(retriever, GraphEnhancedRetriever)


# =========================================================================
# P4-01: TUI CLI entry point stub
# =========================================================================


class TestTUIStubHook:
    """P4-01: TUI command exists in CLI and produces deferred message."""

    def test_tui_command_importable(self):
        from semantiscan.cli.commands.tui import tui_command

        assert tui_command is not None

    def test_tui_command_is_click_command(self):
        import click

        from semantiscan.cli.commands.tui import tui_command

        assert isinstance(tui_command, click.BaseCommand)

    def test_tui_command_name(self):
        from semantiscan.cli.commands.tui import tui_command

        assert tui_command.name == "tui"


# =========================================================================
# graph/ package is importable
# =========================================================================


class TestGraphPackageImportable:
    """The graph/ package and its public API are importable."""

    def test_import_package(self):
        import semantiscan.graph

        assert hasattr(semantiscan.graph, "MetaStoreGraphAdapter")
        assert hasattr(semantiscan.graph, "GraphStoreFactory")
        assert hasattr(semantiscan.graph, "GraphNeighbor")
        assert hasattr(semantiscan.graph, "build_entity_uri")
        assert hasattr(semantiscan.graph, "parse_entity_uri")
        assert hasattr(semantiscan.graph, "classify_query_for_graph")

    def test_all_exports(self):
        from semantiscan.graph import __all__

        expected = {
            "MetaStoreGraphAdapter",
            "GraphStoreFactory",
            "GraphNeighbor",
            "SubgraphResult",
            "CommunityInfo",
            "GraphStats",
            "GraphQueryClassification",
            "ParsedEntityURI",
            "build_entity_uri",
            "parse_entity_uri",
            "entity_uri_from_natural_key",
            "classify_query_for_graph",
            "GraphSyncEnricher",
            # Phase 9C: communities stub
            "detect_communities",
            "get_community_summary",
            "search_communities_by_query",
        }
        assert set(__all__) == expected
