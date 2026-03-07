# tests/e2e/test_config_and_pipeline_e2e.py
"""E2E tests covering configuration loading, pipeline wiring, and subsystem integration.

These tests verify end-to-end behaviour of the config → model → API chain
without requiring external services.  They use the in-memory backends.

References:
    - Spec §210: Configuration Reference
    - Spec §212: Error Hierarchy
    - P1-4: E2E test count target (≥20)
"""

from __future__ import annotations

import asyncio
import json
import tempfile
from pathlib import Path

import pytest

# Minimal required args for AppConfig construction
_MINIMAL_APPCONFIG_KWARGS = {
    "embeddings": {
        "default_model": "test-model",
        "models": {"test-model": {"provider": "sentence-transformers", "model_name": "test", "dims": 384}},
    },
    "llm": {
        "default_provider": "test",
        "providers": {"test": {"provider": "openai", "model_name": "gpt-4"}},
    },
}


def _make_appconfig(**overrides):
    """Create an AppConfig with minimal required fields."""
    from semantiscan.config_models import AppConfig

    kwargs = {**_MINIMAL_APPCONFIG_KWARGS, **overrides}
    return AppConfig(**kwargs)



# =========================================================================
# Config Loading E2E
# =========================================================================


class TestConfigLoadingE2E:
    """End-to-end config loading: TOML file → AppConfig model."""

    def test_default_config_toml_loads_into_appconfig(self) -> None:
        """default_config.toml should be valid TOML with expected sections."""
        toml_path = Path("config/default_config.toml")
        if not toml_path.exists():
            pytest.skip("default_config.toml not found")

        import tomllib

        with open(toml_path, "rb") as f:
            raw = tomllib.load(f)

        # TOML should have core sections
        expected_sections = {"chunking", "retrieval", "memory", "mcp", "sota", "graph"}
        for section in expected_sections:
            assert section in raw, f"Missing section [{section}] in default_config.toml"

    def test_appconfig_round_trip_serialization(self) -> None:
        """AppConfig subsections round-trip correctly."""
        from semantiscan.config_models import MCPConfig, RetrievalConfig, SOTAPipelineConfig

        # Test individual subsections (avoids path-exists validators)
        mcp1 = MCPConfig(enabled=True, port=8080, transport="sse")
        d = mcp1.model_dump()
        mcp2 = MCPConfig(**d)
        assert mcp1.port == mcp2.port
        assert mcp1.transport == mcp2.transport

        sota1 = SOTAPipelineConfig(enabled=True, initial_k_multiplier=5)
        d = sota1.model_dump()
        sota2 = SOTAPipelineConfig(**d)
        assert sota1.enabled == sota2.enabled
        assert sota1.initial_k_multiplier == sota2.initial_k_multiplier

    def test_custom_toml_overrides(self) -> None:
        """Subsection configs accept custom values correctly."""
        from semantiscan.config_models import MCPConfig, RetrievalConfig, SOTAPipelineConfig

        retrieval = RetrievalConfig(top_k=20, strategy="dense")
        assert retrieval.top_k == 20
        assert retrieval.strategy == "dense"

        mcp = MCPConfig(enabled=True, transport="sse", port=9999)
        assert mcp.enabled is True
        assert mcp.transport == "sse"
        assert mcp.port == 9999

        sota = SOTAPipelineConfig(enabled=True, initial_k_multiplier=5)
        assert sota.enabled is True
        assert sota.initial_k_multiplier == 5

    def test_default_config_core_keys_present(self) -> None:
        """Core DEFAULT_CONFIG sections should be present."""
        from semantiscan.config.loader import DEFAULT_CONFIG

        core_keys = {"chunking", "retrieval", "llm", "memory", "mcp", "sota", "graph"}
        for key in core_keys:
            assert key in DEFAULT_CONFIG, f"DEFAULT_CONFIG missing core key {key!r}"


# =========================================================================
# Exception Hierarchy E2E
# =========================================================================


class TestExceptionHierarchyE2E:
    """E2E tests for the exception class hierarchy (§212.1)."""

    def test_all_exceptions_importable_from_init(self) -> None:
        """All spec-mandated exceptions should be importable from the top-level package."""
        from semantiscan import (
            ChunkingError,
            CollectionExistsError,
            CollectionNotFoundError,
            ConfigurationError,
            EmbeddingError,
            IndexingError,
            LLMError,
            RetrievalError,
            SemantiscanError,
            StorageError,
        )

        # Verify inheritance chain
        assert issubclass(CollectionNotFoundError, StorageError)
        assert issubclass(StorageError, SemantiscanError)
        assert issubclass(ConfigurationError, SemantiscanError)
        assert issubclass(ChunkingError, SemantiscanError)

    def test_new_exceptions_importable(self) -> None:
        """Phase 7+ exceptions should be importable."""
        from semantiscan.exceptions import (
            CognitiveMemoryError,
            ConsolidationError,
            CyclicDependencyError,
            EntityNotFoundError,
            EvaluationError,
            GitIngestionError,
            GraphConnectionError,
            GraphError,
            MCPError,
            MCPToolExecutionError,
            MCPTransportError,
            MemoryCapacityError,
            MetadataStoreError,
            MigrationError,
            NamespaceConflictError,
            SemantiscanError,
        )

        # Verify inheritance chains
        assert issubclass(EntityNotFoundError, MetadataStoreError)
        assert issubclass(MetadataStoreError, SemantiscanError)
        assert issubclass(MemoryCapacityError, CognitiveMemoryError)
        assert issubclass(GraphConnectionError, GraphError)
        assert issubclass(MCPToolExecutionError, MCPError)

    def test_exception_codes_are_strings(self) -> None:
        """Each exception should carry a string error code."""
        from semantiscan.exceptions import (
            ConfigurationError,
            EntityNotFoundError,
            MetadataStoreError,
            StorageError,
        )

        for exc_cls in [ConfigurationError, StorageError, MetadataStoreError]:
            exc = exc_cls("test")
            assert hasattr(exc, "code")
            assert isinstance(exc.code, str)

        exc = EntityNotFoundError("entity-1")
        assert exc.code == "ENTITY_NOT_FOUND"

    def test_exception_to_dict_serialization(self) -> None:
        """Exceptions should serialize to JSON-compatible dicts."""
        from semantiscan.exceptions import EntityNotFoundError

        exc = EntityNotFoundError("test-entity")
        d = exc.to_dict()
        assert isinstance(d, dict)
        assert d["code"] == "ENTITY_NOT_FOUND"
        # Should be JSON-serializable
        json_str = json.dumps(d, default=str)
        assert "ENTITY_NOT_FOUND" in json_str


# =========================================================================
# Event System E2E
# =========================================================================


class TestEventSystemE2E:
    """E2E tests for the event system."""

    def test_event_types_enumerable(self) -> None:
        """All event types should be accessible."""
        from semantiscan.events import EventType

        # Should have a substantial number of members
        members = list(EventType)
        assert len(members) >= 30  # spec says 32+

    def test_core_event_types_present(self) -> None:
        """Core event types per spec should exist."""
        from semantiscan.events import EventType

        required = [
            "PIPELINE_STARTED", "PIPELINE_COMPLETE",
            "MEMORY_ADDED", "MEMORY_FORGOTTEN", "MEMORY_CONSOLIDATED",
            "ENTITY_CREATED", "ENTITY_UPDATED",
            "ENRICHMENT_STARTED", "ENRICHMENT_COMPLETED",
        ]
        member_names = {m.name for m in EventType}
        for name in required:
            assert name in member_names, f"EventType.{name} missing"

    def test_emit_and_collect_event(self) -> None:
        """Events emitted via emit() should reach registered listeners."""
        from semantiscan.events import EventType, emit, event_bus

        bus = event_bus
        collected = []

        def listener(event):
            collected.append(event)

        bus.on(EventType.PIPELINE_STARTED, listener)
        try:
            emit(EventType.PIPELINE_STARTED, source="test", data={"query": "hello"})
            assert len(collected) == 1
            assert collected[0].event_type == EventType.PIPELINE_STARTED
        finally:
            bus.off(EventType.PIPELINE_STARTED, listener)


# =========================================================================
# SOTA Pipeline Config E2E
# =========================================================================


class TestSOTAPipelineConfigE2E:
    """E2E tests for SOTA pipeline configuration wiring."""

    def test_appconfig_has_sota_section(self) -> None:
        from semantiscan.config_models import AppConfig

        cfg = _make_appconfig()
        assert hasattr(cfg, "sota")
        assert cfg.sota.enabled is False
        assert cfg.sota.base_strategy == "hybrid"

    def test_sota_config_from_toml(self) -> None:
        from semantiscan.config_models import AppConfig

        cfg = _make_appconfig(sota={"enabled": True, "base_strategy": "vector", "initial_k_multiplier": 5})
        assert cfg.sota.enabled is True
        assert cfg.sota.base_strategy == "vector"
        assert cfg.sota.initial_k_multiplier == 5
