# tests/unit/test_exception_hierarchy.py
"""Tests for the complete exception hierarchy (§212.1-212.3).

Validates that all 30 exception classes exist, follow the correct
inheritance tree, carry proper default error codes, and support
serialization via ``to_dict()``.

References:
    - §212.1 Exception Tree
    - §212.2 Error Code Registry
    - §212.3 v1.0 Exception Additions
"""

from __future__ import annotations

import pytest

from semantiscan.exceptions import (
    # Base
    SemantiscanError,
    # Pre-existing (Phase 1)
    ChunkingError,
    CollectionExistsError,
    CollectionNotFoundError,
    ConfigurationError,
    DimensionMismatchError,
    EmbeddingError,
    IncrementalStateError,
    IndexingError,
    LLMError,
    NoResultsError,
    RetrievalError,
    StorageConnectionError,
    StorageError,
    TemplateError,
    UnsupportedLanguageError,
    # NEW (§212.3)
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
)


# =========================================================================
# Hierarchy validation
# =========================================================================


class TestExceptionHierarchy:
    """Validate the inheritance tree matches §212.1."""

    @pytest.mark.parametrize(
        "exc_cls, parent_cls",
        [
            # Pre-existing
            (ConfigurationError, SemantiscanError),
            (StorageError, SemantiscanError),
            (CollectionNotFoundError, StorageError),
            (CollectionExistsError, StorageError),
            (StorageConnectionError, StorageError),
            (EmbeddingError, SemantiscanError),
            (DimensionMismatchError, EmbeddingError),
            (ChunkingError, SemantiscanError),
            (UnsupportedLanguageError, ChunkingError),
            (RetrievalError, SemantiscanError),
            (NoResultsError, RetrievalError),
            (LLMError, SemantiscanError),
            (IndexingError, SemantiscanError),
            (IncrementalStateError, IndexingError),
            (TemplateError, SemantiscanError),
            # NEW (§212.3)
            (MetadataStoreError, SemantiscanError),
            (EntityNotFoundError, MetadataStoreError),
            (NamespaceConflictError, MetadataStoreError),
            (MigrationError, MetadataStoreError),
            (CognitiveMemoryError, SemantiscanError),
            (MemoryCapacityError, CognitiveMemoryError),
            (ConsolidationError, CognitiveMemoryError),
            (GraphError, SemantiscanError),
            (GraphConnectionError, GraphError),
            (CyclicDependencyError, GraphError),
            (MCPError, SemantiscanError),
            (MCPToolExecutionError, MCPError),
            (MCPTransportError, MCPError),
            (EvaluationError, SemantiscanError),
            (GitIngestionError, SemantiscanError),
        ],
    )
    def test_inheritance(self, exc_cls, parent_cls):
        """Each exception inherits from its spec-defined parent."""
        assert issubclass(exc_cls, parent_cls)
        assert issubclass(exc_cls, SemantiscanError)
        assert issubclass(exc_cls, Exception)

    def test_all_are_catchable_as_base(self):
        """All semantiscan exceptions are catchable via SemantiscanError."""
        all_new = [
            MetadataStoreError("x"),
            EntityNotFoundError("e1"),
            NamespaceConflictError("e1"),
            MigrationError("0001"),
            CognitiveMemoryError("x"),
            MemoryCapacityError("working"),
            ConsolidationError("x"),
            GraphError("x"),
            GraphConnectionError("x"),
            CyclicDependencyError(cycle=["a", "b", "a"]),
            MCPError("x"),
            MCPToolExecutionError("x"),
            MCPTransportError("x"),
            EvaluationError("x"),
            GitIngestionError("x"),
        ]
        for exc in all_new:
            try:
                raise exc
            except SemantiscanError:
                pass  # Expected
            except Exception:
                pytest.fail(f"{exc.__class__.__name__} not caught by SemantiscanError")


# =========================================================================
# Error code validation (§212.2)
# =========================================================================


class TestErrorCodes:
    """Validate default error codes per §212.2."""

    @pytest.mark.parametrize(
        "exc, expected_code",
        [
            (MetadataStoreError("x"), "METASTORE_ERROR"),
            (EntityNotFoundError("e1"), "ENTITY_NOT_FOUND"),
            (NamespaceConflictError("e1"), "NAMESPACE_CONFLICT"),
            (MigrationError("0001"), "MIGRATION_ERROR"),
            (CognitiveMemoryError("x"), "MEMORY_ERROR"),
            (MemoryCapacityError("working"), "MEMORY_CAPACITY"),
            (ConsolidationError("x"), "CONSOLIDATION_ERROR"),
            (GraphError("x"), "GRAPH_ERROR"),
            (GraphConnectionError("x"), "GRAPH_CONNECTION"),
            (CyclicDependencyError(), "CYCLIC_DEPENDENCY"),
            (MCPError("x"), "MCP_ERROR"),
            (MCPToolExecutionError("x"), "MCP_TOOL_ERROR"),
            (MCPTransportError("x"), "MCP_TRANSPORT_ERROR"),
            (EvaluationError("x"), "EVALUATION_ERROR"),
            (GitIngestionError("x"), "GIT_INGESTION_ERROR"),
        ],
    )
    def test_default_code(self, exc, expected_code):
        """Each exception carries its spec-defined default error code."""
        assert exc.code == expected_code


# =========================================================================
# to_dict() serialization
# =========================================================================


class TestSerialization:
    """Validate to_dict() output structure."""

    def test_to_dict_keys(self):
        exc = EntityNotFoundError("entity-42")
        d = exc.to_dict()
        assert d["error"] == "EntityNotFoundError"
        assert d["code"] == "ENTITY_NOT_FOUND"
        assert "entity-42" in d["message"]
        assert d["details"]["entity_id"] == "entity-42"

    def test_namespace_conflict_details(self):
        exc = NamespaceConflictError("e1", key="lang", namespaces=["parser", "llm"])
        d = exc.to_dict()
        assert d["details"]["entity_id"] == "e1"
        assert d["details"]["key"] == "lang"
        assert d["details"]["namespaces"] == ["parser", "llm"]

    def test_migration_error_details(self):
        exc = MigrationError("0004_add_entity_aliases")
        d = exc.to_dict()
        assert d["details"]["migration_id"] == "0004_add_entity_aliases"

    def test_memory_capacity_details(self):
        exc = MemoryCapacityError("working", current=55, limit=50)
        d = exc.to_dict()
        assert d["details"]["tier"] == "working"
        assert d["details"]["current"] == 55
        assert d["details"]["limit"] == 50

    def test_cyclic_dependency_with_cycle(self):
        exc = CyclicDependencyError(cycle=["a.py", "b.py", "a.py"])
        d = exc.to_dict()
        assert d["details"]["cycle"] == ["a.py", "b.py", "a.py"]
        assert "a.py -> b.py -> a.py" in d["message"]

    def test_cyclic_dependency_without_cycle(self):
        exc = CyclicDependencyError(message="Cycle detected in graph")
        assert "Cycle detected in graph" in str(exc)

    def test_cause_preserved(self):
        original = RuntimeError("db down")
        exc = MetadataStoreError("Operation failed", cause=original)
        assert exc.cause is original


# =========================================================================
# Re-exports from __init__.py
# =========================================================================


class TestReExports:
    """Verify new exceptions are importable from the top-level package."""

    def test_import_from_package(self):
        import semantiscan

        for name in [
            "MetadataStoreError",
            "EntityNotFoundError",
            "NamespaceConflictError",
            "MigrationError",
            "CognitiveMemoryError",
            "MemoryCapacityError",
            "ConsolidationError",
            "GraphError",
            "GraphConnectionError",
            "CyclicDependencyError",
            "MCPError",
            "MCPToolExecutionError",
            "MCPTransportError",
            "EvaluationError",
            "GitIngestionError",
        ]:
            assert hasattr(semantiscan, name), f"Missing re-export: {name}"
            cls = getattr(semantiscan, name)
            assert issubclass(cls, SemantiscanError)
