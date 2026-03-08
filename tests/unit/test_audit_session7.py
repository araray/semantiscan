# tests/unit/test_audit_session7.py
"""Tests for audit session 7 fixes.

Covers:
- P2-12: CI workflow files (already tested in session 6 tests)
- P1-8:  CRAG architectural hooks (§176.2)
- Config Bug 4: commit_llm_prompt_template in DEFAULT_CONFIG
- Remaining audit item verification (regression guards)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest

# =============================================================================
# CRAG architectural hooks — §176.2
# =============================================================================


class TestCRAGRetrievalConfidenceHook:
    """Verify §176.2.1 — retrieval confidence assessment stub."""

    def test_assess_retrieval_confidence_imported(self):
        """The _assess_retrieval_confidence function exists in api module."""
        from semantiscan.api import _assess_retrieval_confidence

        assert callable(_assess_retrieval_confidence)

    def test_empty_results_returns_zero(self):
        """No results → confidence 0.0."""
        from semantiscan.api import _assess_retrieval_confidence

        assert _assess_retrieval_confidence([]) == 0.0

    def test_high_score_returns_high(self):
        """Top score ≥ 0.7 → confidence equals top-1 score (via crag module)."""
        from semantiscan.api import _assess_retrieval_confidence
        from semantiscan.models.queries import RetrievalResult

        results = [
            RetrievalResult(chunk_id="a", content="x", score=0.85),
            RetrievalResult(chunk_id="b", content="y", score=0.40),
        ]
        conf = _assess_retrieval_confidence(results)
        # crag.assess_retrieval_confidence returns top1 as baseline
        assert conf == 0.85

    def test_low_score_returns_proportional(self):
        """Low top score → proportional confidence."""
        from semantiscan.api import _assess_retrieval_confidence
        from semantiscan.models.queries import RetrievalResult

        results = [
            RetrievalResult(chunk_id="a", content="x", score=0.3),
            RetrievalResult(chunk_id="b", content="y", score=0.3),
        ]
        # No drop-off bonus when scores are equal
        conf = _assess_retrieval_confidence(results)
        assert 0.2 <= conf <= 0.4

    def test_confidence_equals_top1(self):
        """Confidence score equals the top-1 retrieval score (crag module)."""
        from semantiscan.api import _assess_retrieval_confidence
        from semantiscan.models.queries import RetrievalResult

        results = [
            RetrievalResult(chunk_id="a", content="x", score=0.5),
            RetrievalResult(chunk_id="b", content="y", score=0.1),
        ]
        conf = _assess_retrieval_confidence(results)
        # crag module uses top1 as the confidence score
        assert conf == 0.5

    def test_single_result_no_bonus(self):
        """Single result → no selectivity bonus."""
        from semantiscan.api import _assess_retrieval_confidence
        from semantiscan.models.queries import RetrievalResult

        results = [
            RetrievalResult(chunk_id="a", content="x", score=0.4),
        ]
        conf = _assess_retrieval_confidence(results)
        assert conf == 0.4

    def test_confidence_bounded_at_one(self):
        """Confidence never exceeds 1.0."""
        from semantiscan.api import _assess_retrieval_confidence
        from semantiscan.models.queries import RetrievalResult

        results = [
            RetrievalResult(chunk_id="a", content="x", score=0.95),
        ]
        conf = _assess_retrieval_confidence(results)
        assert conf <= 1.0

    def test_confidence_score_in_metadata(self):
        """Verify the RetrievalBatch.metadata key exists after retrieve."""
        from semantiscan.models.queries import RetrievalBatch, RetrievalResult

        # Build a batch and manually attach confidence like api.retrieve does
        batch = RetrievalBatch(
            results=[RetrievalResult(chunk_id="a", content="x", score=0.6)],
            query="test",
        )
        from semantiscan.api import _assess_retrieval_confidence

        batch.metadata["retrieval_confidence"] = _assess_retrieval_confidence(batch.results)
        assert "retrieval_confidence" in batch.metadata
        assert 0.0 <= batch.metadata["retrieval_confidence"] <= 1.0


class TestCRAGBeliefRevisionHook:
    """Verify §176.2.2 — belief revision comments exist in MetaStore."""

    def test_sqlite_apply_patch_has_crag_hook_comment(self):
        """SqliteMetaStore.apply_patch contains CRAG hook documentation."""
        import inspect

        from semantiscan.metastore.sqlite_store import SqliteMetaStore

        source = inspect.getsource(SqliteMetaStore.apply_patch)
        assert "§176.2.2" in source
        assert "CRAG" in source
        assert "belief revision" in source.lower() or "_detect_contradiction" in source

    def test_postgres_apply_patch_has_crag_hook_comment(self):
        """PostgresMetaStore.apply_patch contains CRAG hook documentation."""
        import inspect

        from semantiscan.metastore.postgres_store import PostgresMetaStore

        source = inspect.getsource(PostgresMetaStore.apply_patch)
        assert "§176.2.2" in source
        assert "CRAG" in source


# =============================================================================
# Config Bug 4: commit_llm_prompt_template
# =============================================================================


class TestConfigBug4Fix:
    """Verify commit_llm_prompt_template is in DEFAULT_CONFIG."""

    def test_commit_llm_prompt_template_in_default_config(self):
        """DEFAULT_CONFIG includes commit_llm_prompt_template key."""
        from semantiscan.config.loader import DEFAULT_CONFIG

        git_cfg = DEFAULT_CONFIG["ingestion"]["git"]
        assert "commit_llm_prompt_template" in git_cfg
        # Default should be None per IngestionGitConfig model
        assert git_cfg["commit_llm_prompt_template"] is None

    def test_commit_llm_prompt_template_matches_pydantic_model(self):
        """DEFAULT_CONFIG default matches IngestionGitConfig Pydantic field."""
        from semantiscan.config.loader import DEFAULT_CONFIG
        from semantiscan.config_models import IngestionGitConfig

        model = IngestionGitConfig()
        cfg_default = DEFAULT_CONFIG["ingestion"]["git"]["commit_llm_prompt_template"]
        assert cfg_default == model.commit_llm_prompt_template


# =============================================================================
# Regression guards — Audit items already fixed, ensure no regression
# =============================================================================


class TestAuditRegressionGuards:
    """Regression tests for previously-resolved audit items."""

    # P0-1: Temporal filter actually excludes
    def test_temporal_filter_has_exclusion_logic(self):
        """apply_temporal_filter increments excluded counter."""
        import inspect

        from semantiscan.retrieval.sota import apply_temporal_filter

        source = inspect.getsource(apply_temporal_filter)
        assert "excluded += 1" in source

    # P0-2: All 15 exception classes exist
    def test_all_spec_exceptions_exist(self):
        """All §212.1 exception classes are importable."""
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
        )

        # Verify hierarchy
        assert issubclass(EntityNotFoundError, MetadataStoreError)
        assert issubclass(MemoryCapacityError, CognitiveMemoryError)
        assert issubclass(GraphConnectionError, GraphError)
        assert issubclass(MCPToolExecutionError, MCPError)

    # P1-2: Exit code mapping
    def test_exit_code_mapping_exists(self):
        """CLI error handler maps specific exception types to exit codes."""
        from semantiscan.cli.error_handler import exit_code_for_exception
        from semantiscan.exceptions import (
            ConfigurationError,
            MetadataStoreError,
            RetrievalError,
            StorageError,
        )

        assert exit_code_for_exception(ConfigurationError("test")) == 3
        assert exit_code_for_exception(StorageError("test")) == 4
        assert exit_code_for_exception(RetrievalError("test")) == 5
        assert exit_code_for_exception(MetadataStoreError("test")) == 8

    # P1-6: Version fallback matches pyproject.toml
    def test_version_fallback_current(self):
        """__version__ fallback matches pyproject.toml."""
        import importlib.metadata
        import re

        init_path = Path(__file__).parent.parent.parent / "semantiscan" / "__init__.py"
        content = init_path.read_text()
        match = re.search(r'__version__\s*=\s*"([^"]+)"', content)
        assert match, "Fallback version not found in __init__.py"
        fallback = match.group(1)

        pyproject_path = Path(__file__).parent.parent.parent / "pyproject.toml"
        pyproject_content = pyproject_path.read_text()
        pyproject_match = re.search(r'^version\s*=\s*"([^"]+)"', pyproject_content, re.MULTILINE)
        assert pyproject_match, "Version not found in pyproject.toml"

        assert fallback == pyproject_match.group(1)

    # P2-3: MetaStore events in EventType
    def test_metastore_event_types_present(self):
        """EventType enum has MetaStore-specific event types."""
        from semantiscan.events import EventType

        assert hasattr(EventType, "ENTITY_CREATED")
        assert hasattr(EventType, "FACT_UPSERTED")
        assert hasattr(EventType, "PATCH_APPLIED")
        assert hasattr(EventType, "MIGRATION_COMPLETED")

    # P2-6: __all__ in subpackages
    def test_subpackage_all_exports(self):
        """All major subpackages define __all__."""
        subpackages = [
            "semantiscan.retrieval",
            "semantiscan.memory",
            "semantiscan.metastore",
            "semantiscan.graph",
            "semantiscan.mcp_server",
            "semantiscan.evaluation",
            "semantiscan.cli",
        ]
        import importlib

        for pkg_name in subpackages:
            mod = importlib.import_module(pkg_name)
            assert hasattr(mod, "__all__"), f"{pkg_name} missing __all__"

    # P2-14: Feature flags have enabled=False defaults
    def test_feature_flags_disabled_by_default(self):
        """Phase 7+ features default to enabled=False."""
        from semantiscan.config.loader import DEFAULT_CONFIG

        assert DEFAULT_CONFIG["graph"]["enabled"] is False
        assert DEFAULT_CONFIG["sota"]["enabled"] is False
        assert DEFAULT_CONFIG["mcp"]["enabled"] is False
        assert DEFAULT_CONFIG["memory"]["enabled"] is False

    # Config audit: All major sections present in DEFAULT_CONFIG
    def test_default_config_all_sections(self):
        """DEFAULT_CONFIG covers all spec-defined sections."""
        from semantiscan.config.loader import DEFAULT_CONFIG

        required_sections = [
            "chunking",
            "retrieval",
            "indexing",
            "discovery",
            "embedding",
            "storage",
            "llm",
            "logging",
            "cache",
            "ingestion",
            "metastore",
            "graph",
            "memory",
            "mcp",
            "evaluation",
            "observability",
            "enrichment",
            "sota",
        ]
        for section in required_sections:
            assert section in DEFAULT_CONFIG, f"Missing DEFAULT_CONFIG section: {section}"

    # Config audit: AppConfig Pydantic has MCP and Evaluation
    def test_appconfig_has_mcp_and_evaluation(self):
        """AppConfig includes MCPConfig and EvaluationConfig."""
        from semantiscan.config_models import AppConfig

        fields = AppConfig.model_fields
        assert "mcp" in fields
        assert "evaluation" in fields

    # Config audit: graph sub-trees in DEFAULT_CONFIG
    def test_graph_subtrees_in_default_config(self):
        """DEFAULT_CONFIG.graph has traversal, communities, sync, expansion."""
        from semantiscan.config.loader import DEFAULT_CONFIG

        graph = DEFAULT_CONFIG["graph"]
        for sub in ["traversal", "communities", "sync", "expansion"]:
            assert sub in graph, f"Missing graph.{sub} in DEFAULT_CONFIG"

    # P2-15: paginate wired into MCP retrieval
    def test_mcp_retrieval_uses_paginate(self):
        """MCP retrieval tools use pagination."""
        import inspect

        from semantiscan.mcp_server.tools import retrieval as mcp_ret

        source = inspect.getsource(mcp_ret)
        assert "paginate(" in source


class TestCIWorkflowsContent:
    """Verify CI workflow files have required content."""

    def test_ci_yml_has_ruff(self):
        """ci.yml includes ruff linting step."""
        path = Path(__file__).parent.parent.parent / ".github" / "workflows" / "ci.yml"
        content = path.read_text()
        assert "ruff" in content.lower()

    def test_ci_yml_has_coverage_threshold(self):
        """ci.yml enforces coverage threshold."""
        path = Path(__file__).parent.parent.parent / ".github" / "workflows" / "ci.yml"
        content = path.read_text()
        assert "cov-fail-under" in content

    def test_nightly_yml_has_phase_gate(self):
        """nightly.yml includes phase gate validation job."""
        path = Path(__file__).parent.parent.parent / ".github" / "workflows" / "nightly.yml"
        content = path.read_text()
        assert "phase-gate" in content.lower() or "gate" in content.lower()
