# tests/unit/test_audit_session6.py
"""Tests for Audit Session 6 fixes.

Covers:
    P2-7:  apply_auth_filter configurable fail-closed mode
    P2-1:  CLI error handling standardization (memory.py)
    P2-2:  Legacy typing imports cleanup
    P2-14: Feature flags via config enabled defaults
    Config: GraphExpansionAppConfig wired into AppConfig
    Config: auth_fail_closed wired into SOTAConfig/SOTAPipelineConfig
    P2-12: CI pipeline definitions exist

References:
    - AUDIT_REPORT.md §P2-7, §P2-1, §P2-2, §P2-14, §P2-12
    - CONFIG_AUDIT_REPORT.md: GraphExpansionConfig integration
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest

# =============================================================================
# P2-7: apply_auth_filter fail_closed parameter
# =============================================================================


class TestAuthFilterFailClosed:
    """Tests for configurable fail-open / fail-closed behavior in apply_auth_filter."""

    @pytest.fixture()
    def sample_results(self):
        """Create sample RetrievalResult objects."""
        from semantiscan.models.queries import RetrievalResult

        return [
            RetrievalResult(chunk_id="chunk_a", content="a", score=0.9),
            RetrievalResult(chunk_id="chunk_b", content="b", score=0.8),
            RetrievalResult(chunk_id="chunk_c", content="c", score=0.7),
        ]

    @pytest.fixture()
    def error_meta_store(self):
        """MetaStore that raises on get_resolved_facts."""
        mock = AsyncMock()
        mock.get_resolved_facts = AsyncMock(side_effect=RuntimeError("db down"))
        return mock

    @pytest.fixture()
    def normal_meta_store(self):
        """MetaStore that returns empty facts (no ACLs)."""
        mock = AsyncMock()
        mock.get_resolved_facts = AsyncMock(return_value={})
        return mock

    def test_fail_closed_parameter_exists(self):
        """Verify fail_closed parameter is in the function signature."""
        import inspect

        from semantiscan.retrieval.sota import apply_auth_filter

        sig = inspect.signature(apply_auth_filter)
        assert "fail_closed" in sig.parameters
        param = sig.parameters["fail_closed"]
        assert param.default is False, "fail_closed should default to False (fail-open)"

    @pytest.mark.asyncio
    async def test_fail_open_default_on_error(self, sample_results, error_meta_store):
        """Default behavior: include results when ACL check fails (fail-open)."""
        from semantiscan.retrieval.sota import apply_auth_filter

        result = await apply_auth_filter(
            sample_results,
            error_meta_store,
            actor_id="user:alice",
        )
        # All results should be included despite errors
        assert len(result) == 3

    @pytest.mark.asyncio
    async def test_fail_closed_on_error(self, sample_results, error_meta_store):
        """When fail_closed=True, exclude results on ACL check error."""
        from semantiscan.retrieval.sota import apply_auth_filter

        result = await apply_auth_filter(
            sample_results,
            error_meta_store,
            actor_id="user:alice",
            fail_closed=True,
        )
        # All results should be excluded due to errors
        assert len(result) == 0

    @pytest.mark.asyncio
    async def test_fail_closed_explicit_false(self, sample_results, error_meta_store):
        """Explicit fail_closed=False behaves same as default (fail-open)."""
        from semantiscan.retrieval.sota import apply_auth_filter

        result = await apply_auth_filter(
            sample_results,
            error_meta_store,
            actor_id="user:alice",
            fail_closed=False,
        )
        assert len(result) == 3

    @pytest.mark.asyncio
    async def test_fail_closed_no_effect_on_normal_flow(
        self, sample_results, normal_meta_store
    ):
        """fail_closed has no effect when ACL checks succeed normally."""
        from semantiscan.retrieval.sota import apply_auth_filter

        result = await apply_auth_filter(
            sample_results,
            normal_meta_store,
            actor_id="user:alice",
            fail_closed=True,
        )
        # All pass through — no errors triggered
        assert len(result) == 3

    @pytest.mark.asyncio
    async def test_fail_closed_partial_errors(self, sample_results):
        """When only some chunks error, only those are excluded in fail-closed mode."""
        from semantiscan.retrieval.sota import apply_auth_filter

        # First call succeeds, second raises, third succeeds
        meta = AsyncMock()
        call_count = 0

        async def _resolve(entity_ids, **kw):
            nonlocal call_count
            call_count += 1
            if call_count == 2:
                raise RuntimeError("db hiccup")
            return {entity_ids[0]: {}}

        meta.get_resolved_facts = _resolve

        result = await apply_auth_filter(
            sample_results,
            meta,
            actor_id="user:alice",
            fail_closed=True,
        )
        # 2 succeed, 1 excluded due to error
        assert len(result) == 2

    @pytest.mark.asyncio
    async def test_fail_closed_emits_event_on_error(self, sample_results, error_meta_store):
        """Observability: an event should be emitted on ACL check error."""
        from semantiscan.retrieval.sota import apply_auth_filter

        with patch("semantiscan.retrieval.sota.emit") as mock_emit:
            await apply_auth_filter(
                sample_results,
                error_meta_store,
                actor_id="user:alice",
                fail_closed=True,
            )
            # Should emit one event per failed check
            assert mock_emit.call_count == 3

    @pytest.mark.asyncio
    async def test_no_filtering_without_actor_id(self, sample_results, error_meta_store):
        """No filtering when actor_id is None, regardless of fail_closed."""
        from semantiscan.retrieval.sota import apply_auth_filter

        result = await apply_auth_filter(
            sample_results,
            error_meta_store,
            actor_id=None,
            fail_closed=True,
        )
        assert len(result) == 3


# =============================================================================
# P2-7 integration: auth_fail_closed in SOTAConfig
# =============================================================================


class TestSOTAConfigAuthFailClosed:
    """Verify auth_fail_closed is wired into SOTAConfig and SOTAPipelineConfig."""

    def test_sota_config_has_auth_fail_closed(self):
        """SOTAConfig dataclass includes auth_fail_closed field."""
        from semantiscan.retrieval.sota import SOTAConfig

        cfg = SOTAConfig()
        assert hasattr(cfg, "auth_fail_closed")
        assert cfg.auth_fail_closed is False

    def test_sota_config_from_dict_reads_auth_fail_closed(self):
        """from_config_dict reads auth_fail_closed from config dict."""
        from semantiscan.retrieval.sota import SOTAConfig

        cfg = SOTAConfig.from_config_dict({"auth_fail_closed": True})
        assert cfg.auth_fail_closed is True

    def test_sota_config_from_dict_defaults_false(self):
        """from_config_dict defaults auth_fail_closed to False."""
        from semantiscan.retrieval.sota import SOTAConfig

        cfg = SOTAConfig.from_config_dict({})
        assert cfg.auth_fail_closed is False

    def test_sota_pipeline_config_has_auth_fail_closed(self):
        """SOTAPipelineConfig Pydantic model includes auth_fail_closed."""
        from semantiscan.config_models import SOTAPipelineConfig

        cfg = SOTAPipelineConfig()
        assert hasattr(cfg, "auth_fail_closed")
        assert cfg.auth_fail_closed is False

    def test_sota_pipeline_config_validates_auth_fail_closed(self):
        """SOTAPipelineConfig accepts auth_fail_closed=True."""
        from semantiscan.config_models import SOTAPipelineConfig

        cfg = SOTAPipelineConfig(auth_fail_closed=True)
        assert cfg.auth_fail_closed is True


# =============================================================================
# Config: GraphExpansionAppConfig in AppConfig
# =============================================================================


class TestGraphExpansionAppConfig:
    """Verify GraphExpansionAppConfig is wired into config hierarchy."""

    def test_graph_expansion_config_class_exists(self):
        """GraphExpansionAppConfig Pydantic model exists in config_models."""
        from semantiscan.config_models import GraphExpansionAppConfig

        cfg = GraphExpansionAppConfig()
        assert cfg.max_seed_chunks == 5
        assert cfg.expansion_rounds == 1
        assert cfg.max_depth == 2
        assert cfg.max_graph_results == 10
        assert cfg.graph_score_decay == 0.7
        assert cfg.min_confidence == 0.5
        assert cfg.direction == "both"
        assert cfg.edge_types == ["DEFINES", "CALLS", "IMPORTS", "CONTAINS"]
        assert cfg.rule_filters == []

    def test_graph_config_has_expansion_field(self):
        """GraphConfig has an 'expansion' field of type GraphExpansionAppConfig."""
        from semantiscan.config_models import GraphConfig, GraphExpansionAppConfig

        cfg = GraphConfig()
        assert hasattr(cfg, "expansion")
        assert isinstance(cfg.expansion, GraphExpansionAppConfig)

    # Minimal kwargs to satisfy AppConfig's required field validators.
    _MINIMAL_APP = {
        "embeddings": {
            "default_model": "test",
            "models": {
                "test": {"provider": "sentence-transformers", "model_name": "all-MiniLM-L6-v2"}
            },
        },
        "llm": {
            "default_provider": "test",
            "providers": {"test": {"provider": "openai", "model_name": "gpt-4o-mini"}},
        },
    }

    def test_app_config_has_graph_expansion(self):
        """AppConfig → graph → expansion path works."""
        from semantiscan.config_models import AppConfig

        cfg = AppConfig(**self._MINIMAL_APP)
        assert hasattr(cfg.graph, "expansion")
        assert cfg.graph.expansion.max_seed_chunks == 5
        assert cfg.graph.expansion.graph_score_decay == 0.7

    def test_app_config_graph_expansion_customization(self):
        """AppConfig can accept nested graph.expansion overrides."""
        from semantiscan.config_models import AppConfig

        cfg = AppConfig(
            **self._MINIMAL_APP,
            graph={
                "enabled": True,
                "expansion": {
                    "max_seed_chunks": 10,
                    "expansion_rounds": 2,
                    "graph_score_decay": 0.5,
                    "rule_filters": [
                        {"field": "entity_type", "op": "not_in", "value": ["commit"]}
                    ],
                },
            },
        )
        assert cfg.graph.enabled is True
        assert cfg.graph.expansion.max_seed_chunks == 10
        assert cfg.graph.expansion.expansion_rounds == 2
        assert cfg.graph.expansion.graph_score_decay == 0.5
        assert cfg.graph.expansion.rule_filters[0].field == "entity_type"
        assert cfg.graph.expansion.rule_filters[0].op == "not_in"
        # Defaults for unset fields
        assert cfg.graph.expansion.max_depth == 2

    def test_graph_expansion_validation_bounds(self):
        """GraphExpansionAppConfig validates field bounds."""
        from pydantic import ValidationError

        from semantiscan.config_models import GraphExpansionAppConfig

        with pytest.raises(ValidationError):
            GraphExpansionAppConfig(max_seed_chunks=0)  # ge=1
        with pytest.raises(ValidationError):
            GraphExpansionAppConfig(expansion_rounds=0)  # ge=1
        with pytest.raises(ValidationError):
            GraphExpansionAppConfig(graph_score_decay=1.5)  # le=1.0
        with pytest.raises(ValidationError):
            GraphExpansionAppConfig(min_confidence=-0.1)  # ge=0.0
        with pytest.raises(ValidationError):
            GraphExpansionAppConfig(rule_filters=[{"field": "entity_type", "op": "eval"}])


# =============================================================================
# Config: DEFAULT_CONFIG completeness
# =============================================================================


class TestDefaultConfigCompleteness:
    """Verify DEFAULT_CONFIG has all required sections and keys."""

    @pytest.fixture()
    def default_config(self):
        """Load DEFAULT_CONFIG."""
        from semantiscan.config.loader import DEFAULT_CONFIG

        return DEFAULT_CONFIG

    def test_graph_expansion_in_default_config(self, default_config):
        """DEFAULT_CONFIG has graph.expansion section."""
        assert "expansion" in default_config["graph"]
        exp = default_config["graph"]["expansion"]
        assert exp["max_seed_chunks"] == 5
        assert exp["expansion_rounds"] == 1
        assert exp["max_depth"] == 2
        assert exp["max_graph_results"] == 10
        assert exp["graph_score_decay"] == 0.7
        assert exp["min_confidence"] == 0.5
        assert exp["direction"] == "both"
        assert "edge_types" in exp
        assert exp["rule_filters"] == []

    def test_auth_fail_closed_in_sota_config(self, default_config):
        """DEFAULT_CONFIG has sota.auth_fail_closed."""
        assert "auth_fail_closed" in default_config["sota"]
        assert default_config["sota"]["auth_fail_closed"] is False

    def test_all_top_level_sections_present(self, default_config):
        """All required top-level config sections are present."""
        required_sections = [
            "chunking",
            "retrieval",
            "storage",
            "embedding",
            "llm",
            "logging",
            "cache",
            "discovery",
            "metadata_store",
            "metastore",
            "ingestion",
            "graph",
            "memory",
            "mcp",
            "evaluation",
            "observability",
            "enrichment",
            "sota",
        ]
        for section in required_sections:
            assert section in default_config, f"Missing section: {section}"

    def test_feature_flags_present(self, default_config):
        """All Phase 7+ feature flags default to safe values (P2-14)."""
        assert default_config["graph"]["enabled"] is False
        assert default_config["memory"]["enabled"] is False
        assert default_config["mcp"]["enabled"] is False
        assert default_config["sota"]["enabled"] is False
        assert default_config["observability"]["otel_export_enabled"] is False
        assert default_config["graph"]["communities"]["enabled"] is False


# =============================================================================
# P2-14: Feature flags via config enabled defaults
# =============================================================================


class TestFeatureFlags:
    """Verify feature flags exist via config enabled fields (P2-14)."""

    def test_graph_disabled_by_default(self):
        """Graph is opt-in (enabled=False by default)."""
        from semantiscan.config_models import GraphConfig

        assert GraphConfig().enabled is False

    def test_sota_disabled_by_default(self):
        """SOTA pipeline is opt-in (enabled=False by default)."""
        from semantiscan.config_models import SOTAPipelineConfig

        assert SOTAPipelineConfig().enabled is False

    def test_mcp_disabled_by_default(self):
        """MCP server is opt-in (enabled=False by default)."""
        from semantiscan.config_models import MCPConfig

        assert MCPConfig().enabled is False

    def test_memory_disabled_by_default(self):
        """Cognitive memory is opt-in (enabled=False by default)."""
        from semantiscan.config_models import MemoryConfig

        assert MemoryConfig().enabled is False

    def test_communities_disabled_by_default(self):
        """Community detection is opt-in."""
        from semantiscan.config_models import GraphCommunityConfig

        assert GraphCommunityConfig().enabled is False

    def test_otel_disabled_by_default(self):
        """OpenTelemetry export is opt-in."""
        from semantiscan.config_models import ObservabilityConfig

        assert ObservabilityConfig().otel_export_enabled is False

    def test_feature_flags_in_app_config(self):
        """AppConfig composes all feature flags with safe defaults."""
        from semantiscan.config_models import AppConfig

        minimal = {
            "embeddings": {
                "default_model": "test",
                "models": {
                    "test": {"provider": "sentence-transformers", "model_name": "all-MiniLM-L6-v2"}
                },
            },
            "llm": {
                "default_provider": "test",
                "providers": {"test": {"provider": "openai", "model_name": "gpt-4o-mini"}},
            },
        }
        cfg = AppConfig(**minimal)
        assert cfg.graph.enabled is False
        assert cfg.sota.enabled is False
        assert cfg.mcp.enabled is False
        assert cfg.memory.enabled is False


# =============================================================================
# P2-1: CLI error handling standardization
# =============================================================================


class TestCLIErrorHandlingStandardization:
    """Verify memory.py uses consistent error exit patterns."""

    def test_memory_py_no_sys_exit(self):
        """memory.py should not use sys.exit() directly."""
        import ast

        path = Path(__file__).parent.parent.parent / "semantiscan" / "cli" / "commands" / "memory.py"
        source = path.read_text()
        tree = ast.parse(source)

        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                # Check for sys.exit(...)
                if isinstance(node.func, ast.Attribute):
                    if (
                        isinstance(node.func.value, ast.Name)
                        and node.func.value.id == "sys"
                        and node.func.attr == "exit"
                    ):
                        pytest.fail(
                            f"Found sys.exit() at line {node.lineno} — "
                            f"should use 'raise SystemExit(...)' instead"
                        )

    def test_memory_py_no_sys_import(self):
        """memory.py should not import sys if it's unused."""
        path = Path(__file__).parent.parent.parent / "semantiscan" / "cli" / "commands" / "memory.py"
        source = path.read_text()
        # sys should not be imported
        assert "import sys" not in source

    def test_memory_py_uses_system_exit(self):
        """memory.py uses raise SystemExit() pattern for error exits."""
        path = Path(__file__).parent.parent.parent / "semantiscan" / "cli" / "commands" / "memory.py"
        source = path.read_text()
        # Should have SystemExit raises
        assert "raise SystemExit" in source


# =============================================================================
# P2-2: Legacy typing imports cleanup
# =============================================================================


class TestLegacyTypingImports:
    """Verify legacy typing imports are cleaned up."""

    def test_retrieval_init_no_legacy_imports(self):
        """retrieval/__init__.py should not import Dict or Optional."""
        path = (
            Path(__file__).parent.parent.parent
            / "semantiscan"
            / "retrieval"
            / "__init__.py"
        )
        source = path.read_text()
        # Should not have Dict or Optional in imports
        for line in source.splitlines():
            if line.strip().startswith("from typing import"):
                assert "Dict" not in line, f"Legacy 'Dict' import found: {line}"
                # Optional is acceptable in docstrings but not imports
                if "Optional" in line:
                    pytest.fail(f"Legacy 'Optional' import found: {line}")


# =============================================================================
# P2-12: CI pipeline definitions
# =============================================================================


class TestCIPipelineDefinitions:
    """Verify CI workflow files exist."""

    def test_ci_workflow_exists(self):
        """Per-PR CI workflow file exists."""
        path = Path(__file__).parent.parent.parent / ".github" / "workflows" / "ci.yml"
        assert path.exists(), "Missing .github/workflows/ci.yml"

    def test_nightly_workflow_exists(self):
        """Nightly CI workflow file exists."""
        path = Path(__file__).parent.parent.parent / ".github" / "workflows" / "nightly.yml"
        assert path.exists(), "Missing .github/workflows/nightly.yml"

    def test_ci_workflow_has_test_job(self):
        """CI workflow defines a test job."""
        path = Path(__file__).parent.parent.parent / ".github" / "workflows" / "ci.yml"
        content = path.read_text()
        assert "test:" in content.lower() or "test" in content
        assert "pytest" in content

    def test_ci_workflow_has_security_job(self):
        """CI workflow defines a security scan job."""
        path = Path(__file__).parent.parent.parent / ".github" / "workflows" / "ci.yml"
        content = path.read_text()
        assert "bandit" in content.lower()

    def test_nightly_workflow_has_postgres_job(self):
        """Nightly workflow includes PostgreSQL testing."""
        path = Path(__file__).parent.parent.parent / ".github" / "workflows" / "nightly.yml"
        content = path.read_text()
        assert "postgres" in content.lower()


# =============================================================================
# Reference TOML completeness
# =============================================================================


class TestReferenceTOML:
    """Verify reference TOML file has new sections."""

    @pytest.fixture()
    def toml_content(self):
        """Load reference TOML as text."""
        path = Path(__file__).parent.parent.parent / "config" / "default_config.toml"
        return path.read_text()

    def test_graph_expansion_section(self, toml_content):
        """Reference TOML has [graph.expansion] section."""
        assert "[graph.expansion]" in toml_content
        assert "max_seed_chunks" in toml_content
        assert "expansion_rounds" in toml_content
        assert "graph_score_decay" in toml_content
        assert "rule_filters" in toml_content

    def test_auth_fail_closed_in_sota(self, toml_content):
        """Reference TOML has auth_fail_closed in [sota] section."""
        assert "auth_fail_closed" in toml_content

    def test_all_required_sections(self, toml_content):
        """Reference TOML has all required top-level sections."""
        required = [
            "[chunking]",
            "[retrieval]",
            "[storage]",
            "[embedding]",
            "[llm]",
            "[logging]",
            "[cache]",
            "[discovery]",
            "[metadata_store]",
            "[metastore]",
            "[ingestion]",
            "[graph]",
            "[graph.traversal]",
            "[graph.communities]",
            "[graph.sync]",
            "[graph.expansion]",
            "[memory]",
            "[mcp]",
            "[evaluation]",
            "[observability]",
            "[enrichment]",
            "[sota]",
        ]
        for section in required:
            assert section in toml_content, f"Missing TOML section: {section}"
