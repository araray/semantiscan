# tests/config/test_config_models_new.py
"""Tests for new config model classes added for audit compliance.

Validates MCPConfig, EvaluationConfig, EnrichmentAppConfig,
SOTAPipelineConfig, and their integration into AppConfig.

References:
    - §8.14 MCP config
    - §8.15 Evaluation config
    - §70.5 Enrichment config
    - §40.3 SOTA pipeline config
    - CONFIG_AUDIT_REPORT.md §2.4-2.9
"""

from __future__ import annotations

import pytest

from semantiscan.config_models import (
    AppConfig,
    EnrichmentAppConfig,
    EvaluationConfig,
    MCPConfig,
    SOTAPipelineConfig,
)


class TestMCPConfig:
    """Validate MCP config model (§8.14)."""

    def test_defaults(self):
        cfg = MCPConfig()
        assert cfg.enabled is False
        assert cfg.transport == "stdio"
        assert cfg.port == 8765
        assert cfg.name == "semantiscan"
        assert cfg.version == "1.0.0"
        assert cfg.max_results_per_tool == 20
        assert cfg.enable_memory_tools is True

    def test_from_dict(self):
        cfg = MCPConfig(**{"enabled": True, "transport": "sse", "port": 9000})
        assert cfg.enabled is True
        assert cfg.transport == "sse"
        assert cfg.port == 9000


class TestEvaluationConfig:
    """Validate evaluation config model (§8.15)."""

    def test_defaults(self):
        cfg = EvaluationConfig()
        assert cfg.enabled is True
        assert cfg.collection == "default"
        assert cfg.run_benchmarks is True
        assert cfg.run_ragas is True
        assert cfg.run_chunk_quality is True
        assert cfg.chunk_sample_size == 50
        assert cfg.chunk_quality_min == 0.4
        assert cfg.ragas_faithfulness_min == 0.5
        assert cfg.ragas_relevance_min == 0.5


class TestEnrichmentAppConfig:
    """Validate enrichment config model (§70.5)."""

    def test_defaults(self):
        cfg = EnrichmentAppConfig()
        assert cfg.enabled is True
        assert cfg.poll_interval_seconds == 5.0
        assert cfg.batch_size == 50
        assert cfg.max_retries == 3
        assert cfg.retry_delay_seconds == 1.0
        assert cfg.skip_on_persistent_failure is True
        assert cfg.llm_provider_key is None
        assert cfg.llm_model is None


class TestSOTAPipelineConfig:
    """Validate SOTA pipeline config model (§40.3)."""

    def test_defaults(self):
        cfg = SOTAPipelineConfig()
        assert cfg.base_strategy == "hybrid"
        assert cfg.initial_k_multiplier == 3
        assert cfg.temporal_enabled is True
        assert cfg.auth_enabled is True
        assert cfg.rerank is False
        assert cfg.rerank_model is None


class TestAppConfigIntegration:
    """Validate new config sections are wired into AppConfig."""

    # Minimal required fields for EmbeddingsConfig and LLMConfig
    _MINIMAL = {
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

    def test_app_config_has_new_fields(self):
        """AppConfig includes all new config sections."""
        cfg = AppConfig(**self._MINIMAL)
        assert hasattr(cfg, "mcp")
        assert hasattr(cfg, "evaluation")
        assert hasattr(cfg, "enrichment")
        assert hasattr(cfg, "sota")
        assert isinstance(cfg.mcp, MCPConfig)
        assert isinstance(cfg.evaluation, EvaluationConfig)
        assert isinstance(cfg.enrichment, EnrichmentAppConfig)
        assert isinstance(cfg.sota, SOTAPipelineConfig)

    def test_app_config_from_dict(self):
        """AppConfig can be constructed from a dict with new sections."""
        cfg = AppConfig(
            **self._MINIMAL,
            mcp={"enabled": True, "transport": "sse"},
            evaluation={"run_ragas": False},
            enrichment={"batch_size": 100},
            sota={"rerank": True, "rerank_model": "cohere-rerank-v3"},
        )
        assert cfg.mcp.enabled is True
        assert cfg.mcp.transport == "sse"
        assert cfg.evaluation.run_ragas is False
        assert cfg.enrichment.batch_size == 100
        assert cfg.sota.rerank is True
        assert cfg.sota.rerank_model == "cohere-rerank-v3"

    def test_app_config_default_is_complete(self):
        """Default AppConfig round-trips without errors."""
        cfg = AppConfig(**self._MINIMAL)
        d = cfg.model_dump()
        # All sections present
        for section in [
            "mcp",
            "evaluation",
            "enrichment",
            "sota",
            "memory",
            "graph",
            "observability",
            "metastore",
        ]:
            assert section in d, f"Missing section: {section}"


class TestDefaultConfigCoverage:
    """Ensure DEFAULT_CONFIG covers all new sections."""

    def test_default_config_has_new_sections(self):
        from semantiscan.config.loader import DEFAULT_CONFIG

        for section in ["memory", "mcp", "evaluation", "observability", "enrichment", "sota"]:
            assert section in DEFAULT_CONFIG, f"DEFAULT_CONFIG missing [{section}]"

    def test_memory_keys(self):
        from semantiscan.config.loader import DEFAULT_CONFIG

        mem = DEFAULT_CONFIG["memory"]
        expected_keys = {
            "enabled",
            "working_memory_size",
            "importance_threshold",
            "decay_rate",
            "consolidation_interval",
            "collection_prefix",
            "default_tenant",
            "default_workspace",
        }
        assert expected_keys == set(mem.keys())

    def test_mcp_keys(self):
        from semantiscan.config.loader import DEFAULT_CONFIG

        mcp = DEFAULT_CONFIG["mcp"]
        expected_keys = {
            "enabled",
            "transport",
            "port",
            "name",
            "version",
            "max_results_per_tool",
            "enable_memory_tools",
        }
        assert expected_keys == set(mcp.keys())

    def test_metastore_complete(self):
        from semantiscan.config.loader import DEFAULT_CONFIG

        ms = DEFAULT_CONFIG["metastore"]
        assert "enabled" in ms
        assert "emit_events" in ms
        assert "auto_pid" in ms

    def test_graph_subtrees(self):
        from semantiscan.config.loader import DEFAULT_CONFIG

        g = DEFAULT_CONFIG["graph"]
        assert "traversal" in g
        assert "communities" in g
        assert "sync" in g
        assert g["traversal"]["max_depth"] == 2
        assert g["communities"]["algorithm"] == "leiden"
        assert g["sync"]["mode"] == "event_driven"
