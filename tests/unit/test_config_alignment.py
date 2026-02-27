# tests/unit/test_config_alignment.py
"""
Drift-detection tests for DEFAULT_CONFIG vs AppConfig alignment (IP-AUDIT-0017).

These tests validate that:
1. DEFAULT_CONFIG contains all top-level sections that the runtime path reads.
2. Runtime-accessed keys exist in DEFAULT_CONFIG with correct types.
3. AppConfig sections have corresponding DEFAULT_CONFIG sections.

NOTE: DEFAULT_CONFIG (dict for confy) and AppConfig (Pydantic for validation)
have intentionally different structures. DEFAULT_CONFIG is flat/simple for
user-facing TOML config files; AppConfig is rich/nested for pipeline validation.
This test catches unintentional divergence, not intentional structural differences.
"""

from __future__ import annotations

import pytest


class TestDefaultConfigSections:
    """Verify DEFAULT_CONFIG has all sections the runtime path needs."""

    @pytest.fixture
    def default_config(self):
        from semantiscan.config.loader import DEFAULT_CONFIG

        return DEFAULT_CONFIG

    def test_has_required_sections(self, default_config):
        """Runtime code accesses these top-level sections."""
        required = [
            "chunking",
            "retrieval",
            "indexing",
            "llm",
            "logging",
            "cache",
            "storage",
            "embedding",
            "git",
            "discovery",
            "metadata_store",
            "ingestion",
        ]
        for section in required:
            assert section in default_config, f"DEFAULT_CONFIG missing section: {section}"

    def test_retrieval_has_runtime_keys(self, default_config):
        """Keys accessed by ask command and api.retrieve()."""
        r = default_config["retrieval"]
        assert "top_k" in r
        assert "rerank" in r
        assert "rerank_model" in r
        assert "enrich_with_external_metadata" in r

    def test_llm_has_runtime_keys(self, default_config):
        """Keys accessed by ask command."""
        llm = default_config["llm"]
        assert "enable_query_rewriting" in llm

    def test_metadata_store_has_runtime_keys(self, default_config):
        """Keys accessed by api.index_codebase() and ask command."""
        ms = default_config["metadata_store"]
        assert "db_path" in ms
        assert "ingestion_log_table_name" in ms

    def test_ingestion_git_has_runtime_keys(self, default_config):
        """Keys accessed by api.index_codebase()."""
        git = default_config["ingestion"]["git"]
        assert "enable_commit_llm_analysis" in git
        assert "commit_llm_provider_key" in git
        assert "ingestion_mode" in git

    def test_indexing_has_runtime_keys(self, default_config):
        """Keys accessed by ingest command."""
        idx = default_config["indexing"]
        assert "supported_extensions" in idx
        assert "exclude_patterns" in idx
        assert "batch_size" in idx

    def test_logging_has_runtime_keys(self, default_config):
        """Keys accessed by CLI logging setup."""
        log = default_config["logging"]
        assert "level" in log
        assert "file" in log


class TestAppConfigSections:
    """Verify AppConfig has corresponding sections for DEFAULT_CONFIG."""

    def test_app_config_sections_exist(self):
        from semantiscan.config_models import AppConfig

        # These AppConfig fields should correspond to DEFAULT_CONFIG sections
        fields = AppConfig.model_fields
        expected = [
            "database",  # ↔ storage
            "retrieval",  # ↔ retrieval
            "chunking",  # ↔ chunking
            "llm",  # ↔ llm
            "logging",  # ↔ logging
            "cache",  # ↔ cache
            "ingestion",  # ↔ ingestion + indexing
            "discovery",  # ↔ discovery
            "metadata_store",  # ↔ metadata_store
            "embeddings",  # ↔ embedding
        ]
        for name in expected:
            assert name in fields, f"AppConfig missing field: {name}"


class TestDefaultConfigTypes:
    """Verify DEFAULT_CONFIG values have correct types."""

    @pytest.fixture
    def default_config(self):
        from semantiscan.config.loader import DEFAULT_CONFIG

        return DEFAULT_CONFIG

    def test_retrieval_types(self, default_config):
        r = default_config["retrieval"]
        assert isinstance(r["top_k"], int)
        assert isinstance(r["rerank"], bool)
        assert isinstance(r["enrich_with_external_metadata"], bool)

    def test_llm_types(self, default_config):
        llm = default_config["llm"]
        assert isinstance(llm["temperature"], (int, float))
        assert isinstance(llm["enable_query_rewriting"], bool)

    def test_ingestion_git_types(self, default_config):
        git = default_config["ingestion"]["git"]
        assert isinstance(git["enabled"], bool)
        assert isinstance(git["enable_commit_analysis"], bool)
        assert isinstance(git["enable_commit_llm_analysis"], bool)

    def test_metadata_store_types(self, default_config):
        ms = default_config["metadata_store"]
        assert isinstance(ms["enable"], bool)


class TestDeepCopySafety:
    """Verify get_app_defaults() and get_default_config() return independent copies."""

    def test_get_app_defaults_is_independent(self):
        from semantiscan.config.loader import get_app_defaults

        a = get_app_defaults()
        b = get_app_defaults()
        a["retrieval"]["top_k"] = 999
        assert b["retrieval"]["top_k"] != 999

    def test_get_default_config_is_independent(self):
        from semantiscan.config.loader import get_default_config

        a = get_default_config()
        b = get_default_config()
        a["chunking"]["chunk_size"] = 999
        assert b["chunking"]["chunk_size"] != 999
