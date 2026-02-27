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


class TestFieldLevelReconciliation:
    """Field-level reconciliation between DEFAULT_CONFIG and AppConfig.

    Documents the semantic mapping between the two schemas and catches
    unintentional drift at the field level.

    DEFAULT_CONFIG is user-facing (TOML/confy); AppConfig is runtime
    (Pydantic).  They have intentionally different structures:

    - DEFAULT_CONFIG is flat/simple for user-facing config files
    - AppConfig is rich/nested for pipeline validation
    - Naming differences: storage↔database, embedding↔embeddings, etc.

    This test class ensures:
    1. All runtime-accessed AppConfig fields that depend on config have
       a corresponding DEFAULT_CONFIG key.
    2. No dead AppConfig fields exist (IP-AUDIT-0002 wiring).
    3. New fields added to either schema are flagged for mapping.
    """

    def test_retrieval_field_mapping(self):
        """Retrieval section field-level correspondence."""
        from semantiscan.config.loader import DEFAULT_CONFIG
        from semantiscan.config_models import RetrievalConfig

        dc = DEFAULT_CONFIG["retrieval"]
        ac_fields = set(RetrievalConfig.model_fields.keys())

        # Documented mappings (DEFAULT_CONFIG key → AppConfig field)
        mappings = {
            "top_k": "top_k",
            "rerank": "rerank",
            "rerank_model": "rerank_model",
            "enrich_with_external_metadata": "enrich_with_external_metadata",
            # Renamed: hybrid_search → enable_hybrid_search
            "hybrid_search": "enable_hybrid_search",
            # Renamed: similarity_threshold → min_score
            "similarity_threshold": "min_score",
        }

        for dc_key, ac_key in mappings.items():
            assert dc_key in dc, f"DEFAULT_CONFIG.retrieval missing: {dc_key}"
            assert ac_key in ac_fields, f"AppConfig.RetrievalConfig missing: {ac_key}"

    def test_llm_field_mapping(self):
        """LLM section field-level correspondence."""
        from semantiscan.config.loader import DEFAULT_CONFIG
        from semantiscan.config_models import LLMConfig

        dc = DEFAULT_CONFIG["llm"]
        ac_fields = set(LLMConfig.model_fields.keys())

        assert "enable_query_rewriting" in dc
        assert "enable_query_rewriting" in ac_fields

    def test_llm_context_buffer_in_default_config(self):
        """context_buffer is present in DEFAULT_CONFIG.llm (IP-AUDIT-0002)."""
        from semantiscan.config.loader import DEFAULT_CONFIG

        dc_llm = DEFAULT_CONFIG["llm"]
        assert "context_buffer" in dc_llm
        assert isinstance(dc_llm["context_buffer"], int)
        assert dc_llm["context_buffer"] >= 0

    def test_llm_context_buffer_in_provider_config(self):
        """context_buffer is present in LLMProviderConfig."""
        from semantiscan.config_models import LLMProviderConfig

        assert "context_buffer" in LLMProviderConfig.model_fields

    def test_metadata_store_field_mapping(self):
        """Metadata store field-level correspondence."""
        from semantiscan.config.loader import DEFAULT_CONFIG
        from semantiscan.config_models import MetadataStoreConfig

        dc = DEFAULT_CONFIG["metadata_store"]
        ac_fields = set(MetadataStoreConfig.model_fields.keys())

        mappings = {
            "enable": "enable",
            "ingestion_log_table_name": "ingestion_log_table_name",
            # Renamed: db_path → path
            "db_path": "path",
        }

        for dc_key, ac_key in mappings.items():
            assert dc_key in dc, f"DEFAULT_CONFIG.metadata_store missing: {dc_key}"
            assert ac_key in ac_fields, f"MetadataStoreConfig missing: {ac_key}"

    def test_ingestion_git_field_mapping(self):
        """Ingestion git sub-section field-level correspondence."""
        from semantiscan.config.loader import DEFAULT_CONFIG
        from semantiscan.config_models import IngestionGitConfig

        dc = DEFAULT_CONFIG["ingestion"]["git"]
        ac_fields = set(IngestionGitConfig.model_fields.keys())

        mappings = {
            "enabled": "enabled",
            "default_ref": "default_ref",
            "ingestion_mode": "ingestion_mode",
            "enable_commit_analysis": "enable_commit_analysis",
            "enable_commit_llm_analysis": "enable_commit_llm_analysis",
            "commit_llm_provider_key": "commit_llm_provider_key",
        }

        for dc_key, ac_key in mappings.items():
            assert dc_key in dc, f"DEFAULT_CONFIG.ingestion.git missing: {dc_key}"
            assert ac_key in ac_fields, f"IngestionGitConfig missing: {ac_key}"

    def test_cache_field_mapping(self):
        """Cache section field-level correspondence."""
        from semantiscan.config_models import CacheConfig

        ac_fields = set(CacheConfig.model_fields.keys())

        # AppConfig has granular cache fields (wired in cli/context.py)
        wired_fields = {
            "embedding_cache_enabled",
            "embedding_cache_max_entries",
            "embedding_cache_path",
            "query_cache_enabled",
            "query_cache_max_entries",
            "query_cache_ttl_seconds",
        }

        for f in wired_fields:
            assert f in ac_fields, f"CacheConfig missing wired field: {f}"

    def test_no_dead_config_fields(self):
        """Verify no AppConfig fields are dead (IP-AUDIT-0002 closure).

        All fields that were flagged as dead in the audit are now either
        wired to consuming code or removed.  This test prevents regression.
        """
        import subprocess
        from pathlib import Path

        from semantiscan.config_models import (
            CacheConfig,
            IngestionGitConfig,
            LLMProviderConfig,
            LoggingConfig,
            MetadataStoreConfig,
            RetrievalConfig,
        )

        # Map of config model → fields that MUST be wired
        # (i.e., referenced outside config_models.py)
        must_be_wired = {
            RetrievalConfig: [
                "hybrid_dense_weight",
                "hyde_num_hypothetical_docs",
                "multiquery_num_queries",
                "enrich_with_external_metadata",
            ],
            CacheConfig: [
                "embedding_cache_enabled",
                "embedding_cache_path",
                "embedding_cache_max_entries",
                "query_cache_enabled",
                "query_cache_ttl_seconds",
                "query_cache_max_entries",
            ],
            LoggingConfig: [
                "log_level_console",
                "log_file_enabled",
                "log_directory",
                "log_filename_template",
                "log_level_file",
            ],
            MetadataStoreConfig: [
                "ingestion_log_table_name",
            ],
            IngestionGitConfig: [
                "enable_commit_analysis",
                "enable_commit_llm_analysis",
            ],
            LLMProviderConfig: [
                "context_buffer",
            ],
        }

        src_root = Path(__file__).resolve().parents[2] / "semantiscan"
        dead = []

        for model_cls, fields in must_be_wired.items():
            for field_name in fields:
                # Verify field still exists in model
                assert field_name in model_cls.model_fields, (
                    f"{model_cls.__name__}.{field_name} was removed but is listed as must-be-wired"
                )

                # Verify it's referenced outside config_models.py
                result = subprocess.run(
                    ["grep", "-rl", field_name, str(src_root), "--include=*.py"],
                    capture_output=True,
                    text=True,
                )
                refs = [
                    l
                    for l in result.stdout.strip().split("\n")
                    if l and "config_models.py" not in l and "__pycache__" not in l
                ]
                if not refs:
                    dead.append(f"{model_cls.__name__}.{field_name}")

        assert dead == [], f"Dead config fields detected (IP-AUDIT-0002 regression): {dead}"
