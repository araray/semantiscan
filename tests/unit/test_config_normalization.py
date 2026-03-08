# tests/unit/test_config_normalization.py
"""
Tests for config key normalization — IP-AUDIT-0017 fix.

The ``normalize_config()`` function ensures that TOML configs written
with either DEFAULT_CONFIG key names or AppConfig field names are
handled correctly at runtime.  This prevents the class of bug where
a user sets ``retrieval.enable_hybrid_search = true`` in their TOML
but ``_cfg("retrieval", "hybrid_search")`` returns ``None``.

Tests cover:
1. Field-level alias expansion (both directions)
2. Section-level alias expansion (both directions)
3. Idempotency (calling normalize twice has no effect)
4. Existing values are not overwritten
5. Integration with _cfg() lookups via GlobalContext
"""

from __future__ import annotations

from copy import deepcopy

import pytest

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def default_config():
    from semantiscan.config.loader import DEFAULT_CONFIG

    return deepcopy(DEFAULT_CONFIG)


@pytest.fixture
def normalize():
    from semantiscan.config.loader import normalize_config

    return normalize_config


# ---------------------------------------------------------------------------
# Test: Field alias expansion
# ---------------------------------------------------------------------------


class TestFieldAliasExpansion:
    """normalize_config() copies values between aliased field names."""

    def test_appconfig_name_creates_default_config_name(self, normalize):
        """User TOML uses AppConfig name → DEFAULT_CONFIG name created."""
        cfg = {"retrieval": {"enable_hybrid_search": True}}
        normalize(cfg)
        assert cfg["retrieval"]["hybrid_search"] is True

    def test_default_config_name_creates_appconfig_name(self, normalize):
        """User TOML uses DEFAULT_CONFIG name → AppConfig name created."""
        cfg = {"retrieval": {"hybrid_search": False}}
        normalize(cfg)
        assert cfg["retrieval"]["enable_hybrid_search"] is False

    def test_similarity_threshold_creates_min_score(self, normalize):
        """similarity_threshold → min_score alias."""
        cfg = {"retrieval": {"similarity_threshold": 0.8}}
        normalize(cfg)
        assert cfg["retrieval"]["min_score"] == 0.8

    def test_min_score_creates_similarity_threshold(self, normalize):
        """min_score → similarity_threshold alias."""
        cfg = {"retrieval": {"min_score": 0.6}}
        normalize(cfg)
        assert cfg["retrieval"]["similarity_threshold"] == 0.6

    def test_db_path_creates_path(self, normalize):
        """metadata_store.db_path → path alias."""
        cfg = {"metadata_store": {"db_path": "/tmp/meta.db"}}
        normalize(cfg)
        assert cfg["metadata_store"]["path"] == "/tmp/meta.db"

    def test_path_creates_db_path(self, normalize):
        """metadata_store.path → db_path alias."""
        cfg = {"metadata_store": {"path": "/tmp/meta.db"}}
        normalize(cfg)
        assert cfg["metadata_store"]["db_path"] == "/tmp/meta.db"

    def test_bm25_weight_creates_bm25_k1(self, normalize):
        """retrieval.bm25_weight → bm25_k1 alias."""
        cfg = {"retrieval": {"bm25_weight": 0.3}}
        normalize(cfg)
        assert cfg["retrieval"]["bm25_k1"] == 0.3

    def test_bm25_k1_creates_bm25_weight(self, normalize):
        """retrieval.bm25_k1 → bm25_weight alias."""
        cfg = {"retrieval": {"bm25_k1": 1.2}}
        normalize(cfg)
        assert cfg["retrieval"]["bm25_weight"] == 1.2


# ---------------------------------------------------------------------------
# Test: Both sides present — no overwrite
# ---------------------------------------------------------------------------


class TestNoOverwrite:
    """When both aliased keys have non-default values, both are preserved.

    When one matches DEFAULT_CONFIG and the other doesn't, the non-default
    value wins (user explicitly overrode it via TOML).
    """

    def test_default_propagates_to_alias(self, normalize):
        """When one alias side matches DEFAULT_CONFIG and the other has a
        user-supplied non-default value, the non-default value propagates."""
        from semantiscan.config.loader import DEFAULT_CONFIG

        default_hs = DEFAULT_CONFIG["retrieval"]["hybrid_search"]
        non_default = not default_hs

        # Put the DEFAULT value on the hybrid_search side,
        # and a NON-default value on the enable_hybrid_search side.
        cfg = {"retrieval": {"hybrid_search": default_hs, "enable_hybrid_search": non_default}}
        normalize(cfg)
        # The non-default value should win and propagate to the default side.
        assert cfg["retrieval"]["hybrid_search"] is non_default
        assert cfg["retrieval"]["enable_hybrid_search"] is non_default

    def test_threshold_default_propagates(self, normalize):
        """similarity_threshold=0.5 (default) + min_score=0.7 (user) → user wins."""
        cfg = {"retrieval": {"similarity_threshold": 0.5, "min_score": 0.7}}
        normalize(cfg)
        assert cfg["retrieval"]["similarity_threshold"] == 0.7
        assert cfg["retrieval"]["min_score"] == 0.7

    def test_both_non_default_preserved(self, normalize):
        """When both sides are explicitly non-default, both are preserved."""
        cfg = {"retrieval": {"hybrid_search": False, "enable_hybrid_search": False}}
        normalize(cfg)
        # Both are non-default (default is True) → both kept as-is
        assert cfg["retrieval"]["hybrid_search"] is False
        assert cfg["retrieval"]["enable_hybrid_search"] is False

    def test_both_path_names_preserved(self, normalize):
        """Both path aliases at non-default values are preserved."""
        cfg = {"metadata_store": {"db_path": "/a.db", "path": "/b.db"}}
        normalize(cfg)
        # Both are non-None (default is None) → both kept
        assert cfg["metadata_store"]["db_path"] == "/a.db"
        assert cfg["metadata_store"]["path"] == "/b.db"


# ---------------------------------------------------------------------------
# Test: Section alias expansion
# ---------------------------------------------------------------------------


class TestSectionAliasExpansion:
    """normalize_config() copies sections between aliased section names."""

    def test_storage_creates_database(self, normalize):
        """If 'storage' exists but 'database' doesn't, create alias."""
        cfg = {"storage": {"backend": "chromadb"}}
        normalize(cfg)
        assert cfg["database"] is cfg["storage"]

    def test_database_creates_storage(self, normalize):
        """If 'database' exists but 'storage' doesn't, create alias."""
        cfg = {"database": {"type": "chromadb"}}
        normalize(cfg)
        assert cfg["storage"] is cfg["database"]

    def test_embedding_creates_embeddings(self, normalize):
        """If 'embedding' exists but 'embeddings' doesn't, create alias."""
        cfg = {"embedding": {"model": "text-embedding-3-small"}}
        normalize(cfg)
        assert cfg["embeddings"] is cfg["embedding"]

    def test_embeddings_creates_embedding(self, normalize):
        """If 'embeddings' exists but 'embedding' doesn't, create alias."""
        cfg = {"embeddings": {"default_model": "ada"}}
        normalize(cfg)
        assert cfg["embedding"] is cfg["embeddings"]

    def test_both_sections_present_no_overwrite(self, normalize):
        """When both section names exist, neither is overwritten."""
        cfg = {
            "storage": {"backend": "chromadb"},
            "database": {"type": "pgvector"},
        }
        normalize(cfg)
        assert cfg["storage"]["backend"] == "chromadb"
        assert cfg["database"]["type"] == "pgvector"


# ---------------------------------------------------------------------------
# Test: Idempotency
# ---------------------------------------------------------------------------


class TestIdempotency:
    """normalize_config() is idempotent."""

    def test_double_normalize_same_result(self, normalize):
        cfg = {
            "retrieval": {"enable_hybrid_search": True, "min_score": 0.5},
            "metadata_store": {"path": "/tmp/meta.db"},
            "embedding": {"model": "ada"},
        }
        normalize(cfg)
        snapshot = deepcopy(cfg)
        normalize(cfg)
        assert cfg == snapshot

    def test_triple_normalize_same_result(self, normalize):
        cfg = {"retrieval": {"hybrid_search": False}}
        normalize(cfg)
        normalize(cfg)
        normalize(cfg)
        assert cfg["retrieval"]["hybrid_search"] is False
        assert cfg["retrieval"]["enable_hybrid_search"] is False


# ---------------------------------------------------------------------------
# Test: Edge cases
# ---------------------------------------------------------------------------


class TestEdgeCases:
    """Edge cases for normalize_config()."""

    def test_empty_config(self, normalize):
        """Empty dict doesn't crash."""
        cfg = {}
        normalize(cfg)
        assert cfg == {}

    def test_missing_section_no_crash(self, normalize):
        """Missing sections don't cause errors."""
        cfg = {"unrelated": {"foo": "bar"}}
        normalize(cfg)
        assert cfg == {"unrelated": {"foo": "bar"}}

    def test_non_dict_section_skipped(self, normalize):
        """Non-dict section values don't crash field alias logic."""
        cfg = {"retrieval": "invalid"}
        normalize(cfg)
        assert cfg["retrieval"] == "invalid"

    def test_none_values_handled(self, normalize):
        """None values are properly aliased."""
        cfg = {"metadata_store": {"path": None}}
        normalize(cfg)
        assert cfg["metadata_store"]["db_path"] is None


# ---------------------------------------------------------------------------
# Test: Full DEFAULT_CONFIG normalization
# ---------------------------------------------------------------------------


class TestDefaultConfigNormalization:
    """Normalizing DEFAULT_CONFIG adds forward-compat aliases."""

    def test_default_config_gains_section_aliases(self, default_config, normalize):
        normalize(default_config)
        # Section aliases
        assert "database" in default_config  # aliased from "storage"
        assert "embeddings" in default_config  # aliased from "embedding"

    def test_default_config_gains_field_aliases(self, default_config, normalize):
        normalize(default_config)
        r = default_config["retrieval"]
        # Field aliases created from existing DEFAULT_CONFIG keys
        assert "enable_hybrid_search" in r
        assert "min_score" in r
        assert "bm25_k1" in r

    def test_default_config_field_values_correct(self, default_config, normalize):
        normalize(default_config)
        r = default_config["retrieval"]
        assert r["enable_hybrid_search"] == r["hybrid_search"]
        assert r["min_score"] == r["similarity_threshold"]
        assert r["bm25_k1"] == r["bm25_weight"]


# ---------------------------------------------------------------------------
# Test: Integration with GlobalContext._cfg()
# ---------------------------------------------------------------------------


class TestContextCfgIntegration:
    """Verify _cfg() finds values regardless of naming convention."""

    def _make_context(self, config_override: dict) -> object:
        """Build a GlobalContext with a specific config dict."""
        from copy import deepcopy

        from semantiscan.cli.context import GlobalContext
        from semantiscan.config.loader import DEFAULT_CONFIG, normalize_config

        cfg = deepcopy(DEFAULT_CONFIG)
        # Apply overrides
        for section, values in config_override.items():
            if section in cfg and isinstance(cfg[section], dict) and isinstance(values, dict):
                cfg[section].update(values)
            else:
                cfg[section] = values
        normalize_config(cfg)

        ctx = GlobalContext()
        ctx._config = cfg
        return ctx

    def test_cfg_finds_enable_hybrid_search_via_default_name(self):
        """_cfg('retrieval', 'hybrid_search') works when set via AppConfig name."""
        ctx = self._make_context({"retrieval": {"enable_hybrid_search": True}})
        # Should be found via the DEFAULT_CONFIG name after normalization
        assert ctx._cfg("retrieval", "hybrid_search") is True

    def test_cfg_finds_hybrid_search_via_appconfig_name(self):
        """_cfg('retrieval', 'enable_hybrid_search') works when set via default name."""
        ctx = self._make_context({"retrieval": {"hybrid_search": True}})
        assert ctx._cfg("retrieval", "enable_hybrid_search") is True

    def test_cfg_finds_min_score_via_similarity_threshold(self):
        ctx = self._make_context({"retrieval": {"min_score": 0.8}})
        assert ctx._cfg("retrieval", "similarity_threshold") == 0.8

    def test_cfg_finds_metadata_path_via_db_path(self):
        ctx = self._make_context({"metadata_store": {"path": "/tmp/test.db"}})
        assert ctx._cfg("metadata_store", "db_path") == "/tmp/test.db"
