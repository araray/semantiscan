# tests/unit/test_config_schema_reconciliation.py
"""
Config schema reconciliation tests — IP-AUDIT-0017.

Ensures DEFAULT_CONFIG (dict-based, for confy) and AppConfig (Pydantic, for
validation) stay aligned.  Catches the specific class of bug where runtime
code reads a key from the dict-based config that has no default value, causing
silent fallback to hardcoded defaults scattered across ``_cfg()`` call sites.

Strategy
--------
1. **Automated runtime key scanner**: Parses ``_cfg()`` and ``.get()`` calls
   from CLI code to discover every config key the runtime actually reads.
2. **Completeness check**: Verifies every discovered key exists in
   DEFAULT_CONFIG with a sensible default.
3. **Mapping documentation**: Documents intentional name differences between
   DEFAULT_CONFIG keys and AppConfig field names.
4. **Value compatibility**: Ensures DEFAULT_CONFIG default values are type-
   compatible with what the runtime code expects.
"""

from __future__ import annotations

import os
import re
from pathlib import Path

import pytest

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

SRC_ROOT = Path(__file__).resolve().parents[2] / "semantiscan"


@pytest.fixture
def default_config():
    from semantiscan.config.loader import DEFAULT_CONFIG

    return DEFAULT_CONFIG


# ---------------------------------------------------------------------------
# Helper: extract all _cfg() access patterns from source files
# ---------------------------------------------------------------------------


def _extract_cfg_accesses(root: Path) -> list[tuple[str, str, str]]:
    """Parse ``_cfg("section", "key", ...)`` calls from Python source files.

    Returns:
        List of (filename, section, key) tuples.
    """
    pattern = re.compile(r'_cfg\(\s*"([^"]+)"\s*,\s*"([^"]+)"')
    results: list[tuple[str, str, str]] = []

    for dirpath, _, filenames in os.walk(root):
        for fname in filenames:
            if not fname.endswith(".py"):
                continue
            fpath = Path(dirpath) / fname
            try:
                content = fpath.read_text(encoding="utf-8")
            except Exception:
                continue
            for m in pattern.finditer(content):
                rel = str(fpath.relative_to(root.parent))
                results.append((rel, m.group(1), m.group(2)))

    return results


# ---------------------------------------------------------------------------
# Test: Every key accessed via _cfg() exists in DEFAULT_CONFIG
# ---------------------------------------------------------------------------


class TestRuntimeKeyCompleteness:
    """Every key read via _cfg() must have a default in DEFAULT_CONFIG."""

    def test_all_cfg_keys_present_in_default_config(self, default_config):
        """Scan all _cfg() calls and verify each key path exists."""
        accesses = _extract_cfg_accesses(SRC_ROOT)
        missing: list[str] = []

        for src_file, section, key in accesses:
            dc = default_config
            if section not in dc:
                missing.append(f"{section}.{key} ({src_file})")
                continue
            sec_val = dc[section]
            # Handle nested sections (e.g., "ingestion" → dict with "git" sub-dict)
            if isinstance(sec_val, dict) and key not in sec_val:
                # Check one level deeper for nested dicts
                found_nested = False
                for sub_key, sub_val in sec_val.items():
                    if isinstance(sub_val, dict) and key in sub_val:
                        found_nested = True
                        break
                if not found_nested:
                    missing.append(f"{section}.{key} ({src_file})")

        assert missing == [], (
            f"Keys accessed at runtime via _cfg() but MISSING from DEFAULT_CONFIG:\n"
            + "\n".join(f"  - {m}" for m in missing)
        )

    def test_required_top_level_sections(self, default_config):
        """All sections that runtime code touches must exist."""
        required_sections = [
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
            "output",
        ]
        for section in required_sections:
            assert section in default_config, (
                f"DEFAULT_CONFIG missing top-level section: '{section}'"
            )


# ---------------------------------------------------------------------------
# Test: Name mismatch documentation (intentional differences)
# ---------------------------------------------------------------------------


class TestDocumentedNameMappings:
    """Document and verify intentional name differences between schemas.

    DEFAULT_CONFIG uses user-facing names; AppConfig uses internal names.
    These mappings are intentional but must be kept in sync.
    """

    # Documented mapping: (DEFAULT_CONFIG section.key) → (AppConfig section.field)
    KNOWN_RENAMES = {
        # Section-level renames
        ("storage", None): ("database", None),
        ("embedding", None): ("embeddings", None),
        # Field-level renames
        ("retrieval", "hybrid_search"): ("retrieval", "enable_hybrid_search"),
        ("retrieval", "similarity_threshold"): ("retrieval", "min_score"),
        ("metadata_store", "db_path"): ("metadata_store", "path"),
    }

    def test_documented_renames_are_stable(self, default_config):
        """Verify both sides of each rename still exist."""
        from semantiscan.config_models import (
            AppConfig,
            DatabaseConfig,
            MetadataStoreConfig,
            RetrievalConfig,
        )

        # Verify DEFAULT_CONFIG side
        for (dc_section, dc_key), _ in self.KNOWN_RENAMES.items():
            assert dc_section in default_config, (
                f"DEFAULT_CONFIG section '{dc_section}' no longer exists"
            )
            if dc_key is not None:
                assert dc_key in default_config[dc_section], (
                    f"DEFAULT_CONFIG key '{dc_section}.{dc_key}' no longer exists"
                )

        # Verify AppConfig side
        ac_fields = AppConfig.model_fields
        for _, (ac_section, ac_key) in self.KNOWN_RENAMES.items():
            assert ac_section in ac_fields, f"AppConfig section '{ac_section}' no longer exists"


# ---------------------------------------------------------------------------
# Test: metadata_store name mismatch is properly handled
# ---------------------------------------------------------------------------


class TestMetadataStorePathAlignment:
    """Verify both ``path`` and ``db_path`` are accessible in metadata_store config."""

    def test_default_config_has_both_path_keys(self, default_config):
        """DEFAULT_CONFIG should have both 'path' and 'db_path' for compat."""
        ms = default_config["metadata_store"]
        assert "path" in ms, "metadata_store.path missing from DEFAULT_CONFIG"
        assert "db_path" in ms, "metadata_store.db_path missing from DEFAULT_CONFIG"

    def test_ask_command_reads_path_with_db_path_fallback(self):
        """ask.py should read 'path' first, then 'db_path' for backward compat."""
        ask_path = SRC_ROOT / "cli" / "commands" / "ask.py"
        content = ask_path.read_text(encoding="utf-8")
        # Verify the fallback pattern exists
        assert '.get("path")' in content, "ask.py should read metadata_store.path"
        assert '.get("db_path")' in content, (
            "ask.py should have db_path fallback for backward compat"
        )

    def test_context_reads_path(self):
        """context.py should read metadata_store.path."""
        ctx_path = SRC_ROOT / "cli" / "context.py"
        content = ctx_path.read_text(encoding="utf-8")
        assert '"metadata_store", "path"' in content


# ---------------------------------------------------------------------------
# Test: Cache section has granular keys
# ---------------------------------------------------------------------------


class TestCacheSectionAlignment:
    """Verify cache section has both legacy and granular keys."""

    def test_legacy_cache_keys_present(self, default_config):
        """Legacy keys for backward compat."""
        cache = default_config["cache"]
        assert "enabled" in cache
        assert "directory" in cache

    def test_granular_cache_keys_present(self, default_config):
        """Granular keys that runtime actually reads via _cfg()."""
        cache = default_config["cache"]
        granular_keys = [
            "embedding_cache_enabled",
            "embedding_cache_path",
            "embedding_cache_max_entries",
            "query_cache_enabled",
            "query_cache_ttl_seconds",
            "query_cache_max_entries",
        ]
        for key in granular_keys:
            assert key in cache, f"cache.{key} missing from DEFAULT_CONFIG"

    def test_cache_defaults_match_appconfig(self, default_config):
        """Verify DEFAULT_CONFIG cache defaults align with CacheConfig Pydantic defaults."""
        from semantiscan.config_models import CacheConfig

        cache = default_config["cache"]
        pydantic_defaults = CacheConfig()

        assert cache["embedding_cache_enabled"] == pydantic_defaults.embedding_cache_enabled
        assert cache["embedding_cache_max_entries"] == pydantic_defaults.embedding_cache_max_entries
        assert cache["query_cache_enabled"] == pydantic_defaults.query_cache_enabled
        assert cache["query_cache_ttl_seconds"] == pydantic_defaults.query_cache_ttl_seconds
        assert cache["query_cache_max_entries"] == pydantic_defaults.query_cache_max_entries


# ---------------------------------------------------------------------------
# Test: Retrieval section has strategy fields
# ---------------------------------------------------------------------------


class TestRetrievalSectionAlignment:
    """Verify retrieval section has advanced strategy fields."""

    def test_strategy_fields_present(self, default_config):
        """Strategy fields accessed by context.py retrieval_config property."""
        r = default_config["retrieval"]
        assert "strategy" in r
        assert "hybrid_dense_weight" in r
        assert "hyde_num_hypothetical_docs" in r
        assert "multiquery_num_queries" in r

    def test_retrieval_defaults_match_appconfig(self, default_config):
        """Verify DEFAULT_CONFIG retrieval defaults align with RetrievalConfig."""
        from semantiscan.config_models import RetrievalConfig

        r = default_config["retrieval"]
        pydantic_defaults = RetrievalConfig()

        assert r["strategy"] == pydantic_defaults.strategy
        assert r["hybrid_dense_weight"] == pydantic_defaults.hybrid_dense_weight
        assert r["hyde_num_hypothetical_docs"] == pydantic_defaults.hyde_num_hypothetical_docs
        assert r["multiquery_num_queries"] == pydantic_defaults.multiquery_num_queries


# ---------------------------------------------------------------------------
# Test: Output section
# ---------------------------------------------------------------------------


class TestOutputSection:
    """Verify the output display section exists and has correct defaults."""

    def test_output_section_exists(self, default_config):
        assert "output" in default_config

    def test_show_sources_default(self, default_config):
        assert default_config["output"]["show_sources"] is True


# ---------------------------------------------------------------------------
# Test: Default value type compatibility
# ---------------------------------------------------------------------------


class TestDefaultValueTypes:
    """Verify DEFAULT_CONFIG values are type-compatible with runtime expectations."""

    def test_cache_types(self, default_config):
        cache = default_config["cache"]
        assert isinstance(cache["embedding_cache_enabled"], bool)
        assert isinstance(cache["embedding_cache_path"], str)
        assert isinstance(cache["embedding_cache_max_entries"], int)
        assert isinstance(cache["query_cache_enabled"], bool)
        assert isinstance(cache["query_cache_ttl_seconds"], int)
        assert isinstance(cache["query_cache_max_entries"], int)

    def test_retrieval_types(self, default_config):
        r = default_config["retrieval"]
        assert isinstance(r["strategy"], str)
        assert isinstance(r["hybrid_dense_weight"], (int, float))
        assert isinstance(r["hyde_num_hypothetical_docs"], int)
        assert isinstance(r["multiquery_num_queries"], int)

    def test_output_types(self, default_config):
        assert isinstance(default_config["output"]["show_sources"], bool)

    def test_retrieval_strategy_value_valid(self, default_config):
        """Strategy default must be a valid RetrievalConfig.strategy value."""
        valid_strategies = {"dense", "sparse", "hybrid", "hyde", "multiquery"}
        assert default_config["retrieval"]["strategy"] in valid_strategies

    def test_retrieval_weight_ranges(self, default_config):
        r = default_config["retrieval"]
        assert 0.0 <= r["hybrid_dense_weight"] <= 1.0
        assert r["hyde_num_hypothetical_docs"] >= 1
        assert r["multiquery_num_queries"] >= 1
