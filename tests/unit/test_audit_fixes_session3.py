# tests/unit/test_audit_fixes_session3.py
"""Tests for audit fix session 3.

Covers:
    V-CFG-12: MCP transport/port validation
    P2-14: Feature flags (enabled defaults)
    P2-1: CLI exit code mapping wiring
    P2-15: Pagination wiring in MCP retrieval
    P1-12: v1_to_v2 rollback exports
    P1-6: __version__ fallback
    P2-2: Legacy typing imports removed
"""

from __future__ import annotations

import pytest

# =========================================================================
# V-CFG-12: MCP SSE port validation
# =========================================================================


class TestMCPConfigValidation:
    """MCP transport and port field validation."""

    def test_valid_stdio_transport(self) -> None:
        from semantiscan.config_models import MCPConfig

        cfg = MCPConfig(transport="stdio")
        assert cfg.transport == "stdio"

    def test_valid_sse_transport(self) -> None:
        from semantiscan.config_models import MCPConfig

        cfg = MCPConfig(transport="sse")
        assert cfg.transport == "sse"

    def test_invalid_transport_raises(self) -> None:
        from semantiscan.config_models import MCPConfig

        with pytest.raises(ValueError, match="MCP transport must be one of"):
            MCPConfig(transport="websocket")

    def test_valid_port_range_min(self) -> None:
        from semantiscan.config_models import MCPConfig

        cfg = MCPConfig(port=1)
        assert cfg.port == 1

    def test_valid_port_range_max(self) -> None:
        from semantiscan.config_models import MCPConfig

        cfg = MCPConfig(port=65535)
        assert cfg.port == 65535

    def test_port_zero_raises(self) -> None:
        from semantiscan.config_models import MCPConfig

        with pytest.raises(ValueError, match="MCP SSE port must be"):
            MCPConfig(port=0)

    def test_port_too_high_raises(self) -> None:
        from semantiscan.config_models import MCPConfig

        with pytest.raises(ValueError, match="MCP SSE port must be"):
            MCPConfig(port=70000)

    def test_negative_port_raises(self) -> None:
        from semantiscan.config_models import MCPConfig

        with pytest.raises(ValueError, match="MCP SSE port must be"):
            MCPConfig(port=-1)

    def test_default_values_valid(self) -> None:
        from semantiscan.config_models import MCPConfig

        cfg = MCPConfig()
        assert cfg.transport == "stdio"
        assert cfg.port == 8765
        assert cfg.enabled is False


# =========================================================================
# P2-14: Feature flags
# =========================================================================


class TestFeatureFlags:
    """Verify feature flags have correct defaults per §195.2."""

    def test_sota_disabled_by_default(self) -> None:
        from semantiscan.config_models import SOTAPipelineConfig

        cfg = SOTAPipelineConfig()
        assert cfg.enabled is False

    def test_enrichment_enabled_by_default(self) -> None:
        from semantiscan.config_models import EnrichmentAppConfig

        cfg = EnrichmentAppConfig()
        assert cfg.enabled is True

    def test_mcp_disabled_by_default(self) -> None:
        from semantiscan.config_models import MCPConfig

        cfg = MCPConfig()
        assert cfg.enabled is False

    def test_graph_disabled_by_default(self) -> None:
        from semantiscan.config_models import GraphConfig

        cfg = GraphConfig()
        assert cfg.enabled is False

    def test_memory_disabled_by_default(self) -> None:
        from semantiscan.config_models import MemoryConfig

        cfg = MemoryConfig()
        assert cfg.enabled is False

    def test_sota_has_sub_flags(self) -> None:
        from semantiscan.config_models import SOTAPipelineConfig

        cfg = SOTAPipelineConfig()
        assert cfg.temporal_enabled is True
        assert cfg.auth_enabled is True
        assert cfg.rerank is False

    def test_default_config_has_sota_enabled_key(self) -> None:
        from semantiscan.config.loader import DEFAULT_CONFIG

        assert "sota" in DEFAULT_CONFIG
        assert "enabled" in DEFAULT_CONFIG["sota"]
        assert DEFAULT_CONFIG["sota"]["enabled"] is False


# =========================================================================
# P2-1: CLI exit code mapping
# =========================================================================


class TestCLIExitCodeMapping:
    """Verify exit_code_for_exception produces correct codes."""

    def test_configuration_error_code_3(self) -> None:
        from semantiscan.cli.error_handler import exit_code_for_exception
        from semantiscan.exceptions import ConfigurationError

        assert exit_code_for_exception(ConfigurationError("bad config")) == 3

    def test_storage_error_code_4(self) -> None:
        from semantiscan.cli.error_handler import exit_code_for_exception
        from semantiscan.exceptions import StorageError

        assert exit_code_for_exception(StorageError("disk full")) == 4

    def test_collection_not_found_inherits_storage_code(self) -> None:
        from semantiscan.cli.error_handler import exit_code_for_exception
        from semantiscan.exceptions import CollectionNotFoundError

        assert exit_code_for_exception(CollectionNotFoundError("test")) == 4

    def test_retrieval_error_code_5(self) -> None:
        from semantiscan.cli.error_handler import exit_code_for_exception
        from semantiscan.exceptions import RetrievalError

        assert exit_code_for_exception(RetrievalError("fail")) == 5

    def test_indexing_error_code_6(self) -> None:
        from semantiscan.cli.error_handler import exit_code_for_exception
        from semantiscan.exceptions import IndexingError

        assert exit_code_for_exception(IndexingError("fail")) == 6

    def test_git_ingestion_error_code_6(self) -> None:
        from semantiscan.cli.error_handler import exit_code_for_exception
        from semantiscan.exceptions import GitIngestionError

        assert exit_code_for_exception(GitIngestionError("fail")) == 6

    def test_llm_error_code_7(self) -> None:
        from semantiscan.cli.error_handler import exit_code_for_exception
        from semantiscan.exceptions import LLMError

        assert exit_code_for_exception(LLMError("fail")) == 7

    def test_embedding_error_code_7(self) -> None:
        from semantiscan.cli.error_handler import exit_code_for_exception
        from semantiscan.exceptions import EmbeddingError

        assert exit_code_for_exception(EmbeddingError("fail")) == 7

    def test_metadatastore_error_code_8(self) -> None:
        from semantiscan.cli.error_handler import exit_code_for_exception
        from semantiscan.exceptions import MetadataStoreError

        assert exit_code_for_exception(MetadataStoreError("fail")) == 8

    def test_entity_not_found_inherits_metastore_code(self) -> None:
        from semantiscan.cli.error_handler import exit_code_for_exception
        from semantiscan.exceptions import EntityNotFoundError

        assert exit_code_for_exception(EntityNotFoundError("e1")) == 8

    def test_memory_error_code_9(self) -> None:
        from semantiscan.cli.error_handler import exit_code_for_exception
        from semantiscan.exceptions import CognitiveMemoryError

        assert exit_code_for_exception(CognitiveMemoryError("fail")) == 9

    def test_mcp_error_code_10(self) -> None:
        from semantiscan.cli.error_handler import exit_code_for_exception
        from semantiscan.exceptions import MCPError

        assert exit_code_for_exception(MCPError("fail")) == 10

    def test_generic_semantiscan_error_code_1(self) -> None:
        from semantiscan.cli.error_handler import exit_code_for_exception
        from semantiscan.exceptions import SemantiscanError

        assert exit_code_for_exception(SemantiscanError("general")) == 1

    def test_keyboard_interrupt_code_130(self) -> None:
        from semantiscan.cli.error_handler import exit_code_for_exception

        assert exit_code_for_exception(KeyboardInterrupt()) == 130

    def test_unhandled_exception_code_1(self) -> None:
        from semantiscan.cli.error_handler import exit_code_for_exception

        assert exit_code_for_exception(RuntimeError("oops")) == 1

    def test_handle_cli_exception_returns_code(self) -> None:
        from semantiscan.cli.error_handler import handle_cli_exception
        from semantiscan.exceptions import StorageError

        code = handle_cli_exception(StorageError("disk full"))
        assert code == 4

    def test_handle_cli_exception_keyboard_interrupt(self) -> None:
        from semantiscan.cli.error_handler import handle_cli_exception

        code = handle_cli_exception(KeyboardInterrupt())
        assert code == 130


# =========================================================================
# P2-15: Pagination
# =========================================================================


class TestPaginationModule:
    """Test pagination utility functions."""

    def test_paginate_basic(self) -> None:
        from semantiscan.mcp_server.pagination import paginate

        items = list(range(25))
        result = paginate(items, page_size=10)
        assert len(result["items"]) == 10
        assert result["total"] == 25
        assert result["next_cursor"] is not None

    def test_paginate_with_cursor(self) -> None:
        from semantiscan.mcp_server.pagination import encode_cursor, paginate

        items = list(range(25))
        cursor = encode_cursor(10)
        result = paginate(items, page_size=10, cursor=cursor)
        assert result["items"] == list(range(10, 20))
        assert result["next_cursor"] is not None

    def test_paginate_last_page(self) -> None:
        from semantiscan.mcp_server.pagination import encode_cursor, paginate

        items = list(range(25))
        cursor = encode_cursor(20)
        result = paginate(items, page_size=10, cursor=cursor)
        assert result["items"] == list(range(20, 25))
        assert result["next_cursor"] is None

    def test_paginate_empty(self) -> None:
        from semantiscan.mcp_server.pagination import paginate

        result = paginate([], page_size=10)
        assert result["items"] == []
        assert result["total"] == 0
        assert result["next_cursor"] is None

    def test_encode_decode_cursor_round_trip(self) -> None:
        from semantiscan.mcp_server.pagination import decode_cursor, encode_cursor

        for offset in [0, 10, 100, 999]:
            assert decode_cursor(encode_cursor(offset)) == offset

    def test_decode_invalid_cursor_returns_zero(self) -> None:
        from semantiscan.mcp_server.pagination import decode_cursor

        assert decode_cursor("not-a-cursor") == 0
        assert decode_cursor("") == 0


# =========================================================================
# P1-12: v1_to_v2 rollback exports
# =========================================================================


class TestV1ToV2RollbackExports:
    """Verify rollback function and DOWN scripts are exported."""

    def test_rollback_function_importable(self) -> None:
        from semantiscan.metastore.migrations.v1_to_v2 import rollback_v2_to_v1

        assert callable(rollback_v2_to_v1)

    def test_sqlite_down_script_exists(self) -> None:
        from semantiscan.metastore.migrations.v1_to_v2 import SQLITE_DOWN

        assert "DELETE FROM meta_facts" in SQLITE_DOWN
        assert "DELETE FROM meta_entities" in SQLITE_DOWN
        assert "legacy" in SQLITE_DOWN

    def test_postgres_down_script_exists(self) -> None:
        from semantiscan.metastore.migrations.v1_to_v2 import POSTGRES_DOWN

        assert "DELETE FROM meta_facts" in POSTGRES_DOWN
        assert "DELETE FROM meta_entities" in POSTGRES_DOWN
        assert "legacy" in POSTGRES_DOWN

    def test_down_scripts_clean_migration_runs(self) -> None:
        from semantiscan.metastore.migrations.v1_to_v2 import SQLITE_DOWN

        assert "v1_to_v2_migration" in SQLITE_DOWN


# =========================================================================
# P1-6: __version__ fallback
# =========================================================================


class TestVersionFallback:
    """Verify __version__ fallback matches pyproject.toml."""

    def test_version_not_stale(self) -> None:
        """The fallback version should match pyproject.toml."""
        import tomllib
        from pathlib import Path

        pyproject = Path("pyproject.toml")
        if pyproject.exists():
            with open(pyproject, "rb") as f:
                data = tomllib.load(f)
            toml_version = data["project"]["version"]

            # Read the fallback from __init__.py source
            init_path = Path("semantiscan/__init__.py")
            content = init_path.read_text()
            # The fallback is in an except block like:
            # __version__ = "X.Y.Z"
            import re

            match = re.search(r'__version__\s*=\s*"([^"]+)"', content)
            assert match, "Could not find fallback __version__ in __init__.py"
            fallback = match.group(1)
            assert fallback == toml_version, (
                f"Fallback version {fallback!r} != pyproject.toml {toml_version!r}"
            )


# =========================================================================
# P2-2: Legacy typing imports removed
# =========================================================================


class TestLegacyTypingImportsRemoved:
    """Verify legacy typing imports are cleaned up in __init__.py files."""

    @pytest.mark.parametrize(
        "module_path",
        [
            "semantiscan/__init__.py",
            "semantiscan/models/__init__.py",
            "semantiscan/chunking/__init__.py",
            "semantiscan/adapters/__init__.py",
        ],
    )
    def test_no_legacy_typing_imports(self, module_path: str) -> None:
        from pathlib import Path

        content = Path(module_path).read_text()
        assert "from typing import List" not in content, (
            f"{module_path} still has legacy List import"
        )
        assert "from typing import Dict" not in content, (
            f"{module_path} still has legacy Dict import"
        )
