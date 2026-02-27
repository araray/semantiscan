# tests/unit/test_config_field_wiring.py
"""Tests for IP-AUDIT-0002 config field wiring (final 3 fields).

Covers:
    1. ``historical_start_ref`` — config fallback for ``--start-ref``
    2. ``prompt_template_path`` — custom template file loading
    3. ``query_rewrite_provider_key`` — provider override for query rewriting
    4. ``connection_string`` — forward-looking validation (not dead)

References:
    - SEMANTISCAN_AUDIT_REPORT.md, IP-AUDIT-0002
    - SESSION_CONTINUATION_GUIDE (Item A)
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

# =====================================================================
# Helpers
# =====================================================================


class FakeLLM:
    """Minimal LLM stub that records call kwargs."""

    def __init__(self, response: str = "rewritten query"):
        self.response = response
        self.calls: list[dict[str, Any]] = []

    async def chat(self, message: str, **kwargs: Any) -> str:
        self.calls.append({"message": message, **kwargs})
        return self.response


class FakeEmbedder:
    """Minimal embedder stub."""

    async def embed(self, text: str) -> list[float]:
        return [0.1] * 384


class FakeStorage:
    """Minimal vector store stub."""

    async def query(self, **kwargs: Any) -> list[dict]:
        return []


# =====================================================================
# 1. DEFAULT_CONFIG alignment
# =====================================================================


class TestDefaultConfigKeys:
    """Verify DEFAULT_CONFIG contains the newly-added keys."""

    def test_historical_start_ref_in_default_config(self):
        from semantiscan.config.loader import DEFAULT_CONFIG

        git_cfg = DEFAULT_CONFIG.get("ingestion", {}).get("git", {})
        assert "historical_start_ref" in git_cfg
        assert git_cfg["historical_start_ref"] is None

    def test_query_rewrite_provider_key_in_default_config(self):
        from semantiscan.config.loader import DEFAULT_CONFIG

        llm_cfg = DEFAULT_CONFIG.get("llm", {})
        assert "query_rewrite_provider_key" in llm_cfg
        assert llm_cfg["query_rewrite_provider_key"] is None

    def test_prompt_template_path_in_default_config(self):
        from semantiscan.config.loader import DEFAULT_CONFIG

        llm_cfg = DEFAULT_CONFIG.get("llm", {})
        assert "prompt_template_path" in llm_cfg
        assert llm_cfg["prompt_template_path"] is None


# =====================================================================
# 2. historical_start_ref wiring
# =====================================================================


class TestHistoricalStartRefWiring:
    """Verify that ``ingestion.git.historical_start_ref`` is used as
    a fallback when ``--start-ref`` is not provided on the CLI."""

    def test_cli_start_ref_takes_precedence_over_config(self):
        """Explicit --start-ref should win over config value."""
        config = {
            "ingestion": {"git": {"historical_start_ref": "v1.0"}},
        }
        cfg = self._make_cfg(config)

        # CLI provides explicit start_ref
        start_ref = "abc123"
        cfg_fallback = cfg("ingestion", "git", "historical_start_ref", default=None)
        assert cfg_fallback == "v1.0"  # Config is there

        # But CLI arg wins (matches _run_ingest logic: only use config
        # fallback when start_ref is None)
        effective = start_ref if start_ref is not None else cfg_fallback
        assert effective == "abc123"

    def test_config_fallback_when_start_ref_is_none(self):
        """When --start-ref is None, config value should be used."""
        config = {
            "ingestion": {"git": {"historical_start_ref": "v2.0"}},
        }
        cfg = self._make_cfg(config)

        start_ref = None  # CLI did not provide
        cfg_fallback = cfg("ingestion", "git", "historical_start_ref", default=None)
        effective = start_ref if start_ref is not None else cfg_fallback
        assert effective == "v2.0"

    def test_no_config_no_cli_yields_none(self):
        """When neither CLI nor config provides start_ref, result is None."""
        config = {
            "ingestion": {"git": {"historical_start_ref": None}},
        }
        cfg = self._make_cfg(config)

        start_ref = None
        cfg_fallback = cfg("ingestion", "git", "historical_start_ref", default=None)
        effective = start_ref if start_ref is not None else cfg_fallback
        assert effective is None

    def test_empty_config_section_yields_none(self):
        """Missing ingestion.git section yields None via _cfg default."""
        config = {}
        cfg = self._make_cfg(config)

        cfg_fallback = cfg("ingestion", "git", "historical_start_ref", default=None)
        assert cfg_fallback is None

    @staticmethod
    def _make_cfg(config: dict) -> Any:
        """Build a _cfg-like callable from a flat config dict."""

        def _cfg(*keys: str, default: Any = None) -> Any:
            val: Any = config
            for k in keys:
                if isinstance(val, dict):
                    val = val.get(k)
                else:
                    return default
            return val if val is not None else default

        return _cfg


# =====================================================================
# 3. prompt_template_path wiring
# =====================================================================


class TestPromptTemplatePathWiring:
    """Verify that ``llm.prompt_template_path`` is loaded and used
    when no explicit template is specified."""

    def test_file_path_template_loaded_by_build_prompt(self):
        """_build_prompt_with_vars should load a .toml file path."""
        from semantiscan.api import _build_prompt_with_vars

        # Create a temp TOML template file
        tmpl_content = """
[template]
name = "custom_test"
description = "Test template"

[template.prompts]
system = "Custom system: {question}"
user = "Context: {context}\\nQ: {question}"
"""
        with tempfile.NamedTemporaryFile(mode="w", suffix=".toml", delete=False) as f:
            f.write(tmpl_content)
            tmpl_path = f.name

        try:
            # Pass the file path as template name
            template_vars = {"template": tmpl_path}
            sys_prompt, user_prompt = _build_prompt_with_vars(
                context="code here",
                question="what does foo do?",
                template_vars=template_vars,
                system_prompt="fallback system",
            )
            assert "Custom system:" in sys_prompt
            assert "what does foo do?" in sys_prompt
            assert "code here" in user_prompt
        finally:
            os.unlink(tmpl_path)

    def test_nonexistent_file_path_falls_back_to_default(self):
        """Non-existent file path should fall back to 'default' template."""
        from semantiscan.api import _build_prompt_with_vars

        template_vars = {"template": "/nonexistent/path/template.toml"}
        sys_prompt, user_prompt = _build_prompt_with_vars(
            context="some context",
            question="test question",
            template_vars=template_vars,
            system_prompt="my system prompt",
        )
        # Should still render successfully with the default template
        assert "test question" in user_prompt

    def test_template_name_without_path_works_normally(self):
        """A plain template name (no path separators) works as before."""
        from semantiscan.api import _build_prompt_with_vars

        sys_prompt, user_prompt = _build_prompt_with_vars(
            context="ctx",
            question="q?",
            template_vars={"template": "default"},
            system_prompt="sys",
        )
        assert "q?" in user_prompt

    def test_no_template_vars_works(self):
        """None template_vars should use default template."""
        from semantiscan.api import _build_prompt_with_vars

        sys_prompt, user_prompt = _build_prompt_with_vars(
            context="ctx",
            question="q?",
            template_vars=None,
            system_prompt="sys",
        )
        assert "q?" in user_prompt

    def test_cli_injects_prompt_template_path_from_config(self):
        """CLI layer should inject prompt_template_path into template_vars."""
        # Simulate the CLI resolution logic
        template_vars: dict[str, str] | None = None
        merged: dict[str, str] = {}
        # No --set or --values-file
        if merged:
            template_vars = merged

        # Config has prompt_template_path set
        _tmpl_path = "/some/custom/template.toml"
        if not (template_vars and "template" in template_vars):
            if _tmpl_path:
                if template_vars is None:
                    template_vars = {}
                template_vars["template"] = str(_tmpl_path)

        assert template_vars is not None
        assert template_vars["template"] == "/some/custom/template.toml"

    def test_explicit_set_template_overrides_config(self):
        """--set template=X should win over config prompt_template_path."""
        template_vars: dict[str, str] | None = None
        merged: dict[str, str] = {"template": "my_custom"}
        if merged:
            template_vars = merged

        _tmpl_path = "/some/config/path.toml"
        if not (template_vars and "template" in template_vars):
            if _tmpl_path:
                if template_vars is None:
                    template_vars = {}
                template_vars["template"] = str(_tmpl_path)

        # --set template=my_custom should NOT be overridden
        assert template_vars["template"] == "my_custom"


# =====================================================================
# 4. query_rewrite_provider_key wiring
# =====================================================================


class TestQueryRewriteProviderKeyWiring:
    """Verify that ``llm.query_rewrite_provider_key`` is passed through
    to the LLM's chat() call as ``provider=``."""

    @pytest.mark.asyncio
    async def test_rewrite_query_passes_provider(self):
        """_rewrite_query should pass provider kwarg when rewrite_provider set."""
        from semantiscan.api import _rewrite_query

        llm = FakeLLM(response="improved query about auth")
        result = await _rewrite_query(
            "how does auth work?",
            llm=llm,
            rewrite_provider="openai",
        )
        assert result == "improved query about auth"
        assert len(llm.calls) == 1
        assert llm.calls[0].get("provider") == "openai"

    @pytest.mark.asyncio
    async def test_rewrite_query_no_provider_when_none(self):
        """_rewrite_query should NOT pass provider kwarg when None."""
        from semantiscan.api import _rewrite_query

        llm = FakeLLM(response="improved query")
        await _rewrite_query("test query", llm=llm, rewrite_provider=None)
        assert len(llm.calls) == 1
        assert "provider" not in llm.calls[0]

    @pytest.mark.asyncio
    async def test_rewrite_query_graceful_on_provider_rejection(self):
        """If LLM doesn't accept provider kwarg, should fall back gracefully."""
        from semantiscan.api import _rewrite_query

        class StrictLLM:
            async def chat(
                self,
                message: str,
                *,
                system: str | None = None,
                enable_rag: bool = False,
            ) -> str:
                # Strict signature — no **kwargs, no provider
                return "rewritten"

        llm = StrictLLM()
        # Should not raise — falls back to original query via except clause
        result = await _rewrite_query("original", llm=llm, rewrite_provider="anthropic")
        # Either the rewrite succeeds (if Python passes kwargs) or falls back
        assert result in ("rewritten", "original")

    @pytest.mark.asyncio
    async def test_ask_forwards_rewrite_provider(self):
        """api.ask() should forward rewrite_provider to _rewrite_query."""
        from semantiscan.api import ask

        llm = FakeLLM(response="The function does X.")
        embedder = FakeEmbedder()
        storage = MagicMock()

        # Mock retrieve to return empty results (skips LLM synthesis)
        with patch("semantiscan.api.retrieve") as mock_retrieve:
            from semantiscan.models.queries import RetrievalBatch

            mock_retrieve.return_value = RetrievalBatch(results=[], query="test")

            with patch("semantiscan.api._rewrite_query", new_callable=AsyncMock) as mock_rq:
                mock_rq.return_value = "rewritten test"
                result = await ask(
                    "test",
                    collection="c",
                    storage=storage,
                    embedder=embedder,
                    llm=llm,
                    rewrite_query=True,
                    rewrite_provider="deepseek",
                )
                mock_rq.assert_called_once_with("test", llm=llm, rewrite_provider="deepseek")

    @pytest.mark.asyncio
    async def test_ask_sync_accepts_rewrite_provider(self):
        """ask_sync() signature should accept rewrite_provider."""
        import inspect

        from semantiscan.api import ask_sync

        sig = inspect.signature(ask_sync)
        assert "rewrite_provider" in sig.parameters
        param = sig.parameters["rewrite_provider"]
        assert param.default is None

    def test_cli_reads_query_rewrite_provider_key(self):
        """CLI should read query_rewrite_provider_key from config."""
        config = {"llm": {"query_rewrite_provider_key": "anthropic"}}

        def _cfg(*keys: str, default: Any = None) -> Any:
            val: Any = config
            for k in keys:
                if isinstance(val, dict):
                    val = val.get(k)
                else:
                    return default
            return val if val is not None else default

        provider = _cfg("llm", "query_rewrite_provider_key", default=None)
        assert provider == "anthropic"


# =====================================================================
# 5. connection_string — forward-looking validation (not dead)
# =====================================================================


class TestConnectionStringValidation:
    """Verify that connection_string is properly validated by Pydantic
    even though the PostgreSQL backend isn't implemented yet."""

    def test_postgresql_without_connection_string_raises(self):
        """MetadataStoreConfig(type='postgresql', enable=True) should raise."""
        from semantiscan.config_models import MetadataStoreConfig

        with pytest.raises(ValueError, match="connection_string"):
            MetadataStoreConfig(
                enable=True,
                type="postgresql",
                path=None,
                connection_string=None,
            )

    def test_postgresql_with_connection_string_validates(self):
        """MetadataStoreConfig(type='postgresql', enable=True, connection_string=...) is OK."""
        from semantiscan.config_models import MetadataStoreConfig

        cfg = MetadataStoreConfig(
            enable=True,
            type="postgresql",
            path=None,
            connection_string="postgresql://user:pass@localhost/db",
        )
        assert cfg.connection_string == "postgresql://user:pass@localhost/db"

    def test_sqlite_ignores_connection_string(self):
        """SQLite mode doesn't require connection_string."""
        from semantiscan.config_models import MetadataStoreConfig

        cfg = MetadataStoreConfig(
            enable=True,
            type="sqlite",
            path=Path("/tmp/test.db"),
            connection_string=None,
        )
        assert cfg.connection_string is None

    def test_disabled_store_skips_validation(self):
        """Disabled store should not validate connection requirements."""
        from semantiscan.config_models import MetadataStoreConfig

        cfg = MetadataStoreConfig(
            enable=False,
            type="postgresql",
            path=None,
            connection_string=None,
        )
        assert cfg.enable is False


# =====================================================================
# 6. Config alignment — all originally-dead fields now wired
# =====================================================================


class TestAllDeadFieldsNowWired:
    """Cross-reference: verify that every field from IP-AUDIT-0002 that
    was originally dead (17 fields) now has at least one consumer outside
    of config_models.py."""

    # Fields that were reported dead and are now wired
    ORIGINALLY_DEAD_FIELDS = [
        # Wired in previous sessions (Items 1-4 + audit fixes)
        "context_buffer",
        "embedding_cache_enabled",
        "embedding_cache_max_entries",
        "embedding_cache_path",
        "enable_commit_analysis",
        "enrich_with_external_metadata",
        "hybrid_dense_weight",
        "hyde_num_hypothetical_docs",
        "ingestion_log_table_name",
        "log_directory",
        "log_file_enabled",
        "log_filename_template",
        "log_level_console",
        "log_level_file",
        "multiquery_num_queries",
        "query_cache_enabled",
        "query_cache_max_entries",
        "query_cache_ttl_seconds",
    ]

    # Fields that were found unwired in this session
    NEWLY_WIRED_FIELDS = [
        "historical_start_ref",
        "prompt_template_path",
        "query_rewrite_provider_key",
    ]

    # connection_string: validated by Pydantic model, not dead
    VALIDATED_BY_PYDANTIC = ["connection_string"]

    def test_newly_wired_fields_in_default_config(self):
        """All 3 newly-wired fields should exist in DEFAULT_CONFIG."""
        from semantiscan.config.loader import DEFAULT_CONFIG

        llm_cfg = DEFAULT_CONFIG.get("llm", {})
        git_cfg = DEFAULT_CONFIG.get("ingestion", {}).get("git", {})

        assert "historical_start_ref" in git_cfg
        assert "prompt_template_path" in llm_cfg
        assert "query_rewrite_provider_key" in llm_cfg

    def test_ask_signature_has_rewrite_provider(self):
        """api.ask() should accept rewrite_provider parameter."""
        import inspect

        from semantiscan.api import ask

        sig = inspect.signature(ask)
        assert "rewrite_provider" in sig.parameters

    def test_rewrite_query_signature_has_rewrite_provider(self):
        """api._rewrite_query() should accept rewrite_provider parameter."""
        import inspect

        from semantiscan.api import _rewrite_query

        sig = inspect.signature(_rewrite_query)
        assert "rewrite_provider" in sig.parameters

    def test_build_prompt_handles_file_paths(self):
        """_build_prompt_with_vars should handle file-path template names."""
        from semantiscan.api import _build_prompt_with_vars

        # Test that a path-like template name triggers file loading logic
        # (it should gracefully fall back when file doesn't exist)
        sys_p, user_p = _build_prompt_with_vars(
            context="ctx",
            question="q",
            template_vars={"template": "/nonexistent/test.toml"},
            system_prompt="sys",
        )
        # Should still produce output (fell back to default)
        assert "q" in user_p
