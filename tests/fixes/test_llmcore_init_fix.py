# tests/fixes/test_llmcore_init_fix.py
"""
Tests verifying that GlobalContext._init_llmcore() correctly uses
LLMCore.create() async factory instead of the broken LLMCore(config_path=...).

Validates fix for: 'LLMCore.__init__() got an unexpected keyword argument config_path'
"""

import asyncio
import os
import sys
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from semantiscan.cli.context import GlobalContext


def _make_ctx(**kwargs) -> GlobalContext:
    """Create a GlobalContext with a mocked console so Rich is not required."""
    ctx = GlobalContext(**kwargs)
    ctx._console = MagicMock()  # bypass lazy Rich Console creation
    return ctx


class TestLLMCoreInitFix:
    """Verify GlobalContext uses LLMCore.create() async factory."""

    def test_init_uses_create_factory(self):
        """_init_llmcore should call LLMCore.create(), not LLMCore(...)."""
        mock_instance = MagicMock()
        mock_create = AsyncMock(return_value=mock_instance)

        with patch.dict("sys.modules", {"llmcore": MagicMock()}):
            mock_llmcore_module = sys.modules["llmcore"]
            mock_llmcore_module.LLMCore = MagicMock()
            mock_llmcore_module.LLMCore.create = mock_create

            ctx = _make_ctx(config_path="/some/config.toml", quiet=True)
            result = ctx._init_llmcore()

            mock_create.assert_called_once()
            call_kwargs = mock_create.call_args.kwargs
            assert call_kwargs.get("config_file_path") == "/some/config.toml"

    def test_init_passes_provider_override_as_config(self):
        """Provider/model overrides should be passed via config_overrides."""
        mock_instance = MagicMock()
        mock_create = AsyncMock(return_value=mock_instance)

        with patch.dict("sys.modules", {"llmcore": MagicMock()}):
            mock_llmcore_module = sys.modules["llmcore"]
            mock_llmcore_module.LLMCore = MagicMock()
            mock_llmcore_module.LLMCore.create = mock_create

            ctx = _make_ctx(
                config_path="/conf.toml",
                provider_override="deepseek",
                model_override="deepseek-chat",
                quiet=True,
            )
            result = ctx._init_llmcore()

            mock_create.assert_called_once()
            call_kwargs = mock_create.call_args.kwargs
            overrides = call_kwargs.get("config_overrides", {})
            assert overrides.get("llmcore.default_provider") == "deepseek"
            assert overrides.get("llmcore.default_model") == "deepseek-chat"

    def test_init_returns_none_on_import_error(self):
        """Missing llmcore should return None gracefully."""
        saved = sys.modules.pop("llmcore", None)
        try:
            real_import = (
                __builtins__["__import__"]
                if isinstance(__builtins__, dict)
                else __builtins__.__import__
            )

            def _failing_import(name, *args, **kwargs):
                if name == "llmcore":
                    raise ImportError("no llmcore")
                return real_import(name, *args, **kwargs)

            with patch("builtins.__import__", side_effect=_failing_import):
                ctx = _make_ctx(quiet=True)
                result = ctx._init_llmcore()
                assert result is None
        finally:
            if saved is not None:
                sys.modules["llmcore"] = saved

    def test_init_returns_none_on_create_failure(self):
        """LLMCore.create() failure should return None, not crash."""
        mock_create = AsyncMock(side_effect=RuntimeError("DB connection failed"))

        with patch.dict("sys.modules", {"llmcore": MagicMock()}):
            mock_llmcore_module = sys.modules["llmcore"]
            mock_llmcore_module.LLMCore = MagicMock()
            mock_llmcore_module.LLMCore.create = mock_create

            ctx = _make_ctx(quiet=True)
            result = ctx._init_llmcore()
            assert result is None

    def test_init_works_inside_running_event_loop(self):
        """_init_llmcore should work when called from within asyncio.run()."""
        mock_instance = MagicMock()
        mock_create = AsyncMock(return_value=mock_instance)

        async def _test():
            with patch.dict("sys.modules", {"llmcore": MagicMock()}):
                mock_llmcore_module = sys.modules["llmcore"]
                mock_llmcore_module.LLMCore = MagicMock()
                mock_llmcore_module.LLMCore.create = mock_create

                ctx = _make_ctx(config_path="/test.toml", quiet=True)
                result = ctx._init_llmcore()
                assert result is not None
                mock_create.assert_called_once()

        asyncio.run(_test())

    def test_no_overrides_passes_none(self):
        """Without provider/model overrides, config_overrides should be None."""
        mock_instance = MagicMock()
        mock_create = AsyncMock(return_value=mock_instance)

        with patch.dict("sys.modules", {"llmcore": MagicMock()}):
            mock_llmcore_module = sys.modules["llmcore"]
            mock_llmcore_module.LLMCore = MagicMock()
            mock_llmcore_module.LLMCore.create = mock_create

            ctx = _make_ctx(quiet=True)
            ctx._init_llmcore()

            call_kwargs = mock_create.call_args.kwargs
            assert call_kwargs.get("config_overrides") is None

    def test_config_file_path_not_config_path(self):
        """Verify the parameter name is config_file_path, not config_path."""
        mock_instance = MagicMock()
        mock_create = AsyncMock(return_value=mock_instance)

        with patch.dict("sys.modules", {"llmcore": MagicMock()}):
            mock_llmcore_module = sys.modules["llmcore"]
            mock_llmcore_module.LLMCore = MagicMock()
            mock_llmcore_module.LLMCore.create = mock_create

            ctx = _make_ctx(config_path="/my/config.toml", quiet=True)
            ctx._init_llmcore()

            call_kwargs = mock_create.call_args.kwargs
            assert "config_file_path" in call_kwargs
            assert "config_path" not in call_kwargs


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
