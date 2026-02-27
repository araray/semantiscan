# tests/unit/test_improvement_items.py
"""
Tests for the four improvement items implemented in this session:

  #1  LoggingConfig Pydantic wiring (5 dead fields)
  #2  IP-AUDIT-0005 get_documents fallback (get_document singular)
  #3  Token estimator upgrade (replace 4-chars/token heuristic)
  #4  max_context_tokens auto-detection from LLM context window

Each section tests both the happy path and key edge cases.
"""

from __future__ import annotations

import asyncio
import datetime
import json
import logging
import os
import tempfile
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

# ═══════════════════════════════════════════════════════════════════════════
# ITEM #1: LoggingConfig Pydantic Wiring
# ═══════════════════════════════════════════════════════════════════════════


class TestLoggingConfigWiring:
    """Verify LoggingConfig Pydantic fields are consumed by _configure_stdlib_logging."""

    def _make_ctx(self, *, config: dict, verbose: int = 0, quiet: bool = False):
        """Create a minimal GlobalContext-like object for testing."""
        from semantiscan.cli.context import GlobalContext

        ctx = GlobalContext(
            verbose=verbose,
            quiet=quiet,
        )
        ctx._config = config
        return ctx

    def test_log_level_console_wired(self):
        """log_level_console controls console handler level."""
        config = {
            "logging": {
                "log_level_console": "WARNING",
                "log_file_enabled": False,
            }
        }
        ctx = self._make_ctx(config=config)
        root = logging.getLogger()
        original_handlers = root.handlers[:]

        try:
            ctx._configure_stdlib_logging()

            # Find the new StreamHandler added
            new_handlers = [h for h in root.handlers if h not in original_handlers]
            stream_handlers = [
                h
                for h in new_handlers
                if isinstance(h, logging.StreamHandler) and not isinstance(h, logging.FileHandler)
            ]
            assert stream_handlers, "Should have added a console handler"
            assert stream_handlers[0].level == logging.WARNING
        finally:
            # Cleanup handlers
            for h in root.handlers[:]:
                if h not in original_handlers:
                    root.removeHandler(h)

    def test_log_level_console_cli_override(self):
        """CLI -vv overrides log_level_console."""
        config = {
            "logging": {
                "log_level_console": "WARNING",
                "log_file_enabled": False,
            }
        }
        ctx = self._make_ctx(config=config, verbose=2)
        root = logging.getLogger()
        original_handlers = root.handlers[:]

        try:
            ctx._configure_stdlib_logging()
            new_handlers = [h for h in root.handlers if h not in original_handlers]
            stream_handlers = [
                h
                for h in new_handlers
                if isinstance(h, logging.StreamHandler) and not isinstance(h, logging.FileHandler)
            ]
            assert stream_handlers, "Should have added a console handler"
            assert stream_handlers[0].level == logging.DEBUG
        finally:
            for h in root.handlers[:]:
                if h not in original_handlers:
                    root.removeHandler(h)

    def test_log_file_enabled_creates_handler(self):
        """log_file_enabled=True + log_directory + log_filename_template creates file handler."""
        with tempfile.TemporaryDirectory() as tmpdir:
            config = {
                "logging": {
                    "log_level_console": "INFO",
                    "log_file_enabled": True,
                    "log_directory": tmpdir,
                    "log_filename_template": "test_{timestamp:%Y%m%d}.log",
                    "log_level_file": "DEBUG",
                }
            }
            ctx = self._make_ctx(config=config)
            root = logging.getLogger()
            original_handlers = root.handlers[:]

            try:
                ctx._configure_stdlib_logging()
                new_handlers = [h for h in root.handlers if h not in original_handlers]
                file_handlers = [h for h in new_handlers if isinstance(h, logging.FileHandler)]
                assert file_handlers, "Should have created a file handler"

                # Verify the file was created in the right directory
                fh_path = file_handlers[0].baseFilename
                assert tmpdir in fh_path or os.path.dirname(fh_path) == tmpdir
                assert "test_" in os.path.basename(fh_path)
            finally:
                for h in root.handlers[:]:
                    if h not in original_handlers:
                        root.removeHandler(h)
                        if isinstance(h, logging.FileHandler):
                            h.close()

    def test_log_file_disabled_no_handler(self):
        """log_file_enabled=False skips file handler."""
        config = {
            "logging": {
                "log_level_console": "INFO",
                "log_file_enabled": False,
            }
        }
        ctx = self._make_ctx(config=config)
        root = logging.getLogger()
        original_handlers = root.handlers[:]

        try:
            ctx._configure_stdlib_logging()
            new_handlers = [h for h in root.handlers if h not in original_handlers]
            file_handlers = [h for h in new_handlers if isinstance(h, logging.FileHandler)]
            assert not file_handlers, "Should NOT create a file handler"
        finally:
            for h in root.handlers[:]:
                if h not in original_handlers:
                    root.removeHandler(h)

    def test_log_level_file_controls_handler_level(self):
        """log_level_file sets the file handler's level."""
        with tempfile.TemporaryDirectory() as tmpdir:
            config = {
                "logging": {
                    "log_level_console": "INFO",
                    "log_file_enabled": True,
                    "log_directory": tmpdir,
                    "log_filename_template": "test.log",
                    "log_level_file": "ERROR",
                }
            }
            ctx = self._make_ctx(config=config)
            root = logging.getLogger()
            original_handlers = root.handlers[:]

            try:
                ctx._configure_stdlib_logging()
                new_handlers = [h for h in root.handlers if h not in original_handlers]
                file_handlers = [h for h in new_handlers if isinstance(h, logging.FileHandler)]
                assert file_handlers, "Should have created a file handler"
                assert file_handlers[0].level == logging.ERROR
            finally:
                for h in root.handlers[:]:
                    if h not in original_handlers:
                        root.removeHandler(h)
                        if isinstance(h, logging.FileHandler):
                            h.close()

    def test_log_format_applied(self):
        """log_format is used for handler formatters."""
        custom_fmt = "%(name)s -- %(message)s"
        config = {
            "logging": {
                "log_level_console": "INFO",
                "log_file_enabled": False,
                "log_format": custom_fmt,
            }
        }
        ctx = self._make_ctx(config=config)
        root = logging.getLogger()
        original_handlers = root.handlers[:]

        try:
            ctx._configure_stdlib_logging()
            new_handlers = [h for h in root.handlers if h not in original_handlers]
            stream_handlers = [
                h
                for h in new_handlers
                if isinstance(h, logging.StreamHandler) and not isinstance(h, logging.FileHandler)
            ]
            assert stream_handlers
            assert stream_handlers[0].formatter._fmt == custom_fmt
        finally:
            for h in root.handlers[:]:
                if h not in original_handlers:
                    root.removeHandler(h)

    def test_legacy_level_key_fallback(self):
        """Falls back to legacy 'level' key when log_level_console not present."""
        config = {
            "logging": {
                "level": "ERROR",
                "log_file_enabled": False,
            }
        }
        ctx = self._make_ctx(config=config)
        root = logging.getLogger()
        original_handlers = root.handlers[:]

        try:
            ctx._configure_stdlib_logging()
            new_handlers = [h for h in root.handlers if h not in original_handlers]
            stream_handlers = [
                h
                for h in new_handlers
                if isinstance(h, logging.StreamHandler) and not isinstance(h, logging.FileHandler)
            ]
            assert stream_handlers
            assert stream_handlers[0].level == logging.ERROR
        finally:
            for h in root.handlers[:]:
                if h not in original_handlers:
                    root.removeHandler(h)

    def test_legacy_file_key_fallback(self):
        """Falls back to legacy 'file' key when log_file_enabled is False."""
        with tempfile.TemporaryDirectory() as tmpdir:
            log_path = os.path.join(tmpdir, "legacy.log")
            config = {
                "logging": {
                    "file": log_path,
                    "log_file_enabled": False,  # False, but legacy 'file' triggers
                }
            }
            ctx = self._make_ctx(config=config)
            root = logging.getLogger()
            original_handlers = root.handlers[:]

            try:
                ctx._configure_stdlib_logging()
                new_handlers = [h for h in root.handlers if h not in original_handlers]
                file_handlers = [h for h in new_handlers if isinstance(h, logging.FileHandler)]
                assert file_handlers, "Legacy 'file' key should create a file handler"
            finally:
                for h in root.handlers[:]:
                    if h not in original_handlers:
                        root.removeHandler(h)
                        if isinstance(h, logging.FileHandler):
                            h.close()

    def test_default_config_has_pydantic_fields(self):
        """DEFAULT_CONFIG logging section includes Pydantic-aligned field names."""
        from semantiscan.config.loader import DEFAULT_CONFIG

        log_cfg = DEFAULT_CONFIG["logging"]
        assert "log_level_console" in log_cfg
        assert "log_file_enabled" in log_cfg
        assert "log_directory" in log_cfg
        assert "log_filename_template" in log_cfg
        assert "log_level_file" in log_cfg
        assert "log_format" in log_cfg

    def test_default_config_json_serializable(self):
        """DEFAULT_CONFIG must be fully JSON-serializable (regression guard)."""
        from semantiscan.config.loader import DEFAULT_CONFIG

        output = json.dumps(DEFAULT_CONFIG, indent=2, default=str)
        # Round-trip: must parse without errors
        parsed = json.loads(output)
        assert "logging" in parsed


# ═══════════════════════════════════════════════════════════════════════════
# ITEM #2: IP-AUDIT-0005 get_documents Fallback
# ═══════════════════════════════════════════════════════════════════════════


class TestGetDocumentsFallback:
    """Verify get() falls back to get_document (singular) when get_documents is unavailable."""

    @pytest.fixture
    def event_loop(self):
        loop = asyncio.new_event_loop()
        yield loop
        loop.close()

    # --- LLMCoreVectorStoreAdapter tests ---

    @pytest.mark.asyncio
    async def test_llmcore_adapter_uses_get_documents_when_available(self):
        """Strategy 1: uses get_documents() when present."""
        from semantiscan.adapters.llmcore_adapter import LLMCoreVectorStoreAdapter

        mock_llmcore = MagicMock()
        mock_vs = AsyncMock()
        mock_doc = MagicMock(id="doc-1", content="hello", metadata={"k": "v"})
        mock_vs.get_documents = AsyncMock(return_value=[mock_doc])
        mock_llmcore._storage_manager.vector_storage = mock_vs

        adapter = LLMCoreVectorStoreAdapter(mock_llmcore)
        result = await adapter.get("test-coll", ["doc-1"])

        assert len(result) == 1
        assert result[0]["id"] == "doc-1"
        assert result[0]["document"] == "hello"
        mock_vs.get_documents.assert_called_once()

    @pytest.mark.asyncio
    async def test_llmcore_adapter_falls_back_to_get_document_singular(self):
        """Strategy 2: falls back to get_document() (singular) when get_documents missing."""
        from semantiscan.adapters.llmcore_adapter import LLMCoreVectorStoreAdapter

        mock_llmcore = MagicMock()
        mock_vs = MagicMock()
        # Remove get_documents
        if hasattr(mock_vs, "get_documents"):
            del mock_vs.get_documents

        # Add singular get_document
        mock_doc = MagicMock(id="doc-2", content="world", metadata={"a": "b"})
        mock_vs.get_document = AsyncMock(return_value=mock_doc)
        mock_llmcore._storage_manager.vector_storage = mock_vs

        adapter = LLMCoreVectorStoreAdapter(mock_llmcore)
        result = await adapter.get("test-coll", ["doc-2", "doc-3"])

        # get_document called for each ID
        assert mock_vs.get_document.call_count == 2
        # First call returns doc, second returns same mock
        assert len(result) == 2

    @pytest.mark.asyncio
    async def test_llmcore_adapter_get_document_skips_none(self):
        """Singular fallback skips IDs that return None."""
        from semantiscan.adapters.llmcore_adapter import LLMCoreVectorStoreAdapter

        mock_llmcore = MagicMock()
        mock_vs = MagicMock()
        if hasattr(mock_vs, "get_documents"):
            del mock_vs.get_documents

        # Return doc for first, None for second
        mock_doc = MagicMock(id="found", content="data", metadata={})
        mock_vs.get_document = AsyncMock(side_effect=[mock_doc, None])
        mock_llmcore._storage_manager.vector_storage = mock_vs

        adapter = LLMCoreVectorStoreAdapter(mock_llmcore)
        result = await adapter.get("coll", ["found", "missing"])

        assert len(result) == 1
        assert result[0]["id"] == "found"

    @pytest.mark.asyncio
    async def test_llmcore_adapter_get_document_error_skips_id(self):
        """Singular fallback skips IDs where get_document raises."""
        from semantiscan.adapters.llmcore_adapter import LLMCoreVectorStoreAdapter

        mock_llmcore = MagicMock()
        mock_vs = MagicMock()
        if hasattr(mock_vs, "get_documents"):
            del mock_vs.get_documents

        mock_doc = MagicMock(id="ok", content="data", metadata={})
        mock_vs.get_document = AsyncMock(side_effect=[RuntimeError("db error"), mock_doc])
        mock_llmcore._storage_manager.vector_storage = mock_vs

        adapter = LLMCoreVectorStoreAdapter(mock_llmcore)
        result = await adapter.get("coll", ["bad", "ok"])

        assert len(result) == 1
        assert result[0]["id"] == "ok"

    @pytest.mark.asyncio
    async def test_llmcore_adapter_no_method_raises_not_implemented(self):
        """Strategy 3: raises NotImplementedError when neither method exists."""
        from semantiscan.adapters.llmcore_adapter import LLMCoreVectorStoreAdapter

        mock_llmcore = MagicMock()
        mock_vs = MagicMock(spec=[])  # Empty spec = no methods
        mock_llmcore._storage_manager.vector_storage = mock_vs

        adapter = LLMCoreVectorStoreAdapter(mock_llmcore)
        with pytest.raises(NotImplementedError, match="get_documents.*get_document"):
            await adapter.get("coll", ["id-1"])

    # --- VectorStoreProtocolShim tests ---

    @pytest.mark.asyncio
    async def test_shim_uses_get_documents_when_available(self):
        """VectorStoreProtocolShim delegates to get_documents."""
        from semantiscan.retrieval._protocol_adapters import VectorStoreProtocolShim

        mock_adapter = MagicMock()
        mock_adapter.get_documents = MagicMock(
            return_value=[{"id": "x", "document": "y", "metadata": {}}]
        )
        shim = VectorStoreProtocolShim(mock_adapter)

        result = await shim.get("coll", ["x"])
        assert len(result) == 1
        mock_adapter.get_documents.assert_called_once()

    @pytest.mark.asyncio
    async def test_shim_falls_back_to_get_document_singular(self):
        """VectorStoreProtocolShim falls back to get_document (singular)."""
        from semantiscan.retrieval._protocol_adapters import VectorStoreProtocolShim

        mock_adapter = MagicMock(spec=[])
        # Add only singular method
        mock_adapter.get_document = MagicMock(
            return_value={"id": "z", "document": "data", "metadata": {"m": 1}}
        )
        shim = VectorStoreProtocolShim(mock_adapter)

        result = await shim.get("coll", ["z"])
        assert len(result) == 1
        assert result[0]["id"] == "z"
        mock_adapter.get_document.assert_called_once_with("coll", "z")

    @pytest.mark.asyncio
    async def test_shim_no_method_raises_not_implemented(self):
        """VectorStoreProtocolShim raises NotImplementedError when no method."""
        from semantiscan.retrieval._protocol_adapters import VectorStoreProtocolShim

        mock_adapter = MagicMock(spec=[])
        shim = VectorStoreProtocolShim(mock_adapter)

        with pytest.raises(NotImplementedError, match="get_documents.*get_document"):
            await shim.get("coll", ["id-1"])


# ═══════════════════════════════════════════════════════════════════════════
# ITEM #3: Token Estimator Upgrade
# ═══════════════════════════════════════════════════════════════════════════


class TestTokenEstimatorUpgrade:
    """Verify api.ask() uses tokenizer when provided, falling back to heuristic."""

    @pytest.fixture
    def mock_deps(self):
        """Create standard mock dependencies for api.ask()."""
        storage = AsyncMock()
        embedder = AsyncMock()
        embedder.embed = AsyncMock(return_value=[0.1] * 384)
        llm = AsyncMock()
        llm.chat = AsyncMock(return_value="LLM answer")

        # Mock retrieve to return some chunks
        from semantiscan.models.queries import RetrievalBatch, RetrievalResult

        chunk = RetrievalResult(
            content="x" * 400,  # 400 chars = 100 tokens at 4chars/token
            score=0.9,
            chunk_id="chunk-1",
            metadata={
                "file_path": "test.py",
                "start_line": 1,
                "end_line": 10,
            },
        )
        batch = RetrievalBatch(results=[chunk, chunk, chunk])

        return storage, embedder, llm, batch

    @pytest.mark.asyncio
    async def test_tokenizer_used_when_provided(self, mock_deps):
        """When tokenizer is passed, its count_tokens() is used instead of heuristic."""
        storage, embedder, llm, batch = mock_deps
        call_log = []

        class TrackingTokenizer:
            def count_tokens(self, text: str) -> int:
                call_log.append(len(text))
                return len(text) // 3  # Different from the 4-chars heuristic

        with patch("semantiscan.api.retrieve", new_callable=AsyncMock, return_value=batch):
            from semantiscan.api import ask

            result = await ask(
                "What does this do?",
                collection="test",
                storage=storage,
                embedder=embedder,
                llm=llm,
                max_context_tokens=500,
                context_buffer=50,
                tokenizer=TrackingTokenizer(),
            )

        # Tokenizer was actually called
        assert len(call_log) > 0, "Tokenizer should have been called"

    @pytest.mark.asyncio
    async def test_heuristic_used_when_no_tokenizer(self, mock_deps):
        """When tokenizer=None, falls back to 4-chars/token heuristic."""
        storage, embedder, llm, batch = mock_deps

        with patch("semantiscan.api.retrieve", new_callable=AsyncMock, return_value=batch):
            from semantiscan.api import ask

            # Should not raise — uses heuristic fallback
            result = await ask(
                "What?",
                collection="test",
                storage=storage,
                embedder=embedder,
                llm=llm,
                max_context_tokens=500,
                context_buffer=50,
                tokenizer=None,
            )

        assert result.answer is not None

    @pytest.mark.asyncio
    async def test_tokenizer_param_forwarded_through_ask(self, mock_deps):
        """The tokenizer parameter is accepted by ask() signature."""
        storage, embedder, llm, batch = mock_deps

        with patch("semantiscan.api.retrieve", new_callable=AsyncMock, return_value=batch):
            import inspect

            from semantiscan.api import ask

            sig = inspect.signature(ask)
            assert "tokenizer" in sig.parameters, "ask() must accept 'tokenizer' parameter"


# ═══════════════════════════════════════════════════════════════════════════
# ITEM #4: max_context_tokens Auto-Detection
# ═══════════════════════════════════════════════════════════════════════════


class TestMaxContextTokensAutoDetection:
    """Verify auto-detection of max_context_tokens from LLM's context window."""

    @pytest.fixture
    def mock_deps(self):
        """Create standard mock dependencies for api.ask()."""
        storage = AsyncMock()
        embedder = AsyncMock()
        embedder.embed = AsyncMock(return_value=[0.1] * 384)
        llm = AsyncMock()
        llm.chat = AsyncMock(return_value="LLM answer")

        from semantiscan.models.queries import RetrievalBatch, RetrievalResult

        chunk = RetrievalResult(
            content="x" * 2000,
            score=0.9,
            chunk_id="chunk-1",
            metadata={
                "file_path": "test.py",
                "start_line": 1,
                "end_line": 50,
            },
        )
        batch = RetrievalBatch(results=[chunk, chunk, chunk])
        return storage, embedder, llm, batch

    @pytest.mark.asyncio
    async def test_auto_detect_from_get_context_window(self, mock_deps):
        """When max_context_tokens=None and llm.get_context_window() exists, auto-detect."""
        storage, embedder, llm, batch = mock_deps
        llm.get_context_window = MagicMock(return_value=8192)

        with patch("semantiscan.api.retrieve", new_callable=AsyncMock, return_value=batch):
            from semantiscan.api import ask

            result = await ask(
                "What?",
                collection="test",
                storage=storage,
                embedder=embedder,
                llm=llm,
                max_context_tokens=None,  # Trigger auto-detection
            )

        # Auto-detection should have been attempted
        llm.get_context_window.assert_called_once()
        assert result.answer is not None

    @pytest.mark.asyncio
    async def test_auto_detect_zero_means_detect(self, mock_deps):
        """max_context_tokens=0 also triggers auto-detection."""
        storage, embedder, llm, batch = mock_deps
        llm.get_context_window = MagicMock(return_value=4096)

        with patch("semantiscan.api.retrieve", new_callable=AsyncMock, return_value=batch):
            from semantiscan.api import ask

            result = await ask(
                "What?",
                collection="test",
                storage=storage,
                embedder=embedder,
                llm=llm,
                max_context_tokens=0,
            )

        llm.get_context_window.assert_called_once()

    @pytest.mark.asyncio
    async def test_explicit_max_context_tokens_skips_detection(self, mock_deps):
        """When max_context_tokens is explicitly set > 0, skip auto-detection."""
        storage, embedder, llm, batch = mock_deps
        llm.get_context_window = MagicMock(return_value=8192)

        with patch("semantiscan.api.retrieve", new_callable=AsyncMock, return_value=batch):
            from semantiscan.api import ask

            result = await ask(
                "What?",
                collection="test",
                storage=storage,
                embedder=embedder,
                llm=llm,
                max_context_tokens=2000,  # Explicit — no auto-detect
            )

        llm.get_context_window.assert_not_called()

    @pytest.mark.asyncio
    async def test_auto_detect_failure_graceful(self, mock_deps):
        """Auto-detection failure is graceful — no truncation applied."""
        storage, embedder, llm, batch = mock_deps
        llm.get_context_window = MagicMock(side_effect=RuntimeError("no model info"))

        with patch("semantiscan.api.retrieve", new_callable=AsyncMock, return_value=batch):
            from semantiscan.api import ask

            # Should NOT raise — graceful fallback to no truncation
            result = await ask(
                "What?",
                collection="test",
                storage=storage,
                embedder=embedder,
                llm=llm,
                max_context_tokens=None,
            )

        assert result.answer is not None

    @pytest.mark.asyncio
    async def test_auto_detect_returns_none_graceful(self, mock_deps):
        """get_context_window returning None → no truncation."""
        storage, embedder, llm, batch = mock_deps
        llm.get_context_window = MagicMock(return_value=None)

        with patch("semantiscan.api.retrieve", new_callable=AsyncMock, return_value=batch):
            from semantiscan.api import ask

            result = await ask(
                "What?",
                collection="test",
                storage=storage,
                embedder=embedder,
                llm=llm,
                max_context_tokens=None,
            )

        assert result.answer is not None

    @pytest.mark.asyncio
    async def test_no_get_context_window_method(self, mock_deps):
        """LLM without get_context_window() → no truncation, no error."""
        storage, embedder, llm, batch = mock_deps
        # llm is AsyncMock — doesn't have get_context_window unless we add it

        with patch("semantiscan.api.retrieve", new_callable=AsyncMock, return_value=batch):
            from semantiscan.api import ask

            # hasattr check should pass without error
            result = await ask(
                "What?",
                collection="test",
                storage=storage,
                embedder=embedder,
                llm=llm,
                max_context_tokens=None,
            )

        assert result.answer is not None

    def test_get_context_window_via_provider_details(self):
        """LLMCoreLLMAdapter.get_context_window() queries provider details."""
        from semantiscan.adapters.llmcore_adapter import LLMCoreLLMAdapter

        mock_llmcore = MagicMock()
        mock_details = MagicMock(max_context_length=128000)
        mock_llmcore.get_provider_details = MagicMock(return_value=mock_details)

        adapter = LLMCoreLLMAdapter(mock_llmcore, default_provider="openai")
        result = adapter.get_context_window()

        assert result == 128000

    def test_get_context_window_returns_none_on_failure(self):
        """get_context_window() returns None when all detection paths fail."""
        from semantiscan.adapters.llmcore_adapter import LLMCoreLLMAdapter

        mock_llmcore = MagicMock()
        mock_llmcore.get_provider_details = MagicMock(side_effect=Exception("nope"))
        # Remove _provider_manager and get_model_card
        del mock_llmcore._provider_manager
        del mock_llmcore.get_model_card

        adapter = LLMCoreLLMAdapter(mock_llmcore, default_provider="openai")
        result = adapter.get_context_window()

        assert result is None

    def test_get_context_window_via_model_card(self):
        """Falls back to model card when provider details lack context_length."""
        from semantiscan.adapters.llmcore_adapter import LLMCoreLLMAdapter

        mock_llmcore = MagicMock()
        # get_provider_details returns object without max_context_length
        mock_details = MagicMock(spec=[])
        mock_llmcore.get_provider_details = MagicMock(return_value=mock_details)
        del mock_llmcore._provider_manager

        # Model card fallback
        mock_context = MagicMock(max_input_tokens=32768)
        mock_card = MagicMock(context=mock_context)
        mock_llmcore.get_model_card = MagicMock(return_value=mock_card)

        adapter = LLMCoreLLMAdapter(
            mock_llmcore, default_provider="anthropic", default_model="claude-sonnet-4-5-20250929"
        )
        result = adapter.get_context_window()

        assert result == 32768


# ═══════════════════════════════════════════════════════════════════════════
# INTEGRATION: CLI tokenizer property
# ═══════════════════════════════════════════════════════════════════════════


class TestGlobalContextTokenizer:
    """Verify GlobalContext.tokenizer property is available and forwarded."""

    def test_tokenizer_property_exists(self):
        """GlobalContext exposes a tokenizer property."""
        from semantiscan.cli.context import GlobalContext

        assert hasattr(GlobalContext, "tokenizer")

    def test_ask_sync_accepts_tokenizer(self):
        """ask_sync() forwards tokenizer parameter."""
        import inspect

        from semantiscan.api import ask_sync

        sig = inspect.signature(ask_sync)
        assert "tokenizer" in sig.parameters
        assert "context_buffer" in sig.parameters
        assert "max_context_tokens" in sig.parameters
