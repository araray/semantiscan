# tests/unit/test_commentator.py
"""
Comprehensive unit tests for the LLM commentator module (Phase 3).

Covers:
- CommitAnalyzer: single/batch analysis, caching, retry, rate limiting
- ChunkAnnotator: single/batch annotation, caching, retry
- CommentatorStats: serialization
- _extract_category: classification extraction
- _safe_format: template rendering safety
- Integration: IndexManager._run_commit_analysis wiring
- CLI: --enable-llm-analysis flag propagation
- Events: commit analysis event emission
- Config wiring: enable_commit_analysis, enable_commit_llm_analysis
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


class MockLLM:
    """Mock LLM that returns configurable responses."""

    def __init__(
        self,
        response: str = "Test analysis result.",
        fail_count: int = 0,
        delay: float = 0.0,
    ):
        self.response = response
        self.fail_count = fail_count
        self.delay = delay
        self._call_count = 0

    async def chat(
        self,
        message: str,
        *,
        system: str | None = None,
        session_id: str | None = None,
        enable_rag: bool = False,
        save_session: bool = False,
        stream: bool = False,
        provider: str | None = None,
        model: str | None = None,
    ) -> str:
        self._call_count += 1
        if self.delay:
            await asyncio.sleep(self.delay)
        if self._call_count <= self.fail_count:
            raise RuntimeError(f"LLM call failed (attempt {self._call_count})")
        return self.response

    @property
    def call_count(self) -> int:
        return self._call_count


@dataclass
class FakeGitContext:
    """Minimal GitContext stand-in for testing."""

    commit_sha: str = "abc12345"
    author: str = "Test Author"
    author_date: datetime = field(
        default_factory=lambda: datetime(2025, 6, 15, 12, 0, 0, tzinfo=timezone.utc)
    )
    message: str = "fix: resolve null pointer in auth module"
    file_path: str = "src/auth.py"
    commit_full_sha: str | None = None
    file_status: str | None = "M"
    branch: str | None = "main"
    repo_name: str | None = "test-repo"


@dataclass
class FakeChunkMetadata:
    """Minimal ChunkMetadata stand-in for testing."""

    file_path: str = "src/auth.py"
    language: str = "python"
    chunk_type: str = "function"


@dataclass
class FakeProcessedChunk:
    """Minimal ProcessedChunk stand-in for testing."""

    id: str = "src/auth.py:0"
    content: str = "def authenticate(user, password):\n    return check_creds(user, password)"
    metadata: FakeChunkMetadata = field(default_factory=FakeChunkMetadata)


# ---------------------------------------------------------------------------
# CommitAnalysisResult / ChunkAnnotationResult / CommentatorStats
# ---------------------------------------------------------------------------


class TestCommitAnalysisResult:
    """Tests for CommitAnalysisResult dataclass."""

    def test_ok_with_analysis(self):
        from semantiscan.core.llm.commentator import CommitAnalysisResult

        r = CommitAnalysisResult(commit_sha="abc12345", analysis="Some analysis")
        assert r.ok is True
        assert r.analysis == "Some analysis"
        assert r.error is None

    def test_not_ok_with_error(self):
        from semantiscan.core.llm.commentator import CommitAnalysisResult

        r = CommitAnalysisResult(commit_sha="abc12345", error="Failed")
        assert r.ok is False

    def test_not_ok_no_analysis(self):
        from semantiscan.core.llm.commentator import CommitAnalysisResult

        r = CommitAnalysisResult(commit_sha="abc12345")
        assert r.ok is False

    def test_from_cache_flag(self):
        from semantiscan.core.llm.commentator import CommitAnalysisResult

        r = CommitAnalysisResult(commit_sha="abc12345", analysis="cached", from_cache=True)
        assert r.ok is True
        assert r.from_cache is True

    def test_category_stored(self):
        from semantiscan.core.llm.commentator import CommitAnalysisResult

        r = CommitAnalysisResult(
            commit_sha="abc12345", analysis="A bugfix commit", category="bugfix"
        )
        assert r.category == "bugfix"


class TestChunkAnnotationResult:
    """Tests for ChunkAnnotationResult dataclass."""

    def test_ok_with_annotation(self):
        from semantiscan.core.llm.commentator import ChunkAnnotationResult

        r = ChunkAnnotationResult(chunk_id="c1", annotation="Does auth")
        assert r.ok is True

    def test_not_ok_with_error(self):
        from semantiscan.core.llm.commentator import ChunkAnnotationResult

        r = ChunkAnnotationResult(chunk_id="c1", error="Timeout")
        assert r.ok is False


class TestCommentatorStats:
    """Tests for CommentatorStats dataclass."""

    def test_to_dict(self):
        from semantiscan.core.llm.commentator import CommentatorStats

        s = CommentatorStats(
            commits_analyzed=3,
            commits_cached=1,
            commits_failed=0,
            total_llm_calls=3,
            total_duration_ms=1234.56,
        )
        d = s.to_dict()
        assert d["commits_analyzed"] == 3
        assert d["commits_cached"] == 1
        assert d["total_duration_ms"] == 1234.6  # rounded to 1 decimal
        assert d["total_llm_calls"] == 3

    def test_default_values(self):
        from semantiscan.core.llm.commentator import CommentatorStats

        s = CommentatorStats()
        assert s.commits_analyzed == 0
        assert s.total_duration_ms == 0.0


# ---------------------------------------------------------------------------
# _extract_category
# ---------------------------------------------------------------------------


class TestExtractCategory:
    """Tests for _extract_category helper."""

    def test_extracts_bugfix(self):
        from semantiscan.core.llm.commentator import _extract_category

        assert _extract_category("This is a bugfix for the auth module") == "bugfix"

    def test_extracts_feature(self):
        from semantiscan.core.llm.commentator import _extract_category

        assert _extract_category("Category: feature\nAdds new endpoint") == "feature"

    def test_extracts_refactor(self):
        from semantiscan.core.llm.commentator import _extract_category

        assert _extract_category("refactor of the database layer") == "refactor"

    def test_extracts_docs(self):
        from semantiscan.core.llm.commentator import _extract_category

        assert _extract_category("Updated docs for the API") == "docs"

    def test_extracts_chore(self):
        from semantiscan.core.llm.commentator import _extract_category

        assert _extract_category("A chore: bump dependencies") == "chore"

    def test_extracts_test(self):
        from semantiscan.core.llm.commentator import _extract_category

        assert _extract_category("Added test coverage for auth") == "test"

    def test_extracts_config(self):
        from semantiscan.core.llm.commentator import _extract_category

        assert _extract_category("Config change for CI pipeline") == "config"

    def test_returns_none_for_unknown(self):
        from semantiscan.core.llm.commentator import _extract_category

        assert _extract_category("Something unrelated entirely") is None

    def test_case_insensitive(self):
        from semantiscan.core.llm.commentator import _extract_category

        assert _extract_category("BUGFIX for the parser") == "bugfix"

    def test_empty_string(self):
        from semantiscan.core.llm.commentator import _extract_category

        assert _extract_category("") is None


# ---------------------------------------------------------------------------
# _safe_format
# ---------------------------------------------------------------------------


class TestSafeFormat:
    """Tests for _safe_format helper."""

    def test_basic_substitution(self):
        from semantiscan.core.llm.commentator import _safe_format

        result = _safe_format("Hello {name}!", {"name": "World"})
        assert result == "Hello World!"

    def test_missing_key_preserved(self):
        from semantiscan.core.llm.commentator import _safe_format

        result = _safe_format("{known} and {unknown}", {"known": "yes"})
        assert "yes" in result
        assert "{unknown}" in result

    def test_empty_template(self):
        from semantiscan.core.llm.commentator import _safe_format

        result = _safe_format("", {"key": "val"})
        assert result == ""

    def test_no_placeholders(self):
        from semantiscan.core.llm.commentator import _safe_format

        result = _safe_format("No placeholders here", {})
        assert result == "No placeholders here"


# ---------------------------------------------------------------------------
# _get_commit_attr
# ---------------------------------------------------------------------------


class TestGetCommitAttr:
    """Tests for _get_commit_attr helper."""

    def test_dict_access(self):
        from semantiscan.core.llm.commentator import _get_commit_attr

        d = {"sha": "abc123", "message": "test"}
        assert _get_commit_attr(d, "sha") == "abc123"

    def test_dataclass_access(self):
        from semantiscan.core.llm.commentator import _get_commit_attr

        ctx = FakeGitContext(commit_sha="abc12345")
        assert _get_commit_attr(ctx, "commit_sha") == "abc12345"

    def test_fallback_names(self):
        from semantiscan.core.llm.commentator import _get_commit_attr

        d = {"commit_hash": "abc123"}
        assert _get_commit_attr(d, "sha", "commit_hash") == "abc123"

    def test_none_when_missing(self):
        from semantiscan.core.llm.commentator import _get_commit_attr

        assert _get_commit_attr({}, "sha", "missing") is None


# ---------------------------------------------------------------------------
# CommitAnalyzer
# ---------------------------------------------------------------------------


class TestCommitAnalyzer:
    """Tests for CommitAnalyzer."""

    @pytest.fixture
    def llm(self):
        return MockLLM(response="Summary: Fixed auth. Category: bugfix. Impact: Low.")

    @pytest.fixture
    def analyzer(self, llm):
        from semantiscan.core.llm.commentator import CommitAnalyzer

        return CommitAnalyzer(llm=llm, rate_limit_delay=0)

    @pytest.fixture
    def commit(self):
        return FakeGitContext()

    def test_analyze_single_commit(self, analyzer, commit):
        result = asyncio.get_event_loop().run_until_complete(analyzer.analyze(commit))
        assert result.ok is True
        assert "bugfix" in result.analysis.lower()
        assert result.category == "bugfix"
        assert result.from_cache is False
        assert result.duration_ms > 0

    def test_analyze_caches_result(self, analyzer, commit):
        loop = asyncio.get_event_loop()
        r1 = loop.run_until_complete(analyzer.analyze(commit))
        r2 = loop.run_until_complete(analyzer.analyze(commit))
        assert r1.ok and r2.ok
        assert r2.from_cache is True
        assert r2.duration_ms == 0.0
        assert analyzer.llm.call_count == 1  # Only called once

    def test_analyze_with_dict_commit(self, analyzer):
        commit_dict = {
            "sha": "def45678",
            "message": "feat: add pagination",
            "author": "Dev",
            "author_date": "2025-06-15",
        }
        result = asyncio.get_event_loop().run_until_complete(analyzer.analyze(commit_dict))
        assert result.ok is True
        assert result.commit_sha == "def45678"

    def test_analyze_with_changed_files(self, analyzer, commit):
        result = asyncio.get_event_loop().run_until_complete(
            analyzer.analyze(commit, changed_files=["src/auth.py", "tests/test_auth.py"])
        )
        assert result.ok is True

    def test_analyze_retry_on_failure(self):
        from semantiscan.core.llm.commentator import CommitAnalyzer

        # Fails once, succeeds on second attempt
        llm = MockLLM(response="Fixed. Category: bugfix.", fail_count=1)
        analyzer = CommitAnalyzer(llm=llm, max_retries=2, retry_delay=0.01, rate_limit_delay=0)
        result = asyncio.get_event_loop().run_until_complete(analyzer.analyze(FakeGitContext()))
        assert result.ok is True
        assert llm.call_count == 2

    def test_analyze_all_retries_exhausted(self):
        from semantiscan.core.llm.commentator import CommitAnalyzer

        llm = MockLLM(fail_count=10)  # Always fails
        analyzer = CommitAnalyzer(llm=llm, max_retries=1, retry_delay=0.01, rate_limit_delay=0)
        result = asyncio.get_event_loop().run_until_complete(analyzer.analyze(FakeGitContext()))
        assert result.ok is False
        assert result.error is not None
        assert llm.call_count == 2  # initial + 1 retry

    def test_analyze_batch(self, analyzer):
        from semantiscan.core.llm.commentator import CommentatorStats

        commits = [
            FakeGitContext(commit_sha="aaa11111", message="fix: typo"),
            FakeGitContext(commit_sha="bbb22222", message="feat: new API"),
            FakeGitContext(commit_sha="ccc33333", message="docs: update README"),
        ]
        results, stats = asyncio.get_event_loop().run_until_complete(
            analyzer.analyze_batch(commits)
        )
        assert len(results) == 3
        assert all(r.ok for r in results)
        assert stats.commits_analyzed == 3
        assert stats.commits_cached == 0
        assert stats.total_llm_calls == 3

    def test_analyze_batch_with_cache_hit(self, analyzer):
        commits = [
            FakeGitContext(commit_sha="aaa11111", message="fix: typo"),
            FakeGitContext(commit_sha="aaa11111", message="fix: typo"),  # duplicate
        ]
        results, stats = asyncio.get_event_loop().run_until_complete(
            analyzer.analyze_batch(commits)
        )
        assert len(results) == 2
        assert stats.commits_analyzed == 1
        assert stats.commits_cached == 1

    def test_analyze_uses_prompt_manager(self):
        from semantiscan.core.llm.commentator import CommitAnalyzer

        llm = MockLLM(response="feature analysis")
        pm = MagicMock()
        pm.has_template.return_value = True
        pm.render.return_value = ("custom system", "custom user prompt")

        analyzer = CommitAnalyzer(llm=llm, prompt_manager=pm, rate_limit_delay=0)
        result = asyncio.get_event_loop().run_until_complete(analyzer.analyze(FakeGitContext()))
        assert result.ok is True
        pm.has_template.assert_called_once_with("commit_enrichment")
        pm.render.assert_called_once()

    def test_analyze_falls_back_when_prompt_manager_fails(self):
        from semantiscan.core.llm.commentator import CommitAnalyzer

        llm = MockLLM(response="fallback analysis. bugfix")
        pm = MagicMock()
        pm.has_template.return_value = True
        pm.render.side_effect = RuntimeError("Template broken")

        analyzer = CommitAnalyzer(llm=llm, prompt_manager=pm, rate_limit_delay=0)
        result = asyncio.get_event_loop().run_until_complete(analyzer.analyze(FakeGitContext()))
        assert result.ok is True  # Falls back to built-in

    def test_provider_and_model_forwarded(self):
        from semantiscan.core.llm.commentator import CommitAnalyzer

        llm = AsyncMock()
        llm.chat = AsyncMock(return_value="analysis. bugfix.")
        analyzer = CommitAnalyzer(
            llm=llm,
            provider="openai",
            model="gpt-4o-mini",
            rate_limit_delay=0,
        )
        asyncio.get_event_loop().run_until_complete(analyzer.analyze(FakeGitContext()))
        call_kwargs = llm.chat.call_args.kwargs
        assert call_kwargs["provider"] == "openai"
        assert call_kwargs["model"] == "gpt-4o-mini"
        assert call_kwargs["enable_rag"] is False
        assert call_kwargs["save_session"] is False

    def test_enable_rag_always_false(self):
        from semantiscan.core.llm.commentator import CommitAnalyzer

        llm = AsyncMock()
        llm.chat = AsyncMock(return_value="result. feature.")
        analyzer = CommitAnalyzer(llm=llm, rate_limit_delay=0)
        asyncio.get_event_loop().run_until_complete(analyzer.analyze(FakeGitContext()))
        assert llm.chat.call_args.kwargs["enable_rag"] is False


# ---------------------------------------------------------------------------
# ChunkAnnotator
# ---------------------------------------------------------------------------


class TestChunkAnnotator:
    """Tests for ChunkAnnotator."""

    @pytest.fixture
    def llm(self):
        return MockLLM(response="Authenticates users by checking credentials against the store.")

    @pytest.fixture
    def annotator(self, llm):
        from semantiscan.core.llm.commentator import ChunkAnnotator

        return ChunkAnnotator(llm=llm, rate_limit_delay=0)

    @pytest.fixture
    def chunk(self):
        return FakeProcessedChunk()

    def test_annotate_single_chunk(self, annotator, chunk):
        result = asyncio.get_event_loop().run_until_complete(annotator.annotate(chunk))
        assert result.ok is True
        assert "Authenticates" in result.annotation
        assert result.from_cache is False

    def test_annotate_caches_result(self, annotator, chunk):
        loop = asyncio.get_event_loop()
        r1 = loop.run_until_complete(annotator.annotate(chunk))
        r2 = loop.run_until_complete(annotator.annotate(chunk))
        assert r2.from_cache is True
        assert annotator.llm.call_count == 1

    def test_annotate_batch(self, annotator):
        chunks = [FakeProcessedChunk(id=f"chunk_{i}", content=f"code block {i}") for i in range(5)]
        results, stats = asyncio.get_event_loop().run_until_complete(
            annotator.annotate_batch(chunks)
        )
        assert len(results) == 5
        assert all(r.ok for r in results)
        assert stats.chunks_annotated == 5
        assert stats.total_llm_calls == 5

    def test_annotate_retry_on_failure(self):
        from semantiscan.core.llm.commentator import ChunkAnnotator

        llm = MockLLM(response="Recovered annotation", fail_count=1)
        annotator = ChunkAnnotator(llm=llm, max_retries=2, retry_delay=0.01, rate_limit_delay=0)
        result = asyncio.get_event_loop().run_until_complete(
            annotator.annotate(FakeProcessedChunk())
        )
        assert result.ok is True
        assert llm.call_count == 2

    def test_annotate_graceful_degradation(self):
        from semantiscan.core.llm.commentator import ChunkAnnotator

        llm = MockLLM(fail_count=10)
        annotator = ChunkAnnotator(llm=llm, max_retries=0, retry_delay=0, rate_limit_delay=0)
        result = asyncio.get_event_loop().run_until_complete(
            annotator.annotate(FakeProcessedChunk())
        )
        assert result.ok is False
        assert result.error is not None

    def test_annotate_content_truncated(self):
        """Verify that long content is truncated before sending to LLM."""
        from semantiscan.core.llm.commentator import ChunkAnnotator

        llm = AsyncMock()
        llm.chat = AsyncMock(return_value="summary")
        annotator = ChunkAnnotator(llm=llm, rate_limit_delay=0)

        chunk = FakeProcessedChunk(content="x" * 10000)
        asyncio.get_event_loop().run_until_complete(annotator.annotate(chunk))

        # The user prompt should have truncated content
        call_args = llm.chat.call_args
        user_msg = call_args.kwargs.get("message") or call_args.args[0]
        # Content in prompt should be <= 4000 chars + template overhead
        assert len(user_msg) < 5000

    def test_annotate_uses_prompt_manager(self):
        from semantiscan.core.llm.commentator import ChunkAnnotator

        llm = MockLLM(response="pm annotation")
        pm = MagicMock()
        pm.has_template.return_value = True
        pm.render.return_value = ("sys prompt", "user prompt")

        annotator = ChunkAnnotator(llm=llm, prompt_manager=pm, rate_limit_delay=0)
        result = asyncio.get_event_loop().run_until_complete(
            annotator.annotate(FakeProcessedChunk())
        )
        assert result.ok is True
        pm.has_template.assert_called_once_with("chunk_annotation")


# ---------------------------------------------------------------------------
# Event emission
# ---------------------------------------------------------------------------


class TestCommentatorEvents:
    """Tests that commentator emits proper events."""

    def test_commit_analysis_emits_events(self):
        from semantiscan.core.llm.commentator import CommitAnalyzer
        from semantiscan.events import EventType

        llm = MockLLM(response="bugfix analysis")
        analyzer = CommitAnalyzer(llm=llm, rate_limit_delay=0)

        emitted = []
        original_emit = None

        # Capture events by patching
        import semantiscan.core.llm.commentator as mod

        original_emit = mod.emit

        def capture_emit(event_type, **kwargs):
            emitted.append(event_type)
            # Don't call original to avoid side effects

        mod.emit = capture_emit
        try:
            asyncio.get_event_loop().run_until_complete(analyzer.analyze(FakeGitContext()))
        finally:
            mod.emit = original_emit

        assert EventType.LLM_CALL_STARTED in emitted
        assert EventType.LLM_CALL_COMPLETE in emitted


# ---------------------------------------------------------------------------
# Builtin templates
# ---------------------------------------------------------------------------


class TestBuiltinTemplates:
    """Tests that the new builtin templates are correctly defined."""

    def test_commit_enrichment_template_exists(self):
        from semantiscan.prompts.builtins import BUILTIN_TEMPLATES

        assert "commit_enrichment" in BUILTIN_TEMPLATES
        tmpl = BUILTIN_TEMPLATES["commit_enrichment"]
        assert tmpl["name"] == "commit_enrichment"
        assert "system" in tmpl["prompts"]
        assert "user" in tmpl["prompts"]
        assert "{context}" in tmpl["prompts"]["user"]
        assert "{question}" in tmpl["prompts"]["user"]
        assert "{commit_sha}" in tmpl["prompts"]["user"]

    def test_chunk_annotation_template_exists(self):
        from semantiscan.prompts.builtins import BUILTIN_TEMPLATES

        assert "chunk_annotation" in BUILTIN_TEMPLATES
        tmpl = BUILTIN_TEMPLATES["chunk_annotation"]
        assert tmpl["name"] == "chunk_annotation"
        assert "{context}" in tmpl["prompts"]["user"]
        assert "{question}" in tmpl["prompts"]["user"]

    def test_commit_enrichment_has_defaults(self):
        from semantiscan.prompts.builtins import BUILTIN_TEMPLATES

        tmpl = BUILTIN_TEMPLATES["commit_enrichment"]
        defaults = tmpl.get("defaults", {})
        assert "commit_sha" in defaults
        assert "commit_author" in defaults

    def test_chunk_annotation_has_defaults(self):
        from semantiscan.prompts.builtins import BUILTIN_TEMPLATES

        tmpl = BUILTIN_TEMPLATES["chunk_annotation"]
        defaults = tmpl.get("defaults", {})
        assert "file_path" in defaults
        assert "language" in defaults


# ---------------------------------------------------------------------------
# Event types
# ---------------------------------------------------------------------------


class TestEventTypes:
    """Tests that new event types are defined."""

    def test_commit_analysis_event_types_exist(self):
        from semantiscan.events import EventType

        assert hasattr(EventType, "COMMIT_ANALYSIS_STARTED")
        assert hasattr(EventType, "COMMIT_ANALYSIS_COMPLETE")
        assert hasattr(EventType, "COMMIT_ANALYSIS_FAILED")
        assert hasattr(EventType, "CHUNK_ANNOTATION_STARTED")
        assert hasattr(EventType, "CHUNK_ANNOTATION_COMPLETE")

    def test_event_types_are_strings(self):
        from semantiscan.events import EventType

        assert EventType.COMMIT_ANALYSIS_STARTED == "commit_analysis_started"
        assert EventType.COMMIT_ANALYSIS_COMPLETE == "commit_analysis_complete"
        assert EventType.COMMIT_ANALYSIS_FAILED == "commit_analysis_failed"


# ---------------------------------------------------------------------------
# core/llm/__init__.py exports
# ---------------------------------------------------------------------------


class TestModuleExports:
    """Tests that the core.llm package exports are correct."""

    def test_commentator_classes_importable(self):
        from semantiscan.core.llm import (
            ChunkAnnotationResult,
            ChunkAnnotator,
            CommentatorStats,
            CommitAnalysisResult,
            CommitAnalyzer,
        )

        assert CommitAnalyzer is not None
        assert ChunkAnnotator is not None
        assert CommitAnalysisResult is not None
        assert ChunkAnnotationResult is not None
        assert CommentatorStats is not None

    def test_all_exports(self):
        import semantiscan.core.llm as llm_pkg

        assert "CommitAnalyzer" in llm_pkg.__all__
        assert "ChunkAnnotator" in llm_pkg.__all__
        assert "CommentatorStats" in llm_pkg.__all__


# ---------------------------------------------------------------------------
# Config wiring (IP-AUDIT-0002: enable_commit_analysis)
# ---------------------------------------------------------------------------


class TestConfigWiring:
    """Tests that config fields are properly wired."""

    def test_enable_commit_analysis_in_config_model(self):
        """Verify the config field exists and defaults to False."""
        from semantiscan.config_models import IngestionGitConfig

        cfg = IngestionGitConfig()
        assert cfg.enable_commit_analysis is False
        assert cfg.enable_commit_llm_analysis is False

    def test_enable_commit_llm_analysis_requires_provider(self):
        """Verify cross-field validation."""
        from semantiscan.config_models import IngestionGitConfig

        with pytest.raises(ValueError, match="commit_llm_provider_key"):
            IngestionGitConfig(enable_commit_llm_analysis=True)

    def test_enable_commit_llm_analysis_with_provider(self):
        from semantiscan.config_models import IngestionGitConfig

        cfg = IngestionGitConfig(enable_commit_llm_analysis=True, commit_llm_provider_key="openai")
        assert cfg.enable_commit_llm_analysis is True
        assert cfg.commit_llm_provider_key == "openai"


# ---------------------------------------------------------------------------
# IndexManager integration
# ---------------------------------------------------------------------------


class TestIndexManagerCommentatorWiring:
    """Tests that IndexManager correctly wires the commentator."""

    def test_index_manager_accepts_new_params(self):
        """Verify IndexManager constructor accepts all new parameters."""
        from semantiscan.indexing.manager import IndexManager

        # Minimal mock objects
        embedder = MagicMock()
        storage = MagicMock()

        manager = IndexManager(
            embedder=embedder,
            storage=storage,
            collection="test",
            enable_commit_llm_analysis=True,
            commit_llm_provider="openai",
            commit_llm_model="gpt-4o-mini",
            prompt_manager=MagicMock(),
        )
        assert manager.enable_commit_llm_analysis is True
        assert manager.commit_llm_provider == "openai"
        assert manager.commit_llm_model == "gpt-4o-mini"
        assert manager.prompt_manager is not None

    def test_index_manager_defaults(self):
        """Verify default values for new parameters."""
        from semantiscan.indexing.manager import IndexManager

        manager = IndexManager(
            embedder=MagicMock(),
            storage=MagicMock(),
            collection="test",
        )
        assert manager.enable_commit_llm_analysis is False
        assert manager.commit_llm_provider is None
        assert manager.commit_llm_model is None
        assert manager.prompt_manager is None


# ---------------------------------------------------------------------------
# api.index_codebase integration
# ---------------------------------------------------------------------------


class TestAPICommentatorWiring:
    """Tests that api.index_codebase passes new params through."""

    def test_index_codebase_signature_includes_new_params(self):
        """Verify api.index_codebase accepts the new parameters."""
        import inspect

        from semantiscan.api import index_codebase

        sig = inspect.signature(index_codebase)
        params = sig.parameters
        assert "enable_commit_llm_analysis" in params
        assert "commit_llm_provider" in params
        assert "commit_llm_model" in params
        assert "prompt_manager" in params

    def test_index_codebase_config_driven_analysis(self):
        """Verify config-driven enable_commit_llm_analysis resolution."""
        # This tests the config reading logic without actually running
        # the full pipeline.
        # The function reads config["ingestion"]["git"]["enable_commit_llm_analysis"]
        # We just verify the parameter exists and defaults to False
        import inspect

        from semantiscan.api import index_codebase

        sig = inspect.signature(index_codebase)
        param = sig.parameters["enable_commit_llm_analysis"]
        assert param.default is False


# ---------------------------------------------------------------------------
# CLI wiring
# ---------------------------------------------------------------------------


class TestCLICommentatorWiring:
    """Tests that CLI options are properly defined."""

    def test_ingest_command_has_llm_analysis_options(self):
        """Verify CLI options exist on ingest command."""
        from semantiscan.cli.commands.ingest import ingest_command

        # Click commands have params attribute
        param_names = [p.name for p in ingest_command.params]
        assert "enable_llm_analysis" in param_names
        assert "llm_provider" in param_names
        assert "llm_model" in param_names

    def test_enable_llm_analysis_is_flag(self):
        """Verify --enable-llm-analysis is a boolean flag."""
        from semantiscan.cli.commands.ingest import ingest_command

        param = next(p for p in ingest_command.params if p.name == "enable_llm_analysis")
        assert param.is_flag is True
        assert param.default is False


# ---------------------------------------------------------------------------
# Rate limiting
# ---------------------------------------------------------------------------


class TestRateLimiting:
    """Tests for rate limiting behavior."""

    def test_analyzer_rate_limits(self):
        from semantiscan.core.llm.commentator import CommitAnalyzer

        llm = MockLLM(response="analysis. feature.")
        # Use a measurable rate limit
        analyzer = CommitAnalyzer(llm=llm, rate_limit_delay=0.05)

        t0 = time.monotonic()
        loop = asyncio.get_event_loop()
        loop.run_until_complete(analyzer.analyze(FakeGitContext(commit_sha="aaa")))
        loop.run_until_complete(analyzer.analyze(FakeGitContext(commit_sha="bbb")))
        elapsed = time.monotonic() - t0

        # Second call should have been delayed by at least rate_limit_delay
        assert elapsed >= 0.04  # Allow small timing margin

    def test_zero_rate_limit(self):
        from semantiscan.core.llm.commentator import CommitAnalyzer

        llm = MockLLM(response="fast. bugfix.")
        analyzer = CommitAnalyzer(llm=llm, rate_limit_delay=0)

        t0 = time.monotonic()
        loop = asyncio.get_event_loop()
        loop.run_until_complete(analyzer.analyze(FakeGitContext(commit_sha="aaa")))
        loop.run_until_complete(analyzer.analyze(FakeGitContext(commit_sha="bbb")))
        elapsed = time.monotonic() - t0

        assert elapsed < 0.5  # Should be very fast without rate limiting
