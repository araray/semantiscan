# tests/unit/test_v024_features.py
# tests/unit/test_v0.24_features.py
"""
Tests for v0.24.0 feature additions.

Covers:
- API: ask() / ask_sync() — template_vars and rewrite_query parameters
- API: _rewrite_query() and _build_prompt_with_vars() helpers
- CLI: ask --set, --values-file, --rewrite-query
- CLI: ingest --repo-name, --contextual
"""

from __future__ import annotations

import inspect
import json
import os
import sys
import tempfile
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

if sys.version_info >= (3, 11):
    import tomllib
else:
    # Requires: pip install tomli
    import tomli as tomllib

from semantiscan.api import _build_prompt_with_vars, _rewrite_query

# =========================================================================
# _build_prompt_with_vars
# =========================================================================

version_to_test = "0.39.17"


class TestBuildPromptWithVars:
    """Tests for the _build_prompt_with_vars helper."""

    def test_no_template_vars_default_format(self):
        """Without template_vars, uses 'default' template via PromptManager."""
        system, user = _build_prompt_with_vars(
            context="code context here",
            question="How does auth work?",
            template_vars=None,
            system_prompt="You are a helper",
        )
        # Should render via PromptManager "default" template
        assert "code context here" in user
        assert "How does auth work?" in user
        # System prompt comes from the default template
        assert isinstance(system, str)

    def test_empty_template_vars_default_format(self):
        """Empty dict behaves like None — uses 'default' template."""
        system, user = _build_prompt_with_vars("ctx", "q", {}, "sys")
        assert "ctx" in user
        assert isinstance(system, str)

    def test_template_vars_appended(self):
        """Key-value vars are passed as extra_vars to PromptManager."""
        system, user = _build_prompt_with_vars(
            context="code",
            question="question",
            template_vars={"language": "python", "framework": "fastapi"},
            system_prompt="sys",
        )
        # The default template doesn't have {language} or {framework}
        # placeholders, so extra_vars are unused by the template itself.
        # But the render should still succeed with context and question.
        assert "code" in user
        assert "question" in user

    def test_template_key_excluded_from_extra(self):
        """The 'template' key is not included in the extra vars."""
        system, user = _build_prompt_with_vars(
            context="code",
            question="q",
            template_vars={"template": "nonexistent", "key": "val"},
            system_prompt="sys",
        )
        # If template render fails, falls through to inline fallback
        # The "template" key should not appear in extra lines
        lines = user.split("\n")
        extra_lines = [l for l in lines if l.startswith("template:")]
        assert len(extra_lines) == 0

    def test_named_template_fallback_on_error(self):
        """When template render fails, falls back to inline format with vars."""
        system, user = _build_prompt_with_vars(
            context="code",
            question="q",
            template_vars={"template": "bad_template_name", "focus": "security"},
            system_prompt="sys",
        )
        # Should still produce a usable prompt
        assert "code" in user
        assert "q" in user


# =========================================================================
# _rewrite_query
# =========================================================================


class TestRewriteQuery:
    """Tests for the _rewrite_query async helper."""

    @pytest.mark.asyncio
    async def test_successful_rewrite(self):
        """Returns rewritten query on success."""
        mock_llm = AsyncMock()
        mock_llm.chat.return_value = "python authentication JWT middleware"
        result = await _rewrite_query("how does auth work?", llm=mock_llm)
        assert result == "python authentication JWT middleware"
        mock_llm.chat.assert_called_once()
        # Verify enable_rag=False is passed
        call_kwargs = mock_llm.chat.call_args
        assert call_kwargs.kwargs.get("enable_rag") is False

    @pytest.mark.asyncio
    async def test_fallback_on_error(self):
        """Returns original query when LLM call fails."""
        mock_llm = AsyncMock()
        mock_llm.chat.side_effect = RuntimeError("LLM down")
        result = await _rewrite_query("original query", llm=mock_llm)
        assert result == "original query"

    @pytest.mark.asyncio
    async def test_fallback_on_empty_response(self):
        """Returns original query when LLM returns empty string."""
        mock_llm = AsyncMock()
        mock_llm.chat.return_value = "   "
        result = await _rewrite_query("original query", llm=mock_llm)
        assert result == "original query"

    @pytest.mark.asyncio
    async def test_strips_whitespace(self):
        """Strips leading/trailing whitespace from rewritten query."""
        mock_llm = AsyncMock()
        mock_llm.chat.return_value = "  cleaned query  \n"
        result = await _rewrite_query("messy query", llm=mock_llm)
        assert result == "cleaned query"


# =========================================================================
# API signatures
# =========================================================================


class TestAPISignatures:
    """Verify ask() and ask_sync() accept the new parameters."""

    def test_ask_has_template_vars(self):
        """ask() accepts template_vars parameter."""
        from semantiscan.api import ask

        sig = inspect.signature(ask)
        assert "template_vars" in sig.parameters
        p = sig.parameters["template_vars"]
        assert p.default is None

    def test_ask_has_rewrite_query(self):
        """ask() accepts rewrite_query parameter."""
        from semantiscan.api import ask

        sig = inspect.signature(ask)
        assert "rewrite_query" in sig.parameters
        p = sig.parameters["rewrite_query"]
        assert p.default is False

    def test_ask_sync_has_template_vars(self):
        """ask_sync() accepts template_vars parameter."""
        from semantiscan.api import ask_sync

        sig = inspect.signature(ask_sync)
        assert "template_vars" in sig.parameters

    def test_ask_sync_has_rewrite_query(self):
        """ask_sync() accepts rewrite_query parameter."""
        from semantiscan.api import ask_sync

        sig = inspect.signature(ask_sync)
        assert "rewrite_query" in sig.parameters


# =========================================================================
# CLI: ask command new options
# =========================================================================


class TestAskCLIOptions:
    """Tests for new ask CLI options."""

    def test_ask_has_set_option(self):
        """ask command has --set option."""
        from semantiscan.cli.commands.ask import ask_command

        param_names = [p.name for p in ask_command.params]
        assert "set_values" in param_names

    def test_ask_has_values_file_option(self):
        """ask command has --values-file option."""
        from semantiscan.cli.commands.ask import ask_command

        param_names = [p.name for p in ask_command.params]
        assert "values_file" in param_names

    def test_ask_has_rewrite_query_option(self):
        """ask command has --rewrite-query option."""
        from semantiscan.cli.commands.ask import ask_command

        param_names = [p.name for p in ask_command.params]
        assert "rewrite_query" in param_names

    def test_ask_help_mentions_set(self):
        """ask --help mentions --set option."""
        from click.testing import CliRunner

        from semantiscan.cli.commands.ask import ask_command

        runner = CliRunner()
        result = runner.invoke(ask_command, ["--help"])
        assert "--set" in result.output

    def test_ask_help_mentions_values_file(self):
        """ask --help mentions --values-file option."""
        from click.testing import CliRunner

        from semantiscan.cli.commands.ask import ask_command

        runner = CliRunner()
        result = runner.invoke(ask_command, ["--help"])
        assert "--values-file" in result.output

    def test_ask_help_mentions_rewrite_query(self):
        """ask --help mentions --rewrite-query option."""
        from click.testing import CliRunner

        from semantiscan.cli.commands.ask import ask_command

        runner = CliRunner()
        result = runner.invoke(ask_command, ["--help"])
        assert "--rewrite-query" in result.output


# =========================================================================
# CLI: ask --values-file helpers
# =========================================================================


class TestAskValuesFileHelpers:
    """Tests for _load_values_file and _flatten_dict in ask.py."""

    def test_load_json_values_file(self):
        """_load_values_file parses JSON."""
        from semantiscan.cli.commands.ask import _load_values_file

        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            json.dump({"lang": "python", "focus": "security"}, f)
            f.flush()
            try:
                result = _load_values_file(f.name)
                assert result["lang"] == "python"
                assert result["focus"] == "security"
            finally:
                os.unlink(f.name)

    def test_load_toml_values_file(self):
        """_load_values_file parses TOML."""
        from semantiscan.cli.commands.ask import _load_values_file

        with tempfile.NamedTemporaryFile(mode="w", suffix=".toml", delete=False) as f:
            f.write('lang = "python"\nfocus = "security"\n')
            f.flush()
            try:
                result = _load_values_file(f.name)
                assert result["lang"] == "python"
                assert result["focus"] == "security"
            finally:
                os.unlink(f.name)

    def test_flatten_nested_dict(self):
        """_flatten_dict converts nested dicts to dot-notation keys."""
        from semantiscan.cli.commands.ask import _flatten_dict

        nested = {"a": {"b": "val1", "c": {"d": "val2"}}}
        flat = _flatten_dict(nested)
        assert flat["a.b"] == "val1"
        assert flat["a.c.d"] == "val2"

    def test_flatten_flat_dict_unchanged(self):
        """_flatten_dict leaves flat dicts unchanged."""
        from semantiscan.cli.commands.ask import _flatten_dict

        flat = {"key1": "val1", "key2": "val2"}
        result = _flatten_dict(flat)
        assert result == flat


# =========================================================================
# CLI: ingest command new options
# =========================================================================


class TestIngestCLIOptions:
    """Tests for new ingest CLI options."""

    def test_ingest_has_repo_name_option(self):
        """ingest command has --repo-name option."""
        from semantiscan.cli.commands.ingest import ingest_command

        param_names = [p.name for p in ingest_command.params]
        assert "repo_name" in param_names

    def test_ingest_has_contextual_option(self):
        """ingest command has --contextual option."""
        from semantiscan.cli.commands.ingest import ingest_command

        param_names = [p.name for p in ingest_command.params]
        assert "contextual" in param_names

    def test_ingest_help_mentions_repo_name(self):
        """ingest --help mentions --repo-name option."""
        from click.testing import CliRunner

        from semantiscan.cli.commands.ingest import ingest_command

        runner = CliRunner()
        result = runner.invoke(ingest_command, ["--help"])
        assert "--repo-name" in result.output

    def test_ingest_help_mentions_contextual(self):
        """ingest --help mentions --contextual option."""
        from click.testing import CliRunner

        from semantiscan.cli.commands.ingest import ingest_command

        runner = CliRunner()
        result = runner.invoke(ingest_command, ["--help"])
        assert "--contextual" in result.output

    def test_contextual_is_flag(self):
        """--contextual is a boolean flag (no value required)."""
        from semantiscan.cli.commands.ingest import ingest_command

        for param in ingest_command.params:
            if param.name == "contextual":
                assert param.is_flag is True
                assert param.default is False
                break
        else:
            pytest.fail("--contextual param not found")


# =========================================================================
# Deprecation warnings for legacy modules
# =========================================================================


class TestDeprecationWarnings:
    """Tests for deprecation warnings on legacy module imports."""

    def test_storage_adapter_deprecation(self):
        """Importing adapters.storage emits DeprecationWarning."""
        import importlib
        import sys
        import warnings

        mod_name = "semantiscan.adapters.storage"
        saved = sys.modules.pop(mod_name, None)
        try:
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always")
                importlib.import_module(mod_name)

                dep_warnings = [
                    x
                    for x in w
                    if issubclass(x.category, DeprecationWarning)
                    and "adapters.storage" in str(x.message)
                ]
                assert len(dep_warnings) >= 1
        finally:
            if saved is not None:
                sys.modules[mod_name] = saved

    def test_core_retrieval_removed(self):
        """core.retrieval was fully removed in v0.32 (Cluster B cleanup)."""
        import importlib
        import sys

        mod_name = "semantiscan.core.retrieval"
        saved = sys.modules.pop(mod_name, None)
        try:
            with pytest.raises(ModuleNotFoundError):
                importlib.import_module(mod_name)
        finally:
            if saved is not None:
                sys.modules[mod_name] = saved


# =========================================================================
# CLI wiring: verify args propagate through to API mocks
# =========================================================================


def _patch_ctx_adapters():
    """Return a dict of mock adapters for GlobalContext."""
    from unittest.mock import MagicMock

    return {
        "embedder": MagicMock(),
        "storage": MagicMock(),
        "llm": MagicMock(),
        "tokenizer": MagicMock(),
    }


class TestAskCLIWiring:
    """End-to-end verification that CLI args propagate to api.ask()."""

    def _invoke(self, args, query_result):
        from unittest.mock import AsyncMock, patch

        from click.testing import CliRunner

        from semantiscan.cli import cli

        runner = CliRunner()
        with (
            patch(
                "semantiscan.cli.context.GlobalContext._get_adapters",
                return_value=_patch_ctx_adapters(),
            ),
            patch(
                "semantiscan.api.ask",
                new_callable=AsyncMock,
                return_value=query_result,
            ) as mock_ask,
        ):
            result = runner.invoke(cli, args)
            return result, mock_ask

    def _sample_qr(self):
        from semantiscan.models.queries import QueryResult

        return QueryResult(
            answer="JWT auth in auth.py.",
            sources=[{"source_file": "auth.py", "start_line": 1, "score": 0.9}],
            query="how?",
            strategy_used="hybrid",
            duration_ms=50.0,
        )

    def test_single_set_flows_to_api(self):
        """--set key=value → template_vars={"key": "value"}."""
        result, mock = self._invoke(
            ["ask", "question", "--set", "lang=python"],
            self._sample_qr(),
        )
        assert result.exit_code == 0
        assert mock.call_args.kwargs["template_vars"] == {"lang": "python"}

    def test_multiple_set_merged(self):
        """Multiple --set flags merge into template_vars."""
        result, mock = self._invoke(
            ["ask", "q", "--set", "a=1", "--set", "b=2"],
            self._sample_qr(),
        )
        assert result.exit_code == 0
        tv = mock.call_args.kwargs["template_vars"]
        assert tv == {"a": "1", "b": "2"}

    def test_no_set_means_none(self):
        """Without --set, template_vars is None."""
        result, mock = self._invoke(["ask", "q"], self._sample_qr())
        assert result.exit_code == 0
        assert mock.call_args.kwargs["template_vars"] is None

    def test_rewrite_query_true(self):
        """--rewrite-query → rewrite_query=True."""
        result, mock = self._invoke(["ask", "q", "--rewrite-query"], self._sample_qr())
        assert result.exit_code == 0
        assert mock.call_args.kwargs["rewrite_query"] is True

    def test_no_rewrite_query(self):
        """--no-rewrite-query → rewrite_query=False."""
        result, mock = self._invoke(["ask", "q", "--no-rewrite-query"], self._sample_qr())
        assert result.exit_code == 0
        assert mock.call_args.kwargs["rewrite_query"] is False

    def test_values_file_json(self, tmp_path):
        """--values-file with JSON propagates template_vars."""
        vf = tmp_path / "vars.json"
        vf.write_text(json.dumps({"lang": "go", "scope": "rpc"}))
        result, mock = self._invoke(["ask", "q", "--values-file", str(vf)], self._sample_qr())
        assert result.exit_code == 0
        tv = mock.call_args.kwargs["template_vars"]
        assert tv["lang"] == "go"
        assert tv["scope"] == "rpc"

    def test_set_overrides_values_file(self, tmp_path):
        """--set overrides same key from --values-file."""
        vf = tmp_path / "vars.json"
        vf.write_text(json.dumps({"lang": "python"}))
        result, mock = self._invoke(
            ["ask", "q", "--values-file", str(vf), "--set", "lang=rust"],
            self._sample_qr(),
        )
        assert result.exit_code == 0
        assert mock.call_args.kwargs["template_vars"]["lang"] == "rust"


class TestIngestCLIWiring:
    """End-to-end verification that ingest CLI args are accepted."""

    def test_repo_name_accepted(self, tmp_path):
        from unittest.mock import AsyncMock, patch

        from click.testing import CliRunner

        from semantiscan.cli import cli
        from semantiscan.models.collections import IndexStats

        (tmp_path / "foo.py").write_text("def foo(): pass")
        stats = IndexStats(
            collection="test",
            files_found=1,
            files_to_process=1,
            files_processed=1,
            files_skipped=0,
            files_errored=0,
            chunks_created=2,
            chunks_embedded=2,
            duration_seconds=0.5,
            mode="snapshot",
        )
        runner = CliRunner()
        with (
            patch(
                "semantiscan.cli.context.GlobalContext._get_adapters",
                return_value=_patch_ctx_adapters(),
            ),
            patch("semantiscan.api.index_codebase", new_callable=AsyncMock, return_value=stats),
        ):
            result = runner.invoke(cli, ["ingest", str(tmp_path), "--repo-name", "mylib"])
            assert result.exit_code == 0

    def test_contextual_accepted(self, tmp_path):
        from unittest.mock import AsyncMock, patch

        from click.testing import CliRunner

        from semantiscan.cli import cli
        from semantiscan.models.collections import IndexStats

        (tmp_path / "bar.py").write_text("x = 1")
        stats = IndexStats(
            collection="test",
            files_found=1,
            files_to_process=1,
            files_processed=1,
            files_skipped=0,
            files_errored=0,
            chunks_created=1,
            chunks_embedded=1,
            duration_seconds=0.3,
            mode="snapshot",
        )
        runner = CliRunner()
        with (
            patch(
                "semantiscan.cli.context.GlobalContext._get_adapters",
                return_value=_patch_ctx_adapters(),
            ),
            patch("semantiscan.api.index_codebase", new_callable=AsyncMock, return_value=stats),
        ):
            result = runner.invoke(cli, ["ingest", str(tmp_path), "--contextual"])
            assert result.exit_code == 0


# =========================================================================
# Model consolidation: RetrievalMethod, RetrievalResult, RetrievalBatch
# =========================================================================


class TestRetrievalMethodEnum:
    """All strategy members of the consolidated RetrievalMethod enum."""

    def test_all_members_present(self):
        from semantiscan.models.queries import RetrievalMethod

        expected = {
            "VECTOR",
            "DENSE",
            "SPARSE",
            "HYBRID",
            "HYDE",
            "MULTI_QUERY",
            "RERANKED",
            "UNKNOWN",
        }
        assert set(RetrievalMethod.__members__.keys()) == expected

    def test_string_values(self):
        from semantiscan.models.queries import RetrievalMethod

        assert RetrievalMethod.VECTOR == "vector"
        assert RetrievalMethod.HYBRID == "hybrid"
        assert RetrievalMethod.UNKNOWN == "unknown"


class TestRetrievalResultConsolidated:
    """Consolidated RetrievalResult with classmethods and properties."""

    def test_from_dict_canonical(self):
        from semantiscan.models.queries import RetrievalResult

        d = {
            "chunk_id": "c1",
            "content": "code",
            "score": 0.85,
            "metadata": {"source_file": "f.py"},
            "strategy": "hybrid",
        }
        r = RetrievalResult.from_dict(d)
        assert r.chunk_id == "c1"
        assert r.score == 0.85

    def test_from_dict_legacy_fields(self):
        """Legacy field names (id, document, retrieval_method) are mapped."""
        from semantiscan.models.queries import RetrievalResult

        d = {
            "id": "leg-id",
            "document": "leg content",
            "score": 0.7,
            "metadata": {},
            "retrieval_method": "sparse",
        }
        r = RetrievalResult.from_dict(d)
        assert r.chunk_id == "leg-id"
        assert r.content == "leg content"
        assert r.strategy == "sparse"

    def test_from_raw_result(self):
        from semantiscan.models.queries import RetrievalResult

        r = RetrievalResult.from_raw_result(
            raw={
                "id": "raw1",
                "content": "raw",
                "score": 0.8,
                "metadata": {"source_file": "raw.py"},
            },
            method="sparse",
        )
        assert r.content == "raw"
        assert r.strategy == "sparse"

    def test_to_context_string(self):
        from semantiscan.models.queries import RetrievalResult

        r = RetrievalResult(
            chunk_id="c1",
            content="def foo(): pass",
            score=0.9,
            metadata={"source_file": "foo.py", "start_line": 1, "end_line": 5},
            strategy="vector",
        )
        ctx = r.to_context_string()
        assert "foo.py" in ctx
        assert "def foo(): pass" in ctx

    def test_chunk_type_property(self):
        from semantiscan.models.queries import RetrievalResult

        r = RetrievalResult(
            chunk_id="c1",
            content="x",
            score=0.5,
            metadata={"chunk_type": "function"},
            strategy="vector",
        )
        assert r.chunk_type == "function"

    def test_additional_score_fields(self):
        from semantiscan.models.queries import RetrievalResult

        r = RetrievalResult(
            chunk_id="c1",
            content="x",
            score=0.9,
            metadata={},
            strategy="hybrid",
            distance=0.1,
            bm25_score=12.5,
            rerank_score=0.95,
        )
        assert r.distance == 0.1
        assert r.bm25_score == 12.5
        assert r.rerank_score == 0.95


class TestRetrievalBatchConsolidated:
    """Consolidated RetrievalBatch with analytics methods."""

    def _make_batch(self):
        from semantiscan.models.queries import RetrievalBatch, RetrievalResult

        results = [
            RetrievalResult(
                chunk_id=f"c{i}",
                content=f"code {i}",
                score=score,
                metadata={"source_file": f"f{i}.py"},
                strategy="vector",
            )
            for i, score in enumerate([0.9, 0.8, 0.7, 0.6])
        ]
        return RetrievalBatch(
            results=results,
            query="test",
            strategy="vector",
            duration_ms=42.0,
        )

    def test_len(self):
        assert len(self._make_batch()) == 4

    def test_top_result(self):
        assert self._make_batch().top_result.score == 0.9

    def test_avg_score(self):
        assert abs(self._make_batch().avg_score - 0.75) < 0.01

    def test_max_min_score(self):
        b = self._make_batch()
        assert b.max_score == 0.9
        assert b.min_score == 0.6

    def test_filter_by_score(self):
        filtered = self._make_batch().filter_by_score(0.75)
        assert len(filtered.results) == 2
        assert all(r.score >= 0.75 for r in filtered.results)

    def test_deduplicate_by_chunk_id(self):
        from semantiscan.models.queries import RetrievalBatch, RetrievalResult

        r = RetrievalResult(
            chunk_id="dup",
            content="code",
            score=0.9,
            metadata={},
            strategy="vector",
        )
        batch = RetrievalBatch(results=[r, r], query="t", strategy="vector")
        assert len(batch.deduplicate(by="chunk_id").results) == 1

    def test_to_context_string(self):
        ctx = self._make_batch().to_context_string()
        assert "f0.py" in ctx
        assert "code 0" in ctx

    def test_empty_batch_safe(self):
        from semantiscan.models.queries import RetrievalBatch

        b = RetrievalBatch(results=[], query="q", strategy="vector")
        assert len(b) == 0
        assert b.top_result is None
        assert b.avg_score == 0.0

    def test_additional_fields(self):
        from semantiscan.models.queries import RetrievalBatch

        b = RetrievalBatch(
            results=[],
            query="q",
            strategy="hyde",
            total_found=100,
            hypotheticals=["h1"],
            expanded_queries=["e1", "e2"],
        )
        assert b.total_found == 100
        assert b.hypotheticals == ["h1"]
        assert b.expanded_queries == ["e1", "e2"]


class TestModelsRetrievalShimRemoved:
    """models/retrieval.py was fully removed in v0.32 (Cluster B cleanup)."""

    def test_shim_module_removed(self):
        """Importing models.retrieval now raises ModuleNotFoundError."""
        import importlib
        import sys

        mod_name = "semantiscan.models.retrieval"
        saved = sys.modules.pop(mod_name, None)
        try:
            with pytest.raises(ModuleNotFoundError):
                importlib.import_module(mod_name)
        finally:
            if saved is not None:
                sys.modules[mod_name] = saved

    def test_canonical_models_still_available(self):
        """Canonical retrieval models in semantiscan.retrieval are unaffected."""
        from semantiscan.models.queries import RetrievalBatch, RetrievalResult

        r = RetrievalResult(
            chunk_id="c1",
            content="code",
            score=0.9,
            metadata={},
            strategy="dense",
        )
        assert r.chunk_id == "c1"
        assert r.score == 0.9


# =========================================================================
# Version sync
# =========================================================================


class TestVersionSync:
    """Version strings are synchronized across entry points."""

    def test_init_version_is_0_26(self):
        import semantiscan

        assert version_to_test in semantiscan.__version__

    def test_pyproject_version(self):
        """Validates that the project version in pyproject.toml matches the expected application version.

        This test parses the TOML file structurally to avoid brittle substring matching and
        ensures the version is checked strictly within the correct project section (PEP 621).

        Raises:
            AssertionError: If pyproject.toml does not exist, lacks the version key, or
                            if the defined version does not match `version_to_test`.
        """

        project_root = Path(__file__).resolve().parents[2]
        pyproject_path = project_root / "pyproject.toml"

        assert pyproject_path.exists(), f"Critical configuration file missing: {pyproject_path}"

        with open(pyproject_path, "rb") as f:
            pyproject_data = tomllib.load(f)

        parsed_version = pyproject_data.get("project", {}).get("version")

        assert parsed_version is not None, (
            "The 'version' key is completely missing from pyproject.toml."
        )
        assert parsed_version == version_to_test, (
            f"Version mismatch detected.\n"
            f"Expected: {version_to_test}\n"
            f"Found in TOML: {parsed_version}"
        )

    def test_readme_version(self):
        from pathlib import Path

        readme = Path(__file__).parent.parent.parent / "README.md"
        if readme.exists():
            # README may still say 0.24.0 until explicitly updated
            content = readme.read_text()
            assert version_to_test in content


# =========================================================================
# Package-level exports
# =========================================================================


class TestPackageExports:
    """semantiscan.__init__ exports canonical model names."""

    def test_retrieval_method_exported(self):
        from semantiscan import RetrievalMethod

        assert RetrievalMethod.VECTOR == "vector"

    def test_retrieval_result_exported(self):
        from semantiscan import RetrievalResult

        assert hasattr(RetrievalResult, "from_dict")

    def test_retrieval_batch_exported(self):
        from semantiscan import RetrievalBatch

        assert hasattr(RetrievalBatch, "filter_by_score")

    def test_query_result_exported(self):
        from semantiscan import QueryResult

        assert hasattr(QueryResult, "to_dict")
