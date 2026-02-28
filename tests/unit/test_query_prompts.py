# tests/unit/test_query_prompts.py
"""
Unit tests for the deprecated query pipeline prompt module.

Covers:
- DEFAULT_PROMPT_TEMPLATE: contains mandatory placeholders
- DEFAULT_REWRITE_PROMPT_TEMPLATE: contains {original_query}
- load_prompt_template(): deprecation warning, fallback chain
- get_builtin_placeholder_values(): deprecation warning, all 10 builtins
- render_prompt_template(): deprecation warning, substitution, validation

References:
    IP-AUDIT-0006 — module had zero direct test references
"""

from __future__ import annotations

import os
import socket
import warnings
from pathlib import Path
from unittest.mock import patch

import pytest

from semantiscan.pipelines.query_prompts import (
    DEFAULT_PROMPT_TEMPLATE,
    DEFAULT_REWRITE_PROMPT_TEMPLATE,
    DEFAULT_TEMPLATE_FILENAME,
    get_builtin_placeholder_values,
    load_prompt_template,
    render_prompt_template,
)

# ---------------------------------------------------------------------------
# DEFAULT templates
# ---------------------------------------------------------------------------


class TestDefaultTemplates:
    """Tests for the built-in template strings."""

    def test_default_prompt_has_context(self):
        """Default template must contain {context} placeholder."""
        assert "{context}" in DEFAULT_PROMPT_TEMPLATE

    def test_default_prompt_has_question(self):
        """Default template must contain {question} placeholder."""
        assert "{question}" in DEFAULT_PROMPT_TEMPLATE

    def test_default_rewrite_has_original_query(self):
        """Rewrite template must contain {original_query}."""
        assert "{original_query}" in DEFAULT_REWRITE_PROMPT_TEMPLATE

    def test_default_template_filename(self):
        """Filename constant should be 'default_rag.tmpl'."""
        assert DEFAULT_TEMPLATE_FILENAME == "default_rag.tmpl"


# ---------------------------------------------------------------------------
# load_prompt_template (deprecated)
# ---------------------------------------------------------------------------


class TestLoadPromptTemplate:
    """Tests for the deprecated load_prompt_template function."""

    def test_deprecation_warning(self):
        """Should emit DeprecationWarning."""
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            load_prompt_template(None)
            deprecation_warnings = [x for x in w if issubclass(x.category, DeprecationWarning)]
            assert len(deprecation_warnings) >= 1
            assert "deprecated" in str(deprecation_warnings[0].message).lower()

    def test_returns_default_when_no_path(self):
        """None path should fall back to the built-in default template."""
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            template = load_prompt_template(None)
        assert "{context}" in template
        assert "{question}" in template

    def test_loads_custom_file(self, tmp_path):
        """Should load template from specified path."""
        custom = tmp_path / "custom.tmpl"
        custom.write_text("Context: {context}\nQ: {question}")

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            template = load_prompt_template(str(custom))

        assert "Context: {context}" in template

    def test_invalid_path_falls_back(self, tmp_path):
        """Non-existent path should fall back to default."""
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            template = load_prompt_template("/nonexistent/path/template.tmpl")

        assert "{context}" in template

    def test_custom_file_missing_placeholders_still_loads(self, tmp_path):
        """Custom file without mandatory placeholders should still load (with warning)."""
        bad_template = tmp_path / "bad.tmpl"
        bad_template.write_text("No placeholders here!")

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            template = load_prompt_template(str(bad_template))

        assert template == "No placeholders here!"


# ---------------------------------------------------------------------------
# get_builtin_placeholder_values (deprecated)
# ---------------------------------------------------------------------------


class TestGetBuiltinPlaceholderValues:
    """Tests for the deprecated builtin placeholder value generator."""

    def test_deprecation_warning(self):
        """Should emit DeprecationWarning."""
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            get_builtin_placeholder_values({})
            deprecation_warnings = [x for x in w if issubclass(x.category, DeprecationWarning)]
            assert len(deprecation_warnings) >= 1

    def test_all_ten_builtins_present(self):
        """All 10 documented built-in placeholders should be returned."""
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            values = get_builtin_placeholder_values({})

        expected_keys = {
            "current_date",
            "current_time",
            "current_datetime_iso",
            "username",
            "hostname",
            "cwd",
            "repo_name",
            "git_ref",
            "query_original",
            "query_rewritten",
        }
        assert expected_keys == set(values.keys())

    def test_hostname_matches(self):
        """hostname should match the actual hostname."""
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            values = get_builtin_placeholder_values({})
        assert values["hostname"] == socket.gethostname()

    def test_runtime_metadata_passthrough(self):
        """repo_name, git_ref, query_* should come from run_metadata."""
        meta = {
            "repo_name": "my-repo",
            "git_ref": "main",
            "query_original": "how does auth work?",
            "query_rewritten": "authentication implementation",
        }
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            values = get_builtin_placeholder_values(meta)

        assert values["repo_name"] == "my-repo"
        assert values["git_ref"] == "main"
        assert values["query_original"] == "how does auth work?"
        assert values["query_rewritten"] == "authentication implementation"

    def test_missing_metadata_defaults(self):
        """Missing metadata fields should produce safe fallbacks."""
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            values = get_builtin_placeholder_values({})

        assert values["repo_name"] == "[Not Applicable]"
        assert values["git_ref"] == "[Not Applicable]"
        assert values["query_original"] == ""
        assert values["query_rewritten"] == ""  # defaults to query_original


# ---------------------------------------------------------------------------
# render_prompt_template (deprecated)
# ---------------------------------------------------------------------------


class TestRenderPromptTemplate:
    """Tests for the deprecated template rendering function."""

    def _render(self, template, context="ctx", question="q", values=None, metadata=None):
        """Helper to call render with deprecation warning suppressed."""
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            return render_prompt_template(
                template_content=template,
                context_str=context,
                question=question,
                prompt_template_values=values or {},
                run_metadata=metadata or {},
            )

    def test_deprecation_warning(self):
        """Should emit DeprecationWarning."""
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            render_prompt_template("{context} {question}", "c", "q", {}, {})
            deprecation_warnings = [x for x in w if issubclass(x.category, DeprecationWarning)]
            assert len(deprecation_warnings) >= 1

    def test_basic_substitution(self):
        """context and question should be substituted."""
        result = self._render("{context} | {question}", context="ctx", question="q")
        assert "ctx | q" in result

    def test_builtin_placeholders_injected(self):
        """Built-in placeholders (hostname, etc.) should be available."""
        result = self._render("Host: {hostname}", context="c", question="q")
        assert f"Host: {socket.gethostname()}" in result

    def test_custom_values_substituted(self):
        """User-provided custom values should be available."""
        result = self._render(
            "{context} {question} {custom_key}",
            values={"custom_key": "custom_val"},
        )
        assert "custom_val" in result

    def test_custom_overrides_builtin(self):
        """Custom values should override built-in values."""
        result = self._render(
            "{hostname}",
            values={"hostname": "overridden"},
        )
        assert result.strip() == "overridden"

    def test_missing_placeholder_raises(self):
        """Template with unresolved placeholders should raise ValueError."""
        with pytest.raises(ValueError, match="without values"):
            self._render("{context} {question} {unknown_key}")

    def test_default_template_renders(self):
        """The built-in DEFAULT_PROMPT_TEMPLATE should render successfully."""
        result = self._render(DEFAULT_PROMPT_TEMPLATE, context="my context", question="my question")
        assert "my context" in result
        assert "my question" in result
