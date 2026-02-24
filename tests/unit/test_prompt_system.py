# tests/unit/test_prompt_system.py
"""
Comprehensive tests for the unified prompt system (Phase 4 revival).

Covers:
- Built-in variable injection in PromptManager.render()
- Safe substitution (str.replace vs str.format)
- get_builtin_vars() function
- Environment variable support (SEMANTISCAN_PROMPT_DIR, SEMANTISCAN_PROMPT_TEMPLATE_PATH)
- Deprecation warnings on legacy query_prompts.py functions
- _build_prompt_with_vars() tuple return and PromptManager integration
- Variable precedence: builtins → defaults → extra_vars → mandatory

References:
    - semantiscan_feature_revival_plan.md, Phase 4
    - IP-AUDIT: Prompt system unification
"""

from __future__ import annotations

import os
import re
import warnings
from datetime import datetime
from pathlib import Path
from unittest.mock import patch

import pytest

from semantiscan.prompts import PromptManager, TemplateError, get_builtin_vars
from semantiscan.prompts.manager import _safe_substitute

# =========================================================================
# get_builtin_vars
# =========================================================================


class TestGetBuiltinVars:
    """Tests for the get_builtin_vars() function."""

    def test_returns_all_expected_keys(self):
        """All 10 built-in variable keys are present."""
        result = get_builtin_vars()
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
        assert set(result.keys()) == expected_keys

    def test_date_format(self):
        """current_date is YYYY-MM-DD format."""
        result = get_builtin_vars()
        assert re.match(r"\d{4}-\d{2}-\d{2}$", result["current_date"])

    def test_time_format(self):
        """current_time is HH:MM:SS format."""
        result = get_builtin_vars()
        assert re.match(r"\d{2}:\d{2}:\d{2}$", result["current_time"])

    def test_iso_datetime_parseable(self):
        """current_datetime_iso is valid ISO format."""
        result = get_builtin_vars()
        # Should not raise
        datetime.fromisoformat(result["current_datetime_iso"])

    def test_hostname_nonempty(self):
        """hostname is a non-empty string."""
        result = get_builtin_vars()
        assert isinstance(result["hostname"], str)
        assert len(result["hostname"]) > 0

    def test_cwd_is_absolute_path(self):
        """cwd is an absolute path string."""
        result = get_builtin_vars()
        assert Path(result["cwd"]).is_absolute()

    def test_defaults_without_metadata(self):
        """Without run_metadata, repo/git/query use defaults."""
        result = get_builtin_vars()
        assert result["repo_name"] == "[Not Applicable]"
        assert result["git_ref"] == "[Not Applicable]"
        assert result["query_original"] == ""
        assert result["query_rewritten"] == ""

    def test_none_metadata_same_as_no_args(self):
        """Passing None explicitly behaves same as no args."""
        result = get_builtin_vars(None)
        assert result["repo_name"] == "[Not Applicable]"

    def test_run_metadata_populates_fields(self):
        """Run metadata values populate the corresponding keys."""
        meta = {
            "repo_name": "semantiscan",
            "git_ref": "v0.32.0",
            "query_original": "what is foo?",
            "query_rewritten": "explain function foo",
        }
        result = get_builtin_vars(meta)
        assert result["repo_name"] == "semantiscan"
        assert result["git_ref"] == "v0.32.0"
        assert result["query_original"] == "what is foo?"
        assert result["query_rewritten"] == "explain function foo"

    def test_partial_metadata(self):
        """Partial metadata fills what's available, defaults the rest."""
        result = get_builtin_vars({"repo_name": "myrepo"})
        assert result["repo_name"] == "myrepo"
        assert result["git_ref"] == "[Not Applicable]"
        assert result["query_original"] == ""

    def test_username_from_env(self):
        """username reads from USER env var."""
        with patch.dict(os.environ, {"USER": "testuser"}, clear=False):
            result = get_builtin_vars()
            assert result["username"] == "testuser"


# =========================================================================
# _safe_substitute
# =========================================================================


class TestSafeSubstitute:
    """Tests for the safe placeholder substitution function."""

    def test_basic_substitution(self):
        """Simple placeholders are replaced."""
        result = _safe_substitute("Hello {name}!", {"name": "World"})
        assert result == "Hello World!"

    def test_multiple_placeholders(self):
        """Multiple different placeholders in one template."""
        result = _safe_substitute(
            "{greeting} {name}, today is {date}",
            {"greeting": "Hi", "name": "Alice", "date": "Monday"},
        )
        assert result == "Hi Alice, today is Monday"

    def test_repeated_placeholder(self):
        """Same placeholder used multiple times."""
        result = _safe_substitute("{x} and {x}", {"x": "foo"})
        assert result == "foo and foo"

    def test_curly_braces_in_values(self):
        """Values containing { and } don't cause errors."""
        code = 'def f():\n    return {"a": 1}'
        result = _safe_substitute("Code:\n{context}", {"context": code})
        assert code in result

    def test_unmatched_placeholders_preserved(self):
        """Placeholders without values are left as-is."""
        result = _safe_substitute("{known} and {unknown}", {"known": "yes"})
        assert result == "yes and {unknown}"

    def test_empty_value(self):
        """Empty string value is valid."""
        result = _safe_substitute("X={val}Y", {"val": ""})
        assert result == "X=Y"

    def test_format_would_fail_but_safe_works(self):
        """str.format() would raise KeyError here; safe_substitute doesn't."""
        template = "Context:\n{context}\n\nNote: use dict['key']"
        # str.format would fail on the ['key'] part
        result = _safe_substitute(template, {"context": "some code"})
        assert "some code" in result
        assert "dict['key']" in result


# =========================================================================
# PromptManager.render() — built-in variable injection
# =========================================================================


class TestPromptManagerBuiltinVars:
    """Tests for built-in variable injection during render."""

    def test_default_template_renders(self):
        """Default template renders with context and question."""
        pm = PromptManager()
        system, user = pm.render("default", context="code", question="why?")
        assert "code" in user
        assert "why?" in user
        assert isinstance(system, str)

    def test_builtin_vars_available_in_custom_template(self):
        """Built-in vars like {current_date} are available in templates."""
        pm = PromptManager()
        pm.register_template(
            {
                "name": "test_builtins",
                "prompts": {
                    "system": "Today is {current_date}. Host: {hostname}",
                    "user": "Context:\n{context}\n\nQuestion: {question}",
                },
                "defaults": {},
            }
        )
        system, user = pm.render("test_builtins", context="ctx", question="q")
        # current_date should be substituted with today's date
        assert re.match(r"Today is \d{4}-\d{2}-\d{2}\.", system)
        assert "ctx" in user

    def test_run_metadata_populates_repo_name(self):
        """run_metadata passes through to built-in vars."""
        pm = PromptManager()
        pm.register_template(
            {
                "name": "git_aware",
                "prompts": {
                    "system": "Analyzing {repo_name} at {git_ref}",
                    "user": "{context}\n{question}",
                },
                "defaults": {},
            }
        )
        system, user = pm.render(
            "git_aware",
            context="code",
            question="q",
            run_metadata={"repo_name": "semantiscan", "git_ref": "main"},
        )
        assert "semantiscan" in system
        assert "main" in system

    def test_extra_vars_override_builtins(self):
        """extra_vars take precedence over built-in vars."""
        pm = PromptManager()
        pm.register_template(
            {
                "name": "override_test",
                "prompts": {
                    "system": "Date: {current_date}",
                    "user": "{context}\n{question}",
                },
                "defaults": {},
            }
        )
        system, _ = pm.render(
            "override_test",
            context="c",
            question="q",
            extra_vars={"current_date": "2099-12-31"},
        )
        assert "2099-12-31" in system

    def test_template_defaults_override_builtins(self):
        """Template defaults take precedence over built-in vars."""
        pm = PromptManager()
        pm.register_template(
            {
                "name": "default_override",
                "prompts": {
                    "system": "User: {username}",
                    "user": "{context}\n{question}",
                },
                "defaults": {"username": "custom_user"},
            }
        )
        system, _ = pm.render("default_override", context="c", question="q")
        assert "custom_user" in system

    def test_mandatory_vars_override_everything(self):
        """context and question always win, even if in extra_vars."""
        pm = PromptManager()
        system, user = pm.render(
            "default",
            context="REAL_CONTEXT",
            question="REAL_QUESTION",
            extra_vars={"context": "FAKE", "question": "FAKE"},
        )
        # Mandatory override happens because they're set last
        assert "REAL_CONTEXT" in user
        assert "REAL_QUESTION" in user

    def test_code_with_curly_braces_in_context(self):
        """Code context with { and } doesn't break rendering."""
        pm = PromptManager()
        code = 'if x:\n    d = {"key": [1,2,3]}\n    print(f"{d}")'
        system, user = pm.render("default", context=code, question="explain")
        assert '{"key": [1,2,3]}' in user


# =========================================================================
# PromptManager — env var support
# =========================================================================


class TestPromptManagerEnvVars:
    """Tests for environment variable configuration."""

    def test_prompt_dir_env_var(self, tmp_path):
        """SEMANTISCAN_PROMPT_DIR overrides user template directory."""
        # Create a template in a custom dir
        tmpl_dir = tmp_path / "custom_prompts"
        tmpl_dir.mkdir()
        tmpl_file = tmpl_dir / "custom.toml"
        tmpl_file.write_text(
            '[template]\nname = "env_custom"\n'
            "[template.prompts]\n"
            'system = "custom system"\n'
            'user = "{context}\\n{question}"\n',
            encoding="utf-8",
        )

        with patch.dict(os.environ, {"SEMANTISCAN_PROMPT_DIR": str(tmpl_dir)}):
            pm = PromptManager(load_builtins=True)
            assert pm.has_template("env_custom")

    def test_prompt_template_path_env_var(self, tmp_path):
        """SEMANTISCAN_PROMPT_TEMPLATE_PATH loads a specific template file."""
        tmpl_file = tmp_path / "special.toml"
        tmpl_file.write_text(
            '[template]\nname = "special"\n'
            "[template.prompts]\n"
            'system = "special system"\n'
            'user = "{context}\\n{question}"\n',
            encoding="utf-8",
        )

        with patch.dict(os.environ, {"SEMANTISCAN_PROMPT_TEMPLATE_PATH": str(tmpl_file)}):
            pm = PromptManager(load_builtins=True)
            assert pm.has_template("special")

    def test_prompt_template_path_missing_file(self, tmp_path):
        """Missing SEMANTISCAN_PROMPT_TEMPLATE_PATH logs warning, doesn't crash."""
        with patch.dict(
            os.environ,
            {"SEMANTISCAN_PROMPT_TEMPLATE_PATH": str(tmp_path / "nonexistent.toml")},
        ):
            # Should not raise
            pm = PromptManager(load_builtins=True)
            assert pm.has_template("default")  # builtins still available

    def test_explicit_user_dir_overrides_env(self, tmp_path):
        """Explicit user_dir parameter takes precedence over env var."""
        env_dir = tmp_path / "env_dir"
        env_dir.mkdir()
        explicit_dir = tmp_path / "explicit_dir"
        explicit_dir.mkdir()

        with patch.dict(os.environ, {"SEMANTISCAN_PROMPT_DIR": str(env_dir)}):
            pm = PromptManager(user_dir=explicit_dir, load_builtins=False)
            # Should use explicit_dir, not env_dir
            assert pm._user_dir == explicit_dir


# =========================================================================
# Deprecation warnings on legacy query_prompts.py
# =========================================================================


class TestLegacyDeprecation:
    """Tests that legacy query_prompts.py functions emit deprecation warnings."""

    def test_load_prompt_template_deprecation(self):
        """load_prompt_template emits DeprecationWarning."""
        from semantiscan.pipelines.query_prompts import load_prompt_template

        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            result = load_prompt_template(None)
            assert len(w) >= 1
            dep_warnings = [x for x in w if issubclass(x.category, DeprecationWarning)]
            assert len(dep_warnings) >= 1
            assert "v0.32.0" in str(dep_warnings[0].message)
            assert "PromptManager" in str(dep_warnings[0].message)
            # Should still work (backward compat)
            assert "{context}" in result
            assert "{question}" in result

    def test_render_prompt_template_deprecation(self):
        """render_prompt_template emits DeprecationWarning."""
        from semantiscan.pipelines.query_prompts import render_prompt_template

        template = "Context: {context}\nQuestion: {question}"
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            result = render_prompt_template(template, "my code", "what is this?", {}, {})
            dep_warnings = [x for x in w if issubclass(x.category, DeprecationWarning)]
            assert len(dep_warnings) >= 1
            assert "v0.32.0" in str(dep_warnings[0].message)
            # Should still work
            assert "my code" in result
            assert "what is this?" in result

    def test_get_builtin_placeholder_values_deprecation(self):
        """get_builtin_placeholder_values emits DeprecationWarning."""
        from semantiscan.pipelines.query_prompts import get_builtin_placeholder_values

        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            result = get_builtin_placeholder_values({})
            dep_warnings = [x for x in w if issubclass(x.category, DeprecationWarning)]
            assert len(dep_warnings) >= 1
            assert "get_builtin_vars" in str(dep_warnings[0].message)
            # Should still return the expected keys
            assert "current_date" in result
            assert "hostname" in result


# =========================================================================
# _build_prompt_with_vars integration
# =========================================================================


class TestBuildPromptWithVarsIntegration:
    """Integration tests for _build_prompt_with_vars with PromptManager."""

    def test_returns_tuple(self):
        """Returns (system, user) tuple."""
        from semantiscan.api import _build_prompt_with_vars

        result = _build_prompt_with_vars("ctx", "q", None, "sys")
        assert isinstance(result, tuple)
        assert len(result) == 2

    def test_default_template_used_without_template_key(self):
        """Without 'template' in vars, uses 'default' template."""
        from semantiscan.api import _build_prompt_with_vars

        system, user = _build_prompt_with_vars("my code", "explain this", None, "system prompt")
        # Should contain the context and question from default template
        assert "my code" in user
        assert "explain this" in user

    def test_run_metadata_forwarded(self):
        """run_metadata is forwarded to PromptManager for built-in vars."""
        from semantiscan.api import _build_prompt_with_vars

        # Register a custom template that uses built-in vars
        from semantiscan.prompts import PromptManager

        pm = PromptManager()
        # The default template doesn't use {repo_name}, but the function
        # should pass run_metadata through without error
        system, user = _build_prompt_with_vars(
            "ctx",
            "q",
            None,
            "sys",
            run_metadata={"repo_name": "test_repo"},
        )
        assert "ctx" in user

    def test_safe_substitution_through_api(self):
        """Code with curly braces passes through safely via api layer."""
        from semantiscan.api import _build_prompt_with_vars

        code = 'x = {"a": 1}\nprint(f"{x}")'
        system, user = _build_prompt_with_vars(code, "what is x?", None, "sys")
        assert '{"a": 1}' in user


# =========================================================================
# Variable precedence
# =========================================================================


class TestVariablePrecedence:
    """Tests for the variable override chain:
    builtins → defaults → extra_vars → mandatory (context, question).
    """

    def _make_pm_with_template(self):
        """Create a PromptManager with a test template using all variable levels."""
        pm = PromptManager()
        pm.register_template(
            {
                "name": "precedence",
                "prompts": {
                    "system": "user={username} date={current_date} custom={custom_key}",
                    "user": "{context}\n{question}",
                },
                "defaults": {"custom_key": "from_defaults", "username": "default_user"},
            }
        )
        return pm

    def test_defaults_override_builtins(self):
        """Template defaults override built-in vars."""
        pm = self._make_pm_with_template()
        system, _ = pm.render("precedence", context="c", question="q")
        # username should be "default_user" (from defaults), not the env username
        assert "default_user" in system
        assert "from_defaults" in system

    def test_extra_vars_override_defaults(self):
        """extra_vars override template defaults."""
        pm = self._make_pm_with_template()
        system, _ = pm.render(
            "precedence",
            context="c",
            question="q",
            extra_vars={"custom_key": "from_extra", "username": "extra_user"},
        )
        assert "from_extra" in system
        assert "extra_user" in system

    def test_mandatory_context_always_wins(self):
        """context and question always use the explicit values."""
        pm = self._make_pm_with_template()
        _, user = pm.render(
            "precedence",
            context="FINAL_CONTEXT",
            question="FINAL_QUESTION",
            extra_vars={"context": "should_be_overridden"},
        )
        assert "FINAL_CONTEXT" in user
        assert "FINAL_QUESTION" in user
