# tests/unit/test_template_inheritance.py
"""
Tests for Phase 4 prompt template features: inheritance and versioning.

Covers:
- Template inheritance via ``extends`` key
- System prompt inheritance (child inherits if not defined)
- User prompt inheritance (child inherits if not defined)
- Defaults merging (parent provides base, child overrides)
- Circular inheritance detection
- Max depth enforcement (3 levels)
- Missing parent detection
- Template schema version warnings
"""

from __future__ import annotations

import logging
from unittest.mock import patch

import pytest

from semantiscan.prompts.manager import (
    CURRENT_TEMPLATE_SCHEMA_VERSION,
    PromptManager,
    TemplateError,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_template(
    name: str,
    *,
    system: str = "System prompt",
    user: str = "Context: {context}\nQuestion: {question}",
    defaults: dict | None = None,
    extends: str | None = None,
    version: str | None = None,
) -> dict:
    """Build a minimal template dict."""
    tmpl: dict = {
        "name": name,
        "prompts": {"system": system, "user": user},
    }
    if defaults:
        tmpl["defaults"] = defaults
    if extends:
        tmpl["extends"] = extends
    if version:
        tmpl["version"] = version
    return tmpl


def _make_pm(*templates) -> PromptManager:
    """Create a PromptManager with given templates (no disk loading)."""
    pm = PromptManager.__new__(PromptManager)
    pm._templates = {}
    pm._user_dir = None
    pm._project_dir = None
    for tmpl in templates:
        pm._templates[tmpl["name"]] = tmpl
    return pm


# ---------------------------------------------------------------------------
# Template Inheritance
# ---------------------------------------------------------------------------


class TestTemplateInheritance:
    """Tests for the extends/inheritance mechanism."""

    def test_no_extends_returns_template_as_is(self):
        parent = _make_template("default", system="Base system", user="Q: {question}\nC: {context}")
        pm = _make_pm(parent)
        sys, usr = pm.render("default", context="ctx", question="q")
        assert "Base system" in sys
        assert "Q: q" in usr

    def test_child_inherits_system_prompt(self):
        parent = _make_template("base", system="Inherited system", user="U: {context} {question}")
        child = _make_template(
            "child",
            system="",  # empty → should inherit from parent
            user="Child user: {context} {question}",
            extends="base",
        )
        # Remove empty system to trigger inheritance
        child["prompts"].pop("system")

        pm = _make_pm(parent, child)
        sys, usr = pm.render("child", context="ctx", question="q")
        assert "Inherited system" in sys
        assert "Child user:" in usr

    def test_child_overrides_system_prompt(self):
        parent = _make_template("base", system="Parent system", user="{context} {question}")
        child = _make_template(
            "child",
            system="Child system",
            user="{context} {question}",
            extends="base",
        )
        pm = _make_pm(parent, child)
        sys, usr = pm.render("child", context="c", question="q")
        assert "Child system" in sys
        assert "Parent system" not in sys

    def test_child_inherits_user_prompt(self):
        parent = _make_template("base", system="Sys", user="Parent user: {context} {question}")
        child = _make_template("child", system="Child sys", extends="base")
        child["prompts"].pop("user")

        pm = _make_pm(parent, child)
        sys, usr = pm.render("child", context="c", question="q")
        assert "Child sys" in sys
        assert "Parent user:" in usr

    def test_defaults_merge_child_overrides_parent(self):
        parent = _make_template(
            "base",
            system="{greeting}",
            user="{tone} {context} {question}",
            defaults={"greeting": "Hello", "tone": "formal"},
        )
        child = _make_template(
            "child",
            extends="base",
            defaults={"tone": "casual"},  # overrides parent
        )
        child["prompts"] = {}  # inherit both prompts

        pm = _make_pm(parent, child)
        sys, usr = pm.render("child", context="c", question="q")
        assert "Hello" in sys  # inherited from parent defaults
        assert "casual" in usr  # overridden by child

    def test_three_level_inheritance(self):
        grandparent = _make_template("gp", system="GP system", user="{context} {question}")
        parent = _make_template("parent", extends="gp")
        parent["prompts"] = {}  # inherit all from grandparent

        child = _make_template("child", extends="parent")
        child["prompts"] = {}

        pm = _make_pm(grandparent, parent, child)
        sys, usr = pm.render("child", context="c", question="q")
        assert "GP system" in sys

    def test_depth_exceeded_stops_inheriting(self, caplog):
        """5 levels: l0 → l1 → l2 → l3 → l4; should warn at depth 3."""
        l0 = _make_template("l0", system="L0", user="{context} {question}")
        l1 = _make_template("l1", extends="l0")
        l1["prompts"] = {}
        l2 = _make_template("l2", extends="l1")
        l2["prompts"] = {}
        l3 = _make_template("l3", extends="l2")
        l3["prompts"] = {}
        l4 = _make_template("l4", extends="l3")
        l4["prompts"] = {}

        pm = _make_pm(l0, l1, l2, l3, l4)
        with caplog.at_level(logging.WARNING, logger="semantiscan.prompts.manager"):
            # Should not crash, but warn about depth
            sys, usr = pm.render("l4", context="c", question="q")
        assert any("depth exceeded" in r.message for r in caplog.records)

    def test_circular_self_reference_raises(self):
        tmpl = _make_template("loop", extends="loop", user="{context} {question}")
        pm = _make_pm(tmpl)
        with pytest.raises(TemplateError, match="extends itself"):
            pm.render("loop", context="c", question="q")

    def test_missing_parent_raises(self):
        child = _make_template("orphan", extends="nonexistent", user="{context} {question}")
        pm = _make_pm(child)
        with pytest.raises(TemplateError, match="not registered"):
            pm.render("orphan", context="c", question="q")


# ---------------------------------------------------------------------------
# Template Versioning
# ---------------------------------------------------------------------------


class TestTemplateVersioning:
    def test_matching_version_no_warning(self, caplog):
        tmpl = _make_template(
            "versioned",
            version=CURRENT_TEMPLATE_SCHEMA_VERSION,
            user="{context} {question}",
        )
        pm = _make_pm()
        with caplog.at_level(logging.WARNING, logger="semantiscan.prompts.manager"):
            pm.register_template(tmpl)
        assert not any("schema" in r.message.lower() for r in caplog.records)

    def test_different_major_version_warns(self, caplog):
        tmpl = _make_template(
            "old_version",
            version="2.0",  # different major than 1.x
            user="{context} {question}",
        )
        pm = _make_pm()
        with caplog.at_level(logging.WARNING, logger="semantiscan.prompts.manager"):
            pm.register_template(tmpl)
        assert any("schema v2.0" in r.message for r in caplog.records)

    def test_same_major_different_minor_no_warning(self, caplog):
        tmpl = _make_template(
            "minor_bump",
            version="1.5",  # same major as 1.0
            user="{context} {question}",
        )
        pm = _make_pm()
        with caplog.at_level(logging.WARNING, logger="semantiscan.prompts.manager"):
            pm.register_template(tmpl)
        assert not any("schema" in r.message.lower() for r in caplog.records)

    def test_no_version_field_no_warning(self, caplog):
        tmpl = _make_template("no_ver", user="{context} {question}")
        pm = _make_pm()
        with caplog.at_level(logging.WARNING, logger="semantiscan.prompts.manager"):
            pm.register_template(tmpl)
        assert not any("schema" in r.message.lower() for r in caplog.records)

    def test_unparseable_version_debug_log(self, caplog):
        tmpl = _make_template("bad_ver", version="abc", user="{context} {question}")
        pm = _make_pm()
        with caplog.at_level(logging.DEBUG, logger="semantiscan.prompts.manager"):
            pm.register_template(tmpl)
        # Should not raise, just debug log
        assert pm.has_template("bad_ver")

    def test_current_version_constant_exists(self):
        assert CURRENT_TEMPLATE_SCHEMA_VERSION
        assert "." in CURRENT_TEMPLATE_SCHEMA_VERSION
