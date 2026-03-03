# tests/unit/test_graph/test_query_classifier.py
"""
Unit tests for graph-aware query classification.

Covers validation checklist items:
    V-VIII-21: classify_query_for_graph() correctly classifies structural queries.
    V-VIII-22: classify_query_for_graph() correctly classifies global sensemaking queries.
    + edge cases: disabled graph, empty queries, dependency queries.
"""

import pytest

from semantiscan.graph.query_classifier import classify_query_for_graph

# =========================================================================
# V-VIII-21: Structural queries
# =========================================================================


class TestStructuralClassification:
    """V-VIII-21: Structural queries are correctly identified."""

    def test_calls_pattern(self):
        result = classify_query_for_graph("what calls the login function?")
        assert result.needs_graph is True
        assert result.query_type == "structural"
        assert result.recommended_pattern == "graph_enhanced"

    def test_called_by_pattern(self):
        result = classify_query_for_graph("which functions are called by main?")
        assert result.needs_graph is True
        assert result.query_type == "structural"

    def test_imports_pattern(self):
        result = classify_query_for_graph("what does auth.py import?")
        assert result.needs_graph is True
        assert result.query_type == "structural"

    def test_imported_by_pattern(self):
        result = classify_query_for_graph("which modules is utils imported by?")
        assert result.needs_graph is True

    def test_inherits_pattern(self):
        result = classify_query_for_graph("what class inherits from BaseModel?")
        assert result.needs_graph is True
        assert result.query_type == "structural"

    def test_extends_pattern(self):
        result = classify_query_for_graph("which classes extend the UserMixin?")
        assert result.needs_graph is True

    def test_implements_pattern(self):
        result = classify_query_for_graph("what implements the Protocol interface?")
        assert result.needs_graph is True

    def test_contains_pattern(self):
        result = classify_query_for_graph("what is contained in the auth module?")
        assert result.needs_graph is True

    def test_defined_in_pattern(self):
        result = classify_query_for_graph("where is the User class defined in?")
        assert result.needs_graph is True


# =========================================================================
# Dependency queries
# =========================================================================


class TestDependencyClassification:
    """Dependency queries are correctly identified."""

    def test_depends_on(self):
        result = classify_query_for_graph("what does the auth module depend on?")
        assert result.needs_graph is True
        assert result.query_type == "dependency"

    def test_used_by(self):
        result = classify_query_for_graph("which components is the database used by?")
        assert result.needs_graph is True
        assert result.query_type == "dependency"

    def test_requires(self):
        result = classify_query_for_graph("what does this function require?")
        assert result.needs_graph is True

    def test_upstream_downstream(self):
        result = classify_query_for_graph("what are the downstream consumers?")
        assert result.needs_graph is True
        assert result.query_type == "dependency"

    def test_impact(self):
        result = classify_query_for_graph("what would be affected by changing this?")
        assert result.needs_graph is True


# =========================================================================
# V-VIII-22: Sensemaking queries
# =========================================================================


class TestSensemakingClassification:
    """V-VIII-22: Sensemaking queries are correctly identified."""

    def test_overview(self):
        result = classify_query_for_graph("give me an overview of the architecture")
        assert result.needs_graph is True
        assert result.query_type == "sensemaking"
        assert result.recommended_pattern == "parallel_fusion"

    def test_relationships_between(self):
        result = classify_query_for_graph(
            "what are the relationships between auth and user modules?"
        )
        assert result.needs_graph is True
        assert result.query_type == "sensemaking"

    def test_how_things_connect(self):
        result = classify_query_for_graph("how do the services connect to each other?")
        assert result.needs_graph is True

    def test_high_level(self):
        result = classify_query_for_graph("what's the high-level design of this system?")
        assert result.needs_graph is True

    def test_big_picture(self):
        result = classify_query_for_graph("show me the big picture of the codebase")
        assert result.needs_graph is True


# =========================================================================
# General / no graph signal
# =========================================================================


class TestGeneralClassification:
    """Queries without graph signal classify as general."""

    def test_simple_question(self):
        result = classify_query_for_graph("how does authentication work?")
        assert result.needs_graph is False
        assert result.query_type == "general"
        assert result.recommended_pattern == "vector"

    def test_factual_query(self):
        result = classify_query_for_graph("what is the default timeout value?")
        assert result.needs_graph is False

    def test_code_snippet_query(self):
        result = classify_query_for_graph("show me the database connection code")
        assert result.needs_graph is False


# =========================================================================
# Edge cases
# =========================================================================


class TestEdgeCases:
    """Edge cases: disabled graph, empty queries."""

    def test_graph_disabled(self):
        result = classify_query_for_graph("what calls login?", graph_enabled=False)
        assert result.needs_graph is False
        assert result.query_type == "general"

    def test_empty_query(self):
        result = classify_query_for_graph("")
        assert result.needs_graph is False

    def test_whitespace_only(self):
        result = classify_query_for_graph("   ")
        assert result.needs_graph is False

    def test_confidence_is_bounded(self):
        """Confidence should be in [0, 1]."""
        result = classify_query_for_graph(
            "what calls and imports and inherits and is contained in this?"
        )
        assert 0.0 <= result.confidence <= 1.0

    def test_reasoning_populated(self):
        """Reasoning string should be non-empty for graph queries."""
        result = classify_query_for_graph("what calls the login function?")
        assert result.reasoning != ""
