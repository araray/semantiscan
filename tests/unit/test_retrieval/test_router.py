# tests/unit/test_retrieval/test_router.py
"""Unit tests for query routing heuristics.

Tests cover:
- Short query → vector
- Conceptual question → hyde (when enabled)
- Complex query → multi_query (when enabled)
- Default fallback → hybrid
- Disabled strategies
"""

from semantiscan.retrieval.router import route_query


class TestShortQueries:
    """≤3 words should route to vector (symbol lookup)."""

    def test_single_word(self):
        assert route_query("authenticate") == "vector"

    def test_two_words(self):
        assert route_query("parse json") == "vector"

    def test_three_words(self):
        assert route_query("get user name") == "vector"

    def test_empty_query(self):
        assert route_query("") == "vector"


class TestConceptualQuestions:
    """How/why/explain questions → hyde (when enabled)."""

    def test_how_question_hyde_enabled(self):
        assert (
            route_query(
                "how does authentication work in the API",
                hyde_enabled=True,
            )
            == "hyde"
        )

    def test_why_question_hyde_enabled(self):
        assert (
            route_query(
                "why is the database connection pooled",
                hyde_enabled=True,
            )
            == "hyde"
        )

    def test_explain_question_hyde_enabled(self):
        assert (
            route_query(
                "explain the retry mechanism for failed requests",
                hyde_enabled=True,
            )
            == "hyde"
        )

    def test_what_is_question_hyde_enabled(self):
        assert (
            route_query(
                "what is the purpose of the middleware layer",
                hyde_enabled=True,
            )
            == "hyde"
        )

    def test_hyde_disabled_falls_through(self):
        result = route_query(
            "how does authentication work in the API",
            hyde_enabled=False,
        )
        # Should NOT route to hyde when disabled
        assert result != "hyde"


class TestComplexQueries:
    """Long/multi-part queries → multi_query (when enabled)."""

    def test_long_query_multi_query_enabled(self):
        query = "find all the places where user authentication tokens are validated and refreshed and cached"
        assert route_query(query, multi_query_enabled=True) == "multi_query"

    def test_multi_part_with_and_keyword(self):
        assert (
            route_query(
                "error handling and retry logic for database connections",
                multi_query_enabled=True,
            )
            == "multi_query"
        )

    def test_multi_query_disabled_falls_through(self):
        query = "find all the places where user authentication tokens are validated and refreshed"
        result = route_query(query, multi_query_enabled=False)
        assert result != "multi_query"


class TestDefaultFallback:
    """Queries that don't match special patterns → default strategy."""

    def test_medium_query_defaults_to_hybrid(self):
        assert route_query("user authentication flow diagram") == "hybrid"

    def test_custom_default_strategy(self):
        assert (
            route_query(
                "user authentication flow",
                default_strategy="vector",
            )
            == "vector"
        )


class TestPriorityOrder:
    """Short-query rule takes priority over conceptual/complex rules."""

    def test_short_how_routes_to_vector(self):
        # "how auth" is ≤3 words → vector, not hyde
        assert route_query("how auth works", hyde_enabled=True) == "vector"

    def test_short_and_routes_to_vector(self):
        # "foo and bar" is ≤3 words → vector, not multi_query
        assert route_query("foo and bar", multi_query_enabled=True) == "vector"

    def test_short_calls_routes_to_vector(self):
        # "calls login" is ≤3 words → vector, not graph_enhanced
        assert route_query("calls login", graph_enabled=True) == "vector"


class TestGraphEnhancedRouting:
    """Graph-relevant queries → graph_enhanced (when enabled)."""

    def test_calls_pattern(self):
        assert (
            route_query(
                "what calls the login function in auth module",
                graph_enabled=True,
            )
            == "graph_enhanced"
        )

    def test_imports_pattern(self):
        assert (
            route_query(
                "which files import the database module",
                graph_enabled=True,
            )
            == "graph_enhanced"
        )

    def test_inherits_pattern(self):
        assert (
            route_query(
                "what class inherits from BaseModel in models",
                graph_enabled=True,
            )
            == "graph_enhanced"
        )

    def test_depends_on_pattern(self):
        assert (
            route_query(
                "what does the auth service depend on exactly",
                graph_enabled=True,
            )
            == "graph_enhanced"
        )

    def test_used_by_pattern(self):
        assert (
            route_query(
                "which components is the cache used by today",
                graph_enabled=True,
            )
            == "graph_enhanced"
        )

    def test_graph_disabled_falls_through(self):
        result = route_query(
            "what calls the login function in auth",
            graph_enabled=False,
        )
        assert result != "graph_enhanced"

    def test_graph_takes_priority_over_hyde(self):
        """Graph patterns match before HyDE conceptual patterns."""
        result = route_query(
            "how does the auth module import the crypto module",
            graph_enabled=True,
            hyde_enabled=True,
        )
        assert result == "graph_enhanced"
