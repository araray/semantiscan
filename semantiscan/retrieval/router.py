# semantiscan/retrieval/router.py
"""
Query router: heuristic-based retrieval strategy selection.

Analyses the query to choose the best retrieval strategy before
executing the search.  Routing decisions are based on query
characteristics (length, keywords, question patterns).

Phase 9C Enhancement (§102):
    - Structural/dependency queries → graph_enhanced.
    - Temporal queries → graph_enhanced (with temporal awareness).
    - Sensemaking queries → graph_enhanced (parallel fusion mode).

References:
    - SEMANTISCAN_SPECIFICATION.md Section 22 (Query Routing)
    - Spec §102: Graph-Enhanced Query Routing
"""

from __future__ import annotations

import logging
import re

logger = logging.getLogger(__name__)


def route_query(
    query: str,
    *,
    default_strategy: str = "hybrid",
    hyde_enabled: bool = False,
    multi_query_enabled: bool = False,
    graph_enabled: bool = False,
    temporal_enabled: bool = False,
) -> str:
    """Select retrieval strategy based on query characteristics.

    Routing heuristics (evaluated in order):

    1. Very short (<=3 words) -> ``"vector"`` (likely a symbol lookup).
    2. Graph-relevant structural/dependency query -> ``"graph_enhanced"``
       (if graph enabled; benefits from graph traversal).
    3. Temporal query ("before the migration", "as of commit") ->
       ``"graph_enhanced"`` (if graph + temporal enabled).
    4. Natural-language "how/why/explain" question -> ``"hyde"``
       (if enabled; benefits most from hypothetical generation).
    5. Complex / multi-part question -> ``"multi_query"``
       (if enabled; benefits from query decomposition).
    6. Everything else -> *default_strategy* (typically ``"hybrid"``).

    Args:
        query: User's query string.
        default_strategy: Fallback strategy name.
        hyde_enabled: Whether HyDE strategy is available.
        multi_query_enabled: Whether multi-query is available.
        graph_enabled: Whether graph-enhanced retrieval is available.
        temporal_enabled: Whether temporal-aware queries are enabled.

    Returns:
        Strategy name: ``"vector"``, ``"hybrid"``, ``"hyde"``,
        ``"multi_query"``, or ``"graph_enhanced"``.
    """
    words = query.split()
    word_count = len(words)

    # Rule 1: very short -> likely a symbol/identifier lookup
    if word_count <= 3:
        logger.debug("Short query (%d words) -> vector strategy", word_count)
        return "vector"

    query_lower = query.lower()

    # Rule 2: graph-relevant structural/dependency queries
    if graph_enabled:
        _GRAPH_PATTERNS = re.compile(
            r"\b(call[s]?|called\s+by|import[s]?|imported\s+by|"
            r"depends?\s+on|used\s+by|inherit[s]?|extends?|"
            r"upstream|downstream|relationship[s]?\s+between)\b"
        )
        if _GRAPH_PATTERNS.search(query_lower):
            logger.debug("Structural/dependency query -> graph_enhanced strategy")
            return "graph_enhanced"

    # Rule 3: temporal queries (§102.2 - Pattern 5 routing)
    if graph_enabled and temporal_enabled:
        _TEMPORAL_PATTERNS = re.compile(
            r"\b(before\s+the|after\s+the|as\s+of\b|at\s+the\s+time|"
            r"prior\s+to|since\s+the|before\s+\w+\s+migration|"
            r"as\s+of\s+commit|historical|before\s+the\s+refactor|"
            r"before\s+the\s+redesign)\b"
        )
        if _TEMPORAL_PATTERNS.search(query_lower):
            logger.debug("Temporal query -> graph_enhanced strategy")
            return "graph_enhanced"

    # Rule 4: natural-language "how/why/explain" question -> HyDE
    _CONCEPTUAL_PATTERNS = re.compile(
        r"\b(how|why|explain|describe|what does|what is|overview|summarize)\b"
    )
    if hyde_enabled and _CONCEPTUAL_PATTERNS.search(query_lower):
        logger.debug("Conceptual question detected -> hyde strategy")
        return "hyde"

    # Rule 5: complex multi-part -> multi-query
    _MULTI_PART_PATTERNS = re.compile(r"\b(and|also|plus|additionally|as well as)\b")
    if multi_query_enabled and (word_count > 12 or _MULTI_PART_PATTERNS.search(query_lower)):
        logger.debug("Complex/multi-part query -> multi_query strategy")
        return "multi_query"

    # Rule 6: default
    logger.debug("No special routing; using default strategy '%s'", default_strategy)
    return default_strategy
