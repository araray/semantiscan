# semantiscan/retrieval/router.py
"""
Query router: heuristic-based retrieval strategy selection.

Analyses the query to choose the best retrieval strategy before
executing the search.  Routing decisions are based on query
characteristics (length, keywords, question patterns).

References:
    - SEMANTISCAN_SPECIFICATION.md Section 22 (Query Routing)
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
) -> str:
    """Select retrieval strategy based on query characteristics.

    Routing heuristics (evaluated in order):

    1. Very short (≤3 words) → ``"vector"`` (likely a symbol lookup).
    2. Natural-language question with "how/why/explain" → ``"hyde"``
       (if enabled; benefits most from hypothetical generation).
    3. Complex / multi-part question → ``"multi_query"``
       (if enabled; benefits from query decomposition).
    4. Everything else → *default_strategy* (typically ``"hybrid"``).

    Args:
        query: User's query string.
        default_strategy: Fallback strategy name.
        hyde_enabled: Whether HyDE strategy is available.
        multi_query_enabled: Whether multi-query is available.
        graph_enabled: Whether graph-enhanced retrieval is available.

    Returns:
        Strategy name: ``"vector"``, ``"hybrid"``, ``"hyde"``, or ``"multi_query"``.
    """
    words = query.split()
    word_count = len(words)

    # Rule 1: very short → likely a symbol/identifier lookup
    if word_count <= 3:
        logger.debug("Short query (%d words) → vector strategy", word_count)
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
            logger.debug("Structural/dependency query detected \u2192 graph_enhanced strategy")
            return "graph_enhanced"

    # Rule 3: natural-language "how/why/explain" question → HyDE
    _CONCEPTUAL_PATTERNS = re.compile(
        r"\b(how|why|explain|describe|what does|what is|overview|summarize)\b"
    )
    if hyde_enabled and _CONCEPTUAL_PATTERNS.search(query_lower):
        logger.debug("Conceptual question detected → hyde strategy")
        return "hyde"

    # Rule 4: complex multi-part → multi-query
    _MULTI_PART_PATTERNS = re.compile(r"\b(and|also|plus|additionally|as well as)\b")
    if multi_query_enabled and (word_count > 12 or _MULTI_PART_PATTERNS.search(query_lower)):
        logger.debug("Complex/multi-part query → multi_query strategy")
        return "multi_query"

    # Rule 5: default
    logger.debug("No special routing; using default strategy '%s'", default_strategy)
    return default_strategy
