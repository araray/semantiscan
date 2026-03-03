# semantiscan/graph/query_classifier.py
"""
Graph-aware query classification (§102).

Classifies user queries to determine whether graph-enhanced retrieval
would add value.  Uses lightweight heuristics (no LLM call) to detect
structural, dependency, and sensemaking queries.

Query Types:
    - **structural**: References code relationships (calls, imports, inherits).
    - **dependency**: Asks about what depends on / is used by something.
    - **sensemaking**: Asks for overview / architecture / how things fit together.
    - **general**: No graph signal detected; use standard vector retrieval.

Design Decisions:
    - Heuristic-only (no LLM) for latency — classification must be <1ms.
    - Conservative: defaults to ``general`` when uncertain.
    - Extensible via pattern lists, not code changes.

References:
    - Spec §102:  Graph-Enhanced Query Routing
    - Spec V-VIII-21, V-VIII-22: Validation checklist
"""

from __future__ import annotations

import re

from .models import GraphQueryClassification

# =============================================================================
# PATTERN LISTS
# =============================================================================

# Structural query patterns — references to code relationships
_STRUCTURAL_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"\b(call[s]?|calling|called\s+by|invoke[s]?)\b", re.IGNORECASE),
    re.compile(r"\b(import[s]?|importing|imported\s+by)\b", re.IGNORECASE),
    re.compile(r"\b(inherit[s]?|extends?|subclass|parent\s+class)\b", re.IGNORECASE),
    re.compile(r"\b(implement[s]?|implementing)\b", re.IGNORECASE),
    re.compile(r"\b(references?|refers?\s+to)\b", re.IGNORECASE),
    re.compile(r"\b(contains?|contained\s+in|defined\s+in)\b", re.IGNORECASE),
]

# Dependency query patterns — asks about usage relationships
_DEPENDENCY_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"\b(depends?\s+on|dependencies|dependent)\b", re.IGNORECASE),
    re.compile(r"\b(used\s+by|uses?|consumers?|consumed\s+by)\b", re.IGNORECASE),
    re.compile(r"\b(requires?|required\s+by|needs?)\b", re.IGNORECASE),
    re.compile(r"\b(affect[s]?|impact[s]?|affected\s+by)\b", re.IGNORECASE),
    re.compile(r"\b(upstream|downstream)\b", re.IGNORECASE),
]

# Sensemaking query patterns — overview / architecture questions
_SENSEMAKING_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"\b(overview|architecture|structure|design)\b", re.IGNORECASE),
    re.compile(r"\b(how\s+(?:does|do)\s+.*\s+fit|how\s+.*\s+connect)\b", re.IGNORECASE),
    re.compile(r"\b(relationships?\s+between|connections?\s+between)\b", re.IGNORECASE),
    re.compile(r"\b(graph|topology|hierarchy|tree)\b", re.IGNORECASE),
    re.compile(r"\b(modules?\s+interact|components?\s+interact)\b", re.IGNORECASE),
    re.compile(r"\b(high.level|big\s+picture|broad\s+view)\b", re.IGNORECASE),
]


# =============================================================================
# CLASSIFIER
# =============================================================================


def classify_query_for_graph(
    query: str,
    *,
    graph_enabled: bool = True,
) -> GraphQueryClassification:
    """Classify a query for graph-enhanced retrieval routing.

    Examines the query text against pattern lists to determine
    whether structural, dependency, or sensemaking retrieval
    would improve results.

    Args:
        query:         User query text.
        graph_enabled: Whether graph features are available.
                       If False, always returns ``needs_graph=False``.

    Returns:
        A ``GraphQueryClassification`` with the routing decision.

    Examples:
        >>> result = classify_query_for_graph("what calls the login function?")
        >>> result.needs_graph
        True
        >>> result.query_type
        'structural'

        >>> result = classify_query_for_graph("explain authentication")
        >>> result.needs_graph
        False
        >>> result.query_type
        'general'
    """
    if not graph_enabled or not query.strip():
        return GraphQueryClassification(
            needs_graph=False,
            query_type="general",
            confidence=1.0,
            recommended_pattern="vector",
            reasoning="Graph disabled or empty query.",
        )

    # Score each category
    structural_score = _score_patterns(query, _STRUCTURAL_PATTERNS)
    dependency_score = _score_patterns(query, _DEPENDENCY_PATTERNS)
    sensemaking_score = _score_patterns(query, _SENSEMAKING_PATTERNS)

    # Determine winner
    scores = {
        "structural": structural_score,
        "dependency": dependency_score,
        "sensemaking": sensemaking_score,
    }
    best_type = max(scores, key=scores.get)  # type: ignore[arg-type]
    best_score = scores[best_type]

    # Threshold: at least one pattern match to qualify
    if best_score < 1.0:
        return GraphQueryClassification(
            needs_graph=False,
            query_type="general",
            confidence=1.0 - max(scores.values()) * 0.5,
            recommended_pattern="vector",
            reasoning="No graph-relevant patterns detected.",
        )

    # Map query type to recommended pattern
    pattern_map = {
        "structural": "graph_enhanced",
        "dependency": "graph_enhanced",
        "sensemaking": "parallel_fusion",
    }

    confidence = min(best_score / 3.0, 1.0)  # Normalize to [0, 1]

    return GraphQueryClassification(
        needs_graph=True,
        query_type=best_type,
        confidence=confidence,
        recommended_pattern=pattern_map.get(best_type, "graph_enhanced"),
        reasoning=f"Matched {int(best_score)} {best_type} pattern(s).",
    )


def _score_patterns(query: str, patterns: list[re.Pattern[str]]) -> float:
    """Count how many patterns match the query.

    Args:
        query:    User query text.
        patterns: Compiled regex patterns to test.

    Returns:
        Number of matching patterns (float for scoring compatibility).
    """
    return float(sum(1 for p in patterns if p.search(query)))
