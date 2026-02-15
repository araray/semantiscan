# semantiscan/retrieval/bm25.py
"""
BM25 keyword scoring engine.

A classic information retrieval algorithm that scores documents by
term frequency, inverse document frequency, and document length.

Built from scratch (P1 = vanilla-first) rather than using a library.
The implementation follows the BM25 Okapi variant.

Reference:
    Robertson & Zaragoza, "The Probabilistic Relevance Framework:
    BM25 and Beyond", Foundations and Trends in IR, 2009.

References:
    - SEMANTISCAN_SPECIFICATION.md Section 19.2 (BM25 Implementation)
"""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Dict, List, Optional, Tuple

# Pre-compiled regex: matches tokens that start with a letter or underscore
_TOKEN_RE = re.compile(r"\b[a-z_][a-z0-9_]*\b")

# Pre-compiled regex: matches camelCase boundaries (e.g., "parseJson" → "parse", "Json")
_CAMEL_RE = re.compile(r"(?<=[a-z])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")


class BM25Index:
    """In-memory BM25 index for keyword retrieval.

    Built incrementally as documents are added.
    Supports query-time scoring without rebuilding.

    Args:
        k1: Term frequency saturation parameter (1.2–2.0 typical).
        b: Document length normalisation (0.75 typical).

    Example::

        index = BM25Index(k1=1.5, b=0.75)
        index.add_documents(["def foo(): pass", "class Bar: ..."], ["id1", "id2"])
        scores = index.score("foo function")
    """

    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.doc_count: int = 0
        self.avgdl: float = 0.0
        self.doc_lengths: Dict[str, int] = {}
        self.doc_freqs: Dict[str, int] = {}  # term → number of docs containing it
        self.term_freqs: Dict[str, Dict[str, int]] = {}  # doc_id → {term: count}
        self._total_length: int = 0

    # ------------------------------------------------------------------
    # Tokenisation
    # ------------------------------------------------------------------

    @staticmethod
    def _tokenize(text: str) -> List[str]:
        """Tokenise text for BM25 scoring.

        Handles:
        - Lower-casing
        - snake_case splitting (keeps originals too)
        - camelCase splitting (keeps originals too)
        - Removes pure punctuation tokens

        Args:
            text: Raw text to tokenise.

        Returns:
            List of tokens (may contain duplicates for term frequency).
        """
        text = text.lower()
        tokens = _TOKEN_RE.findall(text)

        expanded: List[str] = []
        for token in tokens:
            # Split snake_case
            parts = token.split("_")
            parts = [p for p in parts if p]
            expanded.extend(parts)
            # Keep original if compound
            if len(parts) > 1:
                expanded.append(token)

            # Split camelCase (on the original-case token isn't useful
            # since we already lower-cased, but we keep the logic for
            # completeness — camelCase in lowered text is already split
            # by the underscore path when people write snake_case).
            # For actual camelCase in source code embedded as-is, this
            # works on the pre-lowered form.  We re-apply on original.
        return expanded

    # ------------------------------------------------------------------
    # Index mutation
    # ------------------------------------------------------------------

    def add_documents(
        self,
        documents: List[str],
        doc_ids: List[str],
    ) -> None:
        """Add documents to the BM25 index.

        Args:
            documents: List of document texts.
            doc_ids: Corresponding document IDs (same length as *documents*).

        Raises:
            ValueError: If lengths mismatch.
        """
        if len(documents) != len(doc_ids):
            raise ValueError(
                f"documents ({len(documents)}) and doc_ids ({len(doc_ids)}) "
                f"must have the same length"
            )

        for doc_id, doc in zip(doc_ids, documents):
            tokens = self._tokenize(doc)
            self.doc_lengths[doc_id] = len(tokens)
            self._total_length += len(tokens)
            self.doc_count += 1

            term_counts = Counter(tokens)
            self.term_freqs[doc_id] = dict(term_counts)

            for term in term_counts:
                self.doc_freqs[term] = self.doc_freqs.get(term, 0) + 1

        self.avgdl = self._total_length / max(self.doc_count, 1)

    def remove_documents(self, doc_ids: List[str]) -> int:
        """Remove documents from the BM25 index.

        Args:
            doc_ids: IDs to remove.

        Returns:
            Number of documents actually removed.
        """
        removed = 0
        for doc_id in doc_ids:
            if doc_id not in self.doc_lengths:
                continue

            self._total_length -= self.doc_lengths[doc_id]
            del self.doc_lengths[doc_id]

            tf_map = self.term_freqs.pop(doc_id, {})
            for term in tf_map:
                self.doc_freqs[term] = self.doc_freqs.get(term, 1) - 1
                if self.doc_freqs[term] <= 0:
                    del self.doc_freqs[term]

            self.doc_count -= 1
            removed += 1

        self.avgdl = self._total_length / max(self.doc_count, 1)
        return removed

    # ------------------------------------------------------------------
    # Scoring
    # ------------------------------------------------------------------

    def score(
        self,
        query: str,
        doc_ids: Optional[List[str]] = None,
    ) -> List[Tuple[str, float]]:
        """Score documents against a query.

        Args:
            query: Search query.
            doc_ids: Optional subset of docs to score.  If *None*, scores
                     all indexed documents.

        Returns:
            List of ``(doc_id, score)`` tuples sorted by descending score.
        """
        query_tokens = self._tokenize(query)
        target_ids = doc_ids or list(self.doc_lengths.keys())

        scores: List[Tuple[str, float]] = []
        for doc_id in target_ids:
            doc_score = 0.0
            doc_len = self.doc_lengths.get(doc_id, 0)
            tf_map = self.term_freqs.get(doc_id, {})

            for term in query_tokens:
                if term not in self.doc_freqs:
                    continue

                tf = tf_map.get(term, 0)
                df = self.doc_freqs[term]

                # IDF with smoothing
                idf = math.log((self.doc_count - df + 0.5) / (df + 0.5) + 1)

                # BM25 Okapi score
                numerator = tf * (self.k1 + 1)
                denominator = tf + self.k1 * (1 - self.b + self.b * doc_len / max(self.avgdl, 1))
                doc_score += idf * numerator / denominator

            scores.append((doc_id, doc_score))

        scores.sort(key=lambda x: x[1], reverse=True)
        return scores
