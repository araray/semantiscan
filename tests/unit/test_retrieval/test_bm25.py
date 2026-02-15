# tests/unit/test_retrieval/test_bm25.py
"""Unit tests for the BM25 keyword scoring engine.

Tests cover:
- Tokenisation (snake_case splitting, lowercase normalisation)
- Index mutation (add/remove documents, state consistency)
- Scoring (BM25 Okapi formula correctness, ordering, edge cases)
- Empty/degenerate inputs
"""

import pytest

from semantiscan.retrieval.bm25 import BM25Index

# =========================================================================
# Tokenisation
# =========================================================================


class TestTokenisation:
    """Verify _tokenize handles code identifiers correctly."""

    def test_basic_words(self):
        tokens = BM25Index._tokenize("hello world")
        assert "hello" in tokens
        assert "world" in tokens

    def test_snake_case_splitting(self):
        tokens = BM25Index._tokenize("parse_json_data")
        assert "parse" in tokens
        assert "json" in tokens
        assert "data" in tokens
        # Original compound token should also be present
        assert "parse_json_data" in tokens

    def test_lowercasing(self):
        tokens = BM25Index._tokenize("Hello WORLD FooBar")
        assert "hello" in tokens
        assert "world" in tokens
        assert "foobar" in tokens

    def test_empty_input(self):
        tokens = BM25Index._tokenize("")
        assert tokens == []

    def test_single_word(self):
        tokens = BM25Index._tokenize("function")
        assert "function" in tokens

    def test_numeric_tokens(self):
        # Tokens starting with digit should be excluded by regex
        tokens = BM25Index._tokenize("error_404 version2")
        assert "error" in tokens
        assert "version2" in tokens

    def test_underscore_prefix(self):
        tokens = BM25Index._tokenize("_private_method")
        assert "_private_method" in tokens
        assert "private" in tokens
        assert "method" in tokens

    def test_punctuation_ignored(self):
        tokens = BM25Index._tokenize("def foo(): return bar")
        assert "def" in tokens
        assert "foo" in tokens
        assert "return" in tokens
        assert "bar" in tokens


# =========================================================================
# Index Mutation
# =========================================================================


class TestIndexMutation:
    """Verify add/remove document operations and state consistency."""

    def test_add_single_document(self):
        index = BM25Index()
        index.add_documents(["hello world"], ["doc1"])
        assert index.doc_count == 1
        assert "doc1" in index.doc_lengths

    def test_add_multiple_documents(self):
        index = BM25Index()
        docs = ["def foo(): pass", "class Bar: pass", "import os"]
        ids = ["d1", "d2", "d3"]
        index.add_documents(docs, ids)
        assert index.doc_count == 3
        assert index.avgdl > 0

    def test_add_mismatched_lengths_raises(self):
        index = BM25Index()
        with pytest.raises(ValueError, match="same length"):
            index.add_documents(["a", "b"], ["id1"])

    def test_remove_document(self):
        index = BM25Index()
        index.add_documents(["foo bar baz", "hello world"], ["d1", "d2"])
        removed = index.remove_documents(["d1"])
        assert removed == 1
        assert index.doc_count == 1
        assert "d1" not in index.doc_lengths

    def test_remove_nonexistent_document(self):
        index = BM25Index()
        index.add_documents(["hello"], ["d1"])
        removed = index.remove_documents(["nonexistent"])
        assert removed == 0
        assert index.doc_count == 1

    def test_remove_updates_avgdl(self):
        index = BM25Index()
        index.add_documents(["a b c d e", "x y"], ["d1", "d2"])
        avgdl_before = index.avgdl
        index.remove_documents(["d1"])
        assert index.avgdl != avgdl_before

    def test_remove_updates_doc_freqs(self):
        index = BM25Index()
        index.add_documents(["foo bar", "foo baz"], ["d1", "d2"])
        assert index.doc_freqs.get("foo", 0) == 2
        index.remove_documents(["d1"])
        assert index.doc_freqs.get("foo", 0) == 1

    def test_add_empty_document(self):
        """Empty docs should not crash — they just produce zero tokens."""
        index = BM25Index()
        index.add_documents(["", "hello"], ["d1", "d2"])
        assert index.doc_count == 2
        assert index.doc_lengths["d1"] == 0


# =========================================================================
# Scoring
# =========================================================================


class TestScoring:
    """Verify BM25 scoring correctness and ordering."""

    @pytest.fixture()
    def loaded_index(self):
        """Index with known documents for scoring tests."""
        index = BM25Index(k1=1.5, b=0.75)
        docs = [
            "def authenticate(user, password): return check_credentials(user, password)",
            "class UserManager: def create_user(name): pass",
            "import logging; logger = logging.getLogger(__name__)",
        ]
        ids = ["auth", "user_mgr", "logging"]
        index.add_documents(docs, ids)
        return index

    def test_relevant_document_scores_highest(self, loaded_index):
        scores = loaded_index.score("authenticate user password")
        # auth doc has the most matching terms
        assert scores[0][0] == "auth"
        assert scores[0][1] > 0

    def test_irrelevant_query_scores_zero(self, loaded_index):
        scores = loaded_index.score("zzzznonexistent")
        # All scores should be 0 for a term not in any document
        for _, score in scores:
            assert score == 0.0

    def test_scoring_returns_all_docs(self, loaded_index):
        scores = loaded_index.score("user")
        assert len(scores) == 3

    def test_scores_sorted_descending(self, loaded_index):
        scores = loaded_index.score("user authenticate")
        for i in range(len(scores) - 1):
            assert scores[i][1] >= scores[i + 1][1]

    def test_score_subset_of_docs(self, loaded_index):
        scores = loaded_index.score("user", doc_ids=["auth", "user_mgr"])
        assert len(scores) == 2
        doc_ids = [s[0] for s in scores]
        assert "logging" not in doc_ids

    def test_empty_index_returns_empty(self):
        index = BM25Index()
        scores = index.score("anything")
        assert scores == []

    def test_empty_query_returns_zeros(self, loaded_index):
        scores = loaded_index.score("")
        for _, score in scores:
            assert score == 0.0

    def test_k1_parameter_effect(self):
        """Higher k1 should increase the weight of term frequency."""
        docs = ["foo foo foo foo", "foo bar"]
        ids = ["freq_heavy", "mixed"]

        low_k1 = BM25Index(k1=0.5, b=0.75)
        low_k1.add_documents(docs, ids)
        scores_low = dict(low_k1.score("foo"))

        high_k1 = BM25Index(k1=3.0, b=0.75)
        high_k1.add_documents(docs, ids)
        scores_high = dict(high_k1.score("foo"))

        # With higher k1, the difference between freq_heavy and mixed
        # should be larger (more saturation delay)
        diff_low = scores_low["freq_heavy"] - scores_low["mixed"]
        diff_high = scores_high["freq_heavy"] - scores_high["mixed"]
        assert diff_high > diff_low
