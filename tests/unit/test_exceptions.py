# tests/unit/test_exceptions.py
"""
Tests for semantiscan custom exception hierarchy.

Verifies:
- Exception hierarchy and inheritance
- to_dict() serialization
- Specialized exception constructors
- Error code assignment
"""

import pytest

from semantiscan.exceptions import (
    ChunkingError,
    CollectionExistsError,
    CollectionNotFoundError,
    ConfigurationError,
    DimensionMismatchError,
    EmbeddingError,
    IncrementalStateError,
    IndexingError,
    LLMError,
    NoResultsError,
    RetrievalError,
    SemantiscanError,
    StorageConnectionError,
    StorageError,
    TemplateError,
    UnsupportedLanguageError,
)


class TestExceptionHierarchy:
    """Verify the inheritance tree matches the spec."""

    def test_base_exception_is_exception(self):
        """SemantiscanError inherits from Exception."""
        assert issubclass(SemantiscanError, Exception)

    @pytest.mark.parametrize(
        "exc_class,parent_class",
        [
            (ConfigurationError, SemantiscanError),
            (StorageError, SemantiscanError),
            (CollectionNotFoundError, StorageError),
            (CollectionExistsError, StorageError),
            (StorageConnectionError, StorageError),
            (EmbeddingError, SemantiscanError),
            (DimensionMismatchError, EmbeddingError),
            (ChunkingError, SemantiscanError),
            (UnsupportedLanguageError, ChunkingError),
            (RetrievalError, SemantiscanError),
            (NoResultsError, RetrievalError),
            (LLMError, SemantiscanError),
            (IndexingError, SemantiscanError),
            (IncrementalStateError, IndexingError),
            (TemplateError, SemantiscanError),
        ],
    )
    def test_exception_hierarchy(self, exc_class, parent_class):
        """Each exception class inherits from its documented parent."""
        assert issubclass(exc_class, parent_class)

    def test_catching_base_catches_all(self):
        """Catching SemantiscanError catches any semantiscan exception."""
        # Exceptions with simple string constructors
        for exc_cls in [
            ConfigurationError,
            StorageError,
            EmbeddingError,
            ChunkingError,
            RetrievalError,
            LLMError,
            IndexingError,
            TemplateError,
        ]:
            with pytest.raises(SemantiscanError):
                raise exc_cls("test")

        # Exceptions with specialized constructors
        with pytest.raises(SemantiscanError):
            raise CollectionNotFoundError("test")
        with pytest.raises(SemantiscanError):
            raise DimensionMismatchError(expected=384, actual=768)


class TestSemantiscanError:
    """Tests for the base SemantiscanError."""

    def test_basic_construction(self):
        """Can construct with just a message."""
        err = SemantiscanError("Something failed")
        assert str(err) == "Something failed"
        assert err.message == "Something failed"
        assert err.code == "SemantiscanError"
        assert err.details == {}
        assert err.cause is None

    def test_with_all_fields(self):
        """Can construct with all optional fields."""
        cause = ValueError("underlying error")
        err = SemantiscanError(
            "Op failed",
            code="OP_FAILED",
            details={"key": "value"},
            cause=cause,
        )
        assert err.code == "OP_FAILED"
        assert err.details == {"key": "value"}
        assert err.cause is cause

    def test_to_dict(self):
        """to_dict() produces a serializable dict."""
        err = SemantiscanError(
            "test error",
            code="TEST_ERR",
            details={"count": 42},
        )
        d = err.to_dict()
        assert d["error"] == "SemantiscanError"
        assert d["code"] == "TEST_ERR"
        assert d["message"] == "test error"
        assert d["details"]["count"] == 42

    def test_repr(self):
        """__repr__ includes class name and code."""
        err = SemantiscanError("msg", code="CODE")
        r = repr(err)
        assert "SemantiscanError" in r
        assert "CODE" in r


class TestSpecializedExceptions:
    """Tests for exceptions with custom constructors."""

    def test_collection_not_found(self):
        """CollectionNotFoundError has collection_name attr."""
        err = CollectionNotFoundError("my-collection")
        assert err.collection_name == "my-collection"
        assert "my-collection" in str(err)
        assert err.code == "COLLECTION_NOT_FOUND"
        assert err.details["collection"] == "my-collection"

    def test_collection_exists(self):
        """CollectionExistsError has collection_name attr."""
        err = CollectionExistsError("existing-coll")
        assert err.collection_name == "existing-coll"
        assert err.code == "COLLECTION_EXISTS"

    def test_dimension_mismatch(self):
        """DimensionMismatchError has expected/actual attrs."""
        err = DimensionMismatchError(expected=384, actual=768)
        assert err.expected == 384
        assert err.actual == 768
        assert "384" in str(err)
        assert "768" in str(err)
        assert err.code == "DIMENSION_MISMATCH"

    def test_unsupported_language(self):
        """UnsupportedLanguageError has language/file_path attrs."""
        err = UnsupportedLanguageError("brainfuck", file_path="/tmp/hello.bf")
        assert err.language == "brainfuck"
        assert err.file_path == "/tmp/hello.bf"
        assert "brainfuck" in str(err)
        assert "/tmp/hello.bf" in str(err)

    def test_unsupported_language_no_file(self):
        """UnsupportedLanguageError works without file_path."""
        err = UnsupportedLanguageError("cobol")
        assert err.file_path is None

    def test_no_results(self):
        """NoResultsError has query/strategy attrs."""
        err = NoResultsError("how does auth work?", strategy="hybrid")
        assert err.query == "how does auth work?"
        assert err.strategy == "hybrid"
        assert err.code == "NO_RESULTS"

    def test_incremental_state_error(self):
        """IncrementalStateError has state_path attr."""
        err = IncrementalStateError("/var/data/state.json")
        assert err.state_path == "/var/data/state.json"
        assert err.code == "INCREMENTAL_STATE_ERROR"
