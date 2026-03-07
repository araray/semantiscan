# tests/unit/test_cli_error_handler.py
"""Tests for CLI exit code mapping (§212.5).

Validates that ``exit_code_for_exception()`` maps each exception type
to the correct exit code, and that ``handle_cli_exception()`` formats
output correctly for both plain-text and JSON modes.

References:
    - §212.5 CLI Exit Code Mapping
"""

from __future__ import annotations

import pytest

from semantiscan.cli.error_handler import exit_code_for_exception, handle_cli_exception
from semantiscan.exceptions import (
    CognitiveMemoryError,
    CollectionNotFoundError,
    ConfigurationError,
    ConsolidationError,
    CyclicDependencyError,
    EmbeddingError,
    EntityNotFoundError,
    EvaluationError,
    GitIngestionError,
    GraphConnectionError,
    GraphError,
    IndexingError,
    LLMError,
    MCPError,
    MCPToolExecutionError,
    MCPTransportError,
    MemoryCapacityError,
    MetadataStoreError,
    MigrationError,
    NamespaceConflictError,
    NoResultsError,
    RetrievalError,
    SemantiscanError,
    StorageConnectionError,
    StorageError,
)


class TestExitCodeMapping:
    """Verify §212.5 exit code table."""

    @pytest.mark.parametrize(
        "exc, expected_code",
        [
            # 3 — ConfigurationError
            (ConfigurationError("bad config"), 3),
            # 4 — StorageError family
            (StorageError("write failed"), 4),
            (CollectionNotFoundError("my_coll"), 4),
            (StorageConnectionError("unreachable"), 4),
            # 5 — RetrievalError family
            (RetrievalError("strategy failed"), 5),
            (NoResultsError("q", "hybrid"), 5),
            # 6 — IndexingError / GitIngestionError
            (IndexingError("batch failed"), 6),
            (GitIngestionError("clone failed"), 6),
            # 7 — LLMError / EmbeddingError
            (LLMError("timeout"), 7),
            (EmbeddingError("rate limit"), 7),
            # 8 — MetadataStoreError family
            (MetadataStoreError("operation failed"), 8),
            (EntityNotFoundError("e1"), 8),
            (NamespaceConflictError("e1"), 8),
            (MigrationError("0001"), 8),
            # 9 — CognitiveMemoryError family
            (CognitiveMemoryError("tier overflow"), 9),
            (MemoryCapacityError("working", 55, 50), 9),
            (ConsolidationError("sweep failed"), 9),
            # 10 — MCPError family
            (MCPError("server crash"), 10),
            (MCPToolExecutionError("tool failed"), 10),
            (MCPTransportError("transport down"), 10),
            # 1 — Generic SemantiscanError
            (SemantiscanError("unknown"), 1),
            (EvaluationError("eval failed"), 1),  # No specific code for evaluation
            # 1 — Non-semantiscan exception
            (RuntimeError("unexpected"), 1),
            (ValueError("bad input"), 1),
        ],
    )
    def test_exit_code(self, exc, expected_code):
        """Each exception type maps to the correct exit code."""
        assert exit_code_for_exception(exc) == expected_code

    def test_keyboard_interrupt(self):
        """KeyboardInterrupt maps to exit code 130."""
        assert exit_code_for_exception(KeyboardInterrupt()) == 130

    def test_subclass_specificity(self):
        """Subclass exceptions use their parent's exit code, not 1."""
        # CyclicDependencyError → GraphError → SemantiscanError
        # GraphError doesn't have a dedicated exit code, so → 1
        assert exit_code_for_exception(CyclicDependencyError()) == 1
        # GraphConnectionError → GraphError → 1
        assert exit_code_for_exception(GraphConnectionError("unreachable")) == 1


class TestHandleCliException:
    """Test handle_cli_exception output formatting."""

    def test_plain_text_output(self, capsys):
        """Plain-text mode prints human-readable error to stderr."""
        exc = ConfigurationError("Missing required key: llm.model")
        code = handle_cli_exception(exc, json_output=False)
        assert code == 3
        captured = capsys.readouterr()
        assert "ConfigurationError" in captured.err
        assert "Missing required key" in captured.err

    def test_json_output(self, capsys):
        """JSON mode prints structured error to stderr."""
        import json

        exc = StorageError("Write failed", code="STORAGE_WRITE_FAILED")
        code = handle_cli_exception(exc, json_output=True)
        assert code == 4
        captured = capsys.readouterr()
        data = json.loads(captured.err)
        assert data["error"] == "StorageError"
        assert data["code"] == "STORAGE_WRITE_FAILED"

    def test_keyboard_interrupt_silent(self, capsys):
        """KeyboardInterrupt produces minimal output."""
        code = handle_cli_exception(KeyboardInterrupt(), json_output=False)
        assert code == 130

    def test_non_semantiscan_exception(self, capsys):
        """Non-semantiscan exceptions still produce output."""
        code = handle_cli_exception(RuntimeError("oops"), json_output=False)
        assert code == 1
        captured = capsys.readouterr()
        assert "oops" in captured.err
