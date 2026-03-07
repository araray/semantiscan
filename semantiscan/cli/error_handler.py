# semantiscan/cli/error_handler.py
"""CLI exit code mapping per §212.5.

Maps exception types to specific exit codes for programmatic
consumption by shell scripts and CI/CD pipelines.

Exit code table:
    0   — Success
    1   — General / unhandled SemantiscanError
    2   — Usage error (Click)
    3   — ConfigurationError
    4   — StorageError (incl. CollectionNotFound/Exists, Connection)
    5   — RetrievalError (incl. NoResultsError)
    6   — IndexingError, GitIngestionError
    7   — LLMError, EmbeddingError
    8   — MetadataStoreError (incl. EntityNotFound, Migration, etc.)
    9   — CognitiveMemoryError (incl. MemoryCapacity, Consolidation)
    10  — MCPError (incl. MCPToolExecution, MCPTransport)
    130 — KeyboardInterrupt (SIGINT)

References:
    §212.5 CLI Exit Code Mapping
"""

from __future__ import annotations

import logging
import sys
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    pass

logger = logging.getLogger(__name__)


def exit_code_for_exception(exc: BaseException) -> int:
    """Return the CLI exit code for a given exception.

    Checks isinstance in most-specific-first order so that
    subclass exceptions map correctly (e.g. ``EntityNotFoundError``
    → 8, not 1).

    Args:
        exc: The exception to map.

    Returns:
        Integer exit code per §212.5.
    """
    # Lazy import to avoid circular deps at module load time.
    from semantiscan.exceptions import (
        CognitiveMemoryError,
        ConfigurationError,
        EmbeddingError,
        GitIngestionError,
        IndexingError,
        LLMError,
        MCPError,
        MetadataStoreError,
        RetrievalError,
        SemantiscanError,
        StorageError,
    )

    if isinstance(exc, KeyboardInterrupt):
        return 130
    # Order matters: most-specific first within each group.
    if isinstance(exc, ConfigurationError):
        return 3
    if isinstance(exc, StorageError):
        return 4
    if isinstance(exc, RetrievalError):
        return 5
    if isinstance(exc, GitIngestionError):
        return 6
    if isinstance(exc, IndexingError):
        return 6
    if isinstance(exc, EmbeddingError):
        return 7
    if isinstance(exc, LLMError):
        return 7
    if isinstance(exc, MetadataStoreError):
        return 8
    if isinstance(exc, CognitiveMemoryError):
        return 9
    if isinstance(exc, MCPError):
        return 10
    if isinstance(exc, SemantiscanError):
        return 1
    # Non-semantiscan exceptions
    return 1


def handle_cli_exception(exc: BaseException, *, json_output: bool = False) -> int:
    """Handle a CLI exception: log it, format output, return exit code.

    Args:
        exc: The exception that was raised.
        json_output: If True, emit JSON to stderr instead of plain text.

    Returns:
        The exit code to pass to ``sys.exit()``.
    """
    import json as _json

    from semantiscan.exceptions import SemantiscanError

    code = exit_code_for_exception(exc)

    if isinstance(exc, KeyboardInterrupt):
        # Silently exit on Ctrl+C — standard Unix behaviour.
        print("", file=sys.stderr)  # newline after ^C
        return 130

    if isinstance(exc, SemantiscanError):
        if json_output:
            print(_json.dumps(exc.to_dict(), default=str), file=sys.stderr)
        else:
            # Human-readable: "Error (code): message"
            label = exc.__class__.__name__
            print(f"Error [{label}]: {exc.message}", file=sys.stderr)
        logger.debug("CLI exit %d for %s", code, exc.__class__.__name__, exc_info=exc)
    else:
        # Unexpected / non-semantiscan exception
        if json_output:
            print(
                _json.dumps(
                    {"error": exc.__class__.__name__, "message": str(exc)},
                    default=str,
                ),
                file=sys.stderr,
            )
        else:
            print(f"Error: {exc}", file=sys.stderr)
        logger.debug("CLI exit %d for %s", code, exc.__class__.__name__, exc_info=exc)

    return code
