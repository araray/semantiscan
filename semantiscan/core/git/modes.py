# semantiscan/core/git/modes.py
"""
Git ingestion modes for semantiscan.

Modes:
- snapshot: Index current state at a specific ref
- incremental: Only index files changed since last ingestion
- historical: Index all commits in a range
- historical_delta: Index only changed files per commit

Each mode provides different tradeoffs between coverage, efficiency,
and historical context preservation.

Phase 8 Implementation - UNIFIED_IMPLEMENTATION_PLAN.md Section 10
"""

from enum import Enum
from typing import Optional


class IngestionMode(str, Enum):
    """
    Git-aware ingestion modes.

    Modes control how the ingestor processes files from a Git repository,
    balancing between full coverage and incremental efficiency.

    Attributes:
        SNAPSHOT: Index all files at a specific ref (HEAD by default).
            Best for: Initial indexing, fresh start.
            Performance: O(n) where n = total files.

        INCREMENTAL: Index only files changed since last ingestion.
            Best for: Regular updates, CI/CD pipelines.
            Performance: O(m) where m = changed files since last run.
            Requires: State file tracking last ingested commit.

        HISTORICAL: Index all files at each commit in a range.
            Best for: Full repository history analysis.
            Performance: O(c * n) where c = commits, n = avg files/commit.
            Warning: Can be very slow for large repositories.

        HISTORICAL_DELTA: Index only changed files at each commit.
            Best for: Efficient historical analysis.
            Performance: O(c * m) where c = commits, m = avg changes/commit.
            Preserves: Commit-level context for each indexed file.
    """

    SNAPSHOT = "snapshot"
    INCREMENTAL = "incremental"
    HISTORICAL = "historical"
    HISTORICAL_DELTA = "historical_delta"

    @property
    def tracks_history(self) -> bool:
        """
        Whether this mode preserves version history information.

        Returns:
            True if mode indexes multiple commits with history tracking.
        """
        return self in (IngestionMode.HISTORICAL, IngestionMode.HISTORICAL_DELTA)

    @property
    def requires_state(self) -> bool:
        """
        Whether this mode requires persistent state tracking.

        Returns:
            True if mode needs to track last ingestion state.
        """
        return self == IngestionMode.INCREMENTAL

    @property
    def is_delta_based(self) -> bool:
        """
        Whether this mode only processes changed files.

        Returns:
            True if mode filters to changed files only.
        """
        return self in (IngestionMode.INCREMENTAL, IngestionMode.HISTORICAL_DELTA)

    @classmethod
    def from_string(cls, mode_str: str) -> "IngestionMode":
        """
        Create IngestionMode from string value.

        Args:
            mode_str: String representation of mode.

        Returns:
            Corresponding IngestionMode enum value.

        Raises:
            ValueError: If mode_str doesn't match any known mode.
        """
        mode_lower = mode_str.lower().strip()
        for mode in cls:
            if mode.value == mode_lower:
                return mode

        valid_modes = [m.value for m in cls]
        raise ValueError(
            f"Unknown ingestion mode '{mode_str}'. Valid modes: {', '.join(valid_modes)}"
        )

    @classmethod
    def get_default(cls) -> "IngestionMode":
        """
        Get the default ingestion mode.

        Returns:
            SNAPSHOT as the default mode for new ingestions.
        """
        return cls.SNAPSHOT

    def describe(self) -> str:
        """
        Get human-readable description of this mode.

        Returns:
            Description string for user-facing display.
        """
        descriptions = {
            IngestionMode.SNAPSHOT: (
                "Index current state at a specific ref (default: HEAD). "
                "Best for initial indexing or fresh rebuilds."
            ),
            IngestionMode.INCREMENTAL: (
                "Index only files changed since last ingestion. "
                "Best for regular updates and CI/CD pipelines."
            ),
            IngestionMode.HISTORICAL: (
                "Index all files at each commit in a range. "
                "Best for comprehensive history analysis (slow for large repos)."
            ),
            IngestionMode.HISTORICAL_DELTA: (
                "Index only changed files at each commit. "
                "Best for efficient historical analysis with commit context."
            ),
        }
        return descriptions.get(self, f"Unknown mode: {self.value}")


# Default mode constant for easy access
DEFAULT_INGESTION_MODE = IngestionMode.SNAPSHOT


def validate_mode_for_operation(
    mode: IngestionMode,
    has_state_file: bool = False,
    start_ref: Optional[str] = None,
    end_ref: Optional[str] = None,
) -> tuple[bool, Optional[str]]:
    """
    Validate that an ingestion mode is appropriate for the given operation.

    Args:
        mode: The ingestion mode to validate.
        has_state_file: Whether a state file exists for incremental tracking.
        start_ref: Start ref for historical modes (optional).
        end_ref: End ref for historical modes (optional).

    Returns:
        Tuple of (is_valid, error_message).
        If valid, error_message is None.
    """
    if mode == IngestionMode.INCREMENTAL and not has_state_file:
        return (
            False,
            "INCREMENTAL mode requires an existing state file. "
            "Run SNAPSHOT mode first to establish baseline.",
        )

    if mode.tracks_history:
        if not end_ref:
            return (
                False,
                f"{mode.value.upper()} mode requires at least an end_ref "
                "(e.g., 'HEAD' or a specific commit/tag).",
            )

    return (True, None)
