# tests/unit/test_ingest_stats.py
"""
Unit tests for ``semantiscan.pipelines.ingest_stats.IngestionStats``.

Covers:
- Initialization and reset
- All increment/add methods
- Run metadata
- Duration calculation and formatting
- Success determination logic
- Summary dict serialisation
- Rich table output (log_summary)

References:
    - SEMANTISCAN_AUDIT_REPORT.md, IP-AUDIT-0006
"""

from __future__ import annotations

import io
import time
from unittest.mock import patch

import pytest

from semantiscan.pipelines.ingest_stats import IngestionStats

# =========================================================================
# Initialization and reset
# =========================================================================


class TestIngestionStatsInit:
    """Test construction and ``reset()``."""

    def test_default_counters_zero(self):
        """All counters are zero after construction."""
        stats = IngestionStats()
        assert stats.processed_files_total == 0
        assert stats.processed_commits_count == 0
        assert stats.total_initial_chunks == 0
        assert stats.total_final_chunks == 0
        assert stats.sub_chunked_count == 0
        assert stats.files_with_errors_total == 0
        assert stats.commits_failed_processing == 0
        assert stats.commits_analysis_failed == 0
        assert stats.total_queued_for_embedding == 0
        assert stats.total_queued_for_storage == 0

    def test_default_flags_false(self):
        """Failure flags are False after construction."""
        stats = IngestionStats()
        assert stats.git_checkout_failed is False
        assert stats.commit_details_failed_initial is False

    def test_default_metadata(self):
        """Default metadata fields are empty/zero."""
        stats = IngestionStats()
        assert stats.repo_name == ""
        assert stats.target_ref == ""
        assert stats.mode == "snapshot"
        assert stats.start_time == 0.0

    def test_reset_clears_state(self):
        """``reset()`` returns all counters to defaults."""
        stats = IngestionStats()
        stats.processed_files_total = 42
        stats.git_checkout_failed = True
        stats.repo_name = "my-repo"
        stats.total_queued_for_embedding = 100

        stats.reset()

        assert stats.processed_files_total == 0
        assert stats.git_checkout_failed is False
        assert stats.repo_name == ""
        assert stats.total_queued_for_embedding == 0


# =========================================================================
# Increment / add methods
# =========================================================================


class TestIngestionStatsIncrements:
    """Test all increment and add methods."""

    def test_increment_processed_files(self):
        stats = IngestionStats()
        stats.increment_processed_files()
        assert stats.processed_files_total == 1
        stats.increment_processed_files(5)
        assert stats.processed_files_total == 6

    def test_increment_processed_commits(self):
        stats = IngestionStats()
        stats.increment_processed_commits(3)
        assert stats.processed_commits_count == 3

    def test_increment_failed_commits(self):
        stats = IngestionStats()
        stats.increment_failed_commits()
        stats.increment_failed_commits(2)
        assert stats.commits_failed_processing == 3

    def test_increment_failed_commit_analysis(self):
        stats = IngestionStats()
        stats.increment_failed_commit_analysis(4)
        assert stats.commits_analysis_failed == 4

    def test_increment_files_with_errors(self):
        stats = IngestionStats()
        stats.increment_files_with_errors(2)
        assert stats.files_with_errors_total == 2

    def test_add_initial_chunks(self):
        stats = IngestionStats()
        stats.add_initial_chunks(10)
        stats.add_initial_chunks(5)
        assert stats.total_initial_chunks == 15

    def test_add_sub_chunked(self):
        stats = IngestionStats()
        stats.add_sub_chunked(3)
        assert stats.sub_chunked_count == 3

    def test_add_queued_for_embedding(self):
        stats = IngestionStats()
        stats.add_queued_for_embedding(50)
        assert stats.total_queued_for_embedding == 50

    def test_add_queued_for_storage(self):
        stats = IngestionStats()
        stats.add_queued_for_storage(25)
        assert stats.total_queued_for_storage == 25


# =========================================================================
# Failure flag setters
# =========================================================================


class TestIngestionStatsFlags:
    """Test failure flag setters."""

    def test_set_git_checkout_failed(self):
        stats = IngestionStats()
        stats.set_git_checkout_failed()
        assert stats.git_checkout_failed is True

    def test_set_commit_details_failed_initial(self):
        stats = IngestionStats()
        stats.set_commit_details_failed_initial()
        assert stats.commit_details_failed_initial is True


# =========================================================================
# Run metadata
# =========================================================================


class TestIngestionStatsMetadata:
    """Test ``set_run_metadata``."""

    def test_sets_metadata_fields(self):
        stats = IngestionStats()
        stats.set_run_metadata("my-repo", "main", "incremental")
        assert stats.repo_name == "my-repo"
        assert stats.target_ref == "main"
        assert stats.mode == "incremental"

    def test_sets_start_time(self):
        stats = IngestionStats()
        before = time.time()
        stats.set_run_metadata("repo", "HEAD", "snapshot")
        after = time.time()
        assert before <= stats.start_time <= after


# =========================================================================
# Duration
# =========================================================================


class TestIngestionStatsDuration:
    """Test duration calculation and formatting."""

    def test_get_duration_seconds(self):
        stats = IngestionStats()
        stats.start_time = time.time() - 5.0
        duration = stats.get_duration_seconds()
        # Should be approximately 5 seconds (allow tolerance)
        assert 4.5 <= duration <= 6.0

    def test_get_duration_formatted(self):
        stats = IngestionStats()
        # Set start_time to exactly 3661 seconds ago → 01:01:01
        stats.start_time = time.time() - 3661
        formatted = stats.get_duration_formatted()
        assert formatted == "01:01:01"

    def test_duration_zero(self):
        stats = IngestionStats()
        stats.start_time = time.time()
        formatted = stats.get_duration_formatted()
        assert formatted == "00:00:00"


# =========================================================================
# was_successful
# =========================================================================


class TestIngestionStatsSuccess:
    """Test ``was_successful()`` logic."""

    def test_default_is_successful(self):
        """Clean stats → successful."""
        stats = IngestionStats()
        assert stats.was_successful() is True

    def test_git_checkout_failed_is_not_successful(self):
        stats = IngestionStats()
        stats.set_git_checkout_failed()
        assert stats.was_successful() is False

    def test_commit_details_failed_is_not_successful(self):
        stats = IngestionStats()
        stats.set_commit_details_failed_initial()
        assert stats.was_successful() is False

    def test_failed_commits_is_not_successful(self):
        stats = IngestionStats()
        stats.increment_failed_commits()
        assert stats.was_successful() is False

    def test_high_error_rate_is_not_successful(self):
        """More than 10% error rate → not successful."""
        stats = IngestionStats()
        stats.processed_files_total = 100
        stats.files_with_errors_total = 11  # 11% > 10%
        assert stats.was_successful() is False

    def test_low_error_rate_is_successful(self):
        """10% or fewer errors → still successful."""
        stats = IngestionStats()
        stats.processed_files_total = 100
        stats.files_with_errors_total = 10  # exactly 10%
        assert stats.was_successful() is True

    def test_zero_files_with_errors_is_successful(self):
        """Errors > 0 but processed = 0 ⇒ errors > 0 * 0.1 = 0 → fails."""
        stats = IngestionStats()
        stats.processed_files_total = 0
        stats.files_with_errors_total = 1
        # 1 > 0 * 0.1 (0.0) → not successful
        assert stats.was_successful() is False


# =========================================================================
# get_summary_dict
# =========================================================================


class TestIngestionStatsSummaryDict:
    """Test ``get_summary_dict()`` output."""

    def test_contains_all_expected_keys(self):
        stats = IngestionStats()
        stats.set_run_metadata("test-repo", "v1.0", "historical")
        stats.increment_processed_files(10)
        stats.increment_processed_commits(5)
        stats.add_initial_chunks(100)

        d = stats.get_summary_dict()

        expected_keys = {
            "repo_name",
            "target_ref",
            "mode",
            "duration_seconds",
            "duration_formatted",
            "success",
            "processed_commits",
            "failed_commits",
            "analysis_failures",
            "processed_files",
            "files_with_errors",
            "initial_chunks",
            "sub_chunked",
            "queued_for_embedding",
            "queued_for_storage",
            "git_checkout_failed",
            "commit_details_failed",
        }
        assert set(d.keys()) == expected_keys

    def test_values_reflect_state(self):
        stats = IngestionStats()
        stats.set_run_metadata("repo", "HEAD", "snapshot")
        stats.increment_processed_files(3)
        stats.increment_failed_commits(1)
        stats.add_initial_chunks(20)
        stats.set_git_checkout_failed()

        d = stats.get_summary_dict()

        assert d["repo_name"] == "repo"
        assert d["target_ref"] == "HEAD"
        assert d["mode"] == "snapshot"
        assert d["processed_files"] == 3
        assert d["failed_commits"] == 1
        assert d["initial_chunks"] == 20
        assert d["git_checkout_failed"] is True
        assert d["success"] is False  # git_checkout_failed


# =========================================================================
# log_summary (Rich output)
# =========================================================================


class TestIngestionStatsLogSummary:
    """Test ``log_summary()`` Rich console output."""

    def test_log_summary_does_not_raise(self):
        """log_summary should not raise for any state."""
        from rich.console import Console

        stats = IngestionStats()
        stats.set_run_metadata("test", "main", "snapshot")
        stats.increment_processed_files(5)

        # Capture output to suppress it during tests
        console = Console(file=io.StringIO(), force_terminal=True)
        stats.log_summary(console=console)

        output = console.file.getvalue()
        assert "test" in output  # repo_name appears
        assert "snapshot" in output  # mode appears

    def test_log_summary_shows_error_indicators(self):
        """Critical failure flags appear in output."""
        from rich.console import Console

        stats = IngestionStats()
        stats.set_run_metadata("repo", "HEAD", "historical")
        stats.set_git_checkout_failed()
        stats.set_commit_details_failed_initial()

        console = Console(file=io.StringIO(), force_terminal=True)
        stats.log_summary(console=console)

        output = console.file.getvalue()
        assert "Git Checkout Failed" in output
        assert "Commit Details Failed" in output

    def test_log_summary_creates_console_if_none(self):
        """Passing console=None creates a temporary console (no crash)."""
        stats = IngestionStats()
        stats.set_run_metadata("repo", "HEAD", "snapshot")
        # Should not raise
        with patch("semantiscan.pipelines.ingest_stats.Console") as mock_cls:
            mock_console = mock_cls.return_value
            stats.log_summary(console=None)
            # Verify Console() was instantiated and .print() was called
            mock_cls.assert_called_once()
            assert mock_console.print.call_count >= 1
