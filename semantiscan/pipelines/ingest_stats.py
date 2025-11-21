# semantiscan/pipelines/ingest_stats.py
"""
Statistics tracking and reporting for the Ingestion Pipeline.

This module manages all ingestion statistics and provides summary reporting
functionality with rich console formatting.
"""

import logging
import time
from typing import List, Optional
from rich.console import Console
from rich.table import Table

logger = logging.getLogger(__name__)


class IngestionStats:
    """
    Tracks and reports statistics for an ingestion run.

    Attributes:
        All counters and timestamps for tracking ingestion progress and outcomes.
    """

    def __init__(self):
        """Initialize all statistics counters to default values."""
        self.reset()

    def reset(self):
        """Resets statistics counters before starting a new ingestion run."""
        # File and commit counters
        self.processed_files_total = 0           # Total files processed
        self.processed_commits_count = 0         # Commits successfully processed
        self.total_initial_chunks = 0            # Chunks from initial strategies
        self.total_final_chunks = 0              # Final chunks stored
        self.sub_chunked_count = 0               # Oversized chunks that were split
        self.files_with_errors_total = 0         # Files skipped due to errors
        self.commits_failed_processing = 0       # Commits that failed
        self.commits_analysis_failed = 0         # Commits where LLM analysis failed

        # Special failure flags
        self.git_checkout_failed = False         # Initial checkout failed
        self.commit_details_failed_initial = False  # Initial commit details fetch failed

        # Runtime metadata
        self.start_time = 0.0                    # Run start timestamp
        self.repo_name = ""                      # Repository name
        self.target_ref = ""                     # Target Git reference
        self.mode = "snapshot"                   # Ingestion mode

        # Queue statistics
        self.total_queued_for_embedding = 0      # Items queued for embedding
        self.total_queued_for_storage = 0        # Items queued for storage

    def set_run_metadata(self, repo_name: str, target_ref: str, mode: str):
        """
        Sets the metadata for the current run.

        Args:
            repo_name: Name of the repository being ingested.
            target_ref: Git reference being processed.
            mode: Ingestion mode (snapshot, historical, etc.).
        """
        self.repo_name = repo_name
        self.target_ref = target_ref
        self.mode = mode
        self.start_time = time.time()

    def increment_processed_files(self, count: int = 1):
        """Increment the count of successfully processed files."""
        self.processed_files_total += count

    def increment_processed_commits(self, count: int = 1):
        """Increment the count of successfully processed commits."""
        self.processed_commits_count += count

    def increment_failed_commits(self, count: int = 1):
        """Increment the count of failed commits."""
        self.commits_failed_processing += count

    def increment_failed_commit_analysis(self, count: int = 1):
        """Increment the count of failed commit analyses."""
        self.commits_analysis_failed += count

    def increment_files_with_errors(self, count: int = 1):
        """Increment the count of files that had processing errors."""
        self.files_with_errors_total += count

    def add_initial_chunks(self, count: int):
        """Add to the count of initial chunks generated."""
        self.total_initial_chunks += count

    def add_sub_chunked(self, count: int):
        """Add to the count of chunks that were sub-chunked."""
        self.sub_chunked_count += count

    def add_queued_for_embedding(self, count: int):
        """Add to the count of items queued for embedding."""
        self.total_queued_for_embedding += count

    def add_queued_for_storage(self, count: int):
        """Add to the count of items queued for storage."""
        self.total_queued_for_storage += count

    def set_git_checkout_failed(self):
        """Mark that the initial git checkout failed."""
        self.git_checkout_failed = True

    def set_commit_details_failed_initial(self):
        """Mark that the initial commit details fetch failed."""
        self.commit_details_failed_initial = True

    def get_duration_seconds(self) -> float:
        """
        Calculate the duration of the ingestion run.

        Returns:
            Duration in seconds since start_time.
        """
        return time.time() - self.start_time

    def get_duration_formatted(self) -> str:
        """
        Get a formatted duration string (HH:MM:SS).

        Returns:
            Formatted duration string.
        """
        duration = self.get_duration_seconds()
        return time.strftime("%H:%M:%S", time.gmtime(duration))

    def was_successful(self) -> bool:
        """
        Determine if the ingestion run was successful.

        Returns:
            True if no critical errors occurred, False otherwise.
        """
        return not (
            self.git_checkout_failed or
            self.commit_details_failed_initial or
            self.commits_failed_processing > 0 or
            self.files_with_errors_total > self.processed_files_total * 0.1  # >10% error rate
        )

    def log_summary(self, console: Optional[Console] = None):
        """
        Logs and displays a comprehensive summary of the ingestion run.

        Args:
            console: Optional Rich console for formatted output. If None, uses standard logging.
        """
        overall_success = self.was_successful()
        duration_str = self.get_duration_formatted()
        status = "[bold green]Completed Successfully[/]" if overall_success else "[bold red]Completed with Errors[/]"

        # Log to standard logger
        logger.info(
            f"Ingestion run for '{self.repo_name}' ({self.target_ref}, Mode: {self.mode}) finished. "
            f"Status: {'Success' if overall_success else 'Errors Encountered'}"
        )

        # If no console provided, create one for this output
        if console is None:
            console = Console()

        # Create a rich table for the summary
        table = Table(title=f"Ingestion Summary: {self.repo_name}", show_header=True)
        table.add_column("Metric", style="cyan", no_wrap=True)
        table.add_column("Value", style="magenta")

        # Add rows
        table.add_row("Status", status)
        table.add_row("Mode", self.mode)
        table.add_row("Target Reference", self.target_ref)
        table.add_row("Duration", duration_str)
        table.add_row("", "")  # Separator

        table.add_row("Commits Processed", f"{self.processed_commits_count:,}")
        table.add_row("Commits Failed/Skipped", f"{self.commits_failed_processing:,}")
        table.add_row("Commit Analysis Failures", f"{self.commits_analysis_failed:,}")
        table.add_row("", "")  # Separator

        table.add_row("Files Processed", f"{self.processed_files_total:,}")
        table.add_row("Files with Errors", f"{self.files_with_errors_total:,}")
        table.add_row("", "")  # Separator

        table.add_row("Initial Chunks Generated", f"{self.total_initial_chunks:,}")
        table.add_row("Oversized Chunks Sub-Chunked", f"{self.sub_chunked_count:,}")
        table.add_row("Chunks Queued for Embedding", f"{self.total_queued_for_embedding:,}")
        table.add_row("Chunks Queued for Storage", f"{self.total_queued_for_storage:,}")

        # Add critical failure indicators if present
        if self.git_checkout_failed:
            table.add_row("", "")
            table.add_row("[red]Git Checkout Failed[/]", "[red]Yes[/]")

        if self.commit_details_failed_initial:
            table.add_row("[red]Commit Details Failed[/]", "[red]Yes[/]")

        # Display the table
        console.print(table)
        console.print()  # Blank line after table

    def get_summary_dict(self) -> dict:
        """
        Get the summary statistics as a dictionary.

        Returns:
            Dictionary containing all statistics.
        """
        return {
            "repo_name": self.repo_name,
            "target_ref": self.target_ref,
            "mode": self.mode,
            "duration_seconds": self.get_duration_seconds(),
            "duration_formatted": self.get_duration_formatted(),
            "success": self.was_successful(),
            "processed_commits": self.processed_commits_count,
            "failed_commits": self.commits_failed_processing,
            "analysis_failures": self.commits_analysis_failed,
            "processed_files": self.processed_files_total,
            "files_with_errors": self.files_with_errors_total,
            "initial_chunks": self.total_initial_chunks,
            "sub_chunked": self.sub_chunked_count,
            "queued_for_embedding": self.total_queued_for_embedding,
            "queued_for_storage": self.total_queued_for_storage,
            "git_checkout_failed": self.git_checkout_failed,
            "commit_details_failed": self.commit_details_failed_initial,
        }
