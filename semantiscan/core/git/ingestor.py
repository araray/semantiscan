# semantiscan/core/git/ingestor.py
"""
Git-aware file ingestion for semantiscan.

Provides the main GitIngestor class that supports all four
ingestion modes: snapshot, incremental, historical, and historical_delta.

Phase 8 Implementation - UNIFIED_IMPLEMENTATION_PLAN.md Section 10
"""

import asyncio
import fnmatch
import logging
import time
from pathlib import Path
from typing import (
    Any,
    AsyncIterator,
    Callable,
    Dict,
    List,
    Optional,
    Set,
    Tuple,
)

from .blame import GitBlameError, GitBlameProvider
from .context import FileToIngest, GitCommit, GitContext

# Import extractor functions from existing module
from .extractor import (
    GitExtractorError,
    _run_git_command,
    get_changed_files,
    get_commit_details,
    get_commit_history,
    is_git_repository,
    resolve_ref_to_commit,
)
from .modes import DEFAULT_INGESTION_MODE, IngestionMode
from .state import (
    IngestionRecord,
    IngestionState,
    StateStore,
    create_ingestion_record,
)

logger = logging.getLogger(__name__)


class GitIngestorError(Exception):
    """Exception raised for ingestion errors."""

    pass


class GitIngestor:
    """
    Git-aware file ingestor for semantiscan.

    Provides file ingestion with Git context (commit info, blame data)
    across four different modes optimized for different use cases.

    Modes:
        SNAPSHOT: Index all files at a specific ref.
        INCREMENTAL: Index only changed files since last ingestion.
        HISTORICAL: Index all files at each commit in a range.
        HISTORICAL_DELTA: Index only changed files at each commit.

    Usage:
        ingestor = GitIngestor(
            repo_path="/path/to/repo",
            mode=IngestionMode.INCREMENTAL,
        )

        async for file_to_ingest in ingestor.ingest():
            content = file_to_ingest.content
            context = file_to_ingest.git_context
            # Process file...

    State Tracking:
        For INCREMENTAL mode, the ingestor maintains state of the last
        ingested commit. This state is stored in a configurable directory
        and persists across runs.
    """

    def __init__(
        self,
        repo_path: Path,
        mode: IngestionMode = DEFAULT_INGESTION_MODE,
        ref: str = "HEAD",
        start_ref: Optional[str] = None,
        end_ref: Optional[str] = None,
        enable_blame: bool = True,
        include_patterns: Optional[List[str]] = None,
        exclude_patterns: Optional[List[str]] = None,
        state_dir: Optional[str] = None,
        collection_name: str = "default",
        max_file_size: int = 1_048_576,  # 1MB default
    ):
        """
        Initialize the Git ingestor.

        Args:
            repo_path: Path to the Git repository.
            mode: Ingestion mode to use.
            ref: Git reference for snapshot mode (default: HEAD).
            start_ref: Start reference for historical modes (optional).
            end_ref: End reference for historical modes (optional).
            enable_blame: Whether to collect blame information.
            include_patterns: File patterns to include (glob style).
            exclude_patterns: File patterns to exclude (glob style).
            state_dir: Directory for state files (incremental mode).
            collection_name: Vector store collection name.
            max_file_size: Maximum file size to process in bytes.

        Raises:
            GitIngestorError: If repo_path is not a Git repository.
        """
        self.repo_path = Path(repo_path).resolve()
        self.mode = mode
        self.ref = ref
        self.start_ref = start_ref
        self.end_ref = end_ref or ref
        self.enable_blame = enable_blame
        self.include_patterns = include_patterns
        self.exclude_patterns = exclude_patterns or self._default_excludes()
        self.collection_name = collection_name
        self.max_file_size = max_file_size

        # Validate repository
        if not is_git_repository(self.repo_path):
            raise GitIngestorError(f"Path is not a Git repository: {self.repo_path}")

        # Initialize components
        self._blame_provider: Optional[GitBlameProvider] = None
        if enable_blame:
            self._blame_provider = GitBlameProvider(self.repo_path, ref=ref)

        # State management for incremental mode
        self._state_store = StateStore(state_dir or "~/.local/share/semantiscan/state")
        self._state: Optional[IngestionState] = None

        # Caches
        self._commit_cache: Dict[str, GitCommit] = {}

        # Statistics
        self._stats = {
            "files_processed": 0,
            "files_skipped": 0,
            "errors": [],
            "start_time": None,
        }

    @staticmethod
    def _default_excludes() -> List[str]:
        """Default file patterns to exclude."""
        return [
            "**/node_modules/**",
            "**/__pycache__/**",
            "**/.git/**",
            "**/venv/**",
            "**/.venv/**",
            "**/dist/**",
            "**/build/**",
            "**/*.pyc",
            "**/*.pyo",
            "**/*.min.js",
            "**/*.min.css",
            "**/*.lock",
            "**/package-lock.json",
            "**/yarn.lock",
            "**/.DS_Store",
            "**/Thumbs.db",
        ]

    def get_repo_name(self) -> str:
        """Get repository name from remote URL or directory name."""
        try:
            url = _run_git_command(self.repo_path, ["remote", "get-url", "origin"])
            name = url.rstrip("/").split("/")[-1]
            if name.endswith(".git"):
                name = name[:-4]
            return name
        except GitExtractorError:
            return self.repo_path.name

    def get_current_branch(self) -> Optional[str]:
        """Get current branch name."""
        try:
            return _run_git_command(self.repo_path, ["rev-parse", "--abbrev-ref", "HEAD"])
        except GitExtractorError:
            return None

    async def ingest(self) -> AsyncIterator[FileToIngest]:
        """
        Ingest files according to the configured mode.

        Yields:
            FileToIngest objects with path, content, and git context.

        Raises:
            GitIngestorError: If ingestion fails.
        """
        self._stats["start_time"] = time.time()
        self._stats["files_processed"] = 0
        self._stats["files_skipped"] = 0
        self._stats["errors"] = []

        logger.info(f"Starting {self.mode.value} ingestion for {self.repo_path}")

        try:
            if self.mode == IngestionMode.SNAPSHOT:
                async for file_info in self._ingest_snapshot():
                    yield file_info

            elif self.mode == IngestionMode.INCREMENTAL:
                async for file_info in self._ingest_incremental():
                    yield file_info

            elif self.mode == IngestionMode.HISTORICAL:
                async for file_info in self._ingest_historical():
                    yield file_info

            elif self.mode == IngestionMode.HISTORICAL_DELTA:
                async for file_info in self._ingest_historical_delta():
                    yield file_info

            else:
                raise GitIngestorError(f"Unknown mode: {self.mode}")

        except Exception as e:
            self._stats["errors"].append(str(e))
            logger.error(f"Ingestion failed: {e}", exc_info=True)
            raise GitIngestorError(f"Ingestion failed: {e}") from e

        finally:
            duration = time.time() - self._stats["start_time"]
            logger.info(
                f"Ingestion complete: {self._stats['files_processed']} files, "
                f"{self._stats['files_skipped']} skipped, "
                f"{len(self._stats['errors'])} errors, "
                f"{duration:.2f}s"
            )

    async def _ingest_snapshot(self) -> AsyncIterator[FileToIngest]:
        """
        Ingest all files at a specific ref (SNAPSHOT mode).

        This indexes the current state of the repository at the
        specified ref, ignoring history.
        """
        logger.info(f"Snapshot ingestion at ref: {self.ref}")

        # Get commit info
        commit = await self._get_commit(self.ref)
        if not commit:
            raise GitIngestorError(f"Could not resolve ref: {self.ref}")

        # Get all tracked files at this ref
        files = await self._get_tracked_files(self.ref)
        logger.info(f"Found {len(files)} tracked files at {self.ref}")

        # Process each file
        for file_path in files:
            if not self._should_process_file(file_path):
                self._stats["files_skipped"] += 1
                continue

            file_info = await self._create_file_to_ingest(
                file_path,
                commit,
                file_status="M",  # Treat as modified for snapshot
            )

            if file_info:
                self._stats["files_processed"] += 1
                yield file_info

        # Update state
        await self._update_state(commit.sha)

    async def _ingest_incremental(self) -> AsyncIterator[FileToIngest]:
        """
        Ingest only changed files since last ingestion (INCREMENTAL mode).

        This requires previous state to exist. Only files that changed
        between the last ingested commit and current HEAD are processed.
        """
        # Load state
        self._state = self._state_store.get_or_create_state(
            str(self.repo_path),
            self.get_repo_name(),
            self.collection_name,
        )

        if not self._state.has_previous_ingestion:
            logger.warning("No previous ingestion found, falling back to snapshot")
            async for file_info in self._ingest_snapshot():
                yield file_info
            return

        last_sha = self._state.last_commit_sha
        current_sha = resolve_ref_to_commit(self.repo_path, self.ref)

        if not current_sha:
            raise GitIngestorError(f"Could not resolve ref: {self.ref}")

        if last_sha == current_sha:
            logger.info("No changes since last ingestion")
            return

        logger.info(f"Incremental ingestion: {last_sha[:8]} -> {current_sha[:8]}")

        # Get commits between last and current
        commits = get_commit_history(
            self.repo_path,
            end_ref=current_sha,
            start_ref=last_sha,
        )

        if not commits:
            logger.info("No commits to process")
            return

        logger.info(f"Processing {len(commits)} commits")

        # Track all changed files across commits
        changed_files: Dict[str, str] = {}  # path -> latest status

        for commit_sha in commits:
            changes = get_changed_files(self.repo_path, commit_sha)
            if changes:
                changed_files.update(changes)

        logger.info(f"Found {len(changed_files)} changed files")

        # Get current commit info
        commit = await self._get_commit(current_sha)

        # Process changed files
        for file_path, status in changed_files.items():
            if status == "D":
                # File was deleted - skip content, but yield for cleanup
                yield FileToIngest(
                    path=str(self.repo_path / file_path),
                    relative_path=file_path,
                    content=None,
                    git_context=None,
                    status="D",
                )
                continue

            if not self._should_process_file(file_path):
                self._stats["files_skipped"] += 1
                continue

            file_info = await self._create_file_to_ingest(
                file_path,
                commit,
                file_status=status,
            )

            if file_info:
                self._stats["files_processed"] += 1
                yield file_info

        # Update state
        await self._update_state(current_sha)

    async def _ingest_historical(self) -> AsyncIterator[FileToIngest]:
        """
        Ingest all files at each commit in range (HISTORICAL mode).

        This processes every tracked file at every commit between
        start_ref and end_ref. Very thorough but slow for large repos.
        """
        end_sha = resolve_ref_to_commit(self.repo_path, self.end_ref)
        start_sha = None
        if self.start_ref:
            start_sha = resolve_ref_to_commit(self.repo_path, self.start_ref)

        if not end_sha:
            raise GitIngestorError(f"Could not resolve end_ref: {self.end_ref}")

        commits = get_commit_history(
            self.repo_path,
            end_ref=end_sha,
            start_ref=start_sha,
        )

        if not commits:
            logger.info("No commits in range")
            return

        logger.info(
            f"Historical ingestion: {len(commits)} commits "
            f"from {start_sha[:8] if start_sha else 'root'} to {end_sha[:8]}"
        )

        for commit_sha in commits:
            commit = await self._get_commit(commit_sha)
            if not commit:
                continue

            # Get all files at this commit
            files = await self._get_tracked_files(commit_sha)

            logger.debug(f"Processing commit {commit_sha[:8]}: {len(files)} files")

            for file_path in files:
                if not self._should_process_file(file_path):
                    continue

                file_info = await self._create_file_to_ingest(
                    file_path,
                    commit,
                    ref=commit_sha,
                )

                if file_info:
                    self._stats["files_processed"] += 1
                    yield file_info

        # Update state with final commit
        await self._update_state(end_sha)

    async def _ingest_historical_delta(self) -> AsyncIterator[FileToIngest]:
        """
        Ingest only changed files at each commit (HISTORICAL_DELTA mode).

        This is more efficient than HISTORICAL mode as it only processes
        files that changed in each commit, not all files.
        """
        end_sha = resolve_ref_to_commit(self.repo_path, self.end_ref)
        start_sha = None
        if self.start_ref:
            start_sha = resolve_ref_to_commit(self.repo_path, self.start_ref)

        if not end_sha:
            raise GitIngestorError(f"Could not resolve end_ref: {self.end_ref}")

        commits = get_commit_history(
            self.repo_path,
            end_ref=end_sha,
            start_ref=start_sha,
        )

        if not commits:
            logger.info("No commits in range")
            return

        logger.info(
            f"Historical delta ingestion: {len(commits)} commits "
            f"from {start_sha[:8] if start_sha else 'root'} to {end_sha[:8]}"
        )

        for commit_sha in commits:
            commit = await self._get_commit(commit_sha)
            if not commit:
                continue

            # Get changed files for this commit
            changes = get_changed_files(self.repo_path, commit_sha)
            if not changes:
                continue

            logger.debug(f"Processing commit {commit_sha[:8]}: {len(changes)} changed files")

            for file_path, status in changes.items():
                if status == "D":
                    # Yield deletion marker
                    yield FileToIngest(
                        path=str(self.repo_path / file_path),
                        relative_path=file_path,
                        content=None,
                        git_context=GitContext.from_commit(
                            commit,
                            file_path,
                            file_status="D",
                        ),
                        status="D",
                    )
                    continue

                if not self._should_process_file(file_path):
                    continue

                file_info = await self._create_file_to_ingest(
                    file_path,
                    commit,
                    file_status=status,
                    ref=commit_sha,
                )

                if file_info:
                    self._stats["files_processed"] += 1
                    yield file_info

        # Update state with final commit
        await self._update_state(end_sha)

    async def _get_commit(self, ref: str) -> Optional[GitCommit]:
        """
        Get commit information, with caching.
        """
        if ref in self._commit_cache:
            return self._commit_cache[ref]

        details = get_commit_details(self.repo_path, ref)
        if not details:
            return None

        commit = GitCommit.from_extractor_dict(details)
        self._commit_cache[ref] = commit
        self._commit_cache[commit.sha] = commit

        return commit

    async def _get_tracked_files(self, ref: str) -> List[str]:
        """
        Get list of tracked files at a specific ref.
        """
        try:
            output = _run_git_command(self.repo_path, ["ls-tree", "-r", "--name-only", ref])
            return [f.strip() for f in output.splitlines() if f.strip()]
        except GitExtractorError as e:
            logger.error(f"Failed to get tracked files at {ref}: {e}")
            return []

    def _should_process_file(self, file_path: str) -> bool:
        """
        Check if a file should be processed based on patterns.

        Handles glob patterns including ** for recursive directory matching.
        Supports patterns like:
        - **/dirname/** (matches dirname anywhere in path)
        - **/*.ext (matches files with extension anywhere)
        - dirname/* (matches files directly in dirname)
        """
        from pathlib import PurePath

        path = PurePath(file_path)
        path_parts = path.parts

        # Check excludes
        for pattern in self.exclude_patterns:
            if self._matches_glob_pattern(file_path, path_parts, pattern):
                return False

        # Check includes (if specified)
        if self.include_patterns:
            for pattern in self.include_patterns:
                if self._matches_glob_pattern(file_path, path_parts, pattern):
                    return True
            return False

        return True

    def _matches_glob_pattern(self, file_path: str, path_parts: tuple, pattern: str) -> bool:
        """
        Check if a file path matches a glob pattern.

        Handles:
        - **/dirname/** patterns (directory anywhere in path)
        - **/*.ext patterns (extension anywhere)
        - Simple fnmatch patterns
        """
        import re

        # Handle **/dirname/** patterns (directory anywhere in path)
        dir_match = re.match(r"^\*\*/([^/*]+)/\*\*$", pattern)
        if dir_match:
            dir_name = dir_match.group(1)
            return dir_name in path_parts

        # Handle **/*.ext patterns (extension anywhere in path)
        ext_match = re.match(r"^\*\*/\*(\.[^/]+)$", pattern)
        if ext_match:
            ext = ext_match.group(1)
            return file_path.endswith(ext)

        # Handle **/filename patterns (specific filename anywhere)
        filename_match = re.match(r"^\*\*/([^/*]+)$", pattern)
        if filename_match:
            filename = filename_match.group(1)
            return path_parts[-1] == filename if path_parts else False

        # Fallback to fnmatch for simpler patterns
        return fnmatch.fnmatch(file_path, pattern)

    async def _create_file_to_ingest(
        self,
        file_path: str,
        commit: GitCommit,
        file_status: Optional[str] = None,
        ref: Optional[str] = None,
    ) -> Optional[FileToIngest]:
        """
        Create a FileToIngest object with content and context.
        """
        ref = ref or self.ref
        full_path = self.repo_path / file_path

        try:
            # Get file content from git (works even if file doesn't exist in working dir)
            content = await self._get_file_content(file_path, ref)

            if content is None:
                logger.debug(f"Could not read content for {file_path}")
                return None

            # Check file size
            if len(content.encode("utf-8")) > self.max_file_size:
                logger.debug(f"Skipping large file: {file_path}")
                return None

            # Create git context
            git_context = GitContext.from_commit(
                commit,
                file_path,
                file_status=file_status,
                branch=self.get_current_branch(),
                repo_name=self.get_repo_name(),
            )

            return FileToIngest(
                path=str(full_path),
                relative_path=file_path,
                content=content,
                git_context=git_context,
                status=file_status,
            )

        except Exception as e:
            logger.warning(f"Failed to create FileToIngest for {file_path}: {e}")
            self._stats["errors"].append(f"{file_path}: {e}")
            return None

    async def _get_file_content(
        self,
        file_path: str,
        ref: str,
    ) -> Optional[str]:
        """
        Get file content from a specific ref.
        """
        try:
            content = _run_git_command(self.repo_path, ["show", f"{ref}:{file_path}"])
            return content
        except GitExtractorError:
            return None

    async def _update_state(self, commit_sha: str) -> None:
        """
        Update ingestion state after successful run.
        """
        if self._state is None:
            self._state = self._state_store.get_or_create_state(
                str(self.repo_path),
                self.get_repo_name(),
                self.collection_name,
            )

        duration = time.time() - (self._stats["start_time"] or time.time())

        record = create_ingestion_record(
            commit_sha=commit_sha,
            files_processed=self._stats["files_processed"],
            chunks_created=0,  # Updated by caller
            mode=self.mode.value,
            duration_seconds=duration,
            errors=self._stats["errors"],
        )

        self._state.add_ingestion_record(record)
        self._state_store.save_state(self._state)

        logger.debug(f"Updated state with commit {commit_sha[:8]}")

    def get_stats(self) -> Dict[str, Any]:
        """
        Get ingestion statistics.
        """
        return {
            "files_processed": self._stats["files_processed"],
            "files_skipped": self._stats["files_skipped"],
            "errors": self._stats["errors"],
            "duration": (
                time.time() - self._stats["start_time"] if self._stats["start_time"] else 0
            ),
        }

    async def add_blame_to_context(
        self,
        context: GitContext,
        start_line: int,
        end_line: int,
    ) -> GitContext:
        """
        Add blame information to an existing GitContext.

        Args:
            context: The GitContext to enhance.
            start_line: Start line (1-indexed).
            end_line: End line (1-indexed).

        Returns:
            Updated GitContext with blame info.
        """
        if not self._blame_provider:
            return context

        try:
            blame_lines = await self._blame_provider.get_blame_for_range(
                context.file_path,
                start_line,
                end_line,
            )

            # Create new context with blame (dataclass is not frozen here)
            context.blame_info = blame_lines
            context.line_range = (start_line, end_line)

            return context

        except GitBlameError as e:
            logger.debug(f"Could not get blame for {context.file_path}: {e}")
            return context


async def create_git_ingestor(
    repo_path: str,
    mode: str = "snapshot",
    **kwargs: Any,
) -> GitIngestor:
    """
    Factory function to create a GitIngestor.

    Args:
        repo_path: Path to the Git repository.
        mode: Ingestion mode name (string).
        **kwargs: Additional arguments for GitIngestor.

    Returns:
        Configured GitIngestor instance.
    """
    ingestion_mode = IngestionMode.from_string(mode)
    return GitIngestor(
        repo_path=Path(repo_path),
        mode=ingestion_mode,
        **kwargs,
    )
