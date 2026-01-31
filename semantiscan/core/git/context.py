# semantiscan/core/git/context.py
"""
Git context models for chunk metadata.

Provides dataclasses for attaching Git context (commit info, blame data)
to code chunks for enhanced retrieval and provenance tracking.

Phase 8 Implementation - UNIFIED_IMPLEMENTATION_PLAN.md Section 10
"""

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional


@dataclass(frozen=True)
class BlameLine:
    """
    Attribution for a single line from git blame.

    Provides line-level provenance, tracking which commit
    introduced each line of code.

    Attributes:
        line_number: 1-indexed line number in the file.
        commit_sha: Short commit hash (8 chars) that introduced this line.
        author: Name of the author who wrote this line.
        author_email: Email of the author.
        author_date: When this line was authored.
        line_content: The actual content of the line.
        original_line_number: Line number in original file (if different).
    """

    line_number: int
    commit_sha: str
    author: str
    author_email: str
    author_date: datetime
    line_content: str
    original_line_number: Optional[int] = None

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for serialization."""
        return {
            "line_number": self.line_number,
            "commit_sha": self.commit_sha,
            "author": self.author,
            "author_email": self.author_email,
            "author_date": self.author_date.isoformat() if self.author_date else None,
            "line_content": self.line_content[:100],  # Truncate for storage
            "original_line_number": self.original_line_number,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "BlameLine":
        """Create from dictionary."""
        author_date = data.get("author_date")
        if isinstance(author_date, str):
            author_date = datetime.fromisoformat(author_date)
        elif author_date is None:
            author_date = datetime.now(tz=timezone.utc)

        return cls(
            line_number=data["line_number"],
            commit_sha=data["commit_sha"],
            author=data.get("author", "Unknown"),
            author_email=data.get("author_email", ""),
            author_date=author_date,
            line_content=data.get("line_content", ""),
            original_line_number=data.get("original_line_number"),
        )


@dataclass
class GitCommit:
    """
    Information about a single Git commit.

    Comprehensive commit metadata for historical tracking
    and context enrichment.

    Attributes:
        sha: Full commit hash (40 characters).
        short_sha: Short commit hash (8 characters).
        author: Author name.
        author_email: Author email.
        author_date: When the commit was authored.
        committer: Committer name (may differ from author).
        committer_email: Committer email.
        committer_date: When the commit was committed.
        message: Full commit message.
        subject: First line of commit message.
        parent_shas: List of parent commit hashes.
        is_merge: Whether this is a merge commit.
    """

    sha: str
    author: str
    author_email: str
    author_date: datetime
    committer: str
    committer_email: str
    committer_date: datetime
    message: str
    parent_shas: List[str] = field(default_factory=list)

    @property
    def short_sha(self) -> str:
        """Get short commit hash (8 characters)."""
        return self.sha[:8] if self.sha else ""

    @property
    def subject(self) -> str:
        """Get commit subject (first line of message)."""
        if not self.message:
            return ""
        return self.message.split("\n")[0].strip()

    @property
    def is_merge(self) -> bool:
        """Check if this is a merge commit (has multiple parents)."""
        return len(self.parent_shas) > 1

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for serialization."""
        return {
            "sha": self.sha,
            "short_sha": self.short_sha,
            "author": self.author,
            "author_email": self.author_email,
            "author_date": self.author_date.isoformat() if self.author_date else None,
            "committer": self.committer,
            "committer_email": self.committer_email,
            "committer_date": self.committer_date.isoformat() if self.committer_date else None,
            "message": self.message,
            "subject": self.subject,
            "parent_shas": self.parent_shas,
            "is_merge": self.is_merge,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "GitCommit":
        """Create from dictionary."""

        def parse_date(val: Any) -> datetime:
            if isinstance(val, datetime):
                return val
            if isinstance(val, str):
                return datetime.fromisoformat(val)
            return datetime.now(tz=timezone.utc)

        return cls(
            sha=data.get("sha", data.get("commit_hash", "")),
            author=data.get("author", data.get("author_name", "Unknown")),
            author_email=data.get("author_email", ""),
            author_date=parse_date(data.get("author_date", data.get("commit_date"))),
            committer=data.get("committer", data.get("committer_name", "Unknown")),
            committer_email=data.get("committer_email", ""),
            committer_date=parse_date(data.get("committer_date")),
            message=data.get("message", ""),
            parent_shas=data.get("parent_shas", data.get("parent_hashes", [])),
        )

    @classmethod
    def from_extractor_dict(cls, data: Dict[str, Any]) -> "GitCommit":
        """
        Create from git extractor output format.

        Handles the format returned by extractor.get_commit_details().
        """
        return cls(
            sha=data.get("commit_hash", ""),
            author=data.get("author_name", "Unknown"),
            author_email=data.get("author_email", ""),
            author_date=data.get("commit_date", datetime.now(tz=timezone.utc)),
            committer=data.get("committer_name", "Unknown"),
            committer_email=data.get("committer_email", ""),
            committer_date=data.get("committer_date", datetime.now(tz=timezone.utc)),
            message=data.get("message", ""),
            parent_shas=data.get("parent_hashes", []),
        )


@dataclass
class GitContext:
    """
    Complete Git context attached to a chunk.

    This is the primary metadata structure for Git-aware indexing,
    combining commit information with file-specific details.

    Attributes:
        commit_sha: Short commit hash (8 chars).
        commit_full_sha: Full commit hash (40 chars).
        author: Author name.
        author_date: When the code was authored.
        message: Commit message (truncated to 200 chars for storage).
        file_path: Relative path to file within repository.
        file_status: How file changed in this commit (A/M/D/R).
        line_range: Tuple of (start_line, end_line) for this chunk.
        blame_info: Optional list of BlameLine for line-level attribution.
        branch: Optional branch name if available.
        repo_name: Optional repository name.
    """

    commit_sha: str
    author: str
    author_date: datetime
    message: str
    file_path: str
    commit_full_sha: Optional[str] = None
    file_status: Optional[str] = None  # A=Added, M=Modified, D=Deleted, R=Renamed
    line_range: tuple[int, int] = field(default=(0, 0))
    blame_info: Optional[List[BlameLine]] = None
    branch: Optional[str] = None
    repo_name: Optional[str] = None

    def __post_init__(self):
        """Ensure commit_full_sha is set if only commit_sha provided."""
        if self.commit_full_sha is None and len(self.commit_sha) == 40:
            self.commit_full_sha = self.commit_sha
            self.commit_sha = self.commit_sha[:8]

    @property
    def message_truncated(self) -> str:
        """Get truncated message for storage (max 200 chars)."""
        if not self.message:
            return ""
        if len(self.message) <= 200:
            return self.message
        return self.message[:197] + "..."

    @property
    def has_blame(self) -> bool:
        """Check if blame information is available."""
        return self.blame_info is not None and len(self.blame_info) > 0

    @property
    def unique_authors_in_blame(self) -> List[str]:
        """Get list of unique authors from blame info."""
        if not self.blame_info:
            return []
        return list(set(bl.author for bl in self.blame_info))

    def to_metadata(self) -> Dict[str, Any]:
        """
        Convert to metadata dict for storage.

        This format is compatible with chunk metadata storage
        in ChromaDB/pgvector backends.
        """
        metadata = {
            "git_commit_sha": self.commit_sha,
            "git_author": self.author,
            "git_author_date": self.author_date.isoformat() if self.author_date else None,
            "git_message": self.message_truncated,
            "git_file_path": self.file_path,
            "git_line_start": self.line_range[0],
            "git_line_end": self.line_range[1],
        }

        # Add optional fields only if present
        if self.commit_full_sha:
            metadata["git_commit_full_sha"] = self.commit_full_sha
        if self.file_status:
            metadata["git_file_status"] = self.file_status
        if self.branch:
            metadata["git_branch"] = self.branch
        if self.repo_name:
            metadata["git_repo_name"] = self.repo_name
        if self.has_blame:
            # Store blame summary (unique authors count)
            metadata["git_blame_authors_count"] = len(self.unique_authors_in_blame)

        return metadata

    def to_dict(self) -> Dict[str, Any]:
        """Convert to full dictionary for serialization."""
        result = {
            "commit_sha": self.commit_sha,
            "commit_full_sha": self.commit_full_sha,
            "author": self.author,
            "author_date": self.author_date.isoformat() if self.author_date else None,
            "message": self.message,
            "file_path": self.file_path,
            "file_status": self.file_status,
            "line_range": list(self.line_range),
            "branch": self.branch,
            "repo_name": self.repo_name,
        }

        if self.blame_info:
            result["blame_info"] = [bl.to_dict() for bl in self.blame_info]

        return result

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "GitContext":
        """Create from dictionary."""
        blame_info = None
        if "blame_info" in data and data["blame_info"]:
            blame_info = [BlameLine.from_dict(bl) for bl in data["blame_info"]]

        author_date = data.get("author_date")
        if isinstance(author_date, str):
            author_date = datetime.fromisoformat(author_date)
        elif author_date is None:
            author_date = datetime.now(tz=timezone.utc)

        line_range = data.get("line_range", (0, 0))
        if isinstance(line_range, list):
            line_range = tuple(line_range)

        return cls(
            commit_sha=data.get("commit_sha", ""),
            commit_full_sha=data.get("commit_full_sha"),
            author=data.get("author", "Unknown"),
            author_date=author_date,
            message=data.get("message", ""),
            file_path=data.get("file_path", ""),
            file_status=data.get("file_status"),
            line_range=line_range,
            blame_info=blame_info,
            branch=data.get("branch"),
            repo_name=data.get("repo_name"),
        )

    @classmethod
    def from_commit(
        cls,
        commit: GitCommit,
        file_path: str,
        file_status: Optional[str] = None,
        line_range: tuple[int, int] = (0, 0),
        blame_info: Optional[List[BlameLine]] = None,
        branch: Optional[str] = None,
        repo_name: Optional[str] = None,
    ) -> "GitContext":
        """
        Create GitContext from a GitCommit and file info.

        Args:
            commit: The GitCommit object.
            file_path: Relative path to the file.
            file_status: Change status (A/M/D/R).
            line_range: Line range for this chunk.
            blame_info: Optional blame lines.
            branch: Optional branch name.
            repo_name: Optional repository name.

        Returns:
            GitContext instance with combined information.
        """
        return cls(
            commit_sha=commit.short_sha,
            commit_full_sha=commit.sha,
            author=commit.author,
            author_date=commit.author_date,
            message=commit.message,
            file_path=file_path,
            file_status=file_status,
            line_range=line_range,
            blame_info=blame_info,
            branch=branch,
            repo_name=repo_name,
        )


@dataclass
class FileToIngest:
    """
    A file to be ingested with its Git context.

    Used by GitIngestor to yield files for processing.

    Attributes:
        path: Absolute path to the file.
        relative_path: Path relative to repository root.
        content: File content (None = read from disk).
        git_context: Associated Git context.
        status: File change status if from delta mode.
    """

    path: str
    relative_path: str
    content: Optional[str] = None
    git_context: Optional[GitContext] = None
    status: Optional[str] = None  # A=Added, M=Modified, D=Deleted

    @property
    def is_deleted(self) -> bool:
        """Check if file was deleted (should skip content reading)."""
        return self.status == "D"

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "path": self.path,
            "relative_path": self.relative_path,
            "content": self.content,
            "git_context": self.git_context.to_dict() if self.git_context else None,
            "status": self.status,
        }
