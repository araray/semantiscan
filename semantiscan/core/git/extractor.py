# semantiscan/core/git/extractor.py

import subprocess
import logging
from pathlib import Path
from typing import Optional, Dict, List, Tuple, Any
from datetime import datetime
import re

logger = logging.getLogger(__name__)

class GitExtractorError(Exception):
    """Custom exception for Git extraction errors."""
    pass

def _run_git_command(repo_path: Path, command: List[str]) -> str:
    """Helper function to run a Git command and return its stdout."""
    try:
        # Log the command being run, masking sensitive info if necessary in future
        logger.debug(f"Running Git command in '{repo_path}': git {' '.join(command)}")
        result = subprocess.run(
            ['git'] + command,
            cwd=repo_path,
            capture_output=True,
            text=True,
            check=True, # Raise CalledProcessError on non-zero exit code
            encoding='utf-8',
            errors='replace' # Replace characters that can't be decoded
        )
        # Log stdout only at debug level to avoid flooding logs
        logger.debug(f"Git command successful. stdout:\n{result.stdout[:500]}...")
        if result.stderr:
             # Log stderr as warning as it might contain non-fatal info (e.g., progress)
             logger.warning(f"Git command stderr:\n{result.stderr[:500]}...")
        return result.stdout.strip()
    except FileNotFoundError:
        # This error means the 'git' command itself wasn't found
        logger.error("Git command not found. Please ensure Git is installed and in your system's PATH.")
        raise GitExtractorError("Git command not found.")
    except subprocess.CalledProcessError as e:
        # This error means the git command ran but returned a non-zero exit code
        error_message = f"Git command failed: git {' '.join(command)}\n"
        error_message += f"Return Code: {e.returncode}\n"
        # Log the potentially informative stderr
        error_message += f"Stderr: {e.stderr.strip()}"
        logger.error(error_message)
        raise GitExtractorError(error_message) from e
    except Exception as e:
        # Catch any other unexpected exceptions
        logger.error(f"Unexpected error running Git command: git {' '.join(command)}", exc_info=True)
        raise GitExtractorError(f"Unexpected error running Git: {e}") from e

def is_git_repository(path: Path) -> bool:
    """Checks if the given path contains a .git directory."""
    if not path or not path.is_dir():
        return False
    git_dir = path / ".git"
    # Check if .git exists and is either a directory (normal repo) or a file (worktree)
    return git_dir.exists() and (git_dir.is_dir() or git_dir.is_file())

def get_commit_details(repo_path: Path, ref: str = "HEAD") -> Optional[Dict[str, Any]]:
    """
    Gets details for a specific commit reference (hash, author, date, message).

    Args:
        repo_path: Path to the Git repository.
        ref: The Git reference (branch, tag, commit hash). Defaults to HEAD.

    Returns:
        A dictionary with commit details or None if retrieval fails.
        Keys: 'commit_hash', 'author_name', 'author_email', 'commit_date',
              'committer_name', 'committer_email', 'committer_date', 'message'
    """
    if not is_git_repository(repo_path):
        logger.warning(f"Path is not a Git repository: {repo_path}")
        return None

    try:
        # Use a format string that is unlikely to be broken by special characters in messages
        # %H: commit hash
        # %an: author name
        # %ae: author email
        # %at: author date, UNIX timestamp
        # %cn: committer name
        # %ce: committer email
        # %ct: committer date, UNIX timestamp
        # %B: raw body (message)
        # Use null byte as separator - robust against newlines in names/emails/messages
        log_format = "%H%x00%an%x00%ae%x00%at%x00%cn%x00%ce%x00%ct%x00%B"
        # Use -1 to ensure only one commit is returned
        output = _run_git_command(repo_path, ["log", "-1", f"--format={log_format}", ref])

        if not output:
            logger.warning(f"No commit details found for ref '{ref}' in repo '{repo_path}'. Is the ref valid?")
            return None

        # Split only 7 times to get 8 parts (hash, author name, email, ts, committer name, email, ts, message)
        parts = output.split('\x00', 7)
        if len(parts) != 8:
            logger.error(f"Unexpected output format from git log for ref '{ref}'. Expected 8 parts separated by null bytes, got {len(parts)}. Output preview: {output[:500]}...")
            return None

        commit_hash, author_name, author_email, author_timestamp_str, \
        committer_name, committer_email, committer_timestamp_str, message = parts

        # Safely convert timestamps to datetime objects
        try:
            author_timestamp = int(author_timestamp_str)
            # Use timezone-aware UTC datetime objects for consistency
            commit_date = datetime.fromtimestamp(author_timestamp, tz=datetime.timezone.utc)
        except (ValueError, TypeError):
            logger.warning(f"Could not parse author timestamp '{author_timestamp_str}' for commit {commit_hash}. Setting date to None.")
            commit_date = None

        try:
            committer_timestamp = int(committer_timestamp_str)
            committer_date = datetime.fromtimestamp(committer_timestamp, tz=datetime.timezone.utc)
        except (ValueError, TypeError):
             logger.warning(f"Could not parse committer timestamp '{committer_timestamp_str}' for commit {commit_hash}. Setting date to None.")
             committer_date = None

        details = {
            "commit_hash": commit_hash,
            "author_name": author_name.strip(), # Strip potential whitespace
            "author_email": author_email.strip(),
            "commit_date": commit_date, # Store as datetime object
            "committer_name": committer_name.strip(),
            "committer_email": committer_email.strip(),
            "committer_date": committer_date, # Store as datetime object
            "message": message.strip() # Raw message body, stripped
        }
        logger.debug(f"Extracted commit details for ref '{ref}': {details['commit_hash']}, Author: {details['author_name']}, Date: {details['commit_date']}")
        return details

    except GitExtractorError as e:
        logger.error(f"Failed to get commit details for ref '{ref}' in '{repo_path}': {e}")
        return None
    except Exception as e:
        logger.error(f"Unexpected error getting commit details for ref '{ref}': {e}", exc_info=True)
        return None

def checkout_ref(repo_path: Path, ref: str) -> bool:
    """
    Checks out a specific Git reference in the repository.
    Warning: This modifies the working directory state. Use with caution, ideally on clones.

    Args:
        repo_path: Path to the Git repository.
        ref: The Git reference (branch, tag, commit hash) to checkout.

    Returns:
        True if checkout was successful, False otherwise.
    """
    if not is_git_repository(repo_path):
        logger.error(f"Cannot checkout ref, path is not a Git repository: {repo_path}")
        return False

    logger.info(f"Attempting to checkout ref '{ref}' in repository '{repo_path}'...")
    try:
        # Using --quiet to reduce output unless error occurs
        # Avoid --force unless absolutely necessary and configurable
        _run_git_command(repo_path, ["checkout", "--quiet", ref])
        # Verify checkout by checking HEAD hash (optional but good practice)
        current_head = get_current_commit_hash(repo_path)
        target_commit = resolve_ref_to_commit(repo_path, ref)
        if current_head == target_commit:
            logger.info(f"Successfully checked out ref '{ref}' (Commit: {current_head[:7]}) in '{repo_path}'.")
            return True
        else:
            logger.error(f"Checkout command ran, but HEAD ({current_head[:7]}) does not match target commit ({target_commit[:7]}) for ref '{ref}'.")
            return False
    except GitExtractorError as e:
        logger.error(f"Failed to checkout ref '{ref}' in '{repo_path}': {e}")
        return False
    except Exception as e:
        logger.error(f"Unexpected error checking out ref '{ref}': {e}", exc_info=True)
        return False

def get_current_commit_hash(repo_path: Path) -> Optional[str]:
    """Gets the full commit hash of the current HEAD."""
    if not is_git_repository(repo_path):
        logger.warning(f"Cannot get current commit hash, path is not a Git repository: {repo_path}")
        return None
    try:
        # Use rev-parse for a reliable way to get the current commit hash
        return _run_git_command(repo_path, ["rev-parse", "HEAD"])
    except GitExtractorError as e:
        logger.error(f"Failed to get current commit hash in '{repo_path}': {e}")
        return None

def resolve_ref_to_commit(repo_path: Path, ref: str) -> Optional[str]:
    """Resolves any Git reference (branch, tag, short hash) to its full commit hash."""
    if not is_git_repository(repo_path):
        logger.warning(f"Cannot resolve ref, path is not a Git repository: {repo_path}")
        return None
    try:
        # rev-parse is ideal for resolving refs to commit hashes
        return _run_git_command(repo_path, ["rev-parse", ref])
    except GitExtractorError as e:
        logger.error(f"Failed to resolve ref '{ref}' to commit hash in '{repo_path}': {e}")
        return None

# --- New Function ---
def get_commit_history(repo_path: Path, end_ref: str, start_ref: Optional[str] = None) -> Optional[List[str]]:
    """
    Gets a list of commit hashes between start_ref (exclusive) and end_ref (inclusive),
    in chronological order (oldest first).

    Args:
        repo_path: Path to the Git repository.
        end_ref: The target reference (branch, tag, commit) to end at.
        start_ref: The optional starting reference (commit hash, tag). If None,
                   starts from the beginning of the history reachable by end_ref.

    Returns:
        A list of commit hashes in chronological order, or None if an error occurs.
    """
    if not is_git_repository(repo_path):
        logger.error(f"Cannot get commit history, path is not a Git repository: {repo_path}")
        return None

    try:
        # Resolve refs to full commit hashes for robustness
        end_commit = resolve_ref_to_commit(repo_path, end_ref)
        if not end_commit:
            logger.error(f"Could not resolve end reference '{end_ref}' to a commit.")
            return None

        start_commit = None
        if start_ref:
            start_commit = resolve_ref_to_commit(repo_path, start_ref)
            if not start_commit:
                logger.error(f"Could not resolve start reference '{start_ref}' to a commit.")
                return None

        # Construct the rev-list command
        rev_list_cmd = ["rev-list", "--reverse"] # --reverse gives chronological order

        if start_commit:
            # Use range notation: start_commit..end_commit
            # This includes end_commit but excludes start_commit
            rev_range = f"{start_commit}..{end_commit}"
            rev_list_cmd.append(rev_range)
            logger.info(f"Getting commit history for range: {start_commit[:7]}..{end_commit[:7]}")
        else:
            # No start ref provided, list all commits leading up to end_commit
            rev_list_cmd.append(end_commit)
            logger.info(f"Getting all commit history leading up to: {end_commit[:7]}")

        # Execute the command
        output = _run_git_command(repo_path, rev_list_cmd)

        # Split the output into a list of commit hashes
        commit_hashes = output.splitlines()

        # Filter out any empty lines just in case
        commit_hashes = [ch for ch in commit_hashes if ch]

        logger.info(f"Found {len(commit_hashes)} commits in the specified history range.")
        return commit_hashes

    except GitExtractorError as e:
        logger.error(f"Failed to get commit history between '{start_ref}' and '{end_ref}': {e}")
        return None
    except Exception as e:
        logger.error(f"Unexpected error getting commit history: {e}", exc_info=True)
        return None

# --- Optional: Add functions for blame or file history later if needed ---
# def get_file_blame(repo_path: Path, file_path_relative: str, ref: str = "HEAD") -> Optional[List[Dict]]:
#     """Gets blame information for a file."""
#     # Implementation using `git blame -p -- <file>` and parsing porcelain format
#     pass
