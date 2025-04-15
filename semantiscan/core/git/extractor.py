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
    """Helper function to run a Git command and return its output."""
    try:
        logger.debug(f"Running Git command in '{repo_path}': git {' '.join(command)}")
        result = subprocess.run(
            ['git'] + command,
            cwd=repo_path,
            capture_output=True,
            text=True,
            check=True,
            encoding='utf-8',
            errors='replace' # Replace problematic characters
        )
        logger.debug(f"Git command successful. Output:\n{result.stdout[:200]}...")
        return result.stdout.strip()
    except FileNotFoundError:
        logger.error("Git command not found. Please ensure Git is installed and in your PATH.")
        raise GitExtractorError("Git command not found.")
    except subprocess.CalledProcessError as e:
        error_message = f"Git command failed: git {' '.join(command)}\n"
        error_message += f"Return Code: {e.returncode}\n"
        error_message += f"Stderr: {e.stderr.strip()}"
        logger.error(error_message)
        raise GitExtractorError(error_message) from e
    except Exception as e:
        logger.error(f"Unexpected error running Git command: git {' '.join(command)}", exc_info=True)
        raise GitExtractorError(f"Unexpected error running Git: {e}") from e

def is_git_repository(path: Path) -> bool:
    """Checks if the given path is a valid Git repository."""
    git_dir = path / ".git"
    return git_dir.is_dir()

def get_commit_details(repo_path: Path, ref: str = "HEAD") -> Optional[Dict[str, Any]]:
    """
    Gets details for a specific commit reference (hash, author, date, message).

    Args:
        repo_path: Path to the Git repository.
        ref: The Git reference (branch, tag, commit hash). Defaults to HEAD.

    Returns:
        A dictionary with commit details or None if retrieval fails.
        Keys: 'commit_hash', 'author_name', 'author_email', 'commit_date', 'committer_name', 'committer_email', 'committer_date', 'message'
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
        # Use null byte as separator
        log_format = "%H%x00%an%x00%ae%x00%at%x00%cn%x00%ce%x00%ct%x00%B"
        output = _run_git_command(repo_path, ["log", "-1", f"--format={log_format}", ref])

        if not output:
            logger.warning(f"No commit details found for ref '{ref}' in repo '{repo_path}'.")
            return None

        parts = output.split('\x00', 7) # Split only 7 times to get 8 parts
        if len(parts) != 8:
            logger.error(f"Unexpected output format from git log for ref '{ref}'. Expected 8 parts, got {len(parts)}. Output: {output[:500]}...")
            return None

        commit_hash, author_name, author_email, author_timestamp_str, \
        committer_name, committer_email, committer_timestamp_str, message = parts

        try:
            author_timestamp = int(author_timestamp_str)
            commit_date = datetime.utcfromtimestamp(author_timestamp)
        except ValueError:
            logger.warning(f"Could not parse author timestamp '{author_timestamp_str}' for commit {commit_hash}. Setting date to None.")
            commit_date = None

        try:
            committer_timestamp = int(committer_timestamp_str)
            committer_date = datetime.utcfromtimestamp(committer_timestamp)
        except ValueError:
             logger.warning(f"Could not parse committer timestamp '{committer_timestamp_str}' for commit {commit_hash}. Setting date to None.")
             committer_date = None


        details = {
            "commit_hash": commit_hash,
            "author_name": author_name,
            "author_email": author_email,
            "commit_date": commit_date, # Store as datetime object
            "committer_name": committer_name,
            "committer_email": committer_email,
            "committer_date": committer_date, # Store as datetime object
            "message": message.strip() # Raw message body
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
    Warning: This modifies the working directory state. Use with caution or on clones.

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
        # Use --force cautiously, maybe make it optional?
        # Using --quiet to reduce output unless error occurs
        _run_git_command(repo_path, ["checkout", "--quiet", ref])
        logger.info(f"Successfully checked out ref '{ref}' in '{repo_path}'.")
        return True
    except GitExtractorError as e:
        logger.error(f"Failed to checkout ref '{ref}' in '{repo_path}': {e}")
        return False
    except Exception as e:
        logger.error(f"Unexpected error checking out ref '{ref}': {e}", exc_info=True)
        return False

def get_current_commit_hash(repo_path: Path) -> Optional[str]:
    """Gets the commit hash of the current HEAD."""
    if not is_git_repository(repo_path):
        return None
    try:
        return _run_git_command(repo_path, ["rev-parse", "HEAD"])
    except GitExtractorError:
        return None

# --- Optional: Add functions for blame or file history later if needed ---
# def get_file_blame(repo_path: Path, file_path_relative: str, ref: str = "HEAD") -> Optional[List[Dict]]:
#     """Gets blame information for a file."""
#     # Implementation using `git blame -p -- <file>` and parsing porcelain format
#     pass
