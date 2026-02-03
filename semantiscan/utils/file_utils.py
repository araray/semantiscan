# semantiscan/utils/file_utils.py
import fnmatch  # Import fnmatch for glob pattern matching
import logging
import os
from collections.abc import Callable, Generator
from pathlib import Path

# --- Use gitignore-parser library ---
try:
    # --- FIX: Import the correct function name directly ---
    from gitignore_parser import parse_gitignore

    GITIGNORE_PARSER_AVAILABLE = True
except ImportError:
    parse_gitignore = None
    GITIGNORE_PARSER_AVAILABLE = False
    logging.warning(
        "gitignore-parser library not installed. .gitignore files will not be processed. Run 'pip install gitignore-parser'"
    )
# --- End import ---


logger = logging.getLogger(__name__)


# --- Helper function for glob matching ---
def _matches_any_glob(name: str, patterns: list[str]) -> bool:
    """Checks if a name matches any glob pattern in a list."""
    if not patterns:
        return False
    for pattern in patterns:
        if fnmatch.fnmatch(name, pattern):
            return True
    return False


# --- End helper ---


def discover_files(
    start_path: str,
    excluded_dirs: list[str] | None = None,
    excluded_files: list[str] | None = None,
    use_gitignore: bool = True,
) -> Generator[str, None, None]:
    """
    Recursively discovers files in a directory, optionally excluding some
    (using glob patterns for excluded_dirs/excluded_files) and respecting
    .gitignore rules using the gitignore-parser library.

    Args:
        start_path: The directory path to start scanning from.
        excluded_dirs: A list of directory name glob patterns to explicitly exclude.
        excluded_files: A list of file name glob patterns to explicitly exclude.
        use_gitignore: Whether to respect .gitignore files found.

    Yields:
        Absolute paths to discovered files that are not excluded or ignored.
    """
    if excluded_dirs is None:
        # Default non-glob excludes + .git
        excluded_dirs = ["__pycache__", "node_modules", "build", "dist", "venv", ".venv", ".git"]
    if excluded_files is None:
        excluded_files = []  # Default to empty list

    start_path_obj = Path(start_path).resolve()

    if not start_path_obj.is_dir():
        logger.error(f"Provided path is not a directory: {start_path}")
        return

    # --- Load gitignore using gitignore-parser ---
    gitignore_matches: Callable[[str], bool] | None = None
    should_check_gitignore = use_gitignore and GITIGNORE_PARSER_AVAILABLE
    if should_check_gitignore:
        root_gitignore_path = start_path_obj / ".gitignore"
        if root_gitignore_path.is_file():
            try:
                logger.info(f"Loading .gitignore patterns from: {root_gitignore_path}")
                # --- FIX: Use imported parse_gitignore and pass path ---
                gitignore_matches = parse_gitignore(str(root_gitignore_path))
                logger.info("Successfully parsed root .gitignore file.")
            except Exception as e:
                logger.error(
                    f"Failed to parse .gitignore file {root_gitignore_path}: {e}", exc_info=True
                )
                should_check_gitignore = False
        else:
            logger.info(
                f"No .gitignore file found at root: {start_path_obj}. Skipping gitignore checks."
            )
            should_check_gitignore = False
    # --- End gitignore loading ---

    logger.info(
        f"Starting file discovery in: {start_path_obj} (use_gitignore={should_check_gitignore})"
    )

    for root, dirs, files in os.walk(start_path_obj, topdown=True):
        current_dir_path = Path(root)
        logger.debug(f"Scanning directory: {current_dir_path}")

        # --- Directory Exclusion Logic ---
        original_dirs = dirs[:]
        dirs_to_keep = []
        ignored_log_entries = []

        for d in original_dirs:
            # 1. Explicitly excluded dirs (using glob)
            if _matches_any_glob(d, excluded_dirs):
                ignored_log_entries.append(f"{d} (matches excluded_dirs pattern)")
                continue
            # 2. Hidden dirs (by name)
            if d.startswith("."):
                ignored_log_entries.append(f"{d} (hidden)")
                continue
            # 3. .gitignore check using gitignore-parser (on absolute path)
            if should_check_gitignore and gitignore_matches:
                dir_path_abs_str = str(current_dir_path / d)
                if gitignore_matches(dir_path_abs_str):
                    ignored_log_entries.append(f"{d} (matches .gitignore)")
                    continue
            # If not excluded, keep it
            dirs_to_keep.append(d)

        # Update dirs[:] with the filtered list
        dirs[:] = dirs_to_keep

        # Log ignored directories
        if ignored_log_entries:
            try:
                log_rel_path = current_dir_path.relative_to(start_path_obj)
            except ValueError:
                log_rel_path = current_dir_path
            logger.debug(
                f"Ignoring directories in {log_rel_path}: {'; '.join(ignored_log_entries)}"
            )
        # --- End Directory Exclusion ---

        # --- File Processing ---
        for filename in files:
            file_path_abs = current_dir_path / filename
            try:
                file_rel_path_str = str(file_path_abs.relative_to(start_path_obj))
            except ValueError:
                file_rel_path_str = str(file_path_abs)

            # --- File Exclusion Logic ---
            # 1. Explicitly excluded files (using glob)
            if _matches_any_glob(filename, excluded_files):
                logger.debug(
                    f"Excluding file by pattern: {file_rel_path_str} (matches excluded_files)"
                )
                continue

            # 2. Hidden files
            if filename.startswith("."):
                logger.debug(f"Excluding hidden file: {file_rel_path_str}")
                continue

            # 3. .gitignore check using gitignore-parser (on absolute path)
            if should_check_gitignore and gitignore_matches:
                if gitignore_matches(str(file_path_abs)):
                    logger.debug(f"Ignoring file due to .gitignore: {file_rel_path_str}")
                    continue

            # --- End File Exclusion Logic ---

            # Check for binary files
            try:
                if not file_path_abs.is_file():
                    logger.debug(f"Skipping non-file item encountered: {file_rel_path_str}")
                    continue

                with open(file_path_abs, "rb") as f:
                    chunk = f.read(1024)
                    if b"\x00" in chunk:
                        logger.debug(f"Skipping likely binary file: {file_rel_path_str}")
                        continue
            except OSError as e:
                logger.warning(
                    f"Could not read file {file_rel_path_str} (check permissions or if it's a special file like symlink): {e}"
                )
                continue
            except Exception as e:
                logger.warning(f"Could not read file {file_rel_path_str} to check for binary: {e}")
                continue

            yield str(file_path_abs)  # Yield absolute path string
