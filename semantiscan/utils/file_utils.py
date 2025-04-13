import os
from pathlib import Path
import logging
from typing import List, Generator, Optional

# Import for .gitignore handling (Phase 5)
try:
    import gitignorefile
    GITIGNORE_AVAILABLE = True
except ImportError:
    gitignorefile = None
    GITIGNORE_AVAILABLE = False
    logging.warning("gitignorefile library not installed. .gitignore files will not be processed. Run 'pip install gitignorefile'")


logger = logging.getLogger(__name__)

def discover_files(
    start_path: str,
    excluded_dirs: Optional[List[str]] = None,
    excluded_files: Optional[List[str]] = None,
    use_gitignore: bool = True
) -> Generator[str, None, None]:
    """
    Recursively discovers files in a directory, optionally excluding some
    and respecting .gitignore rules (Phase 5).

    Args:
        start_path: The directory path to start scanning from.
        excluded_dirs: A list of directory names to explicitly exclude (in addition to gitignore).
        excluded_files: A list of file names to explicitly exclude (in addition to gitignore).
        use_gitignore: Whether to respect .gitignore files found in the directory structure.

    Yields:
        Absolute paths to discovered files that are not excluded or ignored.
    """
    if excluded_dirs is None:
        # Keep common non-repo excludes, .git is handled by gitignorefile
        excluded_dirs = ['__pycache__', 'node_modules', 'build', 'dist', 'venv', '.venv']
    if excluded_files is None:
        excluded_files = []

    start_path_obj = Path(start_path).resolve() # Ensure absolute path

    if not start_path_obj.is_dir():
        logger.error(f"Provided path is not a directory: {start_path}")
        return

    logger.info(f"Starting file discovery in: {start_path_obj} (use_gitignore={use_gitignore and GITIGNORE_AVAILABLE})")

    # --- .gitignore Handling (Phase 5) ---
    gitignore_matcher = None
    if use_gitignore and GITIGNORE_AVAILABLE:
        try:
            # gitignorefile matches relative to the directory containing the .gitignore
            # We need a way to check absolute paths against the rules found starting from start_path
            # The library might require iterating and checking per directory, or using a root .gitignore
            # Let's try matching against the root .gitignore first if it exists.
            # A more robust implementation might involve finding all .gitignore files and applying rules hierarchically.

            # For simplicity, let's use the library's match function directly within the loop
            # We will call gitignorefile.matches within the loop for each file/dir relative to start_path
            gitignore_matcher = gitignorefile.matches(start_path_obj) # Pass the root path
            logger.info(f"Initialized gitignorefile matcher for root: {start_path_obj}")
        except Exception as e:
            logger.warning(f"Failed to initialize gitignorefile matcher: {e}. Proceeding without gitignore checks.")
            gitignore_matcher = None
    # --- End .gitignore Handling ---


    for root, dirs, files in os.walk(start_path_obj, topdown=True):
        current_dir_path = Path(root)

        # --- Exclusion Logic ---
        # 1. Explicitly excluded dirs
        dirs[:] = [d for d in dirs if d not in excluded_dirs]

        # 2. Hidden dirs (usually excluded by gitignore anyway, but good safety check)
        dirs[:] = [d for d in dirs if not d.startswith('.')]

        # 3. .gitignore check for directories
        if gitignore_matcher:
            original_dirs = dirs[:] # Copy before modifying
            dirs[:] = [d for d in original_dirs if not gitignore_matcher(current_dir_path / d)]
            ignored_dirs = set(original_dirs) - set(dirs)
            if ignored_dirs:
                 logger.debug(f"Ignoring directories due to .gitignore: {ignored_dirs} in {current_dir_path}")
        # --- End Exclusion Logic ---


        for filename in files:
            file_path = current_dir_path / filename

            # --- Exclusion Logic for Files ---
            # 1. Explicitly excluded files
            if filename in excluded_files:
                continue

            # 2. Hidden files
            if filename.startswith('.'):
                continue

            # 3. .gitignore check for files
            if gitignore_matcher and gitignore_matcher(file_path):
                logger.debug(f"Ignoring file due to .gitignore: {file_path}")
                continue
            # --- End Exclusion Logic ---

            # Check for binary files (same as before)
            try:
                # Ensure it's actually a file before trying to open
                if not file_path.is_file():
                    logger.debug(f"Skipping non-file item encountered: {file_path}")
                    continue

                with open(file_path, 'rb') as f:
                    chunk = f.read(1024)
                    # More robust binary check: check for a significant proportion of non-text bytes?
                    # Simple null byte check is often sufficient.
                    if b'\x00' in chunk:
                        logger.debug(f"Skipping likely binary file: {file_path}")
                        continue
            except OSError as e: # Catch specific OS errors like permission denied
                logger.warning(f"Could not read file {file_path} (check permissions or if it's a special file like symlink): {e}")
                continue
            except Exception as e:
                logger.warning(f"Could not read file {file_path} to check for binary: {e}")
                continue # Skip files we can't read


            yield str(file_path) # Yield absolute path string
