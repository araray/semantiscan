import os
from pathlib import Path
import logging
from typing import List, Generator

logger = logging.getLogger(__name__)

def discover_files(start_path: str, excluded_dirs: List[str] = None, excluded_files: List[str] = None) -> Generator[str, None, None]:
    """
    Recursively discovers files in a directory, optionally excluding some.
    NOTE: Ignores .gitignore for now (Phase 5 feature).
    NOTE: Basic exclusion, not pattern matching yet.

    Args:
        start_path: The directory path to start scanning from.
        excluded_dirs: A list of directory names to exclude.
        excluded_files: A list of file names to exclude.

    Yields:
        Absolute paths to discovered files.
    """
    if excluded_dirs is None:
        excluded_dirs = ['.git', '__pycache__', 'node_modules', 'build', 'dist', 'venv', '.venv'] # Common excludes
    if excluded_files is None:
        excluded_files = []

    start_path_obj = Path(start_path).resolve() # Ensure absolute path

    if not start_path_obj.is_dir():
        logger.error(f"Provided path is not a directory: {start_path}")
        return

    logger.info(f"Starting file discovery in: {start_path_obj}")

    for root, dirs, files in os.walk(start_path_obj, topdown=True):
        # Modify dirs in-place to prevent walking into excluded ones
        dirs[:] = [d for d in dirs if d not in excluded_dirs and not d.startswith('.')] # Also exclude hidden dirs

        for file in files:
            if file in excluded_files or file.startswith('.'): # Also exclude hidden files
                continue

            file_path = Path(root) / file
            # Basic check for binary files (can be improved)
            try:
                with open(file_path, 'rb') as f:
                    chunk = f.read(1024)
                    if b'\x00' in chunk: # Null byte often indicates binary
                        logger.debug(f"Skipping likely binary file: {file_path}")
                        continue
            except Exception as e:
                logger.warning(f"Could not read file {file_path} to check for binary: {e}")
                continue # Skip files we can't read

            yield str(file_path)
