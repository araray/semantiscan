import os
import subprocess
import sys
from pathlib import Path
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# --- Configuration ---
# Define the root directory of the project
PROJECT_ROOT = Path(__file__).parent.parent.resolve()

# Define the directory containing the ANTLR grammar files (.g4)
GRAMMAR_DIR = PROJECT_ROOT / "grammars"

# Define the output directory for the generated Python parser code
# Place it within the main package source for easy import
OUTPUT_DIR = PROJECT_ROOT / "semantiscan" / "core" / "chunking" / "antlr_parsers"

# Define the path to the ANTLR JAR file.
# Option 1: Assume 'antlr4' command is in PATH (requires ANTLR installation)
ANTLR_COMMAND = "java -jar /av/avalon/apps/antlr4/antlr-4.13.2-complete.jar"
# Option 2: Specify a direct path to the JAR file (e.g., downloaded manually)
# ANTLR_JAR_PATH = PROJECT_ROOT / "tools" / "antlr-4.13.1-complete.jar" # Example path
# ANTLR_COMMAND = f"java -jar {ANTLR_JAR_PATH}"

# --- Helper Functions ---

def check_antlr_command():
    """Checks if the ANTLR command is accessible."""
    try:
        # Use '-version' or similar lightweight command to check
        cmd = ANTLR_COMMAND.split()
        # Redirect output to avoid printing version info to console during check
        subprocess.check_output(cmd, stderr=subprocess.STDOUT)
        logger.info(f"ANTLR command '{ANTLR_COMMAND}' found.")
        return True
    except (subprocess.CalledProcessError, FileNotFoundError) as e:
        logger.error(f"ANTLR command '{ANTLR_COMMAND}' not found or failed.")
        logger.error("Please ensure ANTLR is installed and accessible in your PATH,")
        logger.error("or update ANTLR_COMMAND in build_antlr_parsers.py to point to the JAR.")
        logger.error(f"Error details: {e}")
        return False

def generate_parser(grammar_file: Path):
    """Generates Python parser code for a single .g4 file."""
    if not grammar_file.is_file() or grammar_file.suffix != '.g4':
        logger.warning(f"Skipping non-grammar file: {grammar_file}")
        return False

    grammar_name = grammar_file.stem # e.g., Python3 from Python3.g4
    language_output_dir = OUTPUT_DIR / grammar_name
    language_output_dir.mkdir(parents=True, exist_ok=True)

    # Create __init__.py in the language-specific directory if it doesn't exist
    init_py = language_output_dir / "__init__.py"
    init_py.touch(exist_ok=True)

    logger.info(f"Generating parser for {grammar_file.name} into {language_output_dir}...")

    # ANTLR command arguments
    # -Dlanguage=Python3 : Target language
    # -o <output_dir>   : Output directory for generated files
    # -visitor          : Generate parse tree visitor class
    # -listener         : Generate parse tree listener class (optional, but good practice)
    # -package <package>: Specify the Python package structure (relative to PYTHONPATH)
    #                     This should align with where the files are placed.
    package_path = str(language_output_dir.relative_to(PROJECT_ROOT)).replace(os.sep, '.')
    # Example: semantiscan.core.chunking.antlr_parsers.Python3

    cmd = ANTLR_COMMAND.split() + [
        "-Dlanguage=Python3",
        "-o", str(language_output_dir),
        "-visitor",
        "-listener",
        "-package", package_path,
        str(grammar_file)
    ]

    try:
        # Run ANTLR command
        process = subprocess.run(cmd, capture_output=True, text=True, check=True)
        logger.info(f"Successfully generated parser for {grammar_name}.")
        if process.stdout:
            logger.debug(f"ANTLR Output:\n{process.stdout}")
        if process.stderr:
            logger.warning(f"ANTLR Warnings/Errors:\n{process.stderr}") # ANTLR often uses stderr for info too
        return True
    except subprocess.CalledProcessError as e:
        logger.error(f"Failed to generate parser for {grammar_file.name}.")
        logger.error(f"Command: {' '.join(e.cmd)}")
        logger.error(f"Return Code: {e.returncode}")
        logger.error(f"Output:\n{e.stdout}")
        logger.error(f"Error Output:\n{e.stderr}")
        return False
    except FileNotFoundError:
         logger.error(f"Failed to run ANTLR command. Ensure '{ANTLR_COMMAND.split()[0]}' is installed and in PATH.")
         return False
    except Exception as e:
        logger.error(f"An unexpected error occurred during generation for {grammar_file.name}: {e}")
        return False

# --- Main Execution ---

def main():
    """Finds grammar files and generates parsers."""
    logger.info("Starting ANTLR parser generation...")

    if not check_antlr_command():
        sys.exit(1) # Exit if ANTLR command is not working

    if not GRAMMAR_DIR.is_dir():
        logger.error(f"Grammar directory not found: {GRAMMAR_DIR}")
        sys.exit(1)

    # Ensure the main output directory exists
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    # Create __init__.py in the main antlr_parsers directory if it doesn't exist
    main_init_py = OUTPUT_DIR / "__init__.py"
    main_init_py.touch(exist_ok=True)

    grammar_files = list(GRAMMAR_DIR.glob("*.g4"))
    if not grammar_files:
        logger.warning(f"No .g4 grammar files found in {GRAMMAR_DIR}.")
        sys.exit(0)

    logger.info(f"Found {len(grammar_files)} grammar files to process.")

    success_count = 0
    failure_count = 0

    for g_file in grammar_files:
        if generate_parser(g_file):
            success_count += 1
        else:
            failure_count += 1

    logger.info("--- Parser Generation Summary ---")
    logger.info(f"Successfully generated: {success_count}")
    logger.info(f"Failed: {failure_count}")

    if failure_count > 0:
        logger.error("Parser generation finished with errors.")
        sys.exit(1)
    else:
        logger.info("Parser generation completed successfully.")
        sys.exit(0)

if __name__ == "__main__":
    main()
