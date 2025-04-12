import os
import subprocess
import sys
from pathlib import Path
import logging
import re

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# --- Configuration ---
PROJECT_ROOT = Path(__file__).parent.parent.resolve()
GRAMMAR_DIR = PROJECT_ROOT / "grammars"
OUTPUT_DIR = PROJECT_ROOT / "semantiscan" / "core" / "chunking" / "antlr_parsers"
ANTLR_COMMAND = "java -jar /av/avalon/apps/antlr4/antlr-4.13.2-complete.jar"
# ANTLR_COMMAND = f"java -jar {PROJECT_ROOT / 'tools' / 'antlr-4.13.1-complete.jar'}" # Alt

# --- Helper Functions ---

def check_antlr_command():
    """Checks if the ANTLR command is accessible."""
    try:
        cmd = ANTLR_COMMAND.split()
        subprocess.check_output(cmd, stderr=subprocess.STDOUT)
        logger.info(f"ANTLR command '{ANTLR_COMMAND}' found.")
        return True
    except (subprocess.CalledProcessError, FileNotFoundError) as e:
        logger.error(f"ANTLR command '{ANTLR_COMMAND}' not found or failed.")
        logger.error("Please ensure ANTLR is installed and accessible in your PATH,")
        logger.error("or update ANTLR_COMMAND in build_antlr_parsers.py to point to the JAR.")
        logger.error(f"Error details: {e}")
        return False

def get_language_name(grammar_file: Path) -> str:
    """Extracts the base language name (e.g., Python3, Java, TypeScript) from the grammar filename."""
    # Remove Lexer, Parser suffixes if they exist
    name = grammar_file.stem
    name = re.sub(r'(?i)(lexer|parser)$', '', name)
    # Handle cases like CPP14Lexer -> CPP14
    return name

def generate_parser_for_language(language_name: str, grammar_files: list[Path]):
    """Generates Python parser code for all related .g4 files for a single language."""

    language_output_dir = OUTPUT_DIR / language_name
    language_output_dir.mkdir(parents=True, exist_ok=True)

    # Create __init__.py in the language-specific directory
    init_py = language_output_dir / "__init__.py"
    init_py.touch(exist_ok=True)

    logger.info(f"Generating parser components for language '{language_name}' into {language_output_dir}...")

    # Determine the correct package path based on the unified output directory
    package_path = str(language_output_dir.relative_to(PROJECT_ROOT)).replace(os.sep, '.')
    # Example: semantiscan.core.chunking.antlr_parsers.Python3

    # Command arguments common to all files for this language
    base_cmd = ANTLR_COMMAND.split() + [
        "-Dlanguage=Python3",
        "-o", str(language_output_dir), # Output all files to the same language dir
        "-visitor",
        "-listener",
        "-package", package_path,
    ]

    # Add all grammar files for this language to the command
    cmd = base_cmd + [str(gf) for gf in grammar_files]

    try:
        # Run ANTLR command once for all related files
        process = subprocess.run(cmd, capture_output=True, text=True, check=True)
        logger.info(f"Successfully generated parser components for {language_name}.")
        if process.stdout:
            logger.debug(f"ANTLR Output:\n{process.stdout}")
        if process.stderr:
            logger.warning(f"ANTLR Warnings/Errors:\n{process.stderr}")
        return True
    except subprocess.CalledProcessError as e:
        logger.error(f"Failed to generate parser components for {language_name}.")
        logger.error(f"Command: {' '.join(e.cmd)}")
        logger.error(f"Return Code: {e.returncode}")
        logger.error(f"Output:\n{e.stdout}")
        logger.error(f"Error Output:\n{e.stderr}")
        return False
    except FileNotFoundError:
         logger.error(f"Failed to run ANTLR command. Ensure '{ANTLR_COMMAND.split()[0]}' is installed and in PATH.")
         return False
    except Exception as e:
        logger.error(f"An unexpected error occurred during generation for {language_name}: {e}")
        return False

# --- Main Execution ---

def main():
    """Finds grammar files, groups them by language, and generates parsers."""
    logger.info("Starting ANTLR parser generation...")

    if not check_antlr_command():
        sys.exit(1)

    if not GRAMMAR_DIR.is_dir():
        logger.error(f"Grammar directory not found: {GRAMMAR_DIR}")
        sys.exit(1)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    main_init_py = OUTPUT_DIR / "__init__.py"
    main_init_py.touch(exist_ok=True)

    all_grammar_files = list(GRAMMAR_DIR.glob("*.g4"))
    if not all_grammar_files:
        logger.warning(f"No .g4 grammar files found in {GRAMMAR_DIR}.")
        sys.exit(0)

    # Group files by language name
    language_groups: dict[str, list[Path]] = {}
    for g_file in all_grammar_files:
        lang_name = get_language_name(g_file)
        if lang_name not in language_groups:
            language_groups[lang_name] = []
        language_groups[lang_name].append(g_file)

    logger.info(f"Found {len(all_grammar_files)} grammar files for {len(language_groups)} languages: {list(language_groups.keys())}")

    success_count = 0
    failure_count = 0

    for lang_name, g_files in language_groups.items():
        if generate_parser_for_language(lang_name, g_files):
            success_count += 1
        else:
            failure_count += 1

    logger.info("--- Parser Generation Summary ---")
    logger.info(f"Languages processed successfully: {success_count}")
    logger.info(f"Languages failed: {failure_count}")

    if failure_count > 0:
        logger.error("Parser generation finished with errors.")
        sys.exit(1)
    else:
        logger.info("Parser generation completed successfully.")
        sys.exit(0)

if __name__ == "__main__":
    main()
