# scripts/build_antlr_parsers.py
"""
ANTLR Parser Generator Script for Semantiscan

This script generates Python parser code from ANTLR v4 grammar files (.g4).
It supports cross-platform operation on Windows 11+ and Linux by using:
- shutil.which() to locate the Java executable
- pathlib.Path for all path operations
- subprocess.run() with argument lists (not shell=True)

Usage:
    python scripts/build_antlr_parsers.py --antlr-jar /path/to/antlr-4.x.y-complete.jar

Requirements:
    - Java Runtime Environment (JRE) must be installed and available in PATH
    - ANTLR 4 complete JAR file
    - Grammar files (.g4) in the grammars/ directory
"""

import os
import subprocess
import sys
from pathlib import Path
import logging
import re
import shutil
import argparse

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# --- Configuration ---
PROJECT_ROOT = Path(__file__).parent.parent.resolve()
GRAMMAR_DIR = PROJECT_ROOT / "grammars"
OUTPUT_DIR = PROJECT_ROOT / "semantiscan" / "core" / "chunking" / "antlr_parsers"

# --- Helper Functions ---

def find_java_executable() -> str | None:
    """
    Find the Java executable using shutil.which().

    Returns:
        str | None: Path to java executable if found, None otherwise
    """
    java_exe = shutil.which("java")
    if not java_exe:
        logger.error(
            "'java' executable not found in PATH. "
            "Please install Java Runtime Environment (JRE) and ensure it is in your PATH."
        )
        logger.error(
            "Download Java from: https://www.oracle.com/java/technologies/downloads/ "
            "or use your system's package manager."
        )
    return java_exe


def check_antlr_jar(jar_path: Path) -> bool:
    """
    Check if the ANTLR JAR file exists and is valid.

    Args:
        jar_path: Path to the ANTLR JAR file

    Returns:
        bool: True if JAR is valid, False otherwise
    """
    if not jar_path.is_file():
        logger.error(f"ANTLR JAR file not found at: {jar_path}")
        return False

    # Verify it's actually a JAR file
    if not jar_path.suffix == '.jar':
        logger.error(f"File is not a JAR file: {jar_path}")
        return False

    return True


def check_antlr_command(java_exe: str, jar_path: Path) -> bool:
    """
    Checks if the ANTLR command is accessible by running it with the help flag.

    Args:
        java_exe: Path to the java executable
        jar_path: Path to the ANTLR JAR file

    Returns:
        bool: True if command works, False otherwise
    """
    try:
        # Build command as a list from the start
        check_cmd = [java_exe, "-jar", str(jar_path)]

        # Run with a timeout to avoid hanging
        result = subprocess.run(
            check_cmd,
            capture_output=True,
            text=True,
            timeout=10,
            check=False  # Don't raise on non-zero exit
        )

        logger.info(f"ANTLR command validation successful using: {java_exe}")
        return True

    except subprocess.TimeoutExpired:
        logger.warning(
            f"ANTLR command check timed out, but Java and JAR seem accessible. "
            f"This might be normal if ANTLR expects input."
        )
        return True
    except FileNotFoundError:
        logger.error(
            f"Java executable '{java_exe}' not found. "
            f"Please ensure Java is installed and in your PATH."
        )
        return False
    except Exception as e:
        logger.error(f"Error checking ANTLR command: {e}")
        return False


def get_language_name(grammar_file: Path) -> str:
    """
    Extracts the base language name from the grammar filename.

    Examples:
        Python3Lexer.g4 -> Python3
        JavaParser.g4 -> Java
        TypeScript.g4 -> TypeScript

    Args:
        grammar_file: Path to the grammar file

    Returns:
        str: Language name extracted from filename
    """
    name = grammar_file.stem
    # Remove common suffixes like Lexer, Parser (case-insensitive)
    name = re.sub(r'(?i)(lexer|parser)$', '', name)
    return name


def run_python3_transform_script(temp_dir: Path) -> bool:
    """
    Runs the Python3 transformGrammar.py script in the specified directory.

    This is a special preprocessing step required for Python3 grammars.

    Args:
        temp_dir: Directory containing the grammar files to transform

    Returns:
        bool: True if transformation succeeded or script not found, False on error
    """
    transform_script = PROJECT_ROOT / "scripts" / "Python3" / "transformGrammar.py"

    if not transform_script.exists():
        logger.warning(
            f"Python3 transform script not found at {transform_script}. "
            f"Skipping transformation."
        )
        return True

    logger.info(f"Applying Python3 transformation script in {temp_dir}...")

    try:
        cmd = [sys.executable, str(transform_script)]
        process = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            check=True,
            cwd=str(temp_dir)
        )

        logger.debug(f"Transformation script output:\n{process.stdout}")
        if process.stderr:
            logger.warning(f"Transformation script stderr:\n{process.stderr}")

        logger.info("Python3 transformation script completed successfully.")
        return True

    except subprocess.CalledProcessError as e:
        logger.error("Failed to run Python3 transformation script.")
        logger.error(f"Command: {' '.join(e.cmd)}")
        logger.error(f"Working Directory: {temp_dir}")
        logger.error(f"Return Code: {e.returncode}")
        logger.error(f"Output:\n{e.stdout}")
        logger.error(f"Error Output:\n{e.stderr}")
        return False
    except Exception as e:
        logger.error(f"Unexpected error running Python3 transformation script: {e}")
        return False


def write_package_init_file(language_name: str, output_dir: Path) -> None:
    """
    Writes the __init__.py file for the generated package, importing key classes.

    Args:
        language_name: Name of the language (e.g., Python3, Java)
        output_dir: Directory where the generated files are located
    """
    init_py_path = output_dir / "__init__.py"

    # Define expected class names based on the grammar name
    lexer_class_name = f"{language_name}Lexer"
    parser_class_name = f"{language_name}Parser"
    # ANTLR generates listener/visitor with "Parser" suffix in the name
    listener_class_name = f"{language_name}ParserListener"
    visitor_class_name = f"{language_name}ParserVisitor"
    # Base classes (specific to Python3 setup)
    lexer_base_class_name = f"{language_name}LexerBase"
    parser_base_class_name = f"{language_name}ParserBase"

    # Define corresponding filenames
    lexer_file = f"{lexer_class_name}.py"
    parser_file = f"{parser_class_name}.py"
    listener_file = f"{listener_class_name}.py"
    visitor_file = f"{visitor_class_name}.py"
    lexer_base_file = f"{lexer_base_class_name}.py"
    parser_base_file = f"{parser_base_class_name}.py"

    logger.info(f"Generating __init__.py for {language_name} package at {init_py_path}")

    imports = []
    all_list = []

    # Helper to add import if file exists
    def add_import(filename: str, classname: str) -> bool:
        """Add import statement if the generated file exists."""
        if (output_dir / filename).exists():
            # Import from module name (filename without .py)
            imports.append(f"from .{filename[:-3]} import {classname}")
            all_list.append(f"'{classname}'")
            return True
        else:
            # Log warning only for core components, debug for optional ones
            if classname in [lexer_class_name, parser_class_name, listener_class_name]:
                logger.warning(f"Generated file not found: {filename}")
            else:
                logger.debug(f"Optional generated file not found: {filename}")
            return False

    # Check for generated files and add imports accordingly
    add_import(lexer_file, lexer_class_name)
    add_import(parser_file, parser_class_name)
    add_import(listener_file, listener_class_name)
    add_import(visitor_file, visitor_class_name)

    # Check for base classes (copied for Python3)
    add_import(lexer_base_file, lexer_base_class_name)
    add_import(parser_base_file, parser_base_class_name)

    # Build __init__.py content
    init_content = "# Generated by build_antlr_parsers.py\n\n"
    init_content += "# flake8: noqa\n"
    init_content += "# fmt: off\n\n"

    # Add imports with error handling
    for imp_line in imports:
        # Extract classname correctly from the import line
        class_name = imp_line.split(" ")[-1]
        init_content += f"try:\n    {imp_line}\nexcept ImportError:\n    {class_name} = None\n"

    init_content += f"\n__all__ = [{', '.join(all_list)}]\n"
    init_content += "# fmt: on\n"

    try:
        with open(init_py_path, "w", encoding="utf-8") as f:
            f.write(init_content)
        logger.info(f"Successfully wrote __init__.py for {language_name}")
    except IOError as e:
        logger.error(f"Failed to write __init__.py for {language_name}: {e}")


def generate_parser_for_language(
    language_name: str,
    grammar_files: list[Path],
    java_exe: str,
    jar_path: Path
) -> bool:
    """
    Generates Python parser code for all related .g4 files for a single language.

    Args:
        language_name: Name of the language (e.g., Python3, Java)
        grammar_files: List of paths to grammar files for this language
        java_exe: Path to the java executable
        jar_path: Path to the ANTLR JAR file

    Returns:
        bool: True if generation succeeded, False otherwise
    """
    # Create output directory for this language
    language_output_dir = OUTPUT_DIR / language_name
    language_output_dir.mkdir(parents=True, exist_ok=True)

    # Ensure __init__.py exists (will be overwritten later)
    init_py = language_output_dir / "__init__.py"
    init_py.touch(exist_ok=True)

    logger.info(
        f"Generating parser components for language '{language_name}' "
        f"into {language_output_dir}..."
    )

    # Create temporary directory for grammar processing
    temp_grammar_dir = OUTPUT_DIR / f"_temp_{language_name}"
    if temp_grammar_dir.exists():
        shutil.rmtree(temp_grammar_dir)
    temp_grammar_dir.mkdir(exist_ok=True)

    processed_grammar_file_names = []
    antlr_generation_successful = False

    try:
        # Step 1: Copy grammar files to temporary directory
        for gf in grammar_files:
            shutil.copy2(gf, temp_grammar_dir / gf.name)
            processed_grammar_file_names.append(gf.name)

        # Step 1.5: Copy base classes for Python3 (if they exist)
        if language_name == "Python3":
            base_lexer_path = PROJECT_ROOT / "scripts" / "Python3" / "Python3LexerBase.py"
            base_parser_path = PROJECT_ROOT / "scripts" / "Python3" / "Python3ParserBase.py"

            if base_lexer_path.exists():
                shutil.copy2(base_lexer_path, language_output_dir)
            else:
                logger.warning(f"Base file not found: {base_lexer_path}")

            if base_parser_path.exists():
                shutil.copy2(base_parser_path, language_output_dir)
            else:
                logger.warning(f"Base file not found: {base_parser_path}")

        # Step 2: Run preprocessing script for Python3
        if language_name == "Python3":
            if not run_python3_transform_script(temp_grammar_dir):
                logger.error("Python3 transformation failed. Aborting.")
                return False

        # Step 3: Run ANTLR to generate parser code
        try:
            package_base = "semantiscan.core.chunking.antlr_parsers"
            package_path = f"{package_base}.{language_name}"
            logger.debug(f"Calculated package path: {package_path}")
        except ValueError as e:
            logger.error(f"Could not determine relative package path. Error: {e}")
            return False

        # Build ANTLR command as a list (NOT a string to be split)
        base_cmd = [
            java_exe,
            "-jar",
            str(jar_path),
            "-Dlanguage=Python3",
            "-o", str(language_output_dir),
            "-visitor",
            "-listener",
            "-package", package_path,
        ]

        # Add grammar filenames (just the names, not full paths)
        cmd = base_cmd + processed_grammar_file_names

        logger.debug(f"Running ANTLR command: {' '.join(cmd)}")

        # Execute ANTLR with explicit arguments list
        process = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            check=True,
            cwd=str(temp_grammar_dir)
        )

        logger.info(f"Successfully generated parser components for {language_name}.")
        antlr_generation_successful = True

        if process.stdout:
            logger.debug(f"ANTLR Output:\n{process.stdout}")
        if process.stderr:
            logger.warning(f"ANTLR Warnings/Errors:\n{process.stderr}")

    except subprocess.CalledProcessError as e:
        logger.error(f"Failed to generate parser components for {language_name}.")
        logger.error(f"Command: {' '.join(e.cmd)}")
        logger.error(f"Working Directory: {temp_grammar_dir}")
        logger.error(f"Return Code: {e.returncode}")
        logger.error(f"Output:\n{e.stdout}")
        logger.error(f"Error Output:\n{e.stderr}")
        return False
    except FileNotFoundError as e:
        logger.error(
            f"Failed to run ANTLR command. "
            f"Java executable '{java_exe}' could not be executed."
        )
        logger.error(f"Error: {e}")
        return False
    except Exception as e:
        logger.error(f"Unexpected error during ANTLR generation for {language_name}: {e}")
        return False
    finally:
        # Clean up temporary directory
        if temp_grammar_dir.exists():
            logger.debug(f"Cleaning up temporary directory: {temp_grammar_dir}")
            shutil.rmtree(temp_grammar_dir)

    # Step 4: Write __init__.py with imports
    if antlr_generation_successful:
        write_package_init_file(language_name, language_output_dir)
        return True
    else:
        logger.error(
            f"Skipping __init__.py generation for {language_name} due to ANTLR errors."
        )
        return False


# --- Main Execution ---
def main() -> int:
    """
    Main entry point. Finds grammar files, groups them by language, and generates parsers.

    Returns:
        int: Exit code (0 for success, 1 for failure)
    """
    parser = argparse.ArgumentParser(
        description="Generate ANTLR parsers for Semantiscan.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python scripts/build_antlr_parsers.py --antlr-jar ~/antlr-4.13.1-complete.jar
  python scripts/build_antlr_parsers.py --antlr-jar C:\\Tools\\antlr-4.13.1-complete.jar

Requirements:
  - Java Runtime Environment (JRE) must be installed
  - ANTLR 4 complete JAR file
  - Grammar files (.g4) in the grammars/ directory
        """
    )
    parser.add_argument(
        "--antlr-jar",
        required=True,
        help="Path to the ANTLR 4 complete JAR file",
        type=str
    )
    args = parser.parse_args()

    # Step 1: Find Java executable
    java_exe = find_java_executable()
    if not java_exe:
        logger.error(
            "Cannot proceed without Java. "
            "Please install JRE and ensure 'java' is in your PATH."
        )
        return 1

    # Step 2: Validate ANTLR JAR path
    antlr_jar_path = Path(args.antlr_jar).resolve()
    if not check_antlr_jar(antlr_jar_path):
        return 1

    logger.info("Starting ANTLR parser generation...")
    logger.info(f"Using Java executable: {java_exe}")
    logger.info(f"Using ANTLR JAR: {antlr_jar_path}")

    # Step 3: Verify ANTLR command works
    if not check_antlr_command(java_exe, antlr_jar_path):
        logger.error("ANTLR command check failed.")
        return 1

    # Step 4: Check for grammar directory
    if not GRAMMAR_DIR.is_dir():
        logger.error(f"Grammar directory not found: {GRAMMAR_DIR}")
        return 1

    # Step 5: Ensure output directory exists
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    main_init_py = OUTPUT_DIR / "__init__.py"
    if not main_init_py.exists():
        main_init_py.touch()

    # Step 6: Find all grammar files
    all_grammar_files = list(GRAMMAR_DIR.glob("*.g4"))
    if not all_grammar_files:
        logger.warning(f"No .g4 grammar files found in {GRAMMAR_DIR}.")
        return 0

    # Step 7: Group grammar files by language
    language_groups: dict[str, list[Path]] = {}
    for g_file in all_grammar_files:
        lang_name = get_language_name(g_file)
        if lang_name not in language_groups:
            language_groups[lang_name] = []
        language_groups[lang_name].append(g_file)

    logger.info(
        f"Found {len(all_grammar_files)} grammar files for "
        f"{len(language_groups)} languages: {list(language_groups.keys())}"
    )

    # Step 8: Generate parsers for each language
    success_count = 0
    failure_count = 0

    for lang_name, g_files in language_groups.items():
        if generate_parser_for_language(lang_name, g_files, java_exe, antlr_jar_path):
            success_count += 1
        else:
            failure_count += 1

    # Step 9: Report results
    logger.info("--- Parser Generation Summary ---")
    logger.info(f"Languages processed successfully: {success_count}")
    logger.info(f"Languages failed: {failure_count}")

    if failure_count > 0:
        logger.error("Parser generation finished with errors.")
        return 1
    else:
        logger.info("Parser generation completed successfully.")
        return 0


if __name__ == "__main__":
    sys.exit(main())
