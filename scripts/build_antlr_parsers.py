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

def check_antlr_command(antlr_command: str):
    """Checks if the ANTLR command is accessible."""
    try:
        cmd = antlr_command.split()
        jar_path_index = -1
        for i, part in enumerate(cmd):
            if part.endswith(".jar"):
                jar_path_index = i
                break
        if jar_path_index != -1 and not Path(cmd[jar_path_index]).is_file():
             logger.error(f"ANTLR JAR file not found at: {cmd[jar_path_index]}")
             return False
        check_cmd = [cmd[0], cmd[1], cmd[jar_path_index]] # java -jar <path_to_jar>
        subprocess.check_output(check_cmd, stderr=subprocess.STDOUT, timeout=10)
        logger.info(f"ANTLR command seems operational: '{antlr_command}'")
        return True
    except FileNotFoundError:
        logger.error(f"Java command '{cmd[0]}' not found. Please ensure Java is installed and in your PATH.")
        return False
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as e:
        logger.warning(f"Could not confirm ANTLR command '{antlr_command}' is fully working, but Java and JAR seem accessible.")
        logger.warning(f"Check output (might be normal help text): {e.output.decode() if hasattr(e, 'output') else e}")
        return True
    except Exception as e:
        logger.error(f"Error checking ANTLR command '{antlr_command}': {e}")
        return False

def get_language_name(grammar_file: Path) -> str:
    """Extracts the base language name (e.g., Python3, Java, TypeScript) from the grammar filename."""
    name = grammar_file.stem
    name = re.sub(r'(?i)(lexer|parser)$', '', name)
    return name

def run_python3_transform_script(temp_dir: Path):
    """Runs the Python3 transformGrammar.py script in the specified directory."""
    transform_script = PROJECT_ROOT / "scripts" / "Python3" / "transformGrammar.py"
    if not transform_script.exists():
        logger.warning(f"Python3 transform script not found at {transform_script}. Skipping transformation.")
        return True
    logger.info(f"Applying Python3 transformation script in {temp_dir}...")
    try:
        cmd = [sys.executable, str(transform_script)]
        process = subprocess.run(cmd, capture_output=True, text=True, check=True, cwd=temp_dir)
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

def write_package_init_file(language_name: str, output_dir: Path):
    """Writes the __init__.py file for the generated package, importing key classes."""
    init_py_path = output_dir / "__init__.py"

    # Define expected class names based on the grammar name
    lexer_class_name = f"{language_name}Lexer"
    parser_class_name = f"{language_name}Parser"
    # ***** ADJUSTED Listener and Visitor names based on observed output *****
    listener_class_name = f"{language_name}ParserListener" # Changed from {language_name}Listener
    visitor_class_name = f"{language_name}ParserVisitor"   # Changed from {language_name}Visitor
    # Base classes (specific to Python3 setup)
    lexer_base_class_name = f"{language_name}LexerBase"
    parser_base_class_name = f"{language_name}ParserBase"

    # Define corresponding filenames
    lexer_file = f"{lexer_class_name}.py"
    parser_file = f"{parser_class_name}.py"
    listener_file = f"{listener_class_name}.py" # Use adjusted name
    visitor_file = f"{visitor_class_name}.py"   # Use adjusted name
    lexer_base_file = f"{lexer_base_class_name}.py"
    parser_base_file = f"{parser_base_class_name}.py"


    logger.info(f"Generating __init__.py for {language_name} package at {init_py_path}")

    imports = []
    all_list = []

    # Helper to add import if file exists
    def add_import(filename, classname):
        if (output_dir / filename).exists():
            imports.append(f"from .{filename[:-3]} import {classname}") # Import from module name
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
    add_import(listener_file, listener_class_name) # Uses adjusted name
    add_import(visitor_file, visitor_class_name)   # Uses adjusted name

    # Check for base classes (copied for Python3)
    add_import(lexer_base_file, lexer_base_class_name)
    add_import(parser_base_file, parser_base_class_name)


    init_content = "# Generated by build_antlr_parsers.py\n\n"
    init_content += "# flake8: noqa\n"
    init_content += "# fmt: off\n"

    # Add imports with error handling
    for imp_line in imports:
        # Extract classname correctly from the import line
        # e.g., "from .Python3ParserListener import Python3ParserListener" -> "Python3ParserListener"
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


def generate_parser_for_language(language_name: str, grammar_files: list[Path], antlr_command: str):
    """Generates Python parser code for all related .g4 files for a single language."""

    language_output_dir = OUTPUT_DIR / language_name
    language_output_dir.mkdir(parents=True, exist_ok=True)

    init_py = language_output_dir / "__init__.py"
    init_py.touch(exist_ok=True)

    logger.info(f"Generating parser components for language '{language_name}' into {language_output_dir}...")

    temp_grammar_dir = OUTPUT_DIR / f"_temp_{language_name}"
    if temp_grammar_dir.exists():
        shutil.rmtree(temp_grammar_dir)
    temp_grammar_dir.mkdir(exist_ok=True)

    processed_grammar_file_names = []
    antlr_generation_successful = False
    try:
        # Step 1: Copy files
        for gf in grammar_files:
            shutil.copy2(gf, temp_grammar_dir / gf.name)
            processed_grammar_file_names.append(gf.name)

        if language_name == "Python3":
            base_lexer_path = PROJECT_ROOT / "scripts" / "Python3" / "Python3LexerBase.py"
            base_parser_path = PROJECT_ROOT / "scripts" / "Python3" / "Python3ParserBase.py"
            if base_lexer_path.exists(): shutil.copy2(base_lexer_path, language_output_dir)
            else: logger.warning(f"Base file not found: {base_lexer_path}")
            if base_parser_path.exists(): shutil.copy2(base_parser_path, language_output_dir)
            else: logger.warning(f"Base file not found: {base_parser_path}")

        # Step 2: Transform
        if language_name == "Python3":
            if not run_python3_transform_script(temp_grammar_dir):
                logger.error(f"Python3 transformation failed. Aborting.")
                return False

        # Step 3: Run ANTLR
        try:
            package_base = "semantiscan.core.chunking.antlr_parsers"
            package_path = f"{package_base}.{language_name}"
            logger.debug(f"Calculated package path: {package_path}")
        except ValueError as e:
             logger.error(f"Could not determine relative package path. Error: {e}")
             return False

        base_cmd = antlr_command.split() + [
            "-Dlanguage=Python3", "-o", str(language_output_dir),
            "-visitor", "-listener", "-package", package_path,
        ]
        cmd = base_cmd + processed_grammar_file_names

        process = subprocess.run(cmd, capture_output=True, text=True, check=True, cwd=temp_grammar_dir)
        logger.info(f"Successfully generated parser components for {language_name}.")
        antlr_generation_successful = True
        if process.stdout: logger.debug(f"ANTLR Output:\n{process.stdout}")
        if process.stderr: logger.warning(f"ANTLR Warnings/Errors:\n{process.stderr}")

    except subprocess.CalledProcessError as e:
        logger.error(f"Failed to generate parser components for {language_name}.")
        logger.error(f"Command: {' '.join(e.cmd)}")
        logger.error(f"Working Directory: {temp_grammar_dir}")
        logger.error(f"Return Code: {e.returncode}")
        logger.error(f"Output:\n{e.stdout}")
        logger.error(f"Error Output:\n{e.stderr}")
        return False
    except FileNotFoundError:
         logger.error(f"Failed to run ANTLR command. Ensure '{antlr_command.split()[0]}' is installed.")
         return False
    except Exception as e:
        logger.error(f"Unexpected error during ANTLR generation for {language_name}: {e}")
        return False
    finally:
        if temp_grammar_dir.exists():
            logger.debug(f"Cleaning up temporary directory: {temp_grammar_dir}")
            shutil.rmtree(temp_grammar_dir)

    # Step 4: Write __init__.py
    if antlr_generation_successful:
        write_package_init_file(language_name, language_output_dir)
        return True
    else:
        logger.error(f"Skipping __init__.py generation for {language_name} due to ANTLR errors.")
        return False


# --- Main Execution ---
def main():
    """Finds grammar files, groups them by language, and generates parsers."""
    parser = argparse.ArgumentParser(description="Generate ANTLR parsers for Semantiscan.")
    parser.add_argument(
        "--antlr-jar", required=True,
        help="Path to the ANTLR 4 complete JAR file", type=str
    )
    args = parser.parse_args()

    antlr_jar_path = Path(args.antlr_jar).resolve()
    if not antlr_jar_path.is_file():
        logger.error(f"ANTLR JAR file not found: {antlr_jar_path}")
        sys.exit(1)

    antlr_command = f"java -jar {str(antlr_jar_path)}"

    logger.info("Starting ANTLR parser generation...")
    logger.info(f"Using ANTLR JAR: {antlr_jar_path}")

    if not check_antlr_command(antlr_command):
        logger.error("ANTLR command check failed.")
        sys.exit(1)

    if not GRAMMAR_DIR.is_dir():
        logger.error(f"Grammar directory not found: {GRAMMAR_DIR}")
        sys.exit(1)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    main_init_py = OUTPUT_DIR / "__init__.py"
    if not main_init_py.exists(): main_init_py.touch()

    all_grammar_files = list(GRAMMAR_DIR.glob("*.g4"))
    if not all_grammar_files:
        logger.warning(f"No .g4 grammar files found in {GRAMMAR_DIR}.")
        sys.exit(0)

    language_groups: dict[str, list[Path]] = {}
    for g_file in all_grammar_files:
        lang_name = get_language_name(g_file)
        if lang_name not in language_groups: language_groups[lang_name] = []
        language_groups[lang_name].append(g_file)

    logger.info(f"Found {len(all_grammar_files)} grammar files for {len(language_groups)} languages: {list(language_groups.keys())}")

    success_count = 0
    failure_count = 0

    for lang_name, g_files in language_groups.items():
        if generate_parser_for_language(lang_name, g_files, antlr_command):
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
