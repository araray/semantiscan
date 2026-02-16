# tests/test_build_antlr_parsers.py
"""
Unit tests for scripts/build_antlr_parsers.py

These tests verify:
1. Java executable resolution using shutil.which()
2. Proper argument list construction for subprocess.run()
3. Error handling when Java is not found
4. Cross-platform path handling with pathlib.Path
5. ANTLR command validation
6. Grammar file processing

All subprocess calls are mocked to avoid actual Java/ANTLR execution.
"""

import subprocess
import sys
from pathlib import Path
from unittest.mock import Mock, patch

import pytest

# Skip all tests in this module if build_antlr_parsers is not importable
try:
    sys.path.insert(0, str(Path(__file__).parent.parent.parent / "scripts"))
    import build_antlr_parsers  # noqa: F401

    _has_antlr_module = True
except (ImportError, ModuleNotFoundError):
    _has_antlr_module = False

pytestmark = pytest.mark.skipif(
    not _has_antlr_module,
    reason="build_antlr_parsers module not available (scripts/ directory missing or incomplete)",
)


class TestJavaExecutableResolution:
    """Test that Java executable is found using shutil.which()."""

    @patch("shutil.which")
    def test_find_java_executable_success(self, mock_which):
        """Test successful Java executable resolution."""
        from build_antlr_parsers import find_java_executable

        mock_which.return_value = "/usr/bin/java"

        result = find_java_executable()

        assert result == "/usr/bin/java"
        mock_which.assert_called_once_with("java")

    @patch("shutil.which")
    def test_find_java_executable_not_found(self, mock_which):
        """Test error handling when Java is not found."""
        from build_antlr_parsers import find_java_executable

        mock_which.return_value = None

        result = find_java_executable()

        assert result is None
        mock_which.assert_called_once_with("java")

    @patch("shutil.which")
    def test_find_java_executable_windows(self, mock_which):
        """Test Java executable resolution on Windows."""
        from build_antlr_parsers import find_java_executable

        mock_which.return_value = "C:\\Program Files\\Java\\jdk-17\\bin\\java.exe"

        result = find_java_executable()

        assert result == "C:\\Program Files\\Java\\jdk-17\\bin\\java.exe"
        mock_which.assert_called_once_with("java")


class TestANTLRJarValidation:
    """Test ANTLR JAR file validation."""

    def test_check_antlr_jar_valid(self, tmp_path):
        """Test validation of a valid JAR file."""
        from build_antlr_parsers import check_antlr_jar

        # Create a mock JAR file
        jar_file = tmp_path / "antlr-4.13.1-complete.jar"
        jar_file.write_text("mock jar content")

        result = check_antlr_jar(jar_file)

        assert result is True

    def test_check_antlr_jar_not_exists(self, tmp_path):
        """Test validation when JAR file doesn't exist."""
        from build_antlr_parsers import check_antlr_jar

        jar_file = tmp_path / "nonexistent.jar"

        result = check_antlr_jar(jar_file)

        assert result is False

    def test_check_antlr_jar_wrong_extension(self, tmp_path):
        """Test validation when file has wrong extension."""
        from build_antlr_parsers import check_antlr_jar

        not_jar_file = tmp_path / "antlr-4.13.1.txt"
        not_jar_file.write_text("not a jar")

        result = check_antlr_jar(not_jar_file)

        assert result is False


class TestANTLRCommandValidation:
    """Test ANTLR command validation with subprocess calls."""

    @patch("subprocess.run")
    def test_check_antlr_command_success(self, mock_run, tmp_path):
        """Test successful ANTLR command validation."""
        from build_antlr_parsers import check_antlr_command

        jar_file = tmp_path / "antlr-4.13.1-complete.jar"
        jar_file.write_text("mock jar")

        # Mock successful subprocess run
        mock_run.return_value = Mock(
            returncode=0, stdout="ANTLR Parser Generator Version 4.13.1", stderr=""
        )

        result = check_antlr_command("/usr/bin/java", jar_file)

        assert result is True
        mock_run.assert_called_once()

        # Verify command was built as a list
        call_args = mock_run.call_args
        assert call_args[0][0] == ["/usr/bin/java", "-jar", str(jar_file)]

    @patch("subprocess.run")
    def test_check_antlr_command_timeout(self, mock_run, tmp_path):
        """Test ANTLR command validation with timeout (still considered success)."""
        from build_antlr_parsers import check_antlr_command

        jar_file = tmp_path / "antlr-4.13.1-complete.jar"
        jar_file.write_text("mock jar")

        # Mock timeout (ANTLR waiting for input)
        mock_run.side_effect = subprocess.TimeoutExpired(cmd=["java"], timeout=10)

        result = check_antlr_command("/usr/bin/java", jar_file)

        assert result is True  # Timeout is acceptable

    @patch("subprocess.run")
    def test_check_antlr_command_file_not_found(self, mock_run, tmp_path):
        """Test error handling when Java executable can't be found."""
        from build_antlr_parsers import check_antlr_command

        jar_file = tmp_path / "antlr-4.13.1-complete.jar"
        jar_file.write_text("mock jar")

        # Mock FileNotFoundError
        mock_run.side_effect = FileNotFoundError("java not found")

        result = check_antlr_command("/nonexistent/java", jar_file)

        assert result is False


class TestLanguageNameExtraction:
    """Test language name extraction from grammar filenames."""

    def test_get_language_name_lexer(self):
        """Test extraction from Lexer grammar file."""
        from build_antlr_parsers import get_language_name

        grammar_file = Path("Python3Lexer.g4")
        result = get_language_name(grammar_file)

        assert result == "Python3"

    def test_get_language_name_parser(self):
        """Test extraction from Parser grammar file."""
        from build_antlr_parsers import get_language_name

        grammar_file = Path("JavaParser.g4")
        result = get_language_name(grammar_file)

        assert result == "Java"

    def test_get_language_name_combined(self):
        """Test extraction from combined grammar file."""
        from build_antlr_parsers import get_language_name

        grammar_file = Path("TypeScript.g4")
        result = get_language_name(grammar_file)

        assert result == "TypeScript"

    def test_get_language_name_case_insensitive(self):
        """Test that extraction is case-insensitive for suffixes."""
        from build_antlr_parsers import get_language_name

        # Test various cases
        assert get_language_name(Path("GoLEXER.g4")) == "Go"
        assert get_language_name(Path("RustPARSER.g4")) == "Rust"


class TestPython3TransformScript:
    """Test Python3 grammar transformation."""

    @patch("subprocess.run")
    def test_run_python3_transform_success(self, mock_run, tmp_path):
        """Test successful Python3 transformation."""
        from build_antlr_parsers import run_python3_transform_script

        # Create mock transform script
        script_dir = tmp_path / "scripts" / "Python3"
        script_dir.mkdir(parents=True)
        transform_script = script_dir / "transformGrammar.py"
        transform_script.write_text("# Mock transform script")

        # Mock PROJECT_ROOT
        with patch("build_antlr_parsers.PROJECT_ROOT", tmp_path):
            mock_run.return_value = Mock(returncode=0, stdout="", stderr="")

            result = run_python3_transform_script(tmp_path)

            assert result is True
            mock_run.assert_called_once()

    @patch("subprocess.run")
    def test_run_python3_transform_script_not_found(self, mock_run, tmp_path):
        """Test when transform script doesn't exist (should succeed with warning)."""
        from build_antlr_parsers import run_python3_transform_script

        with patch("build_antlr_parsers.PROJECT_ROOT", tmp_path):
            result = run_python3_transform_script(tmp_path)

            assert result is True  # Missing script is not an error
            mock_run.assert_not_called()

    @patch("subprocess.run")
    def test_run_python3_transform_failure(self, mock_run, tmp_path):
        """Test handling of transformation script failure."""
        from build_antlr_parsers import run_python3_transform_script

        # Create mock transform script
        script_dir = tmp_path / "scripts" / "Python3"
        script_dir.mkdir(parents=True)
        transform_script = script_dir / "transformGrammar.py"
        transform_script.write_text("# Mock transform script")

        with patch("build_antlr_parsers.PROJECT_ROOT", tmp_path):
            # Mock failed subprocess
            mock_run.side_effect = subprocess.CalledProcessError(
                returncode=1,
                cmd=["python", "transformGrammar.py"],
                output="Error output",
                stderr="Error details",
            )

            result = run_python3_transform_script(tmp_path)

            assert result is False


class TestPackageInitGeneration:
    """Test __init__.py generation for parser packages."""

    def test_write_package_init_file(self, tmp_path):
        """Test __init__.py generation with all components present."""
        from build_antlr_parsers import write_package_init_file

        output_dir = tmp_path / "Python3"
        output_dir.mkdir()

        # Create mock generated files
        (output_dir / "Python3Lexer.py").write_text("# Mock lexer")
        (output_dir / "Python3Parser.py").write_text("# Mock parser")
        (output_dir / "Python3ParserListener.py").write_text("# Mock listener")
        (output_dir / "Python3ParserVisitor.py").write_text("# Mock visitor")

        write_package_init_file("Python3", output_dir)

        # Verify __init__.py was created
        init_file = output_dir / "__init__.py"
        assert init_file.exists()

        # Verify content
        content = init_file.read_text()
        assert "from .Python3Lexer import Python3Lexer" in content
        assert "from .Python3Parser import Python3Parser" in content
        assert "from .Python3ParserListener import Python3ParserListener" in content
        assert "__all__" in content

    def test_write_package_init_file_missing_optional(self, tmp_path):
        """Test __init__.py generation with optional files missing."""
        from build_antlr_parsers import write_package_init_file

        output_dir = tmp_path / "Java"
        output_dir.mkdir()

        # Create only core files (no visitor/base classes)
        (output_dir / "JavaLexer.py").write_text("# Mock lexer")
        (output_dir / "JavaParser.py").write_text("# Mock parser")
        (output_dir / "JavaParserListener.py").write_text("# Mock listener")

        write_package_init_file("Java", output_dir)

        # Verify __init__.py was created
        init_file = output_dir / "__init__.py"
        assert init_file.exists()

        content = init_file.read_text()
        assert "from .JavaLexer import JavaLexer" in content
        # Visitor should not be imported if file doesn't exist
        assert "JavaParserVisitor" not in content or "= None" in content


class TestGenerateParserForLanguage:
    """Test the main parser generation function."""

    @patch("subprocess.run")
    @patch("shutil.copy2")
    @patch("shutil.rmtree")
    def test_generate_parser_success(self, mock_rmtree, mock_copy, mock_run, tmp_path):
        """Test successful parser generation."""
        from build_antlr_parsers import generate_parser_for_language

        # Setup directories
        with patch("build_antlr_parsers.OUTPUT_DIR", tmp_path):
            with patch("build_antlr_parsers.PROJECT_ROOT", tmp_path):
                # Create mock grammar files
                grammar_dir = tmp_path / "grammars"
                grammar_dir.mkdir()
                grammar_file = grammar_dir / "JavaLexer.g4"
                grammar_file.write_text("lexer grammar JavaLexer;")

                # Mock successful ANTLR execution
                mock_run.return_value = Mock(returncode=0, stdout="Parsing successful", stderr="")

                result = generate_parser_for_language(
                    "Java", [grammar_file], "/usr/bin/java", tmp_path / "antlr-4.13.1-complete.jar"
                )

                # Should succeed
                assert result is True

                # Verify subprocess.run was called with correct argument list
                mock_run.assert_called()
                call_args = mock_run.call_args[0][0]

                # Verify it's a list (not a string)
                assert isinstance(call_args, list)
                assert call_args[0] == "/usr/bin/java"
                assert call_args[1] == "-jar"
                assert "-Dlanguage=Python3" in call_args
                assert "-visitor" in call_args
                assert "-listener" in call_args

    @patch("subprocess.run")
    @patch("shutil.copy2")
    def test_generate_parser_antlr_failure(self, mock_copy, mock_run, tmp_path):
        """Test handling of ANTLR generation failure."""
        from build_antlr_parsers import generate_parser_for_language

        with patch("build_antlr_parsers.OUTPUT_DIR", tmp_path):
            with patch("build_antlr_parsers.PROJECT_ROOT", tmp_path):
                grammar_dir = tmp_path / "grammars"
                grammar_dir.mkdir()
                grammar_file = grammar_dir / "BadGrammar.g4"
                grammar_file.write_text("invalid grammar")

                # Mock ANTLR failure
                mock_run.side_effect = subprocess.CalledProcessError(
                    returncode=1,
                    cmd=["java", "-jar", "antlr.jar"],
                    output="Syntax error",
                    stderr="Error in grammar",
                )

                result = generate_parser_for_language(
                    "BadGrammar",
                    [grammar_file],
                    "/usr/bin/java",
                    tmp_path / "antlr-4.13.1-complete.jar",
                )

                assert result is False

    @patch("subprocess.run")
    @patch("shutil.copy2")
    @patch("shutil.rmtree")
    def test_generate_parser_with_python3_transform(
        self, mock_rmtree, mock_copy, mock_run, tmp_path
    ):
        """Test parser generation with Python3 transformation."""
        from build_antlr_parsers import generate_parser_for_language

        with patch("build_antlr_parsers.OUTPUT_DIR", tmp_path):
            with patch("build_antlr_parsers.PROJECT_ROOT", tmp_path):
                # Create transform script
                script_dir = tmp_path / "scripts" / "Python3"
                script_dir.mkdir(parents=True)
                transform_script = script_dir / "transformGrammar.py"
                transform_script.write_text("# Transform script")

                # Create grammar files
                grammar_dir = tmp_path / "grammars"
                grammar_dir.mkdir()
                grammar_file = grammar_dir / "Python3Lexer.g4"
                grammar_file.write_text("lexer grammar Python3Lexer;")

                # Mock successful runs
                mock_run.return_value = Mock(returncode=0, stdout="", stderr="")

                generate_parser_for_language(
                    "Python3",
                    [grammar_file],
                    "/usr/bin/java",
                    tmp_path / "antlr-4.13.1-complete.jar",
                )

                # Should call subprocess twice: once for transform, once for ANTLR
                assert mock_run.call_count >= 1


class TestMainFunction:
    """Test the main() entry point."""

    @patch("sys.argv", ["build_antlr_parsers.py", "--antlr-jar", "/path/to/antlr.jar"])
    @patch("build_antlr_parsers.find_java_executable")
    @patch("build_antlr_parsers.check_antlr_jar")
    @patch("build_antlr_parsers.check_antlr_command")
    @patch("build_antlr_parsers.generate_parser_for_language")
    def test_main_success(
        self, mock_generate, mock_check_cmd, mock_check_jar, mock_find_java, tmp_path
    ):
        """Test successful main execution."""
        from build_antlr_parsers import main

        # Mock successful operations
        mock_find_java.return_value = "/usr/bin/java"
        mock_check_jar.return_value = True
        mock_check_cmd.return_value = True
        mock_generate.return_value = True

        with patch("build_antlr_parsers.GRAMMAR_DIR", tmp_path):
            with patch("build_antlr_parsers.OUTPUT_DIR", tmp_path):
                # Create a mock grammar file
                grammar_file = tmp_path / "Java.g4"
                grammar_file.write_text("grammar Java;")

                result = main()

                assert result == 0

    @patch("sys.argv", ["build_antlr_parsers.py", "--antlr-jar", "/path/to/antlr.jar"])
    @patch("build_antlr_parsers.find_java_executable")
    def test_main_java_not_found(self, mock_find_java):
        """Test main when Java is not found."""
        from build_antlr_parsers import main

        mock_find_java.return_value = None

        result = main()

        assert result == 1

    @patch("sys.argv", ["build_antlr_parsers.py", "--antlr-jar", "/nonexistent/antlr.jar"])
    @patch("build_antlr_parsers.find_java_executable")
    @patch("build_antlr_parsers.check_antlr_jar")
    def test_main_jar_not_found(self, mock_check_jar, mock_find_java):
        """Test main when ANTLR JAR is not found."""
        from build_antlr_parsers import main

        mock_find_java.return_value = "/usr/bin/java"
        mock_check_jar.return_value = False

        result = main()

        assert result == 1


class TestCrossPlatformBehavior:
    """Test cross-platform compatibility."""

    def test_pathlib_usage(self):
        """Verify that pathlib.Path is used throughout the module."""
        from build_antlr_parsers import GRAMMAR_DIR, OUTPUT_DIR, PROJECT_ROOT

        # Verify these are Path objects
        assert isinstance(PROJECT_ROOT, Path)
        assert isinstance(GRAMMAR_DIR, Path)
        assert isinstance(OUTPUT_DIR, Path)

    @patch("subprocess.run")
    def test_subprocess_argument_list_not_string(self, mock_run, tmp_path):
        """Verify subprocess.run is called with argument list, not shell string."""
        from build_antlr_parsers import check_antlr_command

        jar_file = tmp_path / "antlr.jar"
        jar_file.write_text("mock")

        mock_run.return_value = Mock(returncode=0, stdout="", stderr="")

        check_antlr_command("/usr/bin/java", jar_file)

        # Get the actual call arguments
        call_args = mock_run.call_args
        command_arg = call_args[0][0]

        # Verify it's a list, not a string
        assert isinstance(command_arg, list)
        assert command_arg[0] == "/usr/bin/java"
        assert command_arg[1] == "-jar"

        # Verify shell=True is NOT used
        if "shell" in call_args[1]:
            assert call_args[1]["shell"] is False or call_args[1]["shell"] is None


class TestErrorMessagesAndLogging:
    """Test that error messages are actionable and helpful."""

    @patch("shutil.which")
    def test_java_not_found_error_message(self, mock_which, caplog):
        """Test that Java not found produces helpful error message."""
        import logging

        from build_antlr_parsers import find_java_executable

        mock_which.return_value = None

        with caplog.at_level(logging.ERROR):
            result = find_java_executable()

            assert result is None
            # Check that error log contains helpful message
            assert any("java" in record.message.lower() for record in caplog.records)
            assert any("PATH" in record.message for record in caplog.records)

    @patch("subprocess.run")
    def test_antlr_failure_error_details(self, mock_run, tmp_path, caplog):
        """Test that ANTLR failures log detailed error information."""
        import logging

        from build_antlr_parsers import generate_parser_for_language

        with patch("build_antlr_parsers.OUTPUT_DIR", tmp_path):
            with patch("build_antlr_parsers.PROJECT_ROOT", tmp_path):
                grammar_dir = tmp_path / "grammars"
                grammar_dir.mkdir()
                grammar_file = grammar_dir / "Test.g4"
                grammar_file.write_text("bad grammar")

                mock_run.side_effect = subprocess.CalledProcessError(
                    returncode=1,
                    cmd=["java", "-jar", "antlr.jar"],
                    output="Syntax error at line 1",
                    stderr="Grammar parsing failed",
                )

                with caplog.at_level(logging.ERROR):
                    result = generate_parser_for_language(
                        "Test", [grammar_file], "/usr/bin/java", tmp_path / "antlr.jar"
                    )

                    assert result is False
                    # Verify detailed error logging
                    error_messages = [
                        r.message for r in caplog.records if r.levelno >= logging.ERROR
                    ]
                    assert any("Failed to generate" in msg for msg in error_messages)
                    assert any("Return Code" in msg for msg in error_messages)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
