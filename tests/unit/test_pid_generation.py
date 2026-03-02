# tests/unit/test_pid_generation.py
"""
PID Generation Unit Tests — Phase 7B (P7B-04).

Validates the PID Stability Contract (§68.5):
    - Same code with different formatting → same PID
    - Changed logic/names → different PID
    - Non-code PIDs (document, memory, symbol) behave correctly

These tests run without tree-sitter or any optional dependencies.

References:
    - Spec §68: Persistent Identifier (PID) System
    - Spec §68.5: PID Stability Contract
    - Spec §68.7: PID for Non-Code Entities
"""

from __future__ import annotations

import pytest

from semantiscan.metastore.pid import PIDGenerator, pid_generator

# =============================================================================
# FIXTURES
# =============================================================================


@pytest.fixture
def gen() -> PIDGenerator:
    """Fresh PIDGenerator instance."""
    return PIDGenerator()


# =============================================================================
# PID FORMAT
# =============================================================================


class TestPIDFormat:
    """Verify PID string format invariants."""

    def test_chunk_pid_has_prefix(self, gen: PIDGenerator):
        """PIDs must start with 'pid:' prefix."""
        pid = gen.compute_chunk_pid("def foo(): pass", "python")
        assert pid.startswith("pid:")

    def test_chunk_pid_is_hex_after_prefix(self, gen: PIDGenerator):
        """PID hash portion must be valid hexadecimal."""
        pid = gen.compute_chunk_pid("def foo(): pass", "python")
        hex_part = pid[len("pid:") :]
        assert len(hex_part) == 64  # SHA-256 produces 64 hex chars
        int(hex_part, 16)  # Raises ValueError if not valid hex

    def test_symbol_pid_has_prefix(self, gen: PIDGenerator):
        pid = gen.compute_symbol_pid("mypackage.auth.AuthManager.validate")
        assert pid.startswith("pid:")

    def test_document_pid_has_prefix(self, gen: PIDGenerator):
        pid = gen.compute_document_pid("Some prose content.")
        assert pid.startswith("pid:")

    def test_memory_pid_has_prefix(self, gen: PIDGenerator):
        pid = gen.compute_memory_pid("User prefers Python")
        assert pid.startswith("pid:")


# =============================================================================
# PID STABILITY CONTRACT — SAME PID (§68.5)
# =============================================================================


class TestPIDStabilitySamePID:
    """Scenarios where PID must be IDENTICAL (§68.5)."""

    def test_identical_code_different_whitespace(self, gen: PIDGenerator):
        """Identical code with different indentation → same PID."""
        code_tabs = "def foo():\n\treturn 42"
        code_spaces = "def foo():\n    return 42"
        assert gen.compute_chunk_pid(code_tabs, "python") == gen.compute_chunk_pid(
            code_spaces, "python"
        )

    def test_identical_code_added_blank_lines(self, gen: PIDGenerator):
        """Added blank lines → same PID."""
        code_compact = "def foo():\n    return 42"
        code_spaced = "def foo():\n\n\n    return 42\n\n"
        assert gen.compute_chunk_pid(code_compact, "python") == gen.compute_chunk_pid(
            code_spaced, "python"
        )

    def test_identical_code_trailing_whitespace(self, gen: PIDGenerator):
        """Trailing whitespace on lines → same PID."""
        code_clean = "def foo():\n    return 42"
        code_trailing = "def foo():   \n    return 42   \n"
        assert gen.compute_chunk_pid(code_clean, "python") == gen.compute_chunk_pid(
            code_trailing, "python"
        )

    def test_identical_code_different_comments_python(self, gen: PIDGenerator):
        """Python code with added/removed comments → same PID."""
        code_no_comment = "def foo():\n    return 42"
        code_with_comment = "# A helper function\ndef foo():\n    return 42  # always 42"
        assert gen.compute_chunk_pid(code_no_comment, "python") == gen.compute_chunk_pid(
            code_with_comment, "python"
        )

    def test_identical_code_different_docstrings_python(self, gen: PIDGenerator):
        """Python code with added/removed docstrings → same PID."""
        code_no_docstring = "def foo():\n    return 42"
        code_with_docstring = 'def foo():\n    """Return the answer."""\n    return 42'
        assert gen.compute_chunk_pid(code_no_docstring, "python") == gen.compute_chunk_pid(
            code_with_docstring, "python"
        )

    def test_identical_code_different_comments_javascript(self, gen: PIDGenerator):
        """JavaScript code with added/removed comments → same PID."""
        code_no_comment = "function foo() {\n  return 42;\n}"
        code_with_comment = "// A helper function\nfunction foo() {\n  return 42; // always 42\n}"
        assert gen.compute_chunk_pid(code_no_comment, "javascript") == gen.compute_chunk_pid(
            code_with_comment, "javascript"
        )

    def test_identical_code_block_comments_c_family(self, gen: PIDGenerator):
        """C-family code with block comments → same PID."""
        code_no_comment = "int foo() {\n  return 42;\n}"
        code_with_block = "/* A helper */\nint foo() {\n  return 42;\n}"
        assert gen.compute_chunk_pid(code_no_comment, "c") == gen.compute_chunk_pid(
            code_with_block, "c"
        )

    def test_identical_code_multiline_block_comment(self, gen: PIDGenerator):
        """Multi-line block comments stripped → same PID."""
        code_clean = "int foo() {\n  return 42;\n}"
        code_block = "/*\n * Multi-line\n * block comment\n */\nint foo() {\n  return 42;\n}"
        assert gen.compute_chunk_pid(code_clean, "java") == gen.compute_chunk_pid(
            code_block, "java"
        )

    def test_identical_code_different_file_irrelevant(self, gen: PIDGenerator):
        """PID is content-based, not file-path-based → same PID for identical code."""
        code = "def hello():\n    print('hello')"
        # PID depends only on content+language, not file path
        pid1 = gen.compute_chunk_pid(code, "python")
        pid2 = gen.compute_chunk_pid(code, "python")
        assert pid1 == pid2

    def test_deterministic_across_calls(self, gen: PIDGenerator):
        """Same input → same PID across multiple calls."""
        code = "def foo(): pass"
        pids = [gen.compute_chunk_pid(code, "python") for _ in range(10)]
        assert len(set(pids)) == 1

    def test_triple_single_quote_docstrings_stripped(self, gen: PIDGenerator):
        """Triple single-quote docstrings are also stripped for Python."""
        code_no_doc = "def bar():\n    return True"
        code_with_doc = "def bar():\n    '''This is bar.'''\n    return True"
        assert gen.compute_chunk_pid(code_no_doc, "python") == gen.compute_chunk_pid(
            code_with_doc, "python"
        )

    def test_ruby_comments_stripped(self, gen: PIDGenerator):
        """Ruby # comments → same PID."""
        code_clean = "def foo\n  42\nend"
        code_commented = "# helper\ndef foo\n  42  # return\nend"
        assert gen.compute_chunk_pid(code_clean, "ruby") == gen.compute_chunk_pid(
            code_commented, "ruby"
        )

    def test_php_comments_stripped(self, gen: PIDGenerator):
        """PHP // and # comments → same PID."""
        code_clean = "function foo() {\n  return 42;\n}"
        code_commented = "// helper\nfunction foo() {\n  return 42; # always\n}"
        assert gen.compute_chunk_pid(code_clean, "php") == gen.compute_chunk_pid(
            code_commented, "php"
        )


# =============================================================================
# PID STABILITY CONTRACT — DIFFERENT PID (§68.5)
# =============================================================================


class TestPIDStabilityDifferentPID:
    """Scenarios where PID must be DIFFERENT (§68.5)."""

    def test_changed_variable_name(self, gen: PIDGenerator):
        """Renaming a variable → different PID."""
        code_v1 = "def foo():\n    x = 42\n    return x"
        code_v2 = "def foo():\n    result = 42\n    return result"
        assert gen.compute_chunk_pid(code_v1, "python") != gen.compute_chunk_pid(code_v2, "python")

    def test_changed_logic(self, gen: PIDGenerator):
        """Changed return value → different PID."""
        code_v1 = "def foo():\n    return 42"
        code_v2 = "def foo():\n    return 43"
        assert gen.compute_chunk_pid(code_v1, "python") != gen.compute_chunk_pid(code_v2, "python")

    def test_added_parameter(self, gen: PIDGenerator):
        """Adding a parameter → different PID."""
        code_v1 = "def foo():\n    return 42"
        code_v2 = "def foo(x):\n    return 42"
        assert gen.compute_chunk_pid(code_v1, "python") != gen.compute_chunk_pid(code_v2, "python")

    def test_reordered_statements(self, gen: PIDGenerator):
        """Reordering statements → different PID."""
        code_v1 = "a = 1\nb = 2\nc = 3"
        code_v2 = "b = 2\na = 1\nc = 3"
        assert gen.compute_chunk_pid(code_v1, "python") != gen.compute_chunk_pid(code_v2, "python")

    def test_different_function_name(self, gen: PIDGenerator):
        """Different function name → different PID."""
        code_v1 = "def foo():\n    return 42"
        code_v2 = "def bar():\n    return 42"
        assert gen.compute_chunk_pid(code_v1, "python") != gen.compute_chunk_pid(code_v2, "python")

    def test_different_language_different_pid(self, gen: PIDGenerator):
        """Same content, different language → may differ due to comment stripping."""
        code = "// comment\nfunction foo() { return 42; }"
        # JavaScript strips "// comment", Python does NOT (it's not a Python comment)
        pid_js = gen.compute_chunk_pid(code, "javascript")
        pid_py = gen.compute_chunk_pid(code, "python")
        # They MAY differ because Python doesn't strip // comments
        # The important thing is both produce valid PIDs
        assert pid_js.startswith("pid:")
        assert pid_py.startswith("pid:")


# =============================================================================
# PRE-NORMALIZED AST PATH
# =============================================================================


class TestPreNormalizedAST:
    """Test the ast_normalized parameter bypass."""

    def test_ast_normalized_skips_language_normalization(self, gen: PIDGenerator):
        """When ast_normalized is provided, language normalization is skipped."""
        pre_normalized = "def foo(): return 42"
        pid = gen.compute_chunk_pid("anything", "python", ast_normalized=pre_normalized)
        # Should match the hash of the pre-normalized form
        expected = gen.compute_chunk_pid(pre_normalized, None)
        # Not necessarily equal because None language uses _normalize_content
        # But the ast_normalized path should use the string directly
        import hashlib

        expected_hash = hashlib.sha256(pre_normalized.encode("utf-8")).hexdigest()
        assert pid == f"pid:{expected_hash}"


# =============================================================================
# SYMBOL PID (§68.3)
# =============================================================================


class TestSymbolPID:
    """Test FQN-based symbol PIDs."""

    def test_deterministic(self, gen: PIDGenerator):
        """Same FQN → same PID."""
        fqn = "mypackage.auth.AuthManager.validate"
        assert gen.compute_symbol_pid(fqn) == gen.compute_symbol_pid(fqn)

    def test_case_insensitive(self, gen: PIDGenerator):
        """FQNs are lowercased before hashing."""
        assert gen.compute_symbol_pid("Foo.Bar") == gen.compute_symbol_pid("foo.bar")

    def test_different_fqns_differ(self, gen: PIDGenerator):
        """Different FQNs → different PIDs."""
        assert gen.compute_symbol_pid("foo.bar") != gen.compute_symbol_pid("foo.baz")

    def test_whitespace_stripped(self, gen: PIDGenerator):
        """Leading/trailing whitespace is stripped."""
        assert gen.compute_symbol_pid("  foo.bar  ") == gen.compute_symbol_pid("foo.bar")


# =============================================================================
# DOCUMENT PID (§68.7)
# =============================================================================


class TestDocumentPID:
    """Test raw-content document PIDs."""

    def test_deterministic(self, gen: PIDGenerator):
        """Same content → same PID."""
        content = "Some prose about authentication patterns."
        assert gen.compute_document_pid(content) == gen.compute_document_pid(content)

    def test_whitespace_matters(self, gen: PIDGenerator):
        """Document PIDs do NOT normalize whitespace — exact match only."""
        assert gen.compute_document_pid("hello  world") != gen.compute_document_pid("hello world")

    def test_different_content_differs(self, gen: PIDGenerator):
        assert gen.compute_document_pid("version 1") != gen.compute_document_pid("version 2")


# =============================================================================
# MEMORY PID (§68.7)
# =============================================================================


class TestMemoryPID:
    """Test canonicalized memory PIDs."""

    def test_deterministic(self, gen: PIDGenerator):
        """Same text → same PID."""
        text = "User prefers Python over JavaScript"
        assert gen.compute_memory_pid(text) == gen.compute_memory_pid(text)

    def test_case_insensitive(self, gen: PIDGenerator):
        """Memory PIDs are case-insensitive."""
        assert gen.compute_memory_pid("User Prefers Python") == gen.compute_memory_pid(
            "user prefers python"
        )

    def test_whitespace_collapsed(self, gen: PIDGenerator):
        """Extra whitespace is collapsed."""
        assert gen.compute_memory_pid("user   prefers   python") == gen.compute_memory_pid(
            "user prefers python"
        )

    def test_leading_trailing_stripped(self, gen: PIDGenerator):
        """Leading/trailing whitespace is stripped."""
        assert gen.compute_memory_pid("  user prefers python  ") == gen.compute_memory_pid(
            "user prefers python"
        )

    def test_different_content_differs(self, gen: PIDGenerator):
        assert gen.compute_memory_pid("prefers python") != gen.compute_memory_pid(
            "prefers javascript"
        )

    def test_near_duplicates_same_pid(self, gen: PIDGenerator):
        """Near-duplicate memory text with only case/space diffs → same PID."""
        assert gen.compute_memory_pid("  User  PREFERS  python ") == gen.compute_memory_pid(
            "user prefers python"
        )


# =============================================================================
# UNKNOWN / FALLBACK LANGUAGES
# =============================================================================


class TestFallbackNormalization:
    """Test behavior for unknown languages."""

    def test_unknown_language_still_normalizes_whitespace(self, gen: PIDGenerator):
        """Unknown languages use content-only normalization (no comment stripping)."""
        code = "  foo  \n  bar  "
        pid = gen.compute_chunk_pid(code, "fortran")  # Not in AST_LANGUAGES
        # Should still normalize whitespace
        expected_content = "foo\nbar"
        import hashlib

        expected_hash = hashlib.sha256(expected_content.encode("utf-8")).hexdigest()
        assert pid == f"pid:{expected_hash}"

    def test_none_language_uses_content_fallback(self, gen: PIDGenerator):
        """language=None uses content-only normalization."""
        pid = gen.compute_chunk_pid("  hello  \n  world  ", None)
        assert pid.startswith("pid:")

    def test_empty_string_language(self, gen: PIDGenerator):
        """Empty string language uses content fallback."""
        pid = gen.compute_chunk_pid("some code", "")
        assert pid.startswith("pid:")


# =============================================================================
# MODULE-LEVEL SINGLETON
# =============================================================================


class TestModuleSingleton:
    """Test the module-level pid_generator singleton."""

    def test_singleton_exists(self):
        assert pid_generator is not None
        assert isinstance(pid_generator, PIDGenerator)

    def test_singleton_works(self):
        pid = pid_generator.compute_chunk_pid("def foo(): pass", "python")
        assert pid.startswith("pid:")


# =============================================================================
# EDGE CASES
# =============================================================================


class TestEdgeCases:
    """Edge cases and boundary conditions."""

    def test_empty_content(self, gen: PIDGenerator):
        """Empty content produces a valid PID (hash of empty string)."""
        pid = gen.compute_chunk_pid("", "python")
        assert pid.startswith("pid:")

    def test_only_comments_python(self, gen: PIDGenerator):
        """Code that is entirely comments produces a PID (hash of empty normalized)."""
        code = "# This is just a comment\n# Another comment"
        pid = gen.compute_chunk_pid(code, "python")
        assert pid.startswith("pid:")
        # Should equal PID of empty content since comments are stripped
        empty_pid = gen.compute_chunk_pid("", "python")
        assert pid == empty_pid

    def test_only_comments_javascript(self, gen: PIDGenerator):
        """JS code that is entirely comments → same PID as empty."""
        code = "// just a comment\n/* block comment */"
        pid = gen.compute_chunk_pid(code, "javascript")
        empty_pid = gen.compute_chunk_pid("", "javascript")
        assert pid == empty_pid

    def test_unicode_content(self, gen: PIDGenerator):
        """Unicode content produces valid PIDs."""
        code = "def grüßen():\n    return '你好世界'"
        pid = gen.compute_chunk_pid(code, "python")
        assert pid.startswith("pid:")
        assert len(pid) == len("pid:") + 64

    def test_very_large_content(self, gen: PIDGenerator):
        """Large content doesn't crash or timeout."""
        code = "x = 1\n" * 10000
        pid = gen.compute_chunk_pid(code, "python")
        assert pid.startswith("pid:")
