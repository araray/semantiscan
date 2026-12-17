import pytest

from semantiscan.analysis import CppIncludeSite, extract_cpp_includes, extract_cpp_local_includes

pytest.importorskip("tree_sitter_cpp")


def test_cpp_includes_keep_exact_directive_lines_and_preprocessor_scope():
    source = b'\r\n'.join((
        b'// #include "comment.hpp"',
        b'const char* text = R"(#include "string.hpp")";',
        b'#include "board.hpp" // header',
        b'#include <vector>',
        b'#define OPTION "macro.hpp"',
        b'#include OPTION',
        b'#include_next "compiler.hpp"',
        b'#if OPTION',
        b'#  include \\',
        b'    "detail/move.hpp"',
        b'#else',
        b'#  include "fallback.hpp"',
        b'#endif',
        b'#include "trailing.hpp"',
    ))
    expected = (
        CppIncludeSite("board.hpp", 3, 3, False),
        CppIncludeSite("detail/move.hpp", 9, 10, True),
        CppIncludeSite("fallback.hpp", 12, 12, True),
        CppIncludeSite("trailing.hpp", 14, 14, False),
    )
    assert extract_cpp_local_includes(source) == expected
    assert extract_cpp_local_includes(source, max_sites=2) == expected[:2]
    both_forms = (expected[0], CppIncludeSite("vector", 4, 4, False, "angle"), *expected[1:])
    assert extract_cpp_includes(source) == both_forms
    assert extract_cpp_includes(source, max_sites=2) == both_forms[:2]


def test_cpp_include_extraction_respects_caller_cancellation():
    def stop():
        raise TimeoutError("search stopped")

    with pytest.raises(TimeoutError, match="search stopped"):
        extract_cpp_local_includes(b'#include "board.hpp"\n', check=stop)
