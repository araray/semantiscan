# semantiscan/analysis/cpp_declarations.py
"""Exact C++ declaration extraction.

Extracts named declarations as exact byte spans straight from the
tree-sitter AST (the modern ``tree_sitter`` bindings plus the
lazy-imported ``tree_sitter_cpp`` grammar).  The named AST is walked
once with an explicit stack in source order, tracking the enclosing
declaration name as a ``::`` qualifier; only static AST ``name`` fields
are trusted, so names inside comments, strings, or preprocessor lines
are never reported.  Body-bearing namespaces and class/struct/union/
enum regions are captured, plus ``function_definition`` records
(forwards stay out because they have no definition/body).  Offsets are
``start_byte`` (inclusive) / ``end_byte`` (exclusive) into the source
*bytes* passed in (CRLF and multibyte safe).  No preprocessor or
semantic resolution is performed; overload ``selector`` strings are
purely syntactic source slices, not compiler type claims.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Literal

from .declarations import DeclarationSpan

__all__ = [
    "CppDeclarationSpan",
    "CppIncludeSite",
    "cpp_language",
    "extract_cpp_includes",
    "extract_cpp_local_includes",
    "extract_cpp_declarations",
]

_CPP_SUFFIXES = frozenset(
    {
        ".c++",
        ".cc",
        ".cpp",
        ".cxx",
        ".h",
        ".h++",
        ".hh",
        ".hpp",
        ".hxx",
        ".inl",
        ".ipp",
        ".tcc",
        ".tpp",
        ".txx",
    }
)


def cpp_language(path: str | Path) -> str | None:
    """Map a file path to ``"cpp"``, or *None* for any other suffix.

    Normal C++ source/header suffixes (``.cpp``/``.cc``/``.cxx``/
    ``.c++``, ``.hpp``/``.hh``/``.hxx``/``.h++``/``.h``, and inline /
    template implementation suffixes such as ``.ipp``/``.inl``/
    ``.tpp``) map to ``"cpp"``.
    """
    suffix = Path(path).suffix.lower()
    return "cpp" if suffix in _CPP_SUFFIXES else None


@dataclass(frozen=True)
class CppDeclarationSpan(DeclarationSpan):
    """An exact C++ declaration span.

    Attributes:
        name: Short declaration name (e.g. ``"start"``).
        qualified_name: ``::``-separated path (e.g.
            ``"game::core::Board::start"``).
        start_byte: Inclusive byte offset into the source.
        end_byte: Exclusive byte offset into the source.
        selector: Syntactic overload key — the qualified name plus
            whitespace-normalized source bytes from the parameter list
            start through the end of the function declarator (e.g.
            ``"game::core::Board::step(int value) const &"``).  Purely
            lexical; no compiler type claims.  *None* for scopes.
    """

    selector: str | None = None


@dataclass(frozen=True)
class CppIncludeSite:
    """A literal include with a one-based, inclusive source line range."""

    source: str
    start_line: int
    end_line: int
    conditional: bool
    form: Literal["quote", "angle"] = "quote"


@lru_cache(maxsize=1)
def _cpp_grammar():
    import tree_sitter_cpp
    from tree_sitter import Language

    return Language(tree_sitter_cpp.language())


def extract_cpp_local_includes(
    source: bytes, *, max_sites: int | None = None, check: Callable[[], None] | None = None,
) -> tuple[CppIncludeSite, ...]:
    """Read literal quoted directives without resolving paths or evaluating conditions."""
    return _extract_cpp_includes(source, max_sites, check, include_angles=False)


def extract_cpp_includes(
    source: bytes, *, max_sites: int | None = None, check: Callable[[], None] | None = None,
) -> tuple[CppIncludeSite, ...]:
    """Read literal quoted and angle-bracket directives in source order."""
    return _extract_cpp_includes(source, max_sites, check, include_angles=True)


def _extract_cpp_includes(source, max_sites, check, *, include_angles):
    from tree_sitter import Parser

    if max_sites is not None and (type(max_sites) is not int or max_sites < 1):
        raise ValueError("The C++ include limit must be a positive integer.")
    # The grammar requires a directive terminator at EOF. A final missing
    # newline need not change the source's one-based line coordinates.
    if not source.endswith(b"\n"):
        source += b"\n"
    root = Parser(_cpp_grammar()).parse(source).root_node
    if root.has_error:
        raise ValueError("Cannot parse C++ include directives from malformed source.")

    forms: dict[str, tuple[bytes, bytes, Literal["quote", "angle"]]] = {"string_literal": (b'"', b'"', "quote")}
    if include_angles:
        forms["system_lib_string"] = (b"<", b">", "angle")
    sites: list[CppIncludeSite] = []
    pending = [(root, False)]
    while pending:
        if check is not None:
            check()
        node, conditional = pending.pop()
        if node.type == "preproc_include":
            target = node.child_by_field_name("path")
            if target is not None and (form := forms.get(target.type)):
                left, right, kind = form
                raw = source[target.start_byte:target.end_byte]
                if raw.startswith(left) and raw.endswith(right):
                    sites.append(CppIncludeSite(
                        raw[1:-1].decode("utf-8"), node.start_point.row + 1,
                        node.end_point.row + bool(node.end_point.column), conditional, kind,
                    ))
                    if len(sites) == max_sites:
                        break
            continue
        conditional |= node.type in {"preproc_if", "preproc_ifdef", "preproc_elif", "preproc_elifdef", "preproc_else"}
        pending.extend((child, conditional) for child in reversed(node.named_children))
    return tuple(sites)


# Body-bearing scope node types that own a static ``name`` field.
_SCOPE_NODE_TYPES = frozenset(
    {
        "namespace_definition",
        "struct_specifier",
        "class_specifier",
        "union_specifier",
        "enum_specifier",
    }
)

# Declarator-name node types used by the grammar for
# ``function_declarator`` (``operator_cast`` is handled by slicing the
# leading source bytes instead of trusting one name field).
_NAME_NODE_TYPES = frozenset(
    {
        "identifier",
        "field_identifier",
        "qualified_identifier",
        "destructor_name",
        "operator_name",
    }
)

_WHITESPACE = re.compile(r"\s+")
_QUALIFIER_SPACING = re.compile(r"\s*::\s*")


def _normalize(text: str) -> str:
    """Collapse whitespace runs to single spaces and strip the ends."""
    return _WHITESPACE.sub(" ", text).strip()


def _normalize_qualified(text: str) -> str:
    """Normalize whitespace, removing spacing around ``::``."""
    return _normalize(_QUALIFIER_SPACING.sub("::", text))


def _child_of_type(node, node_type: str):
    """Return *node*'s first direct named child of *node_type*, or None."""
    return next(
        (child for child in node.named_children if child.type == node_type),
        None,
    )


def extract_cpp_declarations(source: bytes) -> tuple[CppDeclarationSpan, ...]:
    """Extract named C++ declarations from source bytes.

    Args:
        source: Raw source bytes (never decoded, never executed).

    Returns:
        A tuple of :class:`CppDeclarationSpan` in source order.  Empty
        for a valid file with no named definitions.

    Raises:
        ImportError: If the ``tree_sitter_cpp`` grammar package (or its
            parser) is not installed.
        ValueError: If the root node has syntax errors.
    """
    from tree_sitter import Parser

    raw = bytes(source)
    parser = Parser(_cpp_grammar())
    parsed = parser.parse(raw)
    root = parsed.root_node if hasattr(parsed, "root_node") else parsed
    if root is None or root.has_error:
        raise ValueError(
            f"cannot parse cpp source: syntax error at root node",
        )

    def _text(node) -> str:
        return raw[node.start_byte : node.end_byte].decode("utf-8")

    def _function_span(
        node, start_byte: int, end_byte: int, qualifier: str
    ) -> CppDeclarationSpan | None:
        """Build a record for a ``function_definition`` (optionally a
        directly enclosing ``template_declaration`` wrapper widens the
        exact span via *start_byte*/*end_byte*)."""
        declarator = node.child_by_field_name("declarator")
        # Follow declarator fields (pointer/reference/parenthesized
        # declarators) down to the owning function_declarator; its own
        # ``declarator`` field is the name and is never descended into.
        # A conversion operator declarator is operator_cast itself: it
        # owns no static name field, and its abstract_function_declarator
        # (directly or through the function_declarator) holds the
        # parameter list.
        function_declarator = None
        cast = None
        while declarator is not None:
            if declarator.type == "operator_cast":
                cast = declarator
                break
            if declarator.type == "function_declarator":
                function_declarator = declarator
                break
            declarator = declarator.child_by_field_name("declarator")
        if function_declarator is None and cast is None:
            return None

        if cast is None:
            name_node = function_declarator.child_by_field_name("declarator")
            if name_node is None:
                return None
            if name_node.type == "operator_cast":
                cast = name_node
            elif name_node.type not in _NAME_NODE_TYPES:
                return None

        if cast is not None:
            # A conversion operator owns no static name field; its
            # leading bytes before the abstract function declarator are
            # the name (e.g. ``operator bool``).
            abstract = _child_of_type(cast, "abstract_function_declarator")
            if abstract is None and function_declarator is not None:
                abstract = _child_of_type(
                    function_declarator, "abstract_function_declarator"
                )
            boundary = abstract
            if boundary is None:
                boundary = _child_of_type(cast, "parameter_list")
            if boundary is None and function_declarator is not None:
                boundary = _child_of_type(function_declarator, "parameter_list")
            if boundary is not None:
                name = _normalize(
                    raw[cast.start_byte : boundary.start_byte].decode("utf-8")
                )
            else:
                name = _normalize(_text(cast))
        else:
            abstract = _child_of_type(
                function_declarator, "abstract_function_declarator"
            )
            if name_node is not None:
                name = _normalize_qualified(_text(name_node))
            elif abstract is not None:
                # No static name field at all: the leading bytes before
                # the abstract function declarator are the name.
                name = _normalize(
                    raw[
                        function_declarator.start_byte : abstract.start_byte
                    ].decode("utf-8")
                )
            else:
                return None

        parameters = (
            abstract.child_by_field_name("parameters")
            if abstract is not None
            else None
        )
        if parameters is None:
            for parent in (cast, function_declarator):
                if parent is None:
                    continue
                parameters = _child_of_type(parent, "parameter_list")
                if parameters is not None:
                    break

        if name.startswith("::"):
            name = name[2:]
            qualified_name = name
        elif qualifier and not (
            qualifier and name.startswith(f"{qualifier}::")
        ):
            qualified_name = f"{qualifier}::{name}"
        else:
            qualified_name = name
        short_name = qualified_name.rsplit("::", 1)[-1]

        selector: str | None = None
        if parameters is not None:
            declarator_end = (
                cast.end_byte
                if function_declarator is None
                else function_declarator.end_byte
            )
            selector = qualified_name + _normalize(
                raw[parameters.start_byte : declarator_end].decode("utf-8")
            )
        return CppDeclarationSpan(
            name=short_name,
            qualified_name=qualified_name,
            start_byte=start_byte,
            end_byte=end_byte,
            selector=selector,
        )

    def _scope_span(node, qualifier: str) -> CppDeclarationSpan | None:
        """Build a record for a body-bearing named scope; *None* for
        anonymous scopes (whose children keep the current qualifier)."""
        name_node = node.child_by_field_name("name")
        body = node.child_by_field_name("body")
        if name_node is None or body is None:
            return None
        # The name field covers namespace_identifier,
        # nested_namespace_specifier, and type_identifier.
        name = _normalize_qualified(_text(name_node))
        qualified_name = f"{qualifier}::{name}" if qualifier else name
        return CppDeclarationSpan(
            name=qualified_name.rsplit("::", 1)[-1],
            qualified_name=qualified_name,
            start_byte=node.start_byte,
            end_byte=node.end_byte,
        )

    spans: list[CppDeclarationSpan] = []
    # Explicit stack of (node, qualifier); children are pushed in
    # reverse so pops follow source order.
    stack: list[tuple[object, str]] = [(root, "")]

    while stack:
        node, qualifier = stack.pop()
        node_type = node.type
        start_byte = node.start_byte
        end_byte = node.end_byte
        pending = node.named_children

        if node_type == "function_definition":
            span = _function_span(node, start_byte, end_byte, qualifier)
            if span is not None:
                spans.append(span)
                qualifier = span.qualified_name
        elif node_type == "template_declaration":
            # A directly enclosing template_declaration wrapper belongs
            # to the exact span of its function_definition.
            owned = next(
                (child for child in pending if child.type == "function_definition"),
                None,
            )
            if owned is not None:
                span = _function_span(owned, start_byte, end_byte, qualifier)
                inner = qualifier
                if span is not None:
                    spans.append(span)
                    inner = span.qualified_name
                earlier = [
                    child
                    for child in pending
                    if child.id != owned.id and child.start_byte < owned.start_byte
                ]
                later = [
                    child
                    for child in pending
                    if child.id != owned.id and child.start_byte >= owned.start_byte
                ]
                pending = earlier + list(owned.named_children) + later
        elif node_type in _SCOPE_NODE_TYPES:
            span = _scope_span(node, qualifier)
            if span is not None:
                spans.append(span)
                qualifier = span.qualified_name

        for child in reversed(pending):
            stack.append((child, qualifier))

    return tuple(spans)
