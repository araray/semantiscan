# semantiscan/analysis/declarations.py
"""Exact JavaScript/TypeScript declaration extraction.

Extracts named declarations as exact byte spans straight from the
tree-sitter AST (modern ``tree_sitter`` bindings plus the lazy-imported
``tree_sitter_javascript`` / ``tree_sitter_typescript`` grammars).  The
AST is walked once with an explicit stack in source order, tracking the
enclosing declaration name as a qualifier; only static name nodes are
trusted, so names inside comments, strings, or computed names are never
reported.  Offsets are ``start_byte`` (inclusive) / ``end_byte``
(exclusive) into the source *bytes* passed in (CRLF and multibyte safe).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

__all__ = [
    "DeclarationSpan",
    "ecmascript_language",
    "extract_ecmascript_declarations",
]

_EXTENSION_LANGUAGE: dict[str, str] = {
    ".js": "javascript",
    ".jsx": "javascript",
    ".mjs": "javascript",
    ".cjs": "javascript",
    ".ts": "typescript",
    ".mts": "typescript",
    ".cts": "typescript",
    ".tsx": "tsx",
}


def ecmascript_language(path: str | Path) -> str | None:
    """Map a file path to the ECMAScript grammar name, or *None*.

    ``.js``/``.jsx``/``.mjs``/``.cjs`` map to ``"javascript"``,
    ``.ts``/``.mts``/``.cts`` to ``"typescript"``, and ``.tsx`` to
    ``"tsx"``.  Any other suffix maps to *None*.
    """
    suffix = Path(path).suffix.lower()
    return _EXTENSION_LANGUAGE.get(suffix)


@dataclass(frozen=True)
class DeclarationSpan:
    """An exact declaration span.

    Attributes:
        name: Short declaration name (e.g. ``"login"``).
        qualified_name: Dot-separated path (e.g. ``"Auth.login"``).
        start_byte: Inclusive byte offset into the source.
        end_byte: Exclusive byte offset into the source.
    """

    name: str
    qualified_name: str
    start_byte: int
    end_byte: int


def _load_language(language: str):
    """Return the ``Language`` capsule for *language*, importing lazily.

    Raises:
        ImportError: If the grammar package (or its parser) is missing.
        ValueError: If *language* is not a supported ECMAScript variant.
    """
    if language == "javascript":
        import tree_sitter_javascript

        from tree_sitter import Language

        return Language(tree_sitter_javascript.language())
    if language == "typescript":
        import tree_sitter_typescript

        from tree_sitter import Language

        return Language(tree_sitter_typescript.language_typescript())
    if language == "tsx":
        import tree_sitter_typescript

        from tree_sitter import Language

        return Language(tree_sitter_typescript.language_tsx())
    raise ValueError(f"unsupported ECMAScript language: {language!r}")


# Declarations that own a static ``name`` field and act as scopes.
_DECLARATION_NODE_TYPES = frozenset(
    {
        "function_declaration",
        "generator_function_declaration",
        "class_declaration",
        "abstract_class_declaration",
        "interface_declaration",
        "type_alias_declaration",
        "enum_declaration",
        "namespace_statement",
        "internal_module",
    }
)

# Static (non-computed) name node types.
_NAME_NODE_TYPES = frozenset(
    {
        "identifier",
        "type_identifier",
        "property_identifier",
        "private_property_identifier",
    }
)

# Statements that own ``variable_declarator`` children.
_LEXICAL_NODE_TYPES = frozenset({"lexical_declaration", "variable_declaration"})

# Value node types that make a named variable declarator a declaration
# (the JavaScript grammar names class/generator expressions ``class``
# and ``generator_function``; older grammars use the ``*_expression``
# spellings and ``function``).
_CALLABLE_VALUE_TYPES = frozenset(
    {
        "arrow_function",
        "function",
        "function_expression",
        "generator_function",
        "generator_function_expression",
        "class",
        "class_expression",
    }
)


def extract_ecmascript_declarations(
    source: bytes, *, language: str
) -> tuple[DeclarationSpan, ...]:
    """Extract named declarations from ECMAScript source bytes.

    Args:
        source: Raw source bytes (never decoded, never executed).
        language: One of ``"javascript"``, ``"typescript"``, ``"tsx"``.

    Returns:
        A tuple of :class:`DeclarationSpan` in source order.  Empty for
        a valid file with no named declarations.

    Raises:
        ImportError: If the required grammar package is not installed.
        ValueError: If *language* is unsupported or the root node has
            syntax errors.
    """
    language_capsule = _load_language(language)

    from tree_sitter import Parser

    parser = Parser(language_capsule)
    parsed = parser.parse(bytes(source))
    root = parsed.root_node if hasattr(parsed, "root_node") else parsed
    if root is None or getattr(root, "has_error", False):
        raise ValueError(
            f"cannot parse {language} source: syntax error at root node"
        )

    def _declared_name(node) -> str | None:
        """Stable declared name for a declaration, class method, or
        named variable declarator with a callable/class value."""
        if node.type == "variable_declarator":
            value = node.child_by_field_name("value")
            if value is None or value.type not in _CALLABLE_VALUE_TYPES:
                return None
        name_node = node.child_by_field_name("name")
        if name_node is None or name_node.type not in _NAME_NODE_TYPES:
            return None
        return source[name_node.start_byte : name_node.end_byte].decode("utf-8")

    def _wrapper_declares(wrapper, declaration) -> bool:
        owned = wrapper.child_by_field_name("declaration")
        if owned is None:
            owned = next(
                (
                    child
                    for child in wrapper.named_children
                    if child.type in _DECLARATION_NODE_TYPES
                    or child.type in _LEXICAL_NODE_TYPES
                ),
                None,
            )
        # Node wrappers are created on demand; compare tree-unique ids
        # (falling back to byte identity) rather than object identity.
        if owned is None:
            return False
        return owned.id == declaration.id or (
            owned.start_byte == declaration.start_byte
            and owned.end_byte == declaration.end_byte
        )

    def _span_node(node):
        """Widen a declaration to an unambiguous wrapper."""
        if node.type == "variable_declarator":
            parent = node.parent
            if (
                parent is not None
                and parent.type in _LEXICAL_NODE_TYPES
                and sum(
                    1
                    for child in parent.named_children
                    if child.type == "variable_declarator"
                )
                == 1
            ):
                node = parent
        parent = node.parent
        if (
            parent is not None
            and parent.type == "export_statement"
            and _wrapper_declares(parent, node)
        ):
            node = parent
        return node

    spans: list[DeclarationSpan] = []
    # Explicit stack of (node, qualifier); children are pushed in
    # reverse so pops follow source order.
    stack: list[tuple[object, str]] = [(root, "")]

    while stack:
        node, qualifier = stack.pop()
        node_type = node.type

        is_declaration = (
            node_type in _DECLARATION_NODE_TYPES
            or node_type == "variable_declarator"
            or (
                node_type == "method_definition"
                and node.parent is not None
                and node.parent.type == "class_body"
            )
        )
        name = _declared_name(node) if is_declaration else None

        if name is not None:
            qualified = f"{qualifier}.{name}" if qualifier else name
            span_node = _span_node(node)
            spans.append(
                DeclarationSpan(
                    name, qualified, span_node.start_byte, span_node.end_byte
                )
            )
            qualifier = qualified

        for child in reversed(node.named_children):
            stack.append((child, qualifier))

    spans.sort(key=lambda span: (span.start_byte, span.end_byte))
    return tuple(spans)
