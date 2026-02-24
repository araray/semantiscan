# semantiscan/prompts/__init__.py
"""
Prompt template management for semantiscan.

This package provides a library-level API for loading, managing,
and rendering prompt templates used by RAG queries and CLI commands.

Public API:
    - ``PromptManager``  — Template registry with loading and rendering
    - ``TemplateError``  — Exception for template-related errors
    - ``BUILTIN_TEMPLATES`` — Dict of built-in template definitions

Quick start::

    from semantiscan.prompts import PromptManager

    pm = PromptManager()
    system, user = pm.render(
        "default",
        context="def foo(): return 42",
        question="What does foo do?",
    )

References:
    - SEMANTISCAN_SPECIFICATION.md Section 39
"""

from .builtins import BUILTIN_TEMPLATES
from .manager import PromptManager, TemplateError, get_builtin_vars

__all__ = [
    "PromptManager",
    "TemplateError",
    "BUILTIN_TEMPLATES",
    "get_builtin_vars",
]
