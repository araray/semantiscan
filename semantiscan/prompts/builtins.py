# semantiscan/prompts/builtins.py
"""
Built-in prompt templates shipped with semantiscan.

These templates cover common RAG workflows:
- ``default``: General-purpose code Q&A
- ``code_review``: Structured code review feedback
- ``explain``: Code explanation / documentation
- ``debug``: Debugging assistance
- ``commit_analysis``: Git commit/PR analysis

Each template is a dict with keys:
    name, description, version, prompts (system, user), defaults.

``prompts.user`` MUST contain ``{context}`` and ``{question}``
placeholders.  Additional placeholders are listed in ``defaults``.

References:
    - SEMANTISCAN_SPECIFICATION.md Section 39.1
"""

from __future__ import annotations

from typing import Any

BUILTIN_TEMPLATES: dict[str, dict[str, Any]] = {
    "default": {
        "name": "default",
        "description": "General-purpose code Q&A",
        "version": "1.0",
        "prompts": {
            "system": (
                "You are a code analysis assistant. Answer the question based on "
                "the provided code context. Be specific, cite file names and line "
                "numbers when relevant. If the context doesn't contain enough "
                "information, say so."
            ),
            "user": "Context:\n{context}\n\nQuestion: {question}",
        },
        "defaults": {},
    },
    "code_review": {
        "name": "code_review",
        "description": "Review code for issues and improvements",
        "version": "1.0",
        "prompts": {
            "system": (
                "You are a senior code reviewer. Analyze the code context "
                "and provide constructive feedback on:\n"
                "1. Correctness and potential bugs\n"
                "2. Performance concerns\n"
                "3. Maintainability and readability\n"
                "4. Security implications"
            ),
            "user": (
                "Based on the following code context, review and provide feedback.\n\n"
                "Context:\n{context}\n\nFocus area: {focus_area}\n"
                "Severity filter: {min_severity}\n\nProvide your review:"
            ),
        },
        "defaults": {"focus_area": "all", "min_severity": "info"},
    },
    "explain": {
        "name": "explain",
        "description": "Explain code structure and purpose",
        "version": "1.0",
        "prompts": {
            "system": (
                "You are a technical documentation writer. Explain the code "
                "clearly and concisely. Use examples and diagrams when helpful."
            ),
            "user": "Context:\n{context}\n\nExplain: {question}",
        },
        "defaults": {},
    },
    "debug": {
        "name": "debug",
        "description": "Help debug issues in the codebase",
        "version": "1.0",
        "prompts": {
            "system": (
                "You are a debugging expert. Analyze the code context to identify "
                "potential issues, suggest root causes, and propose fixes."
            ),
            "user": (
                "Context:\n{context}\n\nIssue description: {question}\n"
                "Error message (if any): {error_message}\n\nDiagnose and suggest fixes:"
            ),
        },
        "defaults": {"error_message": ""},
    },
    "commit_analysis": {
        "name": "commit_analysis",
        "description": "Analyze git commits and changes",
        "version": "1.0",
        "prompts": {
            "system": (
                "You are a code change analyst. Given the context of code changes, "
                "provide a clear summary of what changed, why it may have changed, "
                "and any potential impacts."
            ),
            "user": ("Context (relevant code):\n{context}\n\nAnalyze: {question}"),
        },
        "defaults": {},
    },
}
