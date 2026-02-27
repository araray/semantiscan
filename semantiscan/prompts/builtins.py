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
    "commit_enrichment": {
        "name": "commit_enrichment",
        "description": "LLM-powered commit analysis for ingestion enrichment (Phase 3)",
        "version": "1.0",
        "prompts": {
            "system": (
                "You are a senior software engineer analyzing git commit history. "
                "Provide concise, technical summaries focused on what changed, why, "
                "and potential impact.  Classify each commit as one of: "
                "bugfix, feature, refactor, docs, chore, test, config."
            ),
            "user": (
                "Analyze the following git commit and provide:\n"
                "1. A one-sentence summary of the change\n"
                "2. The category (bugfix/feature/refactor/docs/chore/test/config)\n"
                "3. Key technical details (max 3 bullet points)\n"
                "4. Potential impact or risk areas\n\n"
                "Commit: {commit_sha}\n"
                "Author: {commit_author}\n"
                "Date: {commit_date}\n\n"
                "Message:\n{context}\n\n"
                "Changed files:\n{changed_files}\n\n"
                "Focus: {question}"
            ),
        },
        "defaults": {
            "commit_sha": "",
            "commit_author": "",
            "commit_date": "",
            "changed_files": "(not available)",
        },
    },
    "chunk_annotation": {
        "name": "chunk_annotation",
        "description": "LLM-powered chunk annotation for retrieval improvement (Phase 3)",
        "version": "1.0",
        "prompts": {
            "system": (
                "You are a code documentation assistant. Generate a brief, useful "
                "annotation for the given code chunk that helps developers find it "
                "during semantic search.  Focus on what the code does, its role in "
                "the broader system, and any important contracts or side effects."
            ),
            "user": (
                "Annotate the following code chunk with a 1-2 sentence summary.\n\n"
                "File: {file_path}\n"
                "Language: {language}\n"
                "Type: {chunk_type}\n\n"
                "Code:\n{context}\n\n"
                "Focus: {question}"
            ),
        },
        "defaults": {
            "file_path": "",
            "language": "text",
            "chunk_type": "code",
        },
    },
}
