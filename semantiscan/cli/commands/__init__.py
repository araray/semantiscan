# semantiscan/cli/commands/__init__.py
"""CLI command implementations for semantiscan.

Each command module registers a Click command or group that is
wired into the main ``cli`` group by :func:`semantiscan.cli._register_commands`.

Available commands:
    ask         — Ask questions about indexed code
    completion  — Shell completion helpers
    config      — Configuration management
    deps        — Dependency analysis
    eval        — Evaluation and benchmarking
    index       — Index management
    ingest      — Code ingestion pipeline
    meta        — MetaStore v2 inspection (Phase 7B)
    prompt      — Prompt template management
    query       — Semantic code search
    stats       — Collection statistics
    structure   — Codebase structure analysis
"""
