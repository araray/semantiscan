# semantiscan/cli/commands/tui.py
"""
TUI (Text User Interface) command — stub for Phase 9.

The interactive TUI built with Textual is planned for a future release.
This stub provides the CLI entry point so the command is discoverable
in ``--help`` output and produces a clear message when invoked.

References:
    - Spec §150:  TUI (Textual-Based Interactive Interface)
    - Spec §204.3: Architectural hooks (TUI entry point in CLI)
"""

from __future__ import annotations

try:
    import click
except ImportError:
    click = None  # type: ignore[assignment]


if click is not None:

    @click.command("tui")
    def tui_command() -> None:
        """Launch interactive TUI (coming in a future release).

        The Textual-based interactive interface will provide live
        search, graph exploration, and memory browsing.

        Currently under development — expected in v1.1.
        """
        click.echo(
            "✨ The interactive TUI is coming in a future release (v1.1+).\n"
            "\n"
            "In the meantime, use the CLI commands:\n"
            '  semantiscan ask "your question"    — Ask with RAG\n'
            '  semantiscan query "search terms"   — Retrieve chunks\n'
            "  semantiscan meta search             — Search knowledge graph\n"
            "  semantiscan memory recall           — Search memories\n"
        )

else:
    tui_command = None  # type: ignore[assignment]
