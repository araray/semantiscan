# semantiscan/cli/commands/completion.py
"""
Shell completion generation command.

Generates shell completion scripts for Bash, Zsh, and Fish.
Click provides built-in completion support; this command wraps
it with a user-friendly interface.

Usage:

    # Generate and install Bash completions
    semantiscan completion bash >> ~/.bashrc

    # Generate Zsh completions
    semantiscan completion zsh > ~/.zfunc/_semantiscan

    # Generate Fish completions
    semantiscan completion fish > ~/.config/fish/completions/semantiscan.fish

    # Show completions on stdout
    semantiscan completion bash

References:
    - SEMANTISCAN_SPECIFICATION.md Phase 7 (Shell Completions)
    - Click shell completion documentation
"""

from __future__ import annotations

import click

_BASH_SCRIPT = """\
# Bash completion for semantiscan
# Add to ~/.bashrc or ~/.bash_profile:
#   eval "$(semantiscan completion bash)"

_semantiscan_completion() {
    local IFS=$'\\n'
    COMPREPLY=( $( env COMP_WORDS="${COMP_WORDS[*]}" \\
                   COMP_CWORD=$COMP_CWORD \\
                   _SEMANTISCAN_COMPLETE=bash_complete $1 ) )
    return 0
}

_semantiscan_completion_setup() {
    complete -o default -F _semantiscan_completion semantiscan
}

_semantiscan_completion_setup;
"""

_ZSH_SCRIPT = """\
#compdef semantiscan
# Zsh completion for semantiscan
# Save to a file in your $fpath, e.g.:
#   semantiscan completion zsh > ~/.zfunc/_semantiscan
#   # Then add to ~/.zshrc:  fpath=(~/.zfunc $fpath); autoload -Uz compinit; compinit

_semantiscan() {
    local -a completions
    local -a completions_with_descriptions
    local -a response
    (( ! $+commands[semantiscan] )) && return 1

    response=("${(@f)$(env COMP_WORDS="${words[*]}" COMP_CWORD=$((CURRENT-1)) _SEMANTISCAN_COMPLETE=zsh_complete semantiscan)}")

    for key descr in ${(kv)response}; do
        if [[ "$descr" == "_" ]]; then
            completions+=("$key")
        else
            completions_with_descriptions+=("$key":"$descr")
        fi
    done

    if [ -n "$completions_with_descriptions" ]; then
        _describe -V unsorted completions_with_descriptions -U
    fi

    if [ -n "$completions" ]; then
        compadd -U -V unsorted -a completions
    fi
}

if [[ $zsh_eval_context[-1] == loadautofun ]]; then
    _semantiscan "$@"
else
    compdef _semantiscan semantiscan
fi
"""

_FISH_SCRIPT = """\
# Fish completion for semantiscan
# Save to: ~/.config/fish/completions/semantiscan.fish

function __fish_semantiscan_complete
    set -l response (env _SEMANTISCAN_COMPLETE=fish_complete COMP_WORDS=(commandline -cp) COMP_CWORD=(commandline -t) semantiscan)
    for completion in $response
        echo -e $completion
    end
end

complete --no-files --command semantiscan --arguments "(__fish_semantiscan_complete)"
"""

_SHELLS = {
    "bash": _BASH_SCRIPT,
    "zsh": _ZSH_SCRIPT,
    "fish": _FISH_SCRIPT,
}


@click.command("completion")
@click.argument(
    "shell",
    type=click.Choice(["bash", "zsh", "fish"], case_sensitive=False),
)
@click.option(
    "--install",
    is_flag=True,
    default=False,
    help="Print installation instructions after the script.",
)
def completion_command(shell: str, install: bool) -> None:
    """Generate shell completion script.

    Generates a completion script for the specified shell.
    Pipe the output to the appropriate file or eval it directly.

    \\b
    Examples:
      semantiscan completion bash >> ~/.bashrc
      semantiscan completion zsh > ~/.zfunc/_semantiscan
      semantiscan completion fish > ~/.config/fish/completions/semantiscan.fish
      eval "$(semantiscan completion bash)"
    """
    shell_lower = shell.lower()
    script = _SHELLS[shell_lower]
    click.echo(script)

    if install:
        click.echo("# ---", err=True)
        click.echo(f"# Installation instructions for {shell}:", err=True)
        if shell_lower == "bash":
            click.echo(
                '#   Add to ~/.bashrc:  eval "$(semantiscan completion bash)"',
                err=True,
            )
        elif shell_lower == "zsh":
            click.echo(
                "#   Save: semantiscan completion zsh > ~/.zfunc/_semantiscan",
                err=True,
            )
            click.echo(
                "#   Add to ~/.zshrc:  fpath=(~/.zfunc $fpath); autoload -Uz compinit; compinit",
                err=True,
            )
        elif shell_lower == "fish":
            click.echo(
                "#   Save: semantiscan completion fish > ~/.config/fish/completions/semantiscan.fish",
                err=True,
            )
