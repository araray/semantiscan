import click # Import click
from typing import Optional
from semantiscan.config.models import AppConfig

# Import Rich Progress for type hinting
try:
    from rich.progress import Progress
except ImportError:
    Progress = None # type: ignore


class GlobalContext:
    """Holds shared objects accessible by CLI commands."""
    def __init__(self):
        self.config: Optional[AppConfig] = None
        self.progress: Optional[Progress] = None # Rich progress context manager
        self.verbosity: str = "normal" # Store verbosity level ('debug', 'verbose', 'normal', 'silent')


pass_global_context = click.make_pass_decorator(GlobalContext, ensure=True)
