import click # Import click
from typing import Optional
from pathlib import Path # Import Path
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
        # --- Added Field ---
        self.config_file_path: Optional[Path] = None # Store path of loaded config file
        # --- End Added Field ---


pass_global_context = click.make_pass_decorator(GlobalContext, ensure=True)
