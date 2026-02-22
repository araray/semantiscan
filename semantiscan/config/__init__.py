# semantiscan/config/__init__.py
"""SemantiScan Configuration Package.

Configuration loading is delegated to confy (via llmcore).  This package
provides defaults, validation, and a deprecated ``load_config()`` shim.

Recommended usage (via confy)::

    from confy.loader import Config
    from semantiscan.config import DEFAULT_CONFIG

    cfg = Config(
        app_defaults={"semantiscan": DEFAULT_CONFIG},
        file_paths=[("my.toml", "semantiscan")],
        app_prefixes={"semantiscan": "SEMANTISCAN"},
    )
    config = cfg.app("semantiscan").as_dict()

Legacy usage (deprecated)::

    from semantiscan.config import load_config, validate_config

    config = load_config()  # emits DeprecationWarning
    errors = validate_config(config)
"""

from .loader import (
    DEFAULT_CONFIG,
    get_app_defaults,
    get_default_config,
    load_config,
    validate_config,
)

__all__ = [
    "DEFAULT_CONFIG",
    "get_app_defaults",
    "get_default_config",
    "load_config",
    "validate_config",
]
