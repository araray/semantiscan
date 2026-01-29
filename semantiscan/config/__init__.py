# semantiscan/config/__init__.py
"""
SemantiScan Configuration Package.

This package provides configuration loading and validation for semantiscan.
It supports:
- Default configuration values
- TOML file loading with hierarchy (system → user → project)
- Environment variable overrides (SEMANTISCAN_SECTION__KEY format)
- Runtime overrides via function parameters
- Integration with llmcore's configuration system

Usage:
    from semantiscan.config import load_config, validate_config

    # Load with defaults
    config = load_config()

    # Load from specific file
    config = load_config(config_file="./semantiscan.toml")

    # Load with llmcore integration
    config = load_config(llmcore_config=my_llmcore_config)

    # Validate configuration
    errors = validate_config(config)
    if errors:
        print("Config errors:", errors)
"""

from .loader import (
    DEFAULT_CONFIG,
    get_default_config,
    load_config,
    merge_configs,
    validate_config,
)

__all__ = [
    "load_config",
    "get_default_config",
    "validate_config",
    "merge_configs",
    "DEFAULT_CONFIG",
]
