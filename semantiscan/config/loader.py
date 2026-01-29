# semantiscan/config/loader.py
"""
Configuration loader for semantiscan.

This module provides configuration loading with multiple sources:
1. Built-in defaults
2. TOML configuration files (hierarchy: system → user → project)
3. Environment variables (SEMANTISCAN_SECTION__KEY format)
4. Runtime overrides (function parameters)
5. llmcore configuration integration

Configuration is merged in order, with later sources overriding earlier ones.

Usage:
    from semantiscan.config.loader import load_config, validate_config

    # Load with all defaults
    config = load_config()

    # Load from specific file with overrides
    config = load_config(
        config_file="./my_config.toml",
        overrides={"chunking": {"chunk_size": 2000}}
    )
"""

from __future__ import annotations

import logging
import os
from copy import deepcopy
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

logger = logging.getLogger(__name__)


# Default configuration values
DEFAULT_CONFIG: Dict[str, Any] = {
    # Chunking configuration
    "chunking": {
        "chunk_size": 1500,  # Target chunk size in tokens
        "chunk_overlap": 200,  # Overlap between chunks
        "min_chunk_size": 100,  # Minimum chunk size
        "max_chunk_size": 4000,  # Maximum chunk size
        "strategy": "recursive",  # recursive, semantic, ast
        "respect_boundaries": True,  # Respect code boundaries (functions, classes)
        "include_metadata": True,  # Include file/line metadata in chunks
    },
    # Retrieval configuration
    "retrieval": {
        "top_k": 10,  # Number of results to retrieve
        "similarity_threshold": 0.5,  # Minimum similarity score
        "rerank": False,  # Whether to rerank results
        "rerank_model": None,  # Model for reranking
        "hybrid_search": True,  # Use hybrid (vector + keyword) search
        "bm25_weight": 0.3,  # Weight for BM25 in hybrid search
        "vector_weight": 0.7,  # Weight for vector similarity
        "context_window": 2,  # Number of surrounding chunks to include
    },
    # Indexing configuration
    "indexing": {
        "batch_size": 100,  # Documents per batch for embedding
        "parallel_workers": 4,  # Parallel workers for processing
        "skip_hidden": True,  # Skip hidden files/directories
        "skip_binary": True,  # Skip binary files
        "max_file_size_mb": 10,  # Maximum file size to index
        "supported_extensions": [
            ".py",
            ".js",
            ".ts",
            ".jsx",
            ".tsx",
            ".java",
            ".c",
            ".cpp",
            ".h",
            ".hpp",
            ".go",
            ".rs",
            ".rb",
            ".php",
            ".cs",
            ".md",
            ".txt",
            ".rst",
            ".json",
            ".yaml",
            ".yml",
            ".toml",
            ".xml",
            ".html",
            ".css",
            ".scss",
        ],
        "exclude_patterns": [
            "__pycache__",
            "node_modules",
            ".git",
            ".svn",
            "venv",
            ".venv",
            "env",
            ".env",
            "build",
            "dist",
            "target",
            ".tox",
            "*.pyc",
            "*.pyo",
            "*.so",
            "*.dll",
        ],
    },
    # Git integration
    "git": {
        "respect_gitignore": True,  # Honor .gitignore patterns
        "include_git_metadata": True,  # Include commit info in metadata
        "track_history": False,  # Track file history
        "max_history_depth": 10,  # Max commits to track per file
    },
    # File discovery
    "discovery": {
        "follow_symlinks": False,  # Follow symbolic links
        "max_depth": 20,  # Maximum directory depth
        "include_hidden": False,  # Include hidden files
        "detect_encoding": True,  # Auto-detect file encoding
        "fallback_encoding": "utf-8",  # Fallback encoding
    },
    # Embedding configuration (used when standalone mode)
    "embedding": {
        "model": "text-embedding-3-small",  # Default embedding model
        "dimensions": 1536,  # Embedding dimensions
        "batch_size": 100,  # Texts per API call
        "retry_count": 3,  # Retries on failure
        "retry_delay": 1.0,  # Delay between retries
    },
    # Storage configuration (used when standalone mode)
    "storage": {
        "backend": "chromadb",  # chromadb, pgvector, sqlite
        "persist_directory": None,  # Directory for persistent storage
        "collection_name": "semantiscan",  # Default collection name
        "in_memory": True,  # Use in-memory storage
    },
    # LLM configuration (used when standalone mode)
    "llm": {
        "model": "gpt-4o-mini",  # Default LLM model
        "temperature": 0.7,  # Sampling temperature
        "max_tokens": 2048,  # Max tokens per response
        "timeout": 60,  # Request timeout in seconds
    },
    # Logging configuration
    "logging": {
        "level": "INFO",  # Log level
        "format": "%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        "file": None,  # Log file path (None = console only)
    },
    # Cache configuration
    "cache": {
        "enabled": True,  # Enable caching
        "directory": "~/.cache/semantiscan",  # Cache directory
        "max_size_mb": 500,  # Maximum cache size
        "ttl_hours": 168,  # Cache TTL (1 week)
    },
}


def get_default_config() -> Dict[str, Any]:
    """Get a deep copy of the default configuration.

    Returns:
        Dict containing default configuration values.
    """
    return deepcopy(DEFAULT_CONFIG)


def merge_configs(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    """Deep merge two configuration dictionaries.

    Args:
        base: Base configuration.
        override: Configuration to merge on top.

    Returns:
        Merged configuration (new dict, inputs not modified).
    """
    result = deepcopy(base)

    for key, value in override.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = merge_configs(result[key], value)
        else:
            result[key] = deepcopy(value)

    return result


def expand_path(path: Optional[str]) -> Optional[str]:
    """Expand path with ~ and environment variables.

    Args:
        path: Path string to expand.

    Returns:
        Expanded path or None if input was None.
    """
    if path is None:
        return None
    return os.path.expandvars(os.path.expanduser(path))


def load_from_toml(filepath: Union[str, Path]) -> Dict[str, Any]:
    """Load configuration from a TOML file.

    Args:
        filepath: Path to TOML file.

    Returns:
        Configuration dict from file.

    Raises:
        FileNotFoundError: If file doesn't exist.
        ValueError: If file is invalid TOML.
    """
    import toml

    filepath = Path(filepath)
    if not filepath.exists():
        raise FileNotFoundError(f"Configuration file not found: {filepath}")

    try:
        with open(filepath, "r", encoding="utf-8") as f:
            config = toml.load(f)

        # Look for semantiscan-specific section if present
        if "semantiscan" in config:
            return config["semantiscan"]
        elif "tool" in config and "semantiscan" in config["tool"]:
            return config["tool"]["semantiscan"]

        return config

    except Exception as e:
        raise ValueError(f"Failed to parse TOML file {filepath}: {e}") from e


def load_from_env() -> Dict[str, Any]:
    """Load configuration from environment variables.

    Environment variables should be prefixed with SEMANTISCAN_ and use
    double underscore for section separation:
    - SEMANTISCAN_CHUNKING__CHUNK_SIZE=2000
    - SEMANTISCAN_RETRIEVAL__TOP_K=20

    Returns:
        Configuration dict from environment.
    """
    config: Dict[str, Any] = {}
    prefix = "SEMANTISCAN_"

    for key, value in os.environ.items():
        if not key.startswith(prefix):
            continue

        # Remove prefix and split by __
        key_path = key[len(prefix) :].lower().split("__")

        # Convert value to appropriate type
        typed_value: Any
        if value.lower() in ("true", "yes", "1"):
            typed_value = True
        elif value.lower() in ("false", "no", "0"):
            typed_value = False
        elif value.isdigit():
            typed_value = int(value)
        else:
            try:
                typed_value = float(value)
            except ValueError:
                typed_value = value

        # Build nested dict
        current = config
        for part in key_path[:-1]:
            if part not in current:
                current[part] = {}
            current = current[part]
        current[key_path[-1]] = typed_value

    return config


def find_config_file(
    start_dir: Optional[Union[str, Path]] = None,
    filenames: Optional[List[str]] = None,
) -> Optional[Path]:
    """Find a configuration file by searching upward from start_dir.

    Args:
        start_dir: Directory to start search from (default: cwd).
        filenames: List of filenames to look for.

    Returns:
        Path to found config file, or None if not found.
    """
    if filenames is None:
        filenames = [
            "semantiscan.toml",
            ".semantiscan.toml",
            "pyproject.toml",  # Check [tool.semantiscan] section
        ]

    start_dir = Path(start_dir or os.getcwd()).resolve()

    current = start_dir
    for _ in range(20):  # Limit search depth
        for filename in filenames:
            candidate = current / filename
            if candidate.exists():
                # For pyproject.toml, verify it has semantiscan config
                if filename == "pyproject.toml":
                    try:
                        import toml

                        with open(candidate, "r") as f:
                            data = toml.load(f)
                        if "tool" in data and "semantiscan" in data["tool"]:
                            return candidate
                    except Exception:
                        continue
                else:
                    return candidate

        # Move up one directory
        parent = current.parent
        if parent == current:
            break
        current = parent

    return None


def load_config(
    config_file: Optional[Union[str, Path]] = None,
    llmcore_config: Optional[Dict[str, Any]] = None,
    overrides: Optional[Dict[str, Any]] = None,
    auto_discover: bool = True,
    include_env: bool = True,
) -> Dict[str, Any]:
    """Load configuration from multiple sources.

    Configuration is merged in order (later overrides earlier):
    1. Default configuration
    2. Auto-discovered config file (if auto_discover=True)
    3. Specified config file (if provided)
    4. llmcore configuration (if provided)
    5. Environment variables (if include_env=True)
    6. Runtime overrides (if provided)

    Args:
        config_file: Specific config file to load.
        llmcore_config: Configuration from llmcore integration.
        overrides: Runtime overrides dict.
        auto_discover: Whether to auto-discover config files.
        include_env: Whether to include environment variables.

    Returns:
        Merged configuration dict.

    Examples:
        # Basic usage with defaults
        config = load_config()

        # With specific file and overrides
        config = load_config(
            config_file="./my_config.toml",
            overrides={"chunking": {"chunk_size": 2000}}
        )

        # With llmcore integration
        config = load_config(llmcore_config=llmcore.get_semantiscan_config())
    """
    # Start with defaults
    config = get_default_config()

    # Auto-discover config file
    if auto_discover and config_file is None:
        discovered = find_config_file()
        if discovered:
            logger.debug(f"Auto-discovered config file: {discovered}")
            try:
                file_config = load_from_toml(discovered)
                config = merge_configs(config, file_config)
            except Exception as e:
                logger.warning(f"Failed to load discovered config {discovered}: {e}")

    # Load specified config file
    if config_file is not None:
        config_file = Path(expand_path(str(config_file)))
        logger.debug(f"Loading config from: {config_file}")
        file_config = load_from_toml(config_file)
        config = merge_configs(config, file_config)

    # Merge llmcore configuration
    if llmcore_config is not None:
        logger.debug("Merging llmcore configuration")
        config = merge_configs(config, llmcore_config)

    # Load environment variables
    if include_env:
        env_config = load_from_env()
        if env_config:
            logger.debug(f"Loaded {len(env_config)} config sections from environment")
            config = merge_configs(config, env_config)

    # Apply runtime overrides
    if overrides is not None:
        logger.debug("Applying runtime overrides")
        config = merge_configs(config, overrides)

    # Expand paths in config
    _expand_paths_in_config(config)

    return config


def _expand_paths_in_config(config: Dict[str, Any]) -> None:
    """Expand paths in configuration (modifies in place).

    Args:
        config: Configuration dict to process.
    """
    path_keys = {
        ("storage", "persist_directory"),
        ("logging", "file"),
        ("cache", "directory"),
    }

    for section, key in path_keys:
        if section in config and key in config[section]:
            config[section][key] = expand_path(config[section][key])


def validate_config(config: Dict[str, Any]) -> List[str]:
    """Validate configuration values.

    Args:
        config: Configuration dict to validate.

    Returns:
        List of validation error messages (empty if valid).
    """
    errors = []

    # Validate chunking
    if "chunking" in config:
        c = config["chunking"]
        if c.get("chunk_size", 0) < c.get("min_chunk_size", 0):
            errors.append(
                f"chunk_size ({c.get('chunk_size')}) must be >= "
                f"min_chunk_size ({c.get('min_chunk_size')})"
            )
        if c.get("chunk_size", 0) > c.get("max_chunk_size", float("inf")):
            errors.append(
                f"chunk_size ({c.get('chunk_size')}) must be <= "
                f"max_chunk_size ({c.get('max_chunk_size')})"
            )
        if c.get("chunk_overlap", 0) >= c.get("chunk_size", 1):
            errors.append(
                f"chunk_overlap ({c.get('chunk_overlap')}) must be < "
                f"chunk_size ({c.get('chunk_size')})"
            )
        if c.get("strategy") not in ("recursive", "semantic", "ast", None):
            errors.append(
                f"Invalid chunking strategy: {c.get('strategy')}. "
                "Must be one of: recursive, semantic, ast"
            )

    # Validate retrieval
    if "retrieval" in config:
        r = config["retrieval"]
        if not (1 <= r.get("top_k", 10) <= 1000):
            errors.append(f"top_k must be between 1 and 1000, got {r.get('top_k')}")
        if not (0.0 <= r.get("similarity_threshold", 0.5) <= 1.0):
            errors.append(
                f"similarity_threshold must be between 0.0 and 1.0, "
                f"got {r.get('similarity_threshold')}"
            )
        if r.get("hybrid_search"):
            bm25 = r.get("bm25_weight", 0.3)
            vector = r.get("vector_weight", 0.7)
            if not (0.0 <= bm25 <= 1.0):
                errors.append(f"bm25_weight must be between 0.0 and 1.0, got {bm25}")
            if not (0.0 <= vector <= 1.0):
                errors.append(
                    f"vector_weight must be between 0.0 and 1.0, got {vector}"
                )

    # Validate indexing
    if "indexing" in config:
        i = config["indexing"]
        if i.get("batch_size", 1) < 1:
            errors.append(f"batch_size must be >= 1, got {i.get('batch_size')}")
        if i.get("parallel_workers", 1) < 1:
            errors.append(
                f"parallel_workers must be >= 1, got {i.get('parallel_workers')}"
            )
        if i.get("max_file_size_mb", 1) < 1:
            errors.append(
                f"max_file_size_mb must be >= 1, got {i.get('max_file_size_mb')}"
            )

    # Validate embedding
    if "embedding" in config:
        e = config["embedding"]
        if e.get("dimensions", 1) < 1:
            errors.append(
                f"embedding dimensions must be >= 1, got {e.get('dimensions')}"
            )
        if e.get("batch_size", 1) < 1:
            errors.append(
                f"embedding batch_size must be >= 1, got {e.get('batch_size')}"
            )

    # Validate LLM
    if "llm" in config:
        l = config["llm"]
        if not (0.0 <= l.get("temperature", 0.7) <= 2.0):
            errors.append(
                f"LLM temperature must be between 0.0 and 2.0, "
                f"got {l.get('temperature')}"
            )
        if l.get("max_tokens", 1) < 1:
            errors.append(f"LLM max_tokens must be >= 1, got {l.get('max_tokens')}")

    # Validate cache
    if "cache" in config:
        c = config["cache"]
        if c.get("max_size_mb", 1) < 1:
            errors.append(f"cache max_size_mb must be >= 1, got {c.get('max_size_mb')}")
        if c.get("ttl_hours", 1) < 1:
            errors.append(f"cache ttl_hours must be >= 1, got {c.get('ttl_hours')}")

    return errors
