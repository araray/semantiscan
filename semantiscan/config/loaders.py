import os
import toml
from pathlib import Path
from typing import Optional, Dict, Any
from dotenv import load_dotenv
import logging

# Import the Pydantic models
from .models import AppConfig

logger = logging.getLogger(__name__)

# Default configuration values (can be expanded)
DEFAULT_CONFIG: Dict[str, Any] = {
    "database": {
        "type": "chromadb",
        "path": "./semantiscan_db",
        "collection_name": "codebase_default",
    },
    "embeddings": {
        "default_model": "local_default",
        "models": {
            "local_default": {
                "provider": "sentence-transformers",
                "model_name": "all-MiniLM-L6-v2",
                "device": "cpu",
            }
        },
    },
    "chunking": {
        "default_strategy": "RecursiveSplitter",
        "strategies": {
            "yaml": {"extensions": [".yaml", ".yml"], "parser": "PyYAML"},
            "json": {"extensions": [".json"], "parser": "JSON"},
            "toml": {"extensions": [".toml"], "parser": "TOML"},
            "markdown": {"extensions": [".md", ".mkd"], "method": "RecursiveSplitter"},
            "text": {"extensions": [".txt"], "method": "RecursiveSplitter"},
            "logs": {"extensions": [".log"], "method": "LineSplitter"},
        },
        "parameters": {
            "RecursiveSplitter": {"chunk_size": 1000, "chunk_overlap": 150},
            "LineSplitter": {"lines_per_chunk": 50},
        },
    },
}

def merge_configs(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    """Recursively merge override dict into base dict."""
    for key, value in override.items():
        if isinstance(value, dict) and key in base and isinstance(base[key], dict):
            base[key] = merge_configs(base[key], value)
        else:
            base[key] = value
    return base

def load_config(
    config_path: Optional[str] = None,
    db_path_override: Optional[str] = None,
    embedding_model_override: Optional[str] = None,
    # Add more overrides as needed (e.g., llm_provider_override for Phase 4)
) -> AppConfig:
    """
    Loads configuration from multiple sources with precedence:
    1. Default values
    2. Config file (TOML)
    3. Environment variables
    4. CLI arguments (passed as overrides)
    """
    # 1. Start with defaults
    config_data = DEFAULT_CONFIG.copy()

    # 2. Load from config file if specified or found in default locations
    loaded_from_file = False
    if config_path:
        file_path = Path(config_path)
        if file_path.exists():
            try:
                file_config = toml.load(file_path)
                config_data = merge_configs(config_data, file_config)
                loaded_from_file = True
                logger.info(f"Loaded configuration from: {file_path}")
            except Exception as e:
                logger.warning(f"Could not load or parse config file {file_path}: {e}")
        else:
            logger.warning(f"Specified config file not found: {config_path}")
    else:
        # Check default locations (e.g., current dir, user config dir)
        default_paths = [Path("./semantiscan.toml"), Path.home() / ".config" / "semantiscan" / "config.toml"]
        for path in default_paths:
            if path.exists():
                try:
                    file_config = toml.load(path)
                    config_data = merge_configs(config_data, file_config)
                    loaded_from_file = True
                    logger.info(f"Loaded configuration from default location: {path}")
                    break # Load only the first one found
                except Exception as e:
                    logger.warning(f"Could not load or parse config file {path}: {e}")

    if not loaded_from_file:
         logger.info("No config file loaded, using defaults and environment variables.")

    # 3. Load from environment variables
    load_dotenv() # Load .env file if present

    # Example environment variable overrides (use a consistent prefix)
    # Database
    config_data["database"]["path"] = os.getenv("SEMANTISCAN_DATABASE_PATH", config_data["database"]["path"])
    config_data["database"]["collection_name"] = os.getenv("SEMANTISCAN_DB_COLLECTION_NAME", config_data["database"]["collection_name"])

    # Embeddings
    config_data["embeddings"]["default_model"] = os.getenv("SEMANTISCAN_EMBEDDING_MODEL", config_data["embeddings"]["default_model"])
    # Potentially override specific model details via env vars too (more complex)

    # Chunking parameters (example)
    # config_data["chunking"]["parameters"]["RecursiveSplitter"]["chunk_size"] = int(os.getenv("SEMANTISCAN_CHUNK_PARAM_RECURSIVESPLITTER_CHUNK_SIZE", config_data["chunking"]["parameters"]["RecursiveSplitter"]["chunk_size"]))

    # 4. Apply CLI overrides (highest precedence)
    if db_path_override:
        config_data["database"]["path"] = db_path_override
    if embedding_model_override:
         # Ensure the overridden model exists in the config
        if embedding_model_override in config_data.get("embeddings", {}).get("models", {}):
            config_data["embeddings"]["default_model"] = embedding_model_override
        else:
             logger.warning(f"Embedding model override '{embedding_model_override}' not found in configuration models. Using default.")


    # Validate and return Pydantic model
    try:
        app_config = AppConfig(**config_data)
        return app_config
    except Exception as e:
        logger.error(f"Configuration validation failed: {e}")
        raise ValueError(f"Invalid configuration: {e}")
