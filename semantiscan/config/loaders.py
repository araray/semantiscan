import os
import toml
from pathlib import Path
from typing import Optional, Dict, Any
from dotenv import load_dotenv
import logging
from copy import deepcopy # For deep copying defaults

# Import the Pydantic models (Phase 5 structure)
from semantiscan.config.models import (
    AppConfig, DatabaseConfig, EmbeddingsConfig, ChunkingConfig,
    LLMConfig, RetrievalConfig, LoggingConfig, DiscoveryConfig
)

logger = logging.getLogger(__name__)

# Default configuration values (reflecting Phase 5 structure)
DEFAULT_CONFIG: Dict[str, Any] = {
    "database": {
        "type": "chromadb",
        "path": "./semantiscan_db",
        "collection_name": "codebase_default",
    },
    "embeddings": {
        "default_model": "local_minilm", # Changed default key slightly
        "models": {
            "local_minilm": { # Matches new default key
                "provider": "sentence-transformers",
                "model_name": "all-MiniLM-L6-v2",
                "device": "cpu",
                "max_request_tokens": 30000,
                "api_key_env": None,
                "base_url": None,
                "tokenizer_name": None,
            }
            # Add examples for openai, ollama if desired in defaults
        },
    },
    "chunking": {
        "default_strategy": "RecursiveSplitter",
        "strategies": {
             "python": {"extensions": [".py", ".pyw"], "grammar": "Python3", "entry_points": ["functionDef", "classDef", "decorated"]},
             "java": {"extensions": [".java"], "grammar": "Java", "entry_points": ["classDeclaration", "methodDeclaration", "interfaceDeclaration", "enumDeclaration", "constructorDeclaration"]},
             "yaml": {"extensions": [".yaml", ".yml"], "parser": "PyYAML"},
             "json": {"extensions": [".json"], "parser": "JSON"},
             "toml": {"extensions": [".toml"], "parser": "TOML"},
             "markdown": {"extensions": [".md", ".mkd", ".mdx"], "method": "RecursiveSplitter"},
             "text": {"extensions": [".txt", ".rst", ".log"], "method": "LineSplitter"},
             "config_files": {"extensions": [".cfg", ".ini", ".env", ".gitignore", ".properties", ".xml", ".html", ".css", ".js"], "method": "WholeFile"}
        },
        "parameters": {
            "RecursiveSplitter": {"chunk_size": 800, "chunk_overlap": 100},
            "LineSplitter": {"lines_per_chunk": 50},
            "SubChunker": {"chunk_size": 500, "chunk_overlap": 50}
        },
    },
    "llm": {
        "default_provider": "ollama_llama3", # Changed default key
        "providers": {
            "ollama_llama3": { # Matches new default key
                "provider": "ollama",
                "model_name": "llama3:8b",
                "base_url": "http://localhost:11434",
                "parameters": {"temperature": 0.5, "num_ctx": 4096},
                "context_buffer": 250,
                "api_key_env": None,
                "tokenizer_name": None,
            }
            # Add examples for openai if desired in defaults
        }
    },
    "retrieval": {
        "top_k": 7,
        "enable_hybrid_search": False, # Default is False
    },
    "logging": {
        "log_level_console": "INFO",
        "log_file_enabled": True,
        "log_directory": "./semantiscan_logs",
        "log_filename_template": "semantiscan_run_{timestamp:%Y%m%d_%H%M%S}.log",
        "log_level_file": "DEBUG",
        "log_format": "%(asctime)s [%(levelname)-8s] %(name)-25s - %(message)s (%(filename)s:%(lineno)d)"
    },
    "discovery": { # Added Discovery defaults (Phase 5)
        "use_gitignore": True, # Default is True
        "excluded_dirs": ['__pycache__', 'node_modules', 'build', 'dist', 'venv', '.venv'],
        "excluded_files": []
    }
}

def merge_configs(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    """
    Recursively merge override dictionary into base dictionary.
    Handles nested dictionaries like 'models', 'providers', 'strategies', 'parameters' correctly.
    """
    merged = deepcopy(base) # Start with a deep copy of the base
    for key, value in override.items():
        if isinstance(value, dict) and key in merged and isinstance(merged[key], dict):
            # If the key corresponds to a nested dictionary, recurse
            merged[key] = merge_configs(merged[key], value)
        else:
            # Otherwise, override the value directly
            merged[key] = value
    return merged

def load_config(
    config_path: Optional[str] = None,
    # CLI Overrides (Phase 5 - ensure all relevant overrides are included)
    db_path_override: Optional[str] = None,
    embedding_model_override: Optional[str] = None,
    llm_provider_override: Optional[str] = None,
    top_k_override: Optional[int] = None,
    hybrid_search_override: Optional[bool] = None, # Phase 5
    log_dir_override: Optional[str] = None, # Phase 5
    log_filename_override: Optional[str] = None, # Phase 5
    log_level_file_override: Optional[str] = None,
    log_format_override: Optional[str] = None,
    log_file_enabled_override: Optional[bool] = None,
    use_gitignore_override: Optional[bool] = None, # Phase 5

) -> AppConfig:
    """
    Loads configuration from multiple sources with precedence:
    1. Default values
    2. Config file (TOML)
    3. Environment variables
    4. CLI arguments (passed as overrides)
    """
    # 1. Start with defaults (use deepcopy to avoid modifying the global default)
    config_data = deepcopy(DEFAULT_CONFIG)

    # 2. Load from config file if specified or found in default locations
    loaded_from_file = False
    if config_path:
        file_path = Path(config_path)
        if file_path.exists():
            try:
                file_config = toml.load(file_path)
                config_data = merge_configs(config_data, file_config)
                loaded_from_file = True
                logger.info(f"Loaded configuration from specified file: {file_path}")
            except Exception as e:
                logger.warning(f"Could not load or parse config file {file_path}: {e}")
        else:
            logger.warning(f"Specified config file not found: {config_path}")
    else:
        # Check default locations
        default_paths = [Path("./semantiscan.toml"), Path("./config.toml"), Path.home() / ".config" / "semantiscan" / "config.toml"]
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

    # Helper function to get env var with type casting
    def get_env_var(var_name: str, default: Any, cast_type: type = str) -> Any:
        value = os.getenv(var_name)
        if value is None:
            return default
        try:
            if cast_type == bool:
                return value.lower() in ['true', '1', 'yes', 'y']
            elif cast_type == int:
                return int(value)
            elif cast_type == list: # Expect comma-separated list for env vars
                 return [item.strip() for item in value.split(',') if item.strip()]
            else:
                return cast_type(value)
        except ValueError as e:
            logger.warning(f"Could not cast environment variable {var_name}='{value}' to {cast_type}. Using default. Error: {e}")
            return default

    # Apply environment variables using the helper
    # Database
    config_data["database"]["path"] = get_env_var("SEMANTISCAN_DATABASE_PATH", config_data["database"]["path"])
    config_data["database"]["collection_name"] = get_env_var("SEMANTISCAN_DB_COLLECTION_NAME", config_data["database"]["collection_name"])

    # Embeddings
    config_data["embeddings"]["default_model"] = get_env_var("SEMANTISCAN_EMBEDDING_MODEL", config_data["embeddings"]["default_model"])

    # LLM
    config_data["llm"]["default_provider"] = get_env_var("SEMANTISCAN_LLM_PROVIDER", config_data["llm"]["default_provider"])

    # Retrieval
    config_data["retrieval"]["top_k"] = get_env_var("SEMANTISCAN_RETRIEVAL_TOP_K", config_data["retrieval"]["top_k"], int)
    config_data["retrieval"]["enable_hybrid_search"] = get_env_var("SEMANTISCAN_ENABLE_HYBRID_SEARCH", config_data["retrieval"]["enable_hybrid_search"], bool)

    # Logging
    config_data["logging"]["log_file_enabled"] = get_env_var("SEMANTISCAN_LOG_FILE_ENABLED", config_data["logging"]["log_file_enabled"], bool)
    config_data["logging"]["log_directory"] = get_env_var("SEMANTISCAN_LOG_DIRECTORY", config_data["logging"]["log_directory"])
    config_data["logging"]["log_filename_template"] = get_env_var("SEMANTISCAN_LOG_FILENAME_TEMPLATE", config_data["logging"]["log_filename_template"])
    config_data["logging"]["log_level_file"] = get_env_var("SEMANTISCAN_LOG_LEVEL_FILE", config_data["logging"]["log_level_file"]).upper()
    config_data["logging"]["log_format"] = get_env_var("SEMANTISCAN_LOG_FORMAT", config_data["logging"]["log_format"])

    # Discovery (Phase 5)
    config_data["discovery"]["use_gitignore"] = get_env_var("SEMANTISCAN_USE_GITIGNORE", config_data["discovery"]["use_gitignore"], bool)
    config_data["discovery"]["excluded_dirs"] = get_env_var("SEMANTISCAN_EXCLUDED_DIRS", config_data["discovery"]["excluded_dirs"], list)
    config_data["discovery"]["excluded_files"] = get_env_var("SEMANTISCAN_EXCLUDED_FILES", config_data["discovery"]["excluded_files"], list)


    # 4. Apply CLI overrides (highest precedence)
    # Core
    if db_path_override is not None: config_data["database"]["path"] = db_path_override
    if embedding_model_override is not None: config_data["embeddings"]["default_model"] = embedding_model_override
    if llm_provider_override is not None: config_data["llm"]["default_provider"] = llm_provider_override
    if top_k_override is not None: config_data["retrieval"]["top_k"] = top_k_override
    if hybrid_search_override is not None: config_data["retrieval"]["enable_hybrid_search"] = hybrid_search_override
    # Logging
    if log_dir_override is not None: config_data["logging"]["log_directory"] = log_dir_override
    if log_filename_override is not None: config_data["logging"]["log_filename_template"] = log_filename_override
    if log_level_file_override is not None: config_data["logging"]["log_level_file"] = log_level_file_override.upper()
    if log_format_override is not None: config_data["logging"]["log_format"] = log_format_override
    if log_file_enabled_override is not None: config_data["logging"]["log_file_enabled"] = log_file_enabled_override
    # Discovery
    if use_gitignore_override is not None: config_data["discovery"]["use_gitignore"] = use_gitignore_override

    # 5. Validate and return Pydantic model
    try:
        # Validate the final configuration dictionary using the AppConfig model
        app_config = AppConfig(**config_data)
        logger.info("Configuration loaded and validated successfully.")
        return app_config
    except Exception as e:
        logger.error(f"Configuration validation failed: {e}", exc_info=True)
        # Optionally log the final config_data that failed validation (careful with secrets)
        # logger.debug(f"Failed config data: {config_data}")
        raise ValueError(f"Invalid configuration: {e}")
