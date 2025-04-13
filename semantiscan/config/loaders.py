import os
import toml
from pathlib import Path
from typing import Optional, Dict, Any
from dotenv import load_dotenv
import logging

# Import the Pydantic models
from semantiscan.config.models import (
    AppConfig, DatabaseConfig, EmbeddingsConfig, ChunkingConfig,
    LLMConfig, RetrievalConfig, LoggingConfig # Added LoggingConfig
)

logger = logging.getLogger(__name__)

# Default configuration values (expanded for Phase 4 + Logging)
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
                "max_request_tokens": 30000, # Example high limit for local model
            }
        },
    },
    "chunking": {
        "default_strategy": "RecursiveSplitter",
        "strategies": {
            # Add python/java/etc. strategies here if desired as defaults
             "python": {"extensions": [".py"], "grammar": "Python3", "entry_points": ["functionDef", "classDef"]},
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
            "SubChunker": {"chunk_size": 500, "chunk_overlap": 50}
        },
    },
    "llm": {
        "default_provider": "ollama_default",
        "providers": {
            "ollama_default": {
                "provider": "ollama",
                "model_name": "llama3:8b",
                "base_url": "http://localhost:11434",
                "parameters": {"temperature": 0.5, "num_ctx": 4096},
                "context_buffer": 250,
            }
        }
    },
    "retrieval": {
        "top_k": 5,
    },
    # Added Logging defaults
    "logging": {
        "log_level_console": "INFO",
        "log_file_enabled": True,
        "log_directory": "./semantiscan_logs",
        "log_filename_template": "semantiscan_run_{timestamp:%Y%m%d_%H%M%S}.log",
        "log_level_file": "DEBUG",
        "log_format": "%(asctime)s - %(name)-25s - %(levelname)-8s - %(message)s"
    }
}

def merge_configs(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    """Recursively merge override dict into base dict."""
    for key, value in override.items():
        if isinstance(value, dict) and key in base and isinstance(base[key], dict):
            # Special handling for 'models', 'providers', 'strategies', 'parameters' dicts: merge them instead of replacing
            if key in ['models', 'providers', 'strategies', 'parameters']:
                 merged_sub_dict = base[key].copy()
                 # Recursively merge nested dicts within these special keys too
                 for sub_key, sub_value in value.items():
                     if sub_key in merged_sub_dict and isinstance(sub_value, dict) and isinstance(merged_sub_dict[sub_key], dict):
                         merged_sub_dict[sub_key] = merge_configs(merged_sub_dict[sub_key], sub_value)
                     else:
                         merged_sub_dict[sub_key] = sub_value
                 base[key] = merged_sub_dict
            else:
                 base[key] = merge_configs(base[key], value)
        else:
            base[key] = value
    return base

def load_config(
    config_path: Optional[str] = None,
    # CLI Overrides
    db_path_override: Optional[str] = None,
    embedding_model_override: Optional[str] = None,
    llm_provider_override: Optional[str] = None,
    top_k_override: Optional[int] = None,
    # Logging CLI Overrides (add more as needed)
    log_file_override: Optional[str] = None,
    log_level_file_override: Optional[str] = None,
    log_format_override: Optional[str] = None,
    log_file_enabled_override: Optional[bool] = None,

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

    # Database
    config_data["database"]["path"] = os.getenv("SEMANTISCAN_DATABASE_PATH", config_data["database"]["path"])
    config_data["database"]["collection_name"] = os.getenv("SEMANTISCAN_DB_COLLECTION_NAME", config_data["database"]["collection_name"])

    # Embeddings
    config_data["embeddings"]["default_model"] = os.getenv("SEMANTISCAN_EMBEDDING_MODEL", config_data["embeddings"]["default_model"])

    # LLM
    config_data["llm"]["default_provider"] = os.getenv("SEMANTISCAN_LLM_PROVIDER", config_data["llm"]["default_provider"])

    # Retrieval
    config_data["retrieval"]["top_k"] = int(os.getenv("SEMANTISCAN_RETRIEVAL_TOP_K", config_data["retrieval"]["top_k"]))

    # Logging (add environment variable overrides)
    config_data["logging"]["log_file_enabled"] = os.getenv("SEMANTISCAN_LOG_FILE_ENABLED", str(config_data["logging"]["log_file_enabled"])).lower() == 'true'
    config_data["logging"]["log_directory"] = os.getenv("SEMANTISCAN_LOG_DIRECTORY", config_data["logging"]["log_directory"])
    config_data["logging"]["log_filename_template"] = os.getenv("SEMANTISCAN_LOG_FILENAME_TEMPLATE", config_data["logging"]["log_filename_template"])
    config_data["logging"]["log_level_file"] = os.getenv("SEMANTISCAN_LOG_LEVEL_FILE", config_data["logging"]["log_level_file"]).upper()
    config_data["logging"]["log_format"] = os.getenv("SEMANTISCAN_LOG_FORMAT", config_data["logging"]["log_format"])
    # Console level primarily set by CLI flag, but env var could be a fallback if needed
    # config_data["logging"]["log_level_console"] = os.getenv("SEMANTISCAN_LOG_LEVEL_CONSOLE", config_data["logging"]["log_level_console"]).upper()


    # 4. Apply CLI overrides (highest precedence)
    if db_path_override:
        config_data["database"]["path"] = db_path_override
    if embedding_model_override:
        if embedding_model_override in config_data.get("embeddings", {}).get("models", {}):
            config_data["embeddings"]["default_model"] = embedding_model_override
        else:
             logger.warning(f"Embedding model override '{embedding_model_override}' not found in configuration models. Using default.")
    if llm_provider_override:
        if llm_provider_override in config_data.get("llm", {}).get("providers", {}):
            config_data["llm"]["default_provider"] = llm_provider_override
        else:
            logger.warning(f"LLM provider override '{llm_provider_override}' not found in configuration providers. Using default.")
    if top_k_override is not None:
        config_data["retrieval"]["top_k"] = top_k_override

    # Logging CLI Overrides
    if log_file_override is not None: # Check for None because path could be empty string intentionally?
        config_data["logging"]["log_filename_template"] = log_file_override # Override template/path
        # If a direct file path is given, assume log_directory is implicitly handled or not needed
    if log_level_file_override is not None:
        config_data["logging"]["log_level_file"] = log_level_file_override.upper()
    if log_format_override is not None:
         config_data["logging"]["log_format"] = log_format_override
    if log_file_enabled_override is not None:
         config_data["logging"]["log_file_enabled"] = log_file_enabled_override


    # Validate and return Pydantic model
    try:
        # Manually create nested models to handle potential validation issues during direct **kwargs expansion
        db_conf = DatabaseConfig(**config_data.get("database", {}))
        emb_conf = EmbeddingsConfig(**config_data.get("embeddings", {}))
        chk_conf = ChunkingConfig(**config_data.get("chunking", {}))
        llm_conf = LLMConfig(**config_data.get("llm", {}))
        ret_conf = RetrievalConfig(**config_data.get("retrieval", {}))
        log_conf = LoggingConfig(**config_data.get("logging", {})) # Added Logging validation

        app_config = AppConfig(
            database=db_conf,
            embeddings=emb_conf,
            chunking=chk_conf,
            llm=llm_conf,
            retrieval=ret_conf,
            logging=log_conf # Added Logging config
        )
        logger.info("Configuration loaded and validated successfully.")
        return app_config
    except Exception as e:
        logger.error(f"Configuration validation failed: {e}", exc_info=True)
        raise ValueError(f"Invalid configuration: {e}")
