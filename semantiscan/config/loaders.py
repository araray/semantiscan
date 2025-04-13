import os
import toml
from pathlib import Path
from typing import Optional, Dict, Any
from dotenv import load_dotenv
import logging

# Import the Pydantic models
from .models import AppConfig, DatabaseConfig, EmbeddingsConfig, ChunkingConfig, LLMConfig, RetrievalConfig

logger = logging.getLogger(__name__)

# Default configuration values (expanded for Phase 4)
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
            # Example Ollama embedding config could be added here as default if desired
            # "ollama_nomic": {
            #     "provider": "ollama",
            #     "model_name": "nomic-embed-text",
            #     "base_url": "http://localhost:11434"
            # }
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
    "llm": { # Added Phase 4
        "default_provider": "ollama_default",
        "providers": {
            "ollama_default": {
                "provider": "ollama",
                "model_name": "llama3:8b", # Example, user should have this model pulled
                "base_url": "http://localhost:11434",
                "parameters": {"temperature": 0.5}
            }
        }
    },
    "retrieval": { # Added Phase 4/5
        "top_k": 5,
    }
}

def merge_configs(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    """Recursively merge override dict into base dict."""
    for key, value in override.items():
        if isinstance(value, dict) and key in base and isinstance(base[key], dict):
            # Special handling for 'models' and 'providers' dicts: merge them instead of replacing
            if key in ['models', 'providers']:
                 merged_sub_dict = base[key].copy()
                 merged_sub_dict.update(value)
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
    llm_provider_override: Optional[str] = None, # Added Phase 4
    top_k_override: Optional[int] = None,       # Added Phase 4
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
    # Example: Override Ollama embedding URL via env var
    # ollama_embed_url = os.getenv("SEMANTISCAN_EMBEDDING_OLLAMA_BASE_URL")
    # if ollama_embed_url:
    #     for model_key, model_config in config_data.get("embeddings", {}).get("models", {}).items():
    #         if model_config.get("provider") == "ollama":
    #             config_data["embeddings"]["models"][model_key]["base_url"] = ollama_embed_url


    # LLM (Phase 4)
    config_data["llm"]["default_provider"] = os.getenv("SEMANTISCAN_LLM_PROVIDER", config_data["llm"]["default_provider"])
    # Example: Override Ollama LLM URL
    # ollama_llm_url = os.getenv("SEMANTISCAN_LLM_OLLAMA_BASE_URL")
    # if ollama_llm_url:
    #     for provider_key, provider_config in config_data.get("llm", {}).get("providers", {}).items():
    #         if provider_config.get("provider") == "ollama":
    #             config_data["llm"]["providers"][provider_key]["base_url"] = ollama_llm_url


    # Retrieval (Phase 4/5)
    config_data["retrieval"]["top_k"] = int(os.getenv("SEMANTISCAN_RETRIEVAL_TOP_K", config_data["retrieval"]["top_k"]))


    # 4. Apply CLI overrides (highest precedence)
    if db_path_override:
        config_data["database"]["path"] = db_path_override
    if embedding_model_override:
        if embedding_model_override in config_data.get("embeddings", {}).get("models", {}):
            config_data["embeddings"]["default_model"] = embedding_model_override
        else:
             logger.warning(f"Embedding model override '{embedding_model_override}' not found in configuration models. Using default.")
    if llm_provider_override: # Added Phase 4
        if llm_provider_override in config_data.get("llm", {}).get("providers", {}):
            config_data["llm"]["default_provider"] = llm_provider_override
        else:
            logger.warning(f"LLM provider override '{llm_provider_override}' not found in configuration providers. Using default.")
    if top_k_override is not None: # Added Phase 4 (check for None as 0 is valid)
        config_data["retrieval"]["top_k"] = top_k_override


    # Validate and return Pydantic model
    try:
        # Manually create nested models to handle potential validation issues during direct **kwargs expansion
        db_conf = DatabaseConfig(**config_data.get("database", {}))
        emb_conf = EmbeddingsConfig(**config_data.get("embeddings", {}))
        chk_conf = ChunkingConfig(**config_data.get("chunking", {}))
        llm_conf = LLMConfig(**config_data.get("llm", {})) # Added Phase 4
        ret_conf = RetrievalConfig(**config_data.get("retrieval", {})) # Added Phase 4/5

        app_config = AppConfig(
            database=db_conf,
            embeddings=emb_conf,
            chunking=chk_conf,
            llm=llm_conf,
            retrieval=ret_conf
        )
        logger.info("Configuration loaded and validated successfully.")
        return app_config
    except Exception as e:
        logger.error(f"Configuration validation failed: {e}", exc_info=True)
        raise ValueError(f"Invalid configuration: {e}")
