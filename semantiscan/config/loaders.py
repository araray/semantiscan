# semantiscan/config/loaders.py

import os
import toml
import json # Import json for --values-file support
from pathlib import Path
from typing import Optional, Dict, Any, List, Tuple, Literal # Added Literal
from dotenv import load_dotenv
import logging
from copy import deepcopy
from pydantic import ValidationError
import cpuinfo # Import cpuinfo to get CPU count

# Import the Pydantic models and helper function
from semantiscan.config.models import (
    AppConfig, DatabaseConfig, EmbeddingsConfig, ChunkingConfig,
    LLMConfig, RetrievalConfig, LoggingConfig, DiscoveryConfig,
    MetadataStoreConfig, IngestionConfig, get_default_worker_count
)

logger = logging.getLogger(__name__)

# Default configuration values (Updated)
DEFAULT_CONFIG: Dict[str, Any] = {
    "database": {
        "type": "chromadb",
        "path": "./semantiscan_db",
        "collection_name": "codebase_default",
    },
    "metadata_store": {
        "enable": False,
        "type": "sqlite",
        "path": "./semantiscan_metadata.sqlite",
        "connection_string": None,
        "table_name": "chunk_metadata",
        "ingestion_log_table_name": "ingestion_log",
        "file_history_table_name": "file_history", # Added default
    },
    "embeddings": {
        "default_model": "local_minilm",
        "models": {
            "local_minilm": {
                "provider": "sentence-transformers",
                "model_name": "all-MiniLM-L6-v2",
                "device": "cpu",
                "max_request_tokens": 30000,
                "api_key_env": None,
                "base_url": None,
                "tokenizer_name": None,
                "uses_doc_query_prefixes": False,
                "query_prefix": None,
                "document_prefix": None,
            }
        },
    },
    "chunking": {
        "default_strategy": "RecursiveSplitter",
        "strategies": {
                "python_code": {"extensions": [".py", ".pyw"], "strategy_sequence": [{"grammar": "Python3", "entry_points": ["functionDef", "classDef", "decorated"], "hybrid_content": False}, {"method": "RecursiveSplitter"}]},
                "java_code": {"extensions": [".java"], "strategy_sequence": [{"grammar": "Java", "entry_points": ["classDeclaration", "methodDeclaration", "interfaceDeclaration", "enumDeclaration", "constructorDeclaration"]}, {"method": "RecursiveSplitter"}]},
                "yaml_config": {"extensions": [".yaml", ".yml"], "strategy_sequence": [{"parser": "PyYAML"}, {"method": "RecursiveSplitter"}]},
                "json_data": {"extensions": [".json"], "strategy_sequence": [{"parser": "JSON"}, {"method": "WholeFile"}]},
                "toml_config": {"extensions": [".toml"], "strategy_sequence": [{"parser": "TOML"}, {"method": "WholeFile"}]},
                "markdown_docs": {"extensions": [".md", ".mkd", ".mdx"], "strategy_sequence": [{"method": "RecursiveSplitter"}]},
                "plain_text": {"extensions": [".txt", ".rst"], "strategy_sequence": [{"method": "RecursiveSplitter"}]},
                "log_files": {"extensions": [".log", ".trace"], "strategy_sequence": [{"method": "LineSplitter"}]},
                "small_files": {"extensions": [".cfg", ".ini", ".env", ".gitignore", ".properties", ".xml", ".html", ".css", ".js"], "strategy_sequence": [{"method": "WholeFile"}]}
        },
        "parameters": {
            "RecursiveSplitter": {"chunk_size": 800, "chunk_overlap": 100},
            "LineSplitter": {"lines_per_chunk": 50},
            "SubChunker": {"chunk_size": 500, "chunk_overlap": 50}
        },
    },
    "ingestion": {
        "git": {
            "default_ref": "HEAD",
            "commit_message_filter_regex": [],
            "enable_commit_llm_analysis": False,
            "commit_llm_provider_key": None,
            "ingestion_mode": "snapshot", # Default remains snapshot
            "historical_start_ref": None,
        },
        "embedding_workers": get_default_worker_count(), # Added default worker count
    },
    "llm": {
        "default_provider": "ollama_llama3",
        "providers": {
            "ollama_llama3": {
                "provider": "ollama",
                "model_name": "llama3:8b",
                "base_url": "http://localhost:11434",
                "parameters": {"temperature": 0.5, "num_ctx": 4096},
                "context_buffer": 250,
                "api_key_env": None,
                "tokenizer_name": None,
                "max_context_tokens": None,
            }
        },
        "prompt_template_path": None,
        "enable_query_rewriting": False,
        "query_rewrite_provider_key": None,
        "show_sources_in_text": True,
    },
    "retrieval": {
        "top_k": 10,
        "enable_hybrid_search": False,
        "bm25_k1": 1.5,
        "bm25_b": 0.75,
        "enrich_with_external_metadata": False,
    },
    "logging": {
        "log_level_console": "INFO",
        "log_file_enabled": True,
        "log_directory": "./semantiscan_logs",
        "log_filename_template": "semantiscan_run_{timestamp:%Y%m%d_%H%M%S}.log",
        "log_level_file": "DEBUG",
        "log_format": "%(asctime)s [%(levelname)-8s] %(name)-30s - %(message)s (%(filename)s:%(lineno)d)"
    },
    "discovery": {
        "use_gitignore": True,
        "excluded_dirs": ['__pycache__', 'node_modules', 'build', 'dist', 'venv', '.venv', '.git'],
        "excluded_files": []
    }
}


# merge_configs function (unchanged)
def merge_configs(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    """
    Recursively merge override dictionary into base dictionary.
    Handles nested dictionaries correctly.
    """
    merged = deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and key in merged and isinstance(merged[key], dict):
            merged[key] = merge_configs(merged[key], value)
        elif isinstance(value, list) and key in merged and isinstance(merged[key], list):
             merged[key] = value # Override lists entirely
        else:
            merged[key] = value
    return merged

# --- Updated Function Signature (added embedding_workers_override) ---
def load_config(
    config_path: Optional[str] = None,
    # CLI Overrides
    db_path_override: Optional[str] = None,
    db_collection_name_override: Optional[str] = None,
    metadata_store_enable_override: Optional[bool] = None,
    metadata_store_path_override: Optional[str] = None,
    metadata_store_table_name_override: Optional[str] = None,
    metadata_store_log_table_name_override: Optional[str] = None,
    metadata_store_file_history_table_name_override: Optional[str] = None, # Added override
    embedding_model_override: Optional[str] = None,
    llm_provider_override: Optional[str] = None,
    prompt_template_path_override: Optional[str] = None,
    top_k_override: Optional[int] = None,
    hybrid_search_override: Optional[bool] = None,
    enrich_metadata_override: Optional[bool] = None,
    bm25_k1_override: Optional[float] = None,
    bm25_b_override: Optional[float] = None,
    rewrite_query_override: Optional[bool] = None,
    show_sources_override: Optional[bool] = None,
    log_dir_override: Optional[str] = None,
    log_filename_override: Optional[str] = None,
    log_level_file_override: Optional[str] = None,
    log_format_override: Optional[str] = None,
    log_file_enabled_override: Optional[bool] = None,
    use_gitignore_override: Optional[bool] = None,
    # --- Git Ingestion Overrides ---
    ingestion_mode_override: Optional[Literal['snapshot', 'historical', 'historical_delta', 'incremental']] = None, # Updated Literal
    historical_start_ref_override: Optional[str] = None,
    embedding_workers_override: Optional[int] = None # Added override
    # --- End Git Ingestion Overrides ---
) -> Tuple[AppConfig, Optional[Path]]: # Return AppConfig and Path (or None)
    """
    Loads configuration from multiple sources with precedence:
    1. Default values
    2. Config file (TOML)
    3. Environment variables
    4. CLI arguments (passed as overrides)

    Returns:
        A tuple containing the validated AppConfig object and the Path
        of the configuration file loaded (or None if no file was loaded).
    """
    # 1. Start with defaults
    config_data = deepcopy(DEFAULT_CONFIG)
    loaded_config_file_path: Optional[Path] = None

    # 2. Load from config file (Unchanged)
    loaded_from_file = False
    if config_path:
        file_path = Path(config_path).resolve()
        if file_path.exists():
            try:
                file_config = toml.load(file_path)
                config_data = merge_configs(config_data, file_config)
                loaded_from_file = True
                loaded_config_file_path = file_path
                logger.info(f"Loaded configuration from specified file: {file_path}")
            except Exception as e:
                logger.warning(f"Could not load or parse config file {file_path}: {e}")
        else:
            logger.warning(f"Specified config file not found: {config_path}")
    else:
        cwd = Path.cwd()
        home_config_dir = Path.home() / ".config" / "semantiscan"
        default_paths = [
            cwd / "semantiscan.toml",
            cwd / "config.toml",
            home_config_dir / "config.toml"
        ]
        for path in default_paths:
            resolved_path = path.resolve()
            if resolved_path.exists():
                try:
                    file_config = toml.load(resolved_path)
                    config_data = merge_configs(config_data, file_config)
                    loaded_from_file = True
                    loaded_config_file_path = resolved_path
                    logger.info(f"Loaded configuration from default location: {resolved_path}")
                    break
                except Exception as e:
                    logger.warning(f"Could not load or parse config file {resolved_path}: {e}")

    if not loaded_from_file:
            logger.info("No config file loaded, using defaults and environment variables.")


    # 3. Load from environment variables (add new ones)
    load_dotenv()
    def get_env_var(var_name: str, default: Any, cast_type: type = str) -> Any:
        value = os.getenv(var_name)
        if value is None: return default
        try:
            if cast_type == bool: return value.lower() in ['true', '1', 'yes', 'y']
            elif cast_type == int: return int(value)
            elif cast_type == float: return float(value)
            elif cast_type == list: return [item.strip() for item in value.split(',') if item.strip()]
            # --- Handle Literal type for ingestion_mode ---
            elif cast_type == Literal['snapshot', 'historical', 'historical_delta', 'incremental']: # Updated Literal
                valid_modes = {'snapshot', 'historical', 'historical_delta', 'incremental'}
                if value.lower() in valid_modes:
                    return value.lower()
                else:
                    logger.warning(f"Invalid value '{value}' for environment variable {var_name}. Expected one of {valid_modes}. Using default.")
                    return default
            # --- End Literal handling ---
            else: return cast_type(value)
        except ValueError as e:
            logger.warning(f"Could not cast environment variable {var_name}='{value}' to {cast_type}. Using default. Error: {e}")
            return default

    # Ensure top-level keys exist before accessing subkeys
    config_data.setdefault("database", {})
    config_data.setdefault("metadata_store", {})
    config_data.setdefault("embeddings", {})
    config_data.setdefault("llm", {})
    config_data.setdefault("retrieval", {})
    config_data.setdefault("logging", {})
    config_data.setdefault("discovery", {})
    config_data.setdefault("ingestion", {}).setdefault("git", {})

    # Load existing env vars (unchanged)
    config_data["database"]["path"] = get_env_var("SEMANTISCAN_DATABASE_PATH", config_data["database"].get("path"))
    config_data["database"]["collection_name"] = get_env_var("SEMANTISCAN_DB_COLLECTION_NAME", config_data["database"].get("collection_name"))
    config_data["embeddings"]["default_model"] = get_env_var("SEMANTISCAN_EMBEDDING_MODEL", config_data["embeddings"].get("default_model"))
    config_data["llm"]["default_provider"] = get_env_var("SEMANTISCAN_LLM_PROVIDER", config_data["llm"].get("default_provider"))
    config_data["llm"]["prompt_template_path"] = get_env_var("SEMANTISCAN_PROMPT_TEMPLATE_PATH", config_data["llm"].get("prompt_template_path"))
    config_data["retrieval"]["top_k"] = get_env_var("SEMANTISCAN_RETRIEVAL_TOP_K", config_data["retrieval"].get("top_k"), int)
    config_data["retrieval"]["enable_hybrid_search"] = get_env_var("SEMANTISCAN_ENABLE_HYBRID_SEARCH", config_data["retrieval"].get("enable_hybrid_search"), bool)
    config_data["retrieval"]["bm25_k1"] = get_env_var("SEMANTISCAN_BM25_K1", config_data["retrieval"].get("bm25_k1"), float)
    config_data["retrieval"]["bm25_b"] = get_env_var("SEMANTISCAN_BM25_B", config_data["retrieval"].get("bm25_b"), float)
    config_data["logging"]["log_file_enabled"] = get_env_var("SEMANTISCAN_LOG_FILE_ENABLED", config_data["logging"].get("log_file_enabled"), bool)
    config_data["logging"]["log_directory"] = get_env_var("SEMANTISCAN_LOG_DIRECTORY", config_data["logging"].get("log_directory"))
    config_data["logging"]["log_filename_template"] = get_env_var("SEMANTISCAN_LOG_FILENAME_TEMPLATE", config_data["logging"].get("log_filename_template"))
    config_data["logging"]["log_level_file"] = get_env_var("SEMANTISCAN_LOG_LEVEL_FILE", config_data["logging"].get("log_level_file", "DEBUG")).upper()
    config_data["logging"]["log_format"] = get_env_var("SEMANTISCAN_LOG_FORMAT", config_data["logging"].get("log_format"))
    config_data["discovery"]["use_gitignore"] = get_env_var("SEMANTISCAN_USE_GITIGNORE", config_data["discovery"].get("use_gitignore"), bool)
    default_excluded_dirs = DEFAULT_CONFIG.get("discovery", {}).get("excluded_dirs", [])
    config_data["discovery"]["excluded_dirs"] = get_env_var("SEMANTISCAN_EXCLUDED_DIRS", config_data["discovery"].get("excluded_dirs", default_excluded_dirs), list)
    default_excluded_files = DEFAULT_CONFIG.get("discovery", {}).get("excluded_files", [])
    config_data["discovery"]["excluded_files"] = get_env_var("SEMANTISCAN_EXCLUDED_FILES", config_data["discovery"].get("excluded_files", default_excluded_files), list)
    config_data["metadata_store"]["enable"] = get_env_var("SEMANTISCAN_METADATA_ENABLE", config_data["metadata_store"].get("enable"), bool)
    config_data["metadata_store"]["path"] = get_env_var("SEMANTISCAN_METADATA_PATH", config_data["metadata_store"].get("path"))
    config_data["metadata_store"]["table_name"] = get_env_var("SEMANTISCAN_METADATA_TABLE_NAME", config_data["metadata_store"].get("table_name"))
    config_data["retrieval"]["enrich_with_external_metadata"] = get_env_var("SEMANTISCAN_RETRIEVAL_ENRICH", config_data["retrieval"].get("enrich_with_external_metadata"), bool)
    config_data["ingestion"]["git"]["default_ref"] = get_env_var("SEMANTISCAN_GIT_DEFAULT_REF", config_data["ingestion"]["git"].get("default_ref"))
    config_data["llm"]["enable_query_rewriting"] = get_env_var("SEMANTISCAN_ENABLE_QUERY_REWRITING", config_data["llm"].get("enable_query_rewriting"), bool)
    config_data["llm"]["query_rewrite_provider_key"] = get_env_var("SEMANTISCAN_QUERY_REWRITE_PROVIDER", config_data["llm"].get("query_rewrite_provider_key"))
    config_data["llm"]["show_sources_in_text"] = get_env_var("SEMANTISCAN_SHOW_SOURCES", config_data["llm"].get("show_sources_in_text"), bool)

    # Load NEW env vars
    config_data["metadata_store"]["ingestion_log_table_name"] = get_env_var(
        "SEMANTISCAN_METADATA_LOG_TABLE_NAME",
        config_data["metadata_store"].get("ingestion_log_table_name")
    )
    config_data["metadata_store"]["file_history_table_name"] = get_env_var( # Added env var
        "SEMANTISCAN_METADATA_FILE_HISTORY_TABLE_NAME",
        config_data["metadata_store"].get("file_history_table_name")
    )
    config_data["ingestion"]["git"]["ingestion_mode"] = get_env_var(
        "SEMANTISCAN_GIT_INGESTION_MODE",
        config_data["ingestion"]["git"].get("ingestion_mode"),
        cast_type=Literal['snapshot', 'historical', 'historical_delta', 'incremental'] # Updated Literal
    )
    config_data["ingestion"]["git"]["historical_start_ref"] = get_env_var(
        "SEMANTISCAN_GIT_HISTORICAL_START_REF",
        config_data["ingestion"]["git"].get("historical_start_ref")
    )
    config_data["ingestion"]["embedding_workers"] = get_env_var( # Added env var
        "SEMANTISCAN_INGESTION_EMBEDDING_WORKERS",
        config_data["ingestion"].get("embedding_workers"),
        cast_type=int
    )


    # 4. Apply CLI overrides
    if db_path_override is not None: config_data["database"]["path"] = db_path_override
    if db_collection_name_override is not None: config_data["database"]["collection_name"] = db_collection_name_override
    if metadata_store_enable_override is not None: config_data["metadata_store"]["enable"] = metadata_store_enable_override
    if metadata_store_path_override is not None: config_data["metadata_store"]["path"] = metadata_store_path_override
    if metadata_store_table_name_override is not None: config_data["metadata_store"]["table_name"] = metadata_store_table_name_override
    if metadata_store_log_table_name_override is not None: config_data["metadata_store"]["ingestion_log_table_name"] = metadata_store_log_table_name_override
    if metadata_store_file_history_table_name_override is not None: config_data["metadata_store"]["file_history_table_name"] = metadata_store_file_history_table_name_override # Apply override
    if embedding_model_override is not None: config_data["embeddings"]["default_model"] = embedding_model_override
    if llm_provider_override is not None: config_data["llm"]["default_provider"] = llm_provider_override
    if prompt_template_path_override is not None: config_data["llm"]["prompt_template_path"] = prompt_template_path_override
    if top_k_override is not None: config_data["retrieval"]["top_k"] = top_k_override
    if hybrid_search_override is not None: config_data["retrieval"]["enable_hybrid_search"] = hybrid_search_override
    if enrich_metadata_override is not None: config_data["retrieval"]["enrich_with_external_metadata"] = enrich_metadata_override
    if bm25_k1_override is not None: config_data["retrieval"]["bm25_k1"] = bm25_k1_override
    if bm25_b_override is not None: config_data["retrieval"]["bm25_b"] = bm25_b_override
    if rewrite_query_override is not None: config_data["llm"]["enable_query_rewriting"] = rewrite_query_override
    if show_sources_override is not None: config_data["llm"]["show_sources_in_text"] = show_sources_override
    if log_dir_override is not None: config_data["logging"]["log_directory"] = log_dir_override
    if log_filename_override is not None: config_data["logging"]["log_filename_template"] = log_filename_override
    if log_level_file_override is not None: config_data["logging"]["log_level_file"] = log_level_file_override.upper()
    if log_format_override is not None: config_data["logging"]["log_format"] = log_format_override
    if log_file_enabled_override is not None: config_data["logging"]["log_file_enabled"] = log_file_enabled_override
    if use_gitignore_override is not None: config_data["discovery"]["use_gitignore"] = use_gitignore_override
    # --- Apply Git Ingestion Overrides ---
    if ingestion_mode_override is not None: config_data["ingestion"]["git"]["ingestion_mode"] = ingestion_mode_override
    if historical_start_ref_override is not None: config_data["ingestion"]["git"]["historical_start_ref"] = historical_start_ref_override
    if embedding_workers_override is not None: config_data["ingestion"]["embedding_workers"] = embedding_workers_override # Apply override
    # --- End Apply Git Ingestion Overrides ---


    # 5. Validate and return Pydantic model and loaded path
    try:
        # Ensure nested dicts exist before validation (redundant due to setdefault above, but safe)
        config_data.setdefault("ingestion", {}).setdefault("git", {})
        config_data.setdefault("llm", {})
        config_data.setdefault("metadata_store", {})

        app_config = AppConfig(**config_data)
        logger.info("Configuration loaded and validated successfully.")
        # Log effective settings... (unchanged)
        logger.info(f"Effective Vector DB Collection: {app_config.database.collection_name}")
        logger.info(f"External Metadata Store Enabled: {app_config.metadata_store.enable}")
        if app_config.metadata_store.enable:
             logger.info(f"Metadata Store Type: {app_config.metadata_store.type}, Path/Conn: {app_config.metadata_store.path or app_config.metadata_store.connection_string}, Table: {app_config.metadata_store.table_name}, Log Table: {app_config.metadata_store.ingestion_log_table_name}, History Table: {app_config.metadata_store.file_history_table_name}") # Log new table name
        logger.info(f"Retrieval Metadata Enrichment Enabled: {app_config.retrieval.enrich_with_external_metadata}")
        logger.info(f"Query Rewriting Enabled: {app_config.llm.enable_query_rewriting}")
        logger.info(f"Show Sources in Text Output: {app_config.llm.show_sources_in_text}")
        logger.info(f"Effective Prompt Template Path: {app_config.llm.prompt_template_path}")
        logger.info(f"Effective Git Ingestion Mode: {app_config.ingestion.git.ingestion_mode}") # Log effective mode
        logger.info(f"Effective Embedding Workers: {app_config.ingestion.embedding_workers}") # Log effective worker count

        return app_config, loaded_config_file_path

    except ValidationError as e:
        # (Error handling remains the same)
        error_details = e.errors()
        error_messages = []
        is_default_provider_error = False
        is_llm_analysis_provider_error = False
        is_enrichment_error = False
        is_rewrite_provider_error = False
        is_historical_mode_error = False # Added flag

        for error in error_details:
            loc_str = ".".join(map(str, error['loc'])) if error['loc'] else "Config Root"
            msg = error['msg']
            error_messages.append(f"  - Location: {loc_str}, Message: {msg}")

            if error['loc'] == ('llm', 'providers') and 'default_provider' in msg.lower():
                 is_default_provider_error = True
            if "provider key" in msg and "commit analysis" in msg:
                 is_llm_analysis_provider_error = True
            if "Cannot enable 'enrich_with_external_metadata'" in msg:
                 is_enrichment_error = True
            if "provider key" in msg and "query rewriting" in msg:
                 is_rewrite_provider_error = True
            # --- Check for historical mode error ---
            if "requires the external metadata store" in msg and "ingestion mode" in msg:
                 is_historical_mode_error = True
            # --- End check ---

        full_error_message = f"Configuration validation failed:\n" + "\n".join(error_messages)
        logger.critical(full_error_message)

        # --- Updated error reporting ---
        if is_default_provider_error:
             default_llm = config_data.get("llm", {}).get("default_provider", "N/A")
             defined_llms = list(config_data.get("llm", {}).get("providers", {}).keys())
             raise ValueError(f"Configuration Error: The default LLM provider '{default_llm}' is not defined "
                              f"in the [llm.providers] section. Available providers: {defined_llms}. "
                              f"Check config file, SEMANTISCAN_LLM_PROVIDER, or --llm-provider.")
        elif is_llm_analysis_provider_error:
              analysis_key = config_data.get("ingestion", {}).get("git", {}).get("commit_llm_provider_key", "N/A")
              defined_llms = list(config_data.get("llm", {}).get("providers", {}).keys())
              raise ValueError(f"Configuration Error: The LLM provider '{analysis_key}' specified for commit analysis "
                               f"(ingestion.git.commit_llm_provider_key) is not defined in [llm.providers]. Available: {defined_llms}.")
        elif is_enrichment_error:
              raise ValueError("Configuration Error: Cannot enable 'enrich_with_external_metadata' in [retrieval] "
                               "because the [metadata_store] is not enabled. Please set metadata_store.enable = true.")
        elif is_rewrite_provider_error:
              rewrite_key = config_data.get("llm", {}).get("query_rewrite_provider_key", "N/A")
              defined_llms = list(config_data.get("llm", {}).get("providers", {}).keys())
              raise ValueError(f"Configuration Error: The LLM provider '{rewrite_key}' specified for query rewriting "
                               f"(llm.query_rewrite_provider_key) is not defined in [llm.providers]. Available: {defined_llms}.")
        elif is_historical_mode_error:
             mode = config_data.get("ingestion", {}).get("git", {}).get("ingestion_mode", "N/A")
             raise ValueError(f"Configuration Error: Ingestion mode '{mode}' requires the external metadata store "
                              f"to be enabled (metadata_store.enable = true). Check config file or SEMANTISCAN_METADATA_ENABLE.")
        else:
             raise ValueError(f"Invalid configuration found. Please check the details below and your settings:\n" + "\n".join(error_messages))
        # --- End updated error reporting ---

    except Exception as e:
        logger.error(f"Unexpected error during configuration processing: {e}", exc_info=True)
        raise ValueError(f"Failed to process configuration: {e}")

# --- Helper Function --- (Unchanged)
def load_values_file(file_path: Path) -> Dict[str, str]:
    """Loads key-value pairs from a TOML or JSON file."""
    values = {}
    if not file_path.is_file():
        logger.error(f"Values file not found: {file_path}")
        raise FileNotFoundError(f"Values file not found: {file_path}")

    try:
        if file_path.suffix.lower() == ".toml":
            values = toml.load(file_path)
        elif file_path.suffix.lower() == ".json":
            with open(file_path, 'r', encoding='utf-8') as f:
                values = json.load(f)
        else:
            logger.error(f"Unsupported file type for --values-file: {file_path.suffix}. Use .toml or .json.")
            raise ValueError(f"Unsupported values file type: {file_path.suffix}")

        # Ensure all values are strings for simplicity in template rendering
        return {str(k): str(v) for k, v in values.items()}

    except Exception as e:
        logger.error(f"Error loading values file {file_path}: {e}", exc_info=True)
        raise ValueError(f"Error loading values file {file_path}: {e}") from e
