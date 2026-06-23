# semantiscan/config/loader.py
"""Configuration for semantiscan — delegates to confy.

semantiscan no longer has its own config loading pipeline.
All config loading is handled by confy (via llmcore).  This module
provides:

1. ``DEFAULT_CONFIG`` — built-in defaults (used as ``app_defaults`` in confy)
2. ``validate_config()`` — domain-specific validation
3. ``get_app_defaults()`` — returns defaults for confy registration
4. ``get_default_config()`` — returns a deep copy of ``DEFAULT_CONFIG``
5. ``load_config()`` — **DEPRECATED** backward-compat shim
6. ``find_config_file()`` — lightweight config file discovery (for CLI diagnostics)

Migration guide::

    # BEFORE (own loader):
    from semantiscan.config.loader import load_config
    config = load_config(config_file="my.toml", overrides={...})

    # AFTER (via confy):
    from confy.loader import Config
    from semantiscan.config.loader import DEFAULT_CONFIG
    cfg = Config(
        app_defaults={"semantiscan": DEFAULT_CONFIG},
        file_paths=[("my.toml", "semantiscan")],
        app_prefixes={"semantiscan": "SEMANTISCAN"},
    )
    config = cfg.app("semantiscan").as_dict()
"""

from __future__ import annotations

import logging
import os
import warnings
from copy import deepcopy
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


# =============================================================================
# DEFAULT CONFIGURATION — PRESERVED UNCHANGED
# =============================================================================

DEFAULT_CONFIG: dict[str, Any] = {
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
        "hybrid_search": False,  # Use hybrid (vector + keyword) search
        "bm25_weight": 0.3,  # Weight for BM25 in hybrid search
        "vector_weight": 0.7,  # Weight for vector similarity
        "context_window": 2,  # Number of surrounding chunks to include
        "enrich_with_external_metadata": False,  # Enrich results with metadata store
        # Strategy tuning (IP-AUDIT-0017: read by cli/context.py via _cfg())
        "strategy": "dense",  # dense | sparse | hybrid | hyde | multi_query
        "hybrid_dense_weight": 0.5,  # Weight for dense (vector) in hybrid [0.0–1.0]
        "hyde_num_hypothetical_docs": 1,  # HyDE: number of hypothetical documents
        "multiquery_num_queries": 3,  # Multi-query: number of reformulated queries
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
        "enable_query_rewriting": False,  # Enable LLM-based query rewriting
        "query_rewrite_provider_key": None,  # LLM provider key for query rewriting
        "prompt_template_path": None,  # Path to custom prompt template file (.toml)
        "context_buffer": 200,  # Safety buffer (tokens) reserved for LLM response
        "max_context_tokens": 0,  # Max tokens for assembled context (0 = no limit)
    },
    # Logging configuration
    # Keys align with LoggingConfig Pydantic model fields.
    "logging": {
        "level": "INFO",  # Legacy alias (kept for backward compat)
        "format": "%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        "file": None,  # Legacy alias (kept for backward compat)
        # Pydantic-aligned keys (IP-AUDIT-0002):
        "log_level_console": "INFO",
        "log_file_enabled": False,
        "log_directory": "./semantiscan_logs",
        "log_filename_template": "semantiscan_{timestamp:%Y%m%d_%H%M%S}.log",
        "log_level_file": "DEBUG",
        "log_format": "%(asctime)s [%(levelname)-8s] %(name)-30s - %(message)s (%(filename)s:%(lineno)d)",
    },
    # Cache configuration
    "cache": {
        "enabled": True,  # Enable caching
        "directory": "~/.cache/semantiscan",  # Cache directory
        "max_size_mb": 500,  # Maximum cache size
        "ttl_hours": 168,  # Cache TTL (1 week)
        # Granular cache controls (IP-AUDIT-0017: read by cli/context.py via _cfg())
        "embedding_cache_enabled": False,  # Enable dedicated embedding cache
        "embedding_cache_path": "",  # Embedding cache SQLite path
        "embedding_cache_max_entries": 100000,  # Max entries in embedding cache
        "query_cache_enabled": False,  # Enable query result cache
        "query_cache_ttl_seconds": 300,  # Query cache TTL in seconds
        "query_cache_max_entries": 256,  # Max cached queries
    },
    # Metadata store configuration (Phase 2)
    "metadata_store": {
        "enable": False,  # Enable external metadata store
        "path": None,  # Canonical SQLite path (IP-AUDIT-0017: read by context.py)
        "db_path": None,  # Legacy alias for 'path' (backward compat)
        "ingestion_log_table_name": "ingestion_log",  # Table for ingestion logs
    },
    # Output display settings (IP-AUDIT-0017: read by cli/context.py)
    "output": {
        "show_sources": True,  # Show source chunk references in answers
    },
    # Ingestion pipeline configuration (Phases 1-3)
    "ingestion": {
        "git": {
            "enabled": True,  # Enable git-aware ingestion
            "default_ref": "HEAD",  # Default git reference
            "ingestion_mode": "snapshot",  # snapshot|historical|historical_delta|incremental
            "historical_start_ref": None,  # Start git ref for historical modes
            "enable_commit_analysis": False,  # Enable commit metadata tracking
            "enable_commit_llm_analysis": False,  # Enable LLM-based commit analysis
            "commit_llm_provider_key": None,  # LLM provider for commit analysis
            "commit_llm_prompt_template": None,  # Custom prompt template for commit analysis
        },
    },
    # MetaStore v2 configuration (Phase 7+)
    # Controls the knowledge-graph metadata backend used for entity/fact/edge
    # storage and graph-enhanced retrieval.
    "metastore": {
        "enabled": True,  # Master switch for MetaStore v2
        "backend": "sqlite",  # sqlite | postgres
        "sqlite_path": "~/.llmcore/metastore.db",  # SQLite DB path
        "postgres_url": None,  # PostgreSQL connection URL
        "emit_events": True,  # Emit events to meta_events table
        "auto_pid": True,  # Auto-compute persistent identifiers
    },
    # Knowledge graph configuration (§8.13, Phase 9 hooks)
    # Controls graph-enhanced retrieval features.  Graph is opt-in
    # (disabled by default).  When enabled, default backend is metadata_store.
    "graph": {
        "enabled": False,  # Enable graph-enhanced retrieval
        "backend": "metadata_store",  # metadata_store | arangodb
        "arangodb_url": "",  # ArangoDB server URL (required if backend='arangodb')
        "arangodb_database": "semantiscan",  # ArangoDB database name
        # Graph traversal parameters (§8.13)
        "traversal": {
            "max_depth": 2,  # Maximum traversal depth
            "expansion_limit": 50,  # Maximum nodes expanded per traversal
            "min_confidence": 0.0,  # Minimum edge confidence to traverse
        },
        # Community detection (§8.13)
        "communities": {
            "enabled": False,  # Enable community detection
            "algorithm": "leiden",  # leiden | louvain
            "resolution": 1.0,  # Resolution parameter for community detection
            "min_community_size": 3,  # Minimum nodes per community
            "summarize": True,  # Generate community summaries
            "summary_provider_key": "",  # LLM provider for summaries
            "refresh_interval_hours": 168,  # Re-detect communities every N hours
        },
        # Graph sync enricher (§8.13)
        "sync": {
            "mode": "event_driven",  # event_driven | polling
            "poll_interval_seconds": 5.0,  # Poll interval if mode=polling
            "max_batch_size": 100,  # Max edges per sync batch
            "max_lag_events": 1000,  # Max event lag before forced sync
        },
        # Graph expansion for retrieval (§74.3)
        "expansion": {
            "max_seed_chunks": 5,  # Maximum seed results to graph-expand
            "expansion_rounds": 1,  # Bounded graph expansion frontier rounds
            "max_depth": 2,  # Graph traversal depth per seed chunk
            "max_graph_results": 10,  # Cap on graph-expanded results
            "edge_types": ["DEFINES", "CALLS", "IMPORTS", "CONTAINS"],
            "direction": "both",  # outgoing | incoming | both
            "graph_score_decay": 0.7,  # Score multiplier per hop
            "min_confidence": 0.5,  # Minimum edge confidence threshold
            "rule_filters": [],  # Optional post-traversal neighbor filters
        },
    },
    # Cognitive memory configuration (§8.12, Phase 7C)
    # Controls the four-tier memory system: working → core → episodic → semantic.
    "memory": {
        "enabled": False,  # Master switch for cognitive memory
        "working_memory_size": 50,  # Max items in working memory
        "importance_threshold": 0.3,  # Min importance score to persist
        "decay_rate": 0.01,  # Temporal decay rate for memory items
        "consolidation_interval": 86400,  # Seconds between consolidation sweeps
        "collection_prefix": "mem_",  # Vector collection prefix for memory tiers
        "default_tenant": "default",  # Default tenant for memory operations
        "default_workspace": "default",  # Default workspace
    },
    # MCP server configuration (§8.14, Phase 8)
    # Controls the Model Context Protocol server for agent integration.
    "mcp": {
        "enabled": False,  # Enable MCP server
        "transport": "stdio",  # stdio | sse
        "port": 8765,  # SSE transport bind port
        "name": "semantiscan",  # Server name in MCP handshake
        "version": "1.0.0",  # Server version reported in handshake
        "max_results_per_tool": 20,  # Default pagination limit
        "enable_memory_tools": True,  # Expose memory tools
    },
    # Evaluation and benchmarking configuration (§8.15, Phase 5)
    "evaluation": {
        "enabled": True,  # Enable evaluation subsystem
        "collection": "default",  # Collection to evaluate
        "run_benchmarks": True,  # Include IR benchmarks
        "run_ragas": True,  # Include RAGAS evaluation
        "run_chunk_quality": True,  # Include chunk quality assessment
        "chunk_sample_size": 50,  # Number of chunks to sample
        "chunk_quality_min": 0.4,  # Minimum chunk quality score
        "ragas_faithfulness_min": 0.5,  # RAGAS faithfulness threshold
        "ragas_relevance_min": 0.5,  # RAGAS relevance threshold
    },
    # Observability configuration (§188.8, Phase 9A)
    "observability": {
        "otel_export_enabled": False,  # Enable OpenTelemetry export (deferred)
        "metrics_enabled": True,  # Enable internal metrics collection
    },
    # Enrichment pipeline configuration (§70.5, Phase 10)
    "enrichment": {
        "enabled": True,  # Enable enrichment framework
        "poll_interval_seconds": 5.0,  # Background polling interval
        "batch_size": 50,  # Entities per enrichment batch
        "max_retries": 3,  # Retries per enrichment item
        "retry_delay_seconds": 1.0,  # Delay between retries
        "skip_on_persistent_failure": True,  # Skip items that persistently fail
        "concurrent_enrichers": 4,  # Number of concurrent enricher workers
        "checkpoint_interval": 10,  # Checkpoint enrichment progress every N items
        "llm_provider_key": None,  # LLM provider for LLM-based enrichers
        "llm_model": None,  # LLM model for LLM-based enrichers
    },
    # SOTA retrieval pipeline configuration (§40.3, Phase 13)
    "sota": {
        "enabled": False,  # Feature flag for SOTA pipeline (§195.2)
        "base_strategy": "hybrid",  # Base retrieval strategy
        "initial_k_multiplier": 3,  # Fetch K*multiplier, then filter
        "temporal_enabled": True,  # Enable T-axis temporal filtering
        "auth_enabled": True,  # Enable A-axis auth filtering
        "auth_fail_closed": False,  # Fail-closed on ACL errors (strict security)
        "rerank": False,  # Enable post-SOTA reranking
        "rerank_model": None,  # Reranker model name
    },
    # Rich document ingestion configuration (Part XVII, Phase 0)
    # Controls the multimodal document ingestor for HTML, PDF, EPUB, DJVU.
    "document": {
        "enabled": True,  # Master switch for rich document ingestion
        # -- Blob store -------------------------------------------------
        "blob_store": "local",  # "local" | "s3"
        "blob_store_path": "~/.local/share/semantiscan/blobs",
        # "blob_store_bucket": "",      # S3 bucket (when blob_store="s3")
        # "blob_store_prefix": "semantiscan/",  # S3 prefix
        # -- OCR --------------------------------------------------------
        "ocr": {
            "enabled": True,
            "engine": "tesseract",  # tesseract | easyocr | paddleocr | doctr
            "tesseract_languages": "eng+por+spa+deu+fra+chi_sim+rus",
            "fallback_engine": "",  # secondary engine if primary fails
            "min_text_density": 50,  # chars/page below which OCR is triggered
            "confidence_threshold": 0.3,  # below this → low-confidence
        },
        # -- VLM (Vision-Language Model) --------------------------------
        "vlm": {
            "enabled": False,
            "provider": "llmcore",  # llmcore | local | api
            "model": "",  # e.g. "qwen2.5-vl-7b"
            "device": "cpu",  # cpu | cuda | mps
        },
        # -- Formula extraction -----------------------------------------
        "formulas": {
            "enabled": False,
            "engine": "pix2tex",  # pix2tex | unimernet | pix2text | vlm
        },
        # -- Table extraction -------------------------------------------
        "tables": {
            "enabled": False,
            "engine": "pdfplumber",  # pdfplumber | camelot | table_transformer | vlm
        },
        # -- Chart linearization ----------------------------------------
        "charts": {
            "enabled": False,
            "engine": "vlm",  # deplot | vlm
        },
        # -- Chemistry extraction ---------------------------------------
        "chemistry": {
            "enabled": False,
            "engine": "decimer",  # decimer | chemvlm | osra
        },
        # -- Vision captioning ------------------------------------------
        "vision": {
            "enabled": False,
            "model": "blip2",  # blip2 | florence2 | vlm
            "device": "cpu",
        },
        # -- Language detection -----------------------------------------
        "language": {
            "enabled": True,
            "model": "fasttext",  # fasttext | cld3 | glotlid
        },
        # -- Chunking ---------------------------------------------------
        "chunking": {
            "strategy": "auto",  # auto | hierarchical_latex | semantic_cluster | stanza_aware | entity_centric | joint_context
            "max_chunk_tokens": 1000,
            "min_chunk_tokens": 50,
            "overlap_tokens": 50,
            "preserve_equations": True,
            "preserve_tables": True,
            "preserve_stanzas": True,
        },
        # -- Web enrichment ---------------------------------------------
        "enrichment": {
            "allow_internet_access": False,  # MASTER KILL SWITCH
            "cache_ttl_hours": 720,  # 30 days
            "max_requests_per_minute": 10,
            "crossref": {"enabled": True, "email": ""},
            "openalex": {"enabled": True},
            "openlibrary": {"enabled": True},
            "arxiv": {"enabled": True},
            "ncbi": {"enabled": False, "api_key": ""},
            "wikidata": {"enabled": False},
            "orcid": {"enabled": False},
            "ror": {"enabled": False},
        },
        # -- Image embeddings (optional multimodal) ---------------------
        "image_embeddings": {
            "enabled": False,
            "model": "clip-vit-l-14",  # clip-vit-l-14 | siglip
            "collection_suffix": "_images",
        },
        # -- PDF-specific -----------------------------------------------
        "pdf": {
            "layout_engine": "pymupdf",  # pymupdf | docling | mineru | marker
            "extract_outline": True,
            "suppress_headers_footers": True,
            "multicolumn_detection": True,
        },
        # -- DJVU-specific ----------------------------------------------
        "djvu": {
            "prefer_text_layer": True,
            "rasterization_dpi": 300,
        },
        # -- HTML-specific ----------------------------------------------
        "html": {
            "fetch_remote_images": False,  # default: do NOT fetch remote assets
            "strip_scripts": True,
        },
    },
}


# =============================================================================
# PUBLIC API — NEW
# =============================================================================


def get_app_defaults() -> dict[str, Any]:
    """Return a deep copy of semantiscan's default configuration.

    Used by llmcore/confy to register semantiscan's defaults under
    the ``semantiscan`` namespace in the unified config.

    Returns:
        Deep copy of ``DEFAULT_CONFIG``.

    Example::

        from confy.loader import Config
        from semantiscan.config.loader import get_app_defaults

        cfg = Config(app_defaults={"semantiscan": get_app_defaults()})
    """
    return deepcopy(DEFAULT_CONFIG)


def get_default_config() -> dict[str, Any]:
    """Get a deep copy of the default configuration.

    Returns:
        Dict containing default configuration values.
    """
    return deepcopy(DEFAULT_CONFIG)


# =============================================================================
# CONFIG KEY ALIAS NORMALIZATION — IP-AUDIT-0017
# =============================================================================

# Bidirectional alias map: each entry is (section, key) → (section, key).
# Both directions are populated so a TOML written with either naming
# convention gets merged correctly into the runtime dict.
#
# The _runtime_ dict uses DEFAULT_CONFIG names (left side).  If a user's
# TOML uses AppConfig names (right side), normalize_config() copies the
# value under the DEFAULT_CONFIG name so that _cfg() lookups work.

_FIELD_ALIASES: list[tuple[tuple[str, str], tuple[str, str]]] = [
    # (DEFAULT_CONFIG section.key, AppConfig section.field)
    (("retrieval", "hybrid_search"), ("retrieval", "enable_hybrid_search")),
    (("retrieval", "similarity_threshold"), ("retrieval", "min_score")),
    (("retrieval", "bm25_weight"), ("retrieval", "bm25_k1")),
    (("metadata_store", "db_path"), ("metadata_store", "path")),
]

# Section-level aliases: if a user's TOML uses "database" instead of
# "storage", we copy missing keys across.
_SECTION_ALIASES: list[tuple[str, str]] = [
    ("storage", "database"),
    ("embedding", "embeddings"),
]


def normalize_config(config: dict[str, Any]) -> dict[str, Any]:
    """Normalize config key names for forward/backward compatibility.

    Handles the documented naming differences between ``DEFAULT_CONFIG``
    (dict-based, user-facing) and ``AppConfig`` (Pydantic, pipeline).
    After normalization, runtime code using either naming convention
    will find the value.

    Specifically:

    - **Field aliases**: If ``retrieval.enable_hybrid_search`` is set
      but ``retrieval.hybrid_search`` is missing, copies the value
      under the DEFAULT_CONFIG name (and vice versa).
    - **Section aliases**: If ``database`` section exists but ``storage``
      doesn't, copies it (and vice versa).

    This function is idempotent — calling it multiple times on the same
    dict has no additional effect.

    Args:
        config: Configuration dict (modified in place and returned).

    Returns:
        The same dict, normalized.

    References:
        - SEMANTISCAN_AUDIT_REPORT.md, IP-AUDIT-0017
    """
    # --- Section aliases ---
    for name_a, name_b in _SECTION_ALIASES:
        if name_a in config and name_b not in config:
            config[name_b] = config[name_a]
        elif name_b in config and name_a not in config:
            config[name_a] = config[name_b]

    # --- Field aliases ---
    for (sec_a, key_a), (sec_b, key_b) in _FIELD_ALIASES:
        _sync_field(config, sec_a, key_a, sec_b, key_b)

    return config


def _sync_field(
    config: dict[str, Any],
    sec_a: str,
    key_a: str,
    sec_b: str,
    key_b: str,
) -> None:
    """Copy a config value bidirectionally between aliased field names.

    When only one side is present, copies to the other.  When both are
    present, checks whether one still matches its DEFAULT_CONFIG default
    — if so, the non-default value wins.  If both are non-default (user
    explicitly set both), both are kept.

    Args:
        config: Configuration dict.
        sec_a: Section name for first alias.
        key_a: Key name for first alias.
        sec_b: Section name for second alias.
        key_b: Key name for second alias.
    """
    dict_a = config.get(sec_a)
    dict_b = config.get(sec_b) if sec_b != sec_a else dict_a

    if not isinstance(dict_a, dict) or not isinstance(dict_b, dict):
        return

    has_a = key_a in dict_a
    has_b = key_b in dict_b

    if has_b and not has_a:
        dict_a[key_a] = dict_b[key_b]
    elif has_a and not has_b:
        dict_b[key_b] = dict_a[key_a]
    elif has_a and has_b:
        # Both present — propagate the non-default value if one side
        # still matches its DEFAULT_CONFIG default.
        default_a = _get_default_value(sec_a, key_a)
        default_b = _get_default_value(sec_b, key_b)
        a_is_default = dict_a[key_a] == default_a
        b_is_default = dict_b[key_b] == default_b

        if b_is_default and not a_is_default:
            dict_b[key_b] = dict_a[key_a]
        elif a_is_default and not b_is_default:
            dict_a[key_a] = dict_b[key_b]
        # else: both non-default → user explicitly set both → keep both


def _get_default_value(section: str, key: str) -> Any:
    """Look up a key's default value from DEFAULT_CONFIG.

    Returns a sentinel if the key is not found (so equality checks fail
    safely, preventing accidental overwrites).
    """
    missing = object()
    sec = DEFAULT_CONFIG.get(section)
    if isinstance(sec, dict):
        return sec.get(key, missing)
    return missing


# =============================================================================
# VALIDATION — PRESERVED UNCHANGED
# =============================================================================


def validate_config(config: dict[str, Any]) -> list[str]:
    """Validate configuration values.

    Performs domain-specific validation of semantiscan configuration,
    checking value ranges, types, and cross-field constraints.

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
                errors.append(f"vector_weight must be between 0.0 and 1.0, got {vector}")
        # Strategy tuning validation (IP-AUDIT-0017)
        valid_strategies = {"dense", "sparse", "hybrid", "hyde", "multi_query"}
        strategy = r.get("strategy")
        if strategy is not None and strategy not in valid_strategies:
            errors.append(
                f"Invalid retrieval strategy: {strategy!r}. "
                f"Must be one of: {', '.join(sorted(valid_strategies))}"
            )
        hdw = r.get("hybrid_dense_weight")
        if hdw is not None and not (0.0 <= hdw <= 1.0):
            errors.append(f"hybrid_dense_weight must be between 0.0 and 1.0, got {hdw}")
        hyde_n = r.get("hyde_num_hypothetical_docs")
        if hyde_n is not None and hyde_n < 1:
            errors.append(f"hyde_num_hypothetical_docs must be >= 1, got {hyde_n}")
        mq_n = r.get("multiquery_num_queries")
        if mq_n is not None and mq_n < 1:
            errors.append(f"multiquery_num_queries must be >= 1, got {mq_n}")

    # Validate indexing
    if "indexing" in config:
        i = config["indexing"]
        if i.get("batch_size", 1) < 1:
            errors.append(f"batch_size must be >= 1, got {i.get('batch_size')}")
        if i.get("parallel_workers", 1) < 1:
            errors.append(f"parallel_workers must be >= 1, got {i.get('parallel_workers')}")
        if i.get("max_file_size_mb", 1) < 1:
            errors.append(f"max_file_size_mb must be >= 1, got {i.get('max_file_size_mb')}")

    # Validate embedding
    if "embedding" in config:
        e = config["embedding"]
        if e.get("dimensions", 1) < 1:
            errors.append(f"embedding dimensions must be >= 1, got {e.get('dimensions')}")
        if e.get("batch_size", 1) < 1:
            errors.append(f"embedding batch_size must be >= 1, got {e.get('batch_size')}")

    # Validate LLM
    if "llm" in config:
        llm = config["llm"]
        if not (0.0 <= llm.get("temperature", 0.7) <= 2.0):
            errors.append(
                f"LLM temperature must be between 0.0 and 2.0, got {llm.get('temperature')}"
            )
        if llm.get("max_tokens", 1) < 1:
            errors.append(f"LLM max_tokens must be >= 1, got {llm.get('max_tokens')}")

    # Validate cache
    if "cache" in config:
        c = config["cache"]
        if c.get("max_size_mb", 1) < 1:
            errors.append(f"cache max_size_mb must be >= 1, got {c.get('max_size_mb')}")
        if c.get("ttl_hours", 1) < 1:
            errors.append(f"cache ttl_hours must be >= 1, got {c.get('ttl_hours')}")

    return errors


# =============================================================================
# CLI UTILITY — LIGHTWEIGHT CONFIG FILE DISCOVERY
# =============================================================================


def find_config_file(
    start_dir: str | Path | None = None,
    filenames: list[str] | None = None,
) -> Path | None:
    """Find a configuration file by searching upward from *start_dir*.

    Walks the directory tree upward from *start_dir* looking for
    well-known semantiscan config filenames.

    Args:
        start_dir: Directory to start search from (default: cwd).
        filenames: List of filenames to look for.

    Returns:
        Path to found config file, or ``None`` if not found.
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
                        try:
                            import tomllib
                        except ImportError:
                            import tomli as tomllib  # type: ignore[no-redef]
                        with open(candidate, "rb") as f:
                            data = tomllib.load(f)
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


# =============================================================================
# PATH EXPANSION UTILITY — INTERNAL
# =============================================================================


def _expand_paths_in_config(config: dict[str, Any]) -> None:
    """Expand ``~`` and ``$VAR`` in known path keys (modifies in place).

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
            val = config[section][key]
            if val is not None:
                config[section][key] = os.path.expandvars(os.path.expanduser(val))


# =============================================================================
# DEPRECATED — BACKWARD COMPATIBILITY SHIM
# =============================================================================


def load_config(
    config_file: str | Path | None = None,
    llmcore_config: dict[str, Any] | None = None,
    overrides: dict[str, Any] | None = None,
    auto_discover: bool = True,
    include_env: bool = True,
) -> dict[str, Any]:
    """Load configuration — **DEPRECATED**, use confy ``Config`` directly.

    This function is maintained for backward compatibility.  New code
    should use::

        from confy.loader import Config
        from semantiscan.config.loader import DEFAULT_CONFIG

        cfg = Config(
            app_defaults={"semantiscan": DEFAULT_CONFIG},
            file_paths=[("my.toml", "semantiscan")],
            app_prefixes={"semantiscan": "SEMANTISCAN"},
        )
        config = cfg.app("semantiscan").as_dict()

    Args:
        config_file: Specific config file to load.
        llmcore_config: Configuration from llmcore integration.
        overrides: Runtime overrides dict.
        auto_discover: Whether to auto-discover config files.
        include_env: Whether to include environment variables.

    Returns:
        Merged configuration dict.

    .. deprecated::
        Use ``confy.Config(app_defaults={"semantiscan": DEFAULT_CONFIG})``
        instead.
    """
    warnings.warn(
        "semantiscan.config.loader.load_config() is deprecated. "
        "Use confy.Config(app_defaults={'semantiscan': DEFAULT_CONFIG}) instead.",
        DeprecationWarning,
        stacklevel=2,
    )
    try:
        from confy.loader import Config, deep_merge

        file_paths: list[str | tuple[str, str]] = []
        if config_file:
            file_paths.append((str(config_file), "semantiscan"))

        cfg = Config(
            app_defaults={"semantiscan": DEFAULT_CONFIG},
            file_paths=file_paths or None,
            app_prefixes=({"semantiscan": "SEMANTISCAN"} if include_env else {}),
            load_dotenv_file=include_env,
        )
        result = cfg.app("semantiscan")
        config_dict: dict[str, Any] = (
            result.as_dict() if hasattr(result, "as_dict") else dict(result)
        )

        # Merge llmcore config if provided
        if llmcore_config:
            config_dict = deep_merge(config_dict, llmcore_config)

        # Merge runtime overrides
        if overrides:
            config_dict = deep_merge(config_dict, overrides)

        # Expand paths in known keys
        _expand_paths_in_config(config_dict)

        # IP-AUDIT-0017: normalize alias keys for forward/backward compat
        normalize_config(config_dict)

        return config_dict

    except ImportError:
        # confy not available — return defaults with overrides applied manually
        logger.debug("confy not available, using defaults-only fallback")
        config_dict = deepcopy(DEFAULT_CONFIG)

        if llmcore_config:
            config_dict = _merge_dicts(config_dict, llmcore_config)
        if overrides:
            config_dict = _merge_dicts(config_dict, overrides)

        _expand_paths_in_config(config_dict)
        normalize_config(config_dict)
        return config_dict


def _merge_dicts(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Minimal deep merge fallback when confy is not available.

    Only used inside the deprecated ``load_config()`` shim when confy
    cannot be imported.

    Args:
        base: Base configuration.
        override: Configuration to merge on top.

    Returns:
        Merged configuration (new dict, inputs not modified).
    """
    result = deepcopy(base)
    for key, value in override.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = _merge_dicts(result[key], value)
        else:
            result[key] = deepcopy(value)
    return result
