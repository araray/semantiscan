# semantiscan/config_models.py
"""
Pydantic configuration models for semantiscan.

These models define the schema for semantiscan's configuration and are used
to validate configuration dictionaries provided by llmcore/confy.

Note: semantiscan no longer loads its own configuration files. Configuration
is provided by the parent application (llmchat) via llmcore's unified config.
"""

import logging
import os
from pathlib import Path
from typing import Any, ClassVar, Literal

from pydantic import (
    BaseModel,
    DirectoryPath,
    Field,
    field_validator,
    model_validator,
)

_logger = logging.getLogger(__name__)


# --- Helper to get default worker count ---
def get_default_worker_count() -> int:
    """Returns a sensible default for worker count based on CPU cores."""
    try:
        # Try to import cpuinfo for more accurate count
        import cpuinfo

        cpu_count = cpuinfo.get_cpu_info().get("count", os.cpu_count())
        if cpu_count:
            # Default to slightly less than total cores, minimum 1
            return max(1, cpu_count - 1)
    except Exception as exc:
        # Fallback if cpuinfo fails or os.cpu_count() is None
        _logger.debug("cpuinfo unavailable, using fallback worker count: %s", exc)
    return 2  # Sensible fallback default


# --- Logging Config ---
class LoggingConfig(BaseModel):
    """Logging configuration for semantiscan operations."""

    log_level_console: str = Field(
        "INFO",
        description="Console log level (INFO, DEBUG, WARNING, ERROR, CRITICAL). "
        "Overridden by CLI verbosity.",
    )
    log_file_enabled: bool = Field(True, description="Enable logging to a file.")
    log_directory: DirectoryPath = Field(
        "./semantiscan_logs", description="Directory to store log files."
    )
    log_filename_template: str = Field(
        "semantiscan_run_{timestamp:%Y%m%d_%H%M%S}.log",
        description="Template for log filenames. Supports {timestamp} with format codes.",
    )
    log_level_file: str = Field(
        "DEBUG",
        description="Log level for the file (INFO, DEBUG, WARNING, ERROR, CRITICAL).",
    )
    log_format: str = Field(
        "%(asctime)s [%(levelname)-8s] %(name)-30s - %(message)s (%(filename)s:%(lineno)d)",
        description="Python logging format string for file logs.",
    )

    @field_validator("log_level_console", "log_level_file")
    @classmethod
    def check_log_level(cls, v):
        allowed_levels = ["DEBUG", "INFO", "VERBOSE", "WARNING", "ERROR", "CRITICAL"]
        level_upper = v.upper()
        if level_upper not in allowed_levels:
            raise ValueError(f"Invalid log level: {v}. Must be one of {allowed_levels}")
        return level_upper


# --- Database Config ---
class DatabaseConfig(BaseModel):
    """
    Vector database configuration.

    Phase 3 (SYMBIOSIS): Extended to support both direct ChromaDB and
    LLMCore delegation via the `vector_backend` field.

    When `vector_backend="llmcore"`, SemantiScan delegates all vector
    operations to LLMCore's unified storage layer, which can be backed
    by ChromaDB, PostgreSQL+pgvector, or other backends.
    """

    type: str = Field("chromadb", description="Type of vector database (chromadb or llmcore).")
    path: str = Field(
        "./semantiscan_db",
        description="Path to the directory where ChromaDB stores its data. "
        "Only used when vector_backend='chromadb'.",
    )

    @field_validator("path", mode="before")
    @classmethod
    def validate_path(cls, v) -> str:
        """Allow ':memory:' sentinel and empty string; coerce Path objects to str."""
        v = str(v) if not isinstance(v, str) else v
        if v in (":memory:", ""):
            return v
        p = Path(v)
        return str(p)

    collection_name: str = Field(
        "codebase_default",
        description="Name of the collection within the vector store.",
    )

    # Phase 3 (SYMBIOSIS): LLMCore integration options
    vector_backend: str = Field(
        "chromadb",
        description="Vector storage backend: 'chromadb' (direct) or 'llmcore' (delegation). "
        "When 'llmcore', all vector operations go through LLMCore's storage layer.",
    )
    user_id: str | None = Field(
        None,
        description="User ID for multi-tenant isolation when using LLMCore backend.",
    )
    namespace: str | None = Field(
        None, description="Collection namespace prefix when using LLMCore backend."
    )
    batch_size: int = Field(
        100,
        description="Batch size for bulk operations when using LLMCore backend.",
        ge=1,
        le=1000,
    )
    enable_hybrid_search: bool = Field(
        False,
        description="Enable hybrid search (vector + full-text) when backend supports it.",
    )

    @field_validator("vector_backend")
    @classmethod
    def check_vector_backend(cls, v):
        """Validate vector_backend option."""
        allowed = ["chromadb", "llmcore"]
        if v.lower() not in allowed:
            raise ValueError(f"Invalid vector_backend: {v}. Must be one of {allowed}")
        return v.lower()

    @model_validator(mode="after")
    def check_backend_requirements(self) -> "DatabaseConfig":
        """Validate backend-specific requirements."""
        if self.vector_backend == "chromadb":
            # ChromaDB requires path
            if not self.path:
                raise ValueError("path is required when vector_backend='chromadb'")
        # LLMCore backend doesn't require path but may use user_id, namespace
        return self


# --- External Metadata Store Config ---
class MetadataStoreConfig(BaseModel):
    """External metadata store configuration for tracking ingestion history."""

    enable: bool = Field(False, description="Enable the external metadata store.")
    type: str = Field(
        "sqlite",
        description="Type of external store (sqlite or postgresql - postgresql future).",
    )
    path: Path | None = Field(
        None,
        description="Path to the SQLite database file (required if type is sqlite).",
    )
    connection_string: str | None = Field(
        None,
        description="Connection string for PostgreSQL (required if type is postgresql).",
    )
    table_name: str = Field("chunk_metadata", description="Table name for storing chunk metadata.")
    ingestion_log_table_name: str = Field(
        "ingestion_log", description="Table name for logging ingestion runs."
    )
    file_history_table_name: str = Field(
        "file_history", description="Table name for tracking file ingestion history."
    )

    @model_validator(mode="after")
    def check_store_config(self) -> "MetadataStoreConfig":
        """Validate that appropriate connection info is provided based on type."""
        if self.enable:
            if self.type == "sqlite" and not self.path:
                raise ValueError("Metadata store enabled with type 'sqlite' but 'path' is not set.")
            elif self.type == "postgresql" and not self.connection_string:
                raise ValueError(
                    "Metadata store enabled with type 'postgresql' but "
                    "'connection_string' is not set."
                )
        return self


# --- Embedding Model Config ---
class EmbeddingModelConfig(BaseModel):
    """Configuration for a single embedding model."""

    # Providers natively supported by EmbeddingManager.  Other providers
    # (google, cohere, mistral, …) should be routed through the llmcore
    # adapter embedding path instead.
    SUPPORTED_PROVIDERS: ClassVar[frozenset[str]] = frozenset(
        {"sentence-transformers", "openai", "ollama"}
    )

    provider: str = Field(
        ...,
        description=(
            "Embedding provider.  Supported: sentence-transformers, openai, ollama.  "
            "Other providers (google, cohere, …) require the llmcore adapter path."
        ),
    )
    model_name: str = Field(..., description="Name of the specific embedding model")
    device: str = Field("cpu", description="Device for local models (cpu, cuda, mps)")
    api_key_env: str | None = Field(
        None, description="Environment variable name holding the API key"
    )
    max_request_tokens: int = Field(8000, gt=0, description="Maximum tokens per embedding request")
    base_url: str | None = Field(None, description="Base URL for API")
    tokenizer_name: str | None = Field(
        None, description="Specific tokenizer name for token counting"
    )
    uses_doc_query_prefixes: bool = Field(
        False,
        description="Whether this model uses different prefixes for documents vs queries",
    )
    query_prefix: str | None = Field(None, description="Prefix to prepend to query texts")
    document_prefix: str | None = Field(None, description="Prefix to prepend to document texts")

    @field_validator("provider")
    @classmethod
    def validate_provider(cls, v: str) -> str:
        """Reject providers that EmbeddingManager cannot handle."""
        if v not in cls.SUPPORTED_PROVIDERS:
            raise ValueError(
                f"Unsupported embedding provider '{v}'.  "
                f"Supported: {sorted(cls.SUPPORTED_PROVIDERS)}.  "
                f"For other providers use the llmcore adapter embedding path."
            )
        return v


# --- Embeddings Config ---
class EmbeddingsConfig(BaseModel):
    """Embeddings configuration with multiple model support."""

    default_model: str = Field(..., description="Key of the default embedding model to use")
    models: dict[str, EmbeddingModelConfig] = Field(
        default_factory=dict, description="Dictionary of available embedding models"
    )

    @model_validator(mode="after")
    def check_default_model_exists(self) -> "EmbeddingsConfig":
        """Ensure the default model is defined in models dict."""
        if self.default_model not in self.models:
            raise ValueError(
                f"Default embedding model '{self.default_model}' is not defined "
                f"in embeddings.models."
            )
        return self


# --- Chunking Config ---
class ChunkingConfig(BaseModel):
    """Chunking strategy configuration."""

    default_strategy: str = Field("RecursiveSplitter", description="Default chunking strategy name")
    strategies: dict[str, str] = Field(
        default_factory=dict,
        description="Mapping of file extensions/patterns to strategy names",
    )
    parameters: dict[str, Any] = Field(
        default_factory=dict, description="Parameters for each chunking strategy"
    )
    contextual_enabled: bool = Field(
        False, description="Enable Anthropic-style contextual enrichment during indexing"
    )
    contextual_batch_size: int = Field(
        5, ge=1, le=50, description="Chunks to enrich concurrently in contextual mode"
    )

    # Hierarchical chunking (§13)
    hierarchical_enabled: bool = Field(
        False, description="Enable hierarchical chunking with parent context injection"
    )
    hierarchical_max_depth: int = Field(
        3, ge=1, le=10, description="Maximum depth for parent context (module → class → method)"
    )
    include_parent_context: bool = Field(
        True, description="Include parent context prefix in child chunks"
    )

    # Late chunking (§59)
    late_chunking_enabled: bool = Field(
        False,
        description=(
            "Enable late chunking: embed full document first, then "
            "per-chunk token pooling for contextual embeddings"
        ),
    )
    late_chunking_max_tokens_per_segment: int = Field(
        512, ge=64, description="Maximum tokens per encoding segment for late chunking"
    )
    late_chunking_segment_overlap: int = Field(
        64, ge=0, description="Overlap tokens between consecutive segments"
    )
    late_chunking_min_chunk_tokens: int = Field(
        2, ge=1, description="Minimum tokens in a chunk span for valid pooled embedding"
    )
    late_chunking_fallback_to_standard: bool = Field(
        True,
        description="Fall back to standard per-chunk embedding when token-level access unavailable",
    )


# --- LLM Provider Config ---
class LLMProviderConfig(BaseModel):
    """Configuration for a single LLM provider."""

    provider: str = Field(..., description="LLM provider (ollama, openai, anthropic, etc.)")
    model_name: str = Field(..., description="Name of the specific LLM model")
    base_url: str | None = Field("", description="Base URL for API")
    api_key_env: str | None = Field("", description="Environment variable name holding the API key")
    tokenizer_name: str | None = Field(
        "", description="Specific tokenizer name for context estimation"
    )
    context_buffer: int = Field(
        200,
        ge=0,
        description="Safety buffer (in tokens) below the LLM's context window limit",
    )
    parameters: dict[str, Any] = Field(
        default_factory=dict, description="Parameters passed directly to the LLM API"
    )


# --- LLM Config ---
class LLMConfig(BaseModel):
    """
    LLM configuration for semantiscan query answering.

    Note: In Phase 2, semantiscan will use llmcore's LLM providers directly,
    so this configuration may be deprecated in favor of llmcore's LLM config.
    """

    default_provider: str = Field(..., description="Key of the default LLM provider to use")
    providers: dict[str, LLMProviderConfig] = Field(
        default_factory=dict, description="Dictionary of available LLM providers"
    )
    enable_query_rewriting: bool = Field(False, description="Enable query rewriting using an LLM")
    query_rewrite_provider_key: str | None = Field(
        None, description="LLM provider key for query rewriting"
    )
    prompt_template_path: Path | None = Field(
        None, description="Path to custom prompt template file"
    )
    show_sources_in_text: bool = Field(True, description="Show sources section in text output")

    @model_validator(mode="after")
    def check_default_provider_exists(self) -> "LLMConfig":
        """Ensure the default provider is defined in providers dict."""
        if self.default_provider not in self.providers:
            raise ValueError(
                f"Default LLM provider '{self.default_provider}' is not defined in llm.providers."
            )
        return self


# --- Retrieval Config ---
class RetrievalConfig(BaseModel):
    """Retrieval configuration for RAG queries."""

    top_k: int = Field(5, gt=0, description="Number of top chunks to retrieve")
    enable_hybrid_search: bool = Field(False, description="Enable hybrid search (vector + BM25)")
    bm25_k1: float = Field(1.5, ge=0.0, description="BM25 k1 parameter (term frequency saturation)")
    bm25_b: float = Field(
        0.75, ge=0.0, le=1.0, description="BM25 b parameter (length normalization)"
    )
    enrich_with_external_metadata: bool = Field(
        False,
        description="Enrich retrieved chunks with detailed metadata from external store",
    )
    # Phase 5: Advanced retrieval strategies
    strategy: Literal["dense", "sparse", "hybrid", "hyde", "multiquery"] = Field(
        "dense",
        description="Retrieval strategy: dense (vector), sparse (BM25), hybrid (RRF), hyde, multiquery",
    )
    hybrid_dense_weight: float = Field(
        0.5,
        ge=0.0,
        le=1.0,
        description="Weight for dense retrieval in hybrid mode (sparse weight = 1 - dense_weight)",
    )
    hyde_num_hypothetical_docs: int = Field(
        1,
        ge=1,
        le=5,
        description="Number of hypothetical documents to generate for HyDE",
    )
    multiquery_num_queries: int = Field(
        3,
        ge=1,
        le=10,
        description="Number of query variations to generate for MultiQuery",
    )
    multiquery_aggregation: Literal["average", "max", "rrf"] = Field(
        "rrf",
        description="Score aggregation method for MultiQuery retrieval",
    )
    min_score: float | None = Field(
        None,
        ge=0.0,
        le=1.0,
        description="Minimum similarity score threshold for results (None = no filtering)",
    )
    # Reranking (Phase 6 integration)
    rerank: bool = Field(
        False,
        description="Enable post-retrieval reranking to improve precision",
    )
    rerank_model: str | None = Field(
        None,
        description=(
            "Cross-encoder model for reranking (e.g. 'cross-encoder/ms-marco-MiniLM-L-6-v2'). "
            "When None, auto-selects best available strategy."
        ),
    )


# --- Discovery Config ---
class DiscoveryConfig(BaseModel):
    """File discovery configuration for ingestion."""

    use_gitignore: bool = Field(True, description="Respect .gitignore files during file discovery")
    excluded_dirs: list[str] = Field(
        default_factory=lambda: [
            "__pycache__",
            "node_modules",
            "build",
            "dist",
            "venv",
            ".venv",
        ],
        description="Directory names to exclude from scanning",
    )
    excluded_files: list[str] = Field(
        default_factory=list, description="File names to exclude from scanning"
    )


# --- Ingestion Git Config ---
class IngestionGitConfig(BaseModel):
    """Git-aware ingestion configuration."""

    enabled: bool = Field(True, description="Enable Git-aware ingestion features")
    default_ref: str = Field("HEAD", description="Default Git reference to use for ingestion")
    ingestion_mode: Literal["snapshot", "historical", "historical_delta", "incremental"] = Field(
        "snapshot",
        description="Git ingestion mode (snapshot, historical, historical_delta, incremental)",
    )
    enable_commit_analysis: bool = Field(False, description="Enable Git commit history tracking")
    enable_commit_llm_analysis: bool = Field(
        False, description="Enable LLM-based commit message analysis"
    )
    commit_llm_provider_key: str | None = Field(
        None, description="LLM provider key for commit analysis"
    )
    historical_start_ref: str | None = Field(
        None, description="Starting Git reference for historical modes"
    )
    commit_llm_prompt_template: str | None = Field(
        None, description="Custom prompt template for LLM-based commit analysis"
    )

    @model_validator(mode="after")
    def check_llm_analysis_config(self) -> "IngestionGitConfig":
        """Validate that LLM provider is specified if LLM analysis is enabled."""
        if self.enable_commit_llm_analysis and not self.commit_llm_provider_key:
            raise ValueError(
                "If 'enable_commit_llm_analysis' is true, 'commit_llm_provider_key' must be set."
            )
        return self


# --- Incremental Indexing Config ---
class IncrementalIndexConfig(BaseModel):
    """Configuration for incremental indexing state tracking."""

    state_dir: Path = Field(
        default=Path("~/.local/share/semantiscan/index_state"),
        description="Directory for storing index state files",
    )
    batch_size: int = Field(
        50,
        gt=0,
        description="Number of chunks to process per batch during incremental indexing",
    )
    file_patterns: list[str] = Field(
        default=[
            "**/*.py",
            "**/*.js",
            "**/*.ts",
            "**/*.java",
            "**/*.go",
            "**/*.rs",
            "**/*.cpp",
            "**/*.c",
            "**/*.h",
            "**/*.hpp",
            "**/*.md",
            "**/*.txt",
        ],
        description="Glob patterns for files to include in indexing",
    )
    exclude_patterns: list[str] = Field(
        default=[],
        description="Additional glob patterns to exclude (beyond defaults like __pycache__, .git)",
    )

    @field_validator("state_dir", mode="before")
    @classmethod
    def expand_state_dir(cls, v):
        """Expand user home directory in path."""
        if isinstance(v, str):
            return Path(v).expanduser()
        return Path(v).expanduser() if v else v


# --- Rich Document Ingestion Config (Part XVII, §16) ---


class DocumentOcrConfig(BaseModel):
    """OCR engine configuration for scanned document processing.

    Maps to ``[semantiscan.document.ocr]`` in TOML.

    References:
        - SEMANTISCAN_RICH_DOCUMENT_INGESTOR_SPEC.md §6.1
        - SEMANTISCAN_RICH_DOCUMENT_INGESTOR_SPEC.md §16
    """

    enabled: bool = Field(True, description="Enable OCR for scanned pages")
    engine: str = Field(
        "tesseract",
        description="Primary OCR engine: 'tesseract' | 'easyocr' | 'paddleocr' | 'doctr'",
    )
    fallback_engine: str = Field(
        "",
        description="Secondary OCR engine if primary fails (empty = no fallback)",
    )
    tesseract_languages: str = Field(
        "eng",
        description="Tesseract language pack string (e.g., 'eng+deu+fra')",
    )
    min_text_density: int = Field(
        50,
        ge=0,
        description="Characters/page below which OCR is triggered on a page",
    )
    confidence_threshold: float = Field(
        0.3,
        ge=0.0,
        le=1.0,
        description="OCR confidence below this value marks page as low-confidence",
    )
    dpi: int = Field(
        300,
        ge=72,
        le=1200,
        description="Resolution for page rasterization (higher = better OCR, slower)",
    )


class DocumentLidConfig(BaseModel):
    """Language identification configuration.

    Maps to ``[semantiscan.document.lid]`` in TOML.

    References:
        - SEMANTISCAN_RICH_DOCUMENT_INGESTOR_SPEC.md §8.1
    """

    enabled: bool = Field(True, description="Enable per-block language identification")
    engine: str = Field(
        "charrange",
        description=(
            "LID engine: 'fasttext' (176 langs, needs model download) | "
            "'langdetect' (55 langs, pip only) | 'charrange' (zero-dep heuristic)"
        ),
    )
    fasttext_model_path: str = Field(
        "",
        description=(
            "Path to fastText lid.176.bin model. If empty, auto-detects from "
            "~/.cache/semantiscan/ or FASTTEXT_LID_MODEL env var."
        ),
    )
    min_text_length: int = Field(
        20,
        ge=1,
        description="Minimum character count for reliable language detection",
    )


class DocumentNormalizationConfig(BaseModel):
    """Normalization stage configuration.

    Maps to ``[semantiscan.document.normalization]`` in TOML.

    References:
        - SEMANTISCAN_RICH_DOCUMENT_INGESTOR_SPEC.md §8.2, §9
    """

    unicode_normalize: bool = Field(
        True,
        description="Apply NFKC Unicode normalization (resolves ligatures, combining marks)",
    )
    include_boilerplate: bool = Field(
        False,
        description="Include blocks tagged as boilerplate in normalized output",
    )
    include_page_headers: bool = Field(
        False,
        description="Include PAGE_HEADER/PAGE_FOOTER blocks in normalized output",
    )


class DocumentChunkingConfig(BaseModel):
    """Domain-adaptive chunking configuration for rich documents.

    Maps to ``[semantiscan.document.chunking]`` in TOML.
    Controls the strategy selector and chunk budget for the rich
    document ingestion pipeline (Phase 3, Stage 5).

    References:
        - SEMANTISCAN_RICH_DOCUMENT_INGESTOR_SPEC.md §10
        - SEMANTISCAN_RICH_DOCUMENT_INGESTOR_SPEC.md §10.3 (Chunk Budget)
    """

    chunking_strategy: str | None = Field(
        None,
        description=(
            "Explicit strategy override.  If set, bypasses auto-detection.  "
            "Valid: hierarchical_latex, hierarchical_section, semantic_cluster, "
            "stanza_aware, entity_centric, joint_context"
        ),
    )
    max_tokens: int = Field(
        512,
        ge=64,
        le=8192,
        description="Maximum tokens per chunk (embedding window hard limit)",
    )
    min_tokens: int = Field(
        50,
        ge=1,
        le=512,
        description="Minimum tokens per chunk (below this, merge with neighbor)",
    )
    overlap_tokens: int = Field(
        50,
        ge=0,
        le=256,
        description="Token overlap between adjacent chunks for retrieval continuity",
    )
    semantic_threshold_percentile: float = Field(
        95.0,
        ge=50.0,
        le=99.9,
        description=(
            "Percentile for topic-shift detection in semantic_cluster strategy.  "
            "Higher = fewer boundaries = larger chunks"
        ),
    )


class DocumentConfig(BaseModel):
    """Rich document ingestion configuration.

    Top-level container mapping to ``[semantiscan.document]`` in TOML.
    Controls format extractors, OCR, language detection, normalization,
    and blob storage for the rich document ingestion pipeline.

    References:
        - SEMANTISCAN_RICH_DOCUMENT_INGESTOR_SPEC.md §16
        - SEMANTISCAN_RICH_DOCUMENT_INGESTOR_SPEC.md §19 (Degradation)
    """

    enabled: bool = Field(True, description="Enable rich document ingestion pipeline")
    blob_store: str = Field(
        "local",
        description="Blob store backend: 'local' | 's3'",
    )
    blob_store_path: str = Field(
        "~/.local/share/semantiscan/blobs",
        description="Local blob store directory path",
    )
    extract_images: bool = Field(
        True,
        description="Extract embedded images from documents",
    )
    ocr: DocumentOcrConfig = Field(
        default_factory=DocumentOcrConfig,
        description="OCR engine configuration",
    )
    lid: DocumentLidConfig = Field(
        default_factory=DocumentLidConfig,
        description="Language identification configuration",
    )
    normalization: DocumentNormalizationConfig = Field(
        default_factory=DocumentNormalizationConfig,
        description="Normalization stage configuration",
    )
    chunking: DocumentChunkingConfig = Field(
        default_factory=DocumentChunkingConfig,
        description="Domain-adaptive chunking configuration (Phase 3, §10)",
    )


# --- Ingestion Config ---
class IngestionConfig(BaseModel):
    """Ingestion pipeline configuration."""

    embedding_workers: int = Field(
        default_factory=get_default_worker_count,
        gt=0,
        description="Number of parallel workers for embedding generation",
    )
    batch_size: int = Field(
        100, gt=0, description="Number of chunks to process in parallel batches"
    )
    git: IngestionGitConfig = Field(
        default_factory=IngestionGitConfig,
        description="Git-aware ingestion configuration",
    )
    incremental: IncrementalIndexConfig = Field(
        default_factory=IncrementalIndexConfig,
        description="Incremental indexing configuration",
    )


# --- Cache Config ---
class CacheConfig(BaseModel):
    """Configuration for embedding and query caches (Phase 4)."""

    embedding_cache_enabled: bool = Field(False, description="Enable embedding result caching")
    embedding_cache_path: str = Field("", description="File path for persistent embedding cache")
    embedding_cache_max_entries: int = Field(
        100_000, ge=1, description="Maximum entries in the embedding cache"
    )
    query_cache_enabled: bool = Field(False, description="Enable query result caching")
    query_cache_ttl_seconds: int = Field(
        300, ge=1, description="Time-to-live for cached query results in seconds"
    )
    query_cache_max_entries: int = Field(
        256, ge=1, description="Maximum entries in the query cache"
    )


# --- Main App Config ---
class MetaStoreV2Config(BaseModel):
    """MetaStore v2 configuration (§13.3, Phase 7A+).

    Controls the knowledge-graph metadata backend.  MetaStoreConfig is
    distinct from the legacy MetadataStoreConfig above — the legacy one
    drives the v0 MetadataStoreClient, this one drives the v2 MetaStore.
    """

    enabled: bool = Field(default=True, description="Enable MetaStore v2.")
    backend: str = Field(
        default="sqlite",
        description="Backend driver: 'sqlite' or 'postgres'.",
    )
    sqlite_path: str = Field(
        default="~/.llmcore/metastore.db",
        description="Path to SQLite database file.",
    )
    postgres_url: str | None = Field(
        default=None,
        description="PostgreSQL connection URL (required if backend='postgres').",
    )
    emit_events: bool = Field(
        default=True,
        description="Emit events to meta_events table during indexing.",
    )
    auto_pid: bool = Field(
        default=True,
        description="Auto-compute persistent identifiers for entities.",
    )


class MemoryConfig(BaseModel):
    """Cognitive Memory System configuration (§79, Phase 7C).

    Controls memory tier behavior, scoring, and lifecycle.
    Memory is opt-in (disabled by default) to avoid surprising users
    with persistent state on first use.
    """

    enabled: bool = Field(
        default=False,
        description="Enable cognitive memory (opt-in).",
    )
    working_memory_size: int = Field(
        default=50,
        ge=1,
        le=1000,
        description="Max items in the working memory buffer.",
    )
    importance_threshold: float = Field(
        default=0.3,
        ge=0.0,
        le=1.0,
        description="Items below this threshold are candidates for archival.",
    )
    decay_rate: float = Field(
        default=0.01,
        ge=0.0,
        le=1.0,
        description="Time decay coefficient β in the decay function.",
    )
    consolidation_interval: int = Field(
        default=86400,
        ge=60,
        description="Seconds between automatic consolidation runs.",
    )
    collection_prefix: str = Field(
        default="mem_",
        description="Prefix for memory vector collections.",
    )
    default_tenant: str = Field(
        default="default",
        description="Default tenant ID for memory operations.",
    )
    default_workspace: str = Field(
        default="default",
        description="Default workspace ID for memory operations.",
    )


# --- Graph Config (§8.13, Phase 9) ---


class GraphTraversalConfig(BaseModel):
    """Graph traversal parameters (§8.13 [semantiscan.graph.traversal])."""

    max_depth: int = Field(
        default=2,
        ge=1,
        le=5,
        description="Default max traversal depth.",
    )
    expansion_limit: int = Field(
        default=50,
        ge=1,
        le=500,
        description="Max results per traversal.",
    )
    min_confidence: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description="Minimum edge confidence for traversal.",
    )


class GraphCommunityConfig(BaseModel):
    """Community detection parameters (§8.13 [semantiscan.graph.communities])."""

    enabled: bool = Field(
        default=False,
        description="Enable community detection.",
    )
    algorithm: str = Field(
        default="leiden",
        description="Community detection algorithm: 'leiden' | 'label_propagation'.",
    )
    resolution: float = Field(
        default=1.0,
        ge=0.1,
        description="Leiden resolution parameter (higher = more communities).",
    )
    min_community_size: int = Field(
        default=3,
        ge=2,
        description="Minimum members for a retained community.",
    )
    summarize: bool = Field(
        default=True,
        description="Generate LLM summaries for communities.",
    )
    summary_provider_key: str = Field(
        default="",
        description="LLM provider for summaries (empty = default provider).",
    )
    refresh_interval_hours: int = Field(
        default=168,
        ge=1,
        description="Re-run detection every N hours (default 1 week).",
    )


class GraphSyncConfig(BaseModel):
    """Graph sync parameters (§8.13 [semantiscan.graph.sync])."""

    mode: str = Field(
        default="event_driven",
        description="Sync strategy: 'event_driven' | 'dual_write'.",
    )
    poll_interval_seconds: float = Field(
        default=5.0,
        ge=0.1,
        description="Sync enricher poll interval.",
    )
    max_batch_size: int = Field(
        default=100,
        ge=1,
        description="Events per sync batch.",
    )
    max_lag_events: int = Field(
        default=1000,
        ge=1,
        description="Alert threshold for sync lag.",
    )


GraphRuleFilterOp = Literal[
    "eq",
    "neq",
    "in",
    "not_in",
    "exists",
    "missing",
    "contains",
    "not_contains",
    "gt",
    "gte",
    "lt",
    "lte",
    "prefix",
    "suffix",
    "regex",
    "matches",
]


class GraphRuleFilterAppConfig(BaseModel):
    """Post-traversal graph neighbor rule filter."""

    field: str = Field(..., min_length=1, description="Neighbor field or dotted path to inspect.")
    op: GraphRuleFilterOp = Field(
        default="eq",
        description="Comparison operator used by graph expansion rule filtering.",
    )
    value: Any = Field(default=None, description="Comparison value for operators that need one.")


class GraphExpansionAppConfig(BaseModel):
    """Graph expansion parameters (§74.3 [semantiscan.graph.expansion]).

    Mirrors the standalone ``GraphExpansionConfig`` dataclass in
    ``retrieval/graph_expansion.py`` to allow TOML-based configuration
    through the centralized ``AppConfig``.
    """

    max_seed_chunks: int = Field(
        default=5,
        ge=1,
        le=50,
        description="Maximum seed results to graph-expand.",
    )
    expansion_rounds: int = Field(
        default=1,
        ge=1,
        le=5,
        description="Bounded frontier expansion rounds.",
    )
    max_depth: int = Field(
        default=2,
        ge=1,
        le=5,
        description="Graph traversal depth per seed chunk.",
    )
    max_graph_results: int = Field(
        default=10,
        ge=1,
        le=100,
        description="Cap on graph-expanded results appended.",
    )
    edge_types: list[str] = Field(
        default_factory=lambda: ["DEFINES", "CALLS", "IMPORTS", "CONTAINS"],
        description="Edge types to follow during traversal.",
    )
    direction: str = Field(
        default="both",
        description="Traversal direction: 'outgoing' | 'incoming' | 'both'.",
    )
    graph_score_decay: float = Field(
        default=0.7,
        ge=0.0,
        le=1.0,
        description="Score multiplier per hop (seed.score * decay^depth).",
    )
    min_confidence: float = Field(
        default=0.5,
        ge=0.0,
        le=1.0,
        description="Minimum edge confidence threshold.",
    )
    rule_filters: list[GraphRuleFilterAppConfig] = Field(
        default_factory=list,
        description=(
            "Post-traversal neighbor rule filters. Each rule has field, op, "
            "and optional value keys."
        ),
    )


class GraphConfig(BaseModel):
    """Knowledge graph configuration (§8.13, Phase 9).

    Controls graph-enhanced retrieval features.  Graph is opt-in
    (disabled by default).  When enabled, the default backend is
    ``metadata_store`` which requires no additional infrastructure.

    V-CFG-11: ``graph.enabled = true`` AND ``graph.backend = 'arangodb'``
    requires ``graph.arangodb_url`` to be non-empty.
    """

    enabled: bool = Field(
        default=False,
        description="Enable graph-enhanced retrieval (opt-in).",
    )
    backend: str = Field(
        default="metadata_store",
        description="Graph backend: 'metadata_store' (default) | 'arangodb'.",
    )
    arangodb_url: str = Field(
        default="",
        description="ArangoDB server URL (required if backend='arangodb').",
    )
    arangodb_database: str = Field(
        default="semantiscan",
        description="ArangoDB database name.",
    )
    traversal: GraphTraversalConfig = Field(default_factory=GraphTraversalConfig)
    communities: GraphCommunityConfig = Field(default_factory=GraphCommunityConfig)
    sync: GraphSyncConfig = Field(default_factory=GraphSyncConfig)
    expansion: GraphExpansionAppConfig = Field(default_factory=GraphExpansionAppConfig)


# --- Observability Config (§188.8, Phase 9 hook) ---


class ObservabilityConfig(BaseModel):
    """Observability configuration (§188.8, Phase 9 hook).

    Controls metrics, tracing, and observability exports.
    The ``otel_export_enabled`` flag is the Phase 9 hook for
    OpenTelemetry integration (disabled by default).
    """

    otel_export_enabled: bool = Field(
        default=False,
        description="Enable OpenTelemetry export (Phase 9).",
    )
    metrics_enabled: bool = Field(
        default=True,
        description="Enable internal metrics collection.",
    )


class MCPConfig(BaseModel):
    """MCP server configuration (§8.14, Phase 8).

    Controls the Model Context Protocol server for agent integration.
    """

    enabled: bool = Field(default=False, description="Enable MCP server.")
    transport: str = Field(default="stdio", description="Transport: 'stdio' or 'sse'.")
    port: int = Field(default=8765, description="SSE transport bind port.")
    name: str = Field(default="semantiscan", description="Server name in MCP handshake.")
    version: str = Field(default="1.0.0", description="Server version in MCP handshake.")
    max_results_per_tool: int = Field(default=20, description="Default pagination limit.")
    enable_memory_tools: bool = Field(default=True, description="Expose memory tools.")

    @field_validator("transport")
    @classmethod
    def _validate_transport(cls, v: str) -> str:
        allowed = {"stdio", "sse"}
        if v not in allowed:
            raise ValueError(f"MCP transport must be one of {sorted(allowed)}, got {v!r}")
        return v

    @field_validator("port")
    @classmethod
    def _validate_port(cls, v: int) -> int:
        if not 1 <= v <= 65535:
            raise ValueError(f"MCP SSE port must be 1–65535, got {v}")
        return v


class EvaluationConfig(BaseModel):
    """Evaluation and benchmarking configuration (§8.15, Phase 5)."""

    enabled: bool = Field(default=True, description="Enable evaluation subsystem.")
    collection: str = Field(default="default", description="Collection to evaluate.")
    run_benchmarks: bool = Field(default=True, description="Include IR benchmarks.")
    run_ragas: bool = Field(default=True, description="Include RAGAS evaluation.")
    run_chunk_quality: bool = Field(default=True, description="Include chunk quality assessment.")
    chunk_sample_size: int = Field(default=50, description="Number of chunks to sample.")
    chunk_quality_min: float = Field(default=0.4, description="Minimum chunk quality score.")
    ragas_faithfulness_min: float = Field(default=0.5, description="RAGAS faithfulness threshold.")
    ragas_relevance_min: float = Field(default=0.5, description="RAGAS relevance threshold.")


class EnrichmentAppConfig(BaseModel):
    """Enrichment pipeline configuration (§70.5, Phase 10).

    Note: Named ``EnrichmentAppConfig`` to avoid collision with the
    standalone ``EnrichmentConfig`` dataclass in the enrichment module.
    Both serve the same purpose; this Pydantic model integrates
    enrichment settings into the centralized ``AppConfig``.
    """

    enabled: bool = Field(default=True, description="Enable enrichment framework.")
    poll_interval_seconds: float = Field(default=5.0, description="Background polling interval.")
    batch_size: int = Field(default=50, description="Entities per enrichment batch.")
    max_retries: int = Field(default=3, description="Retries per enrichment item.")
    retry_delay_seconds: float = Field(default=1.0, description="Delay between retries.")
    skip_on_persistent_failure: bool = Field(
        default=True, description="Skip items that persistently fail."
    )
    concurrent_enrichers: int = Field(
        default=4, description="Number of concurrent enricher workers."
    )
    checkpoint_interval: int = Field(
        default=10, description="Checkpoint enrichment progress every N items."
    )
    llm_provider_key: str | None = Field(
        default=None, description="LLM provider for LLM-based enrichers."
    )
    llm_model: str | None = Field(default=None, description="LLM model for LLM-based enrichers.")


class SOTAPipelineConfig(BaseModel):
    """SOTA retrieval pipeline configuration (§40.3, Phase 13).

    Note: Named ``SOTAPipelineConfig`` to avoid collision with the
    standalone ``SOTAConfig`` dataclass in ``retrieval/sota.py``.
    """

    enabled: bool = Field(
        default=False,
        description="Enable SOTA multi-axis retrieval pipeline (§195.2 feature flag).",
    )
    base_strategy: str = Field(default="hybrid", description="Base retrieval strategy.")
    initial_k_multiplier: int = Field(default=3, description="Fetch K*multiplier, then filter.")
    temporal_enabled: bool = Field(default=True, description="Enable T-axis temporal filtering.")
    auth_enabled: bool = Field(default=True, description="Enable A-axis auth filtering.")
    auth_fail_closed: bool = Field(
        default=False,
        description=(
            "If True, exclude results when ACL check errors (strict security). "
            "If False (default), include results on error (fail-open)."
        ),
    )
    rerank: bool = Field(default=False, description="Enable post-SOTA reranking.")
    rerank_model: str | None = Field(default=None, description="Reranker model name.")


class AppConfig(BaseModel):
    """
    Root configuration model for semantiscan.

    This model validates configuration dictionaries provided by llmcore/confy.
    In Phase 2, semantiscan receives its configuration from the parent application
    rather than loading its own config files.
    """

    database: DatabaseConfig = Field(default_factory=DatabaseConfig)
    metadata_store: MetadataStoreConfig = Field(default_factory=MetadataStoreConfig)
    metastore: MetaStoreV2Config = Field(default_factory=MetaStoreV2Config)
    memory: MemoryConfig = Field(default_factory=MemoryConfig)
    graph: GraphConfig = Field(default_factory=GraphConfig)
    observability: ObservabilityConfig = Field(default_factory=ObservabilityConfig)
    mcp: MCPConfig = Field(default_factory=MCPConfig)
    evaluation: EvaluationConfig = Field(default_factory=EvaluationConfig)
    enrichment: EnrichmentAppConfig = Field(default_factory=EnrichmentAppConfig)
    sota: SOTAPipelineConfig = Field(default_factory=SOTAPipelineConfig)
    embeddings: EmbeddingsConfig = Field(default_factory=EmbeddingsConfig)
    chunking: ChunkingConfig = Field(default_factory=ChunkingConfig)
    ingestion: IngestionConfig = Field(default_factory=IngestionConfig)
    document: DocumentConfig = Field(
        default_factory=DocumentConfig,
        description="Rich document ingestion pipeline configuration (Part XVII)",
    )
    llm: LLMConfig = Field(default_factory=LLMConfig)
    retrieval: RetrievalConfig = Field(default_factory=RetrievalConfig)
    cache: CacheConfig = Field(default_factory=CacheConfig)
    logging: LoggingConfig = Field(default_factory=LoggingConfig)
    discovery: DiscoveryConfig = Field(default_factory=DiscoveryConfig)

    @model_validator(mode="after")
    def check_commit_llm_provider_exists(self) -> "AppConfig":
        """Ensure commit LLM provider exists if commit analysis is enabled."""
        if self.ingestion.git.enable_commit_llm_analysis:
            provider_key = self.ingestion.git.commit_llm_provider_key
            if provider_key and provider_key not in self.llm.providers:
                raise ValueError(
                    f"LLM provider key '{provider_key}' specified for commit analysis "
                    f"is not defined in [llm.providers]."
                )
        return self

    @model_validator(mode="after")
    def check_enrichment_requires_store(self) -> "AppConfig":
        """Ensure metadata store is enabled if enrichment is requested."""
        if self.retrieval.enrich_with_external_metadata and not self.metadata_store.enable:
            raise ValueError(
                "Cannot enable 'enrich_with_external_metadata' in [retrieval] "
                "if [metadata_store] is not enabled."
            )
        return self

    @model_validator(mode="after")
    def check_historical_modes_require_metadata_store(self) -> "AppConfig":
        """Ensure metadata store is enabled for historical ingestion modes."""
        if self.ingestion.git.ingestion_mode in [
            "historical",
            "historical_delta",
            "incremental",
        ]:
            if not self.metadata_store.enable:
                raise ValueError(
                    f"Ingestion mode '{self.ingestion.git.ingestion_mode}' "
                    f"requires [metadata_store] to be enabled."
                )
        return self

    @model_validator(mode="after")
    def check_memory_requires_metadata_store(self) -> "AppConfig":
        """V-CFG-10: memory.enabled requires metadata_store.enable."""
        if self.memory.enabled and not self.metadata_store.enable:
            raise ValueError(
                "Cannot enable [memory] if [metadata_store] is not enabled. "
                "Memory requires MetaStore for persistent entity storage."
            )
        return self

    @model_validator(mode="after")
    def check_arangodb_requires_url(self) -> "AppConfig":
        """V-CFG-11: graph.backend='arangodb' requires graph.arangodb_url."""
        if self.graph.enabled and self.graph.backend == "arangodb" and not self.graph.arangodb_url:
            raise ValueError(
                "graph.backend = 'arangodb' requires graph.arangodb_url "
                "to be set (e.g., 'http://localhost:8529')."
            )
        return self
