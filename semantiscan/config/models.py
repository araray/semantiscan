# semantiscan/config/models.py

from pydantic import BaseModel, Field, field_validator, model_validator, DirectoryPath, FilePath
from typing import List, Dict, Any, Optional, Literal # Added Literal
from pathlib import Path
import cpuinfo # Import cpuinfo to get CPU count

# --- Helper to get default worker count ---
def get_default_worker_count() -> int:
    """Returns a sensible default for worker count based on CPU cores."""
    try:
        # Use cpuinfo to get logical core count
        cpu_count = cpuinfo.get_cpu_info().get('count', os.cpu_count()) # Fallback to os.cpu_count()
        if cpu_count:
            # Default to slightly less than total cores, minimum 1
            return max(1, cpu_count - 1)
    except Exception:
        # Fallback if cpuinfo fails or os.cpu_count() is None
        pass
    return 2 # Sensible fallback default

# --- Logging Config --- (No changes)
class LoggingConfig(BaseModel):
    log_level_console: str = Field("INFO", description="Default console log level (INFO, DEBUG, WARNING, ERROR, CRITICAL). Overridden by CLI verbosity.")
    log_file_enabled: bool = Field(True, description="Enable logging to a file.")
    log_directory: DirectoryPath = Field("./semantiscan_logs", description="Directory to store log files.")
    log_filename_template: str = Field("semantiscan_run_{timestamp:%Y%m%d_%H%M%S}.log", description="Template for log filenames. Supports {timestamp} with format codes.")
    log_level_file: str = Field("DEBUG", description="Log level for the file (INFO, DEBUG, WARNING, ERROR, CRITICAL).")
    log_format: str = Field("%(asctime)s [%(levelname)-8s] %(name)-30s - %(message)s (%(filename)s:%(lineno)d)", description="Python logging format string for file logs.")

    @field_validator('log_level_console', 'log_level_file')
    @classmethod
    def check_log_level(cls, v):
        allowed_levels = ["DEBUG", "INFO", "VERBOSE", "WARNING", "ERROR", "CRITICAL"]
        level_upper = v.upper()
        if level_upper not in allowed_levels:
            raise ValueError(f"Invalid log level: {v}. Must be one of {allowed_levels}")
        return level_upper

# --- Database Config --- (No changes)
class DatabaseConfig(BaseModel):
    type: str = Field("chromadb", description="Type of vector database (only chromadb supported).")
    path: DirectoryPath = Field("./semantiscan_db", description="Path to the directory where ChromaDB stores its data.")
    collection_name: str = Field("codebase_default", description="Name of the collection within ChromaDB.")

# --- External Metadata Store Config --- (MODIFIED)
class MetadataStoreConfig(BaseModel):
    enable: bool = Field(False, description="Enable the external metadata store.")
    type: str = Field("sqlite", description="Type of external store (sqlite or postgresql - postgresql future).")
    path: Optional[Path] = Field(None, description="Path to the SQLite database file (required if type is sqlite).")
    connection_string: Optional[str] = Field(None, description="Connection string for PostgreSQL (required if type is postgresql).")
    table_name: str = Field("chunk_metadata", description="Name of the table to store rich chunk metadata.")
    ingestion_log_table_name: str = Field("ingestion_log", description="Name of the table to track ingestion state per repo/branch.")
    # --- New Field ---
    file_history_table_name: str = Field("file_history", description="Name of the table to track file changes per commit ('historical_delta' mode).")
    # --- End New Field ---

    @model_validator(mode='after')
    def check_path_or_conn_string(self) -> 'MetadataStoreConfig':
        if self.enable:
            if self.type == "sqlite" and not self.path:
                raise ValueError("Metadata store 'path' is required when type is 'sqlite' and store is enabled.")
            if self.type == "postgresql" and not self.connection_string:
                raise ValueError("Metadata store 'connection_string' is required when type is 'postgresql' and store is enabled.")
            if self.type not in ["sqlite", "postgresql"]:
                raise ValueError(f"Unsupported metadata store type: {self.type}")
        return self

# --- Embedding Config --- (No changes)
class EmbeddingModelConfig(BaseModel):
    provider: str = Field(..., description="Embedding provider (e.g., 'sentence-transformers', 'openai', 'ollama').")
    model_name: str = Field(..., description="Name of the specific model to use.")
    device: Optional[str] = Field("cpu", description="Device for local models ('cpu', 'cuda', 'mps').")
    api_key_env: Optional[str] = Field(None, description="Environment variable name holding the API key.")
    max_request_tokens: Optional[int] = Field(8000, description="Max tokens per API request batch & for sub-chunking limit.")
    base_url: Optional[str] = Field("http://localhost:11434", description="Base URL for Ollama API.")
    tokenizer_name: Optional[str] = Field(None, description="Specific tokenizer name (e.g., 'cl100k_base') for token estimation.")
    uses_doc_query_prefixes: bool = Field(False, description="Set to true if the model requires different prefixes for documents vs. queries (e.g., E5, BGE).")
    query_prefix: Optional[str] = Field(None, description="The prefix to add to queries if uses_doc_query_prefixes is true.")
    document_prefix: Optional[str] = Field(None, description="The prefix to add to documents before embedding if uses_doc_query_prefixes is true.")

class EmbeddingsConfig(BaseModel):
    default_model: str = Field("local_minilm", description="Key of the default embedding model configuration to use.")
    models: Dict[str, EmbeddingModelConfig] = Field(default_factory=dict, description="Dictionary of available embedding model configurations.")

    @field_validator('models')
    @classmethod
    def check_default_model_exists(cls, v, info):
        values = info.data
        default_key = values.get('default_model')
        if default_key and default_key not in v:
            raise ValueError(f"Default embedding model '{default_key}' is not defined in the 'models' dictionary.")
        return v

# --- Chunking Config --- (No changes)
class ChunkingStrategyConfig(BaseModel):
    extensions: List[str] = Field(default_factory=list, description="File extensions this strategy applies to.")
    grammar: Optional[str] = Field(None, description="Name of the ANTLR grammar (must match generated parser package).")
    entry_points: Optional[List[str]] = Field(None, description="ANTLR rule names to treat as chunk boundaries.")
    parser: Optional[str] = Field(None, description="Name of the format-specific parser (e.g., 'PyYAML', 'JSON', 'TOML').")
    method: Optional[str] = Field(None, description="Name of the agnostic chunking method (e.g., 'RecursiveSplitter', 'LineSplitter', 'WholeFile').")
    strategy_sequence: Optional[List[Dict[str, Any]]] = Field(None, description="Sequence of strategies to try.")
    hybrid_content: bool = Field(False, description="Combine related elements in ANTLR chunks.")

    @model_validator(mode='before')
    def handle_strategy_definition(cls, values):
        if values.get('strategy_sequence'):
            return values
        defined_types = sum(1 for field in ['grammar', 'parser', 'method'] if values.get(field) is not None)
        if defined_types == 0:
             raise ValueError("Chunking strategy must define one of: 'grammar', 'parser', 'method', or 'strategy_sequence'.")
        if defined_types > 1:
            raise ValueError("Chunking strategy must define only one of: 'grammar', 'parser', or 'method' if 'strategy_sequence' is not used.")
        if values.get('grammar') is not None and not values.get('entry_points'):
            raise ValueError("Chunking strategy with 'grammar' must also specify a non-empty list of 'entry_points'.")
        return values

class RecursiveSplitterParams(BaseModel):
    chunk_size: int = Field(1000, gt=0)
    chunk_overlap: int = Field(150, ge=0)

class LineSplitterParams(BaseModel):
    lines_per_chunk: int = Field(50, gt=0)

class SubChunkRecursiveSplitterParams(BaseModel):
    chunk_size: int = Field(500, gt=0, description="Chunk size for sub-chunking oversized chunks.")
    chunk_overlap: int = Field(50, ge=0, description="Overlap for sub-chunking.")

class ChunkingParameters(BaseModel):
    RecursiveSplitter: RecursiveSplitterParams = Field(default_factory=RecursiveSplitterParams)
    LineSplitter: LineSplitterParams = Field(default_factory=LineSplitterParams)
    SubChunker: SubChunkRecursiveSplitterParams = Field(default_factory=SubChunkRecursiveSplitterParams, description="Parameters for the secondary chunker used for oversized chunks.")

class ChunkingConfig(BaseModel):
    default_strategy: str = Field("RecursiveSplitter", description="Default agnostic method if no specific rule matches.")
    strategies: Dict[str, ChunkingStrategyConfig] = Field(default_factory=dict, description="Mapping of strategy names to their configurations.")
    parameters: ChunkingParameters = Field(default_factory=ChunkingParameters, description="Parameters for different chunking methods.")

# --- LLM Config --- (No changes)
class LLMProviderConfig(BaseModel):
    provider: str = Field(..., description="LLM provider (e.g., 'ollama', 'openai').")
    model_name: str = Field(..., description="Name of the specific LLM model.")
    base_url: Optional[str] = Field("http://localhost:11434", description="Base URL for Ollama API.")
    api_key_env: Optional[str] = Field(None, description="Environment variable name holding the API key.")
    parameters: Dict[str, Any] = Field(default_factory=dict, description="Parameters passed directly to the LLM API (e.g., temperature, max_tokens).")
    tokenizer_name: Optional[str] = Field(None, description="Specific tokenizer name for LLM context estimation.")
    context_buffer: int = Field(200, ge=0, description="Safety buffer (in tokens) below the LLM's context window limit.")
    max_context_tokens: Optional[int] = Field(None, gt=0, description="Explicit maximum context window size (in tokens) for this model, used by Semantiscan for prompt construction. Overrides inferred limits.")

class LLMConfig(BaseModel):
    default_provider: str = Field("ollama_default", description="Key of the default LLM provider configuration to use.")
    providers: Dict[str, LLMProviderConfig] = Field(default_factory=dict, description="Dictionary of available LLM provider configurations.")
    prompt_template_path: Optional[Path] = Field(None, description="Path to a custom RAG prompt template file.")
    enable_query_rewriting: bool = Field(False, description="Enable LLM query rewriting before retrieval.")
    query_rewrite_provider_key: Optional[str] = Field(None, description="Key of the LLM provider (from [llm.providers]) for query rewriting.")
    show_sources_in_text: bool = Field(True, description="Include the 'Sources Used' section in the text output format.")

    @field_validator('providers')
    @classmethod
    def check_default_provider_exists(cls, v, info):
        values = info.data
        default_key = values.get('default_provider')
        if default_key and default_key not in v:
            raise ValueError(f"Default LLM provider '{default_key}' is not defined in the 'providers' dictionary.")
        return v

    @model_validator(mode='after')
    def check_rewrite_provider(self) -> 'LLMConfig':
        if self.enable_query_rewriting:
            if not self.query_rewrite_provider_key:
                raise ValueError("If 'enable_query_rewriting' is true, 'query_rewrite_provider_key' must be set.")
            if self.query_rewrite_provider_key not in self.providers:
                 raise ValueError(f"LLM provider key '{self.query_rewrite_provider_key}' for query rewriting is not defined in [llm.providers].")
        return self

# --- Retrieval Config --- (No changes)
class RetrievalConfig(BaseModel):
    top_k: int = Field(10, gt=0, description="Max number of chunks to retrieve.")
    enable_hybrid_search: bool = Field(False, description="Enable hybrid search (Vector + BM25). Requires 'rank-bm25'.")
    bm25_k1: float = Field(1.5, gt=0, description="BM25 parameter k1 (controls term frequency saturation).")
    bm25_b: float = Field(0.75, ge=0, le=1, description="BM25 parameter b (controls document length normalization).")
    enrich_with_external_metadata: bool = Field(False, description="Fetch and include rich metadata from external store in query context.")

# --- File Discovery Config --- (No changes)
class DiscoveryConfig(BaseModel):
    use_gitignore: bool = Field(True, description="Whether to respect .gitignore files during file discovery. Requires 'gitignorefile'.")
    excluded_dirs: List[str] = Field(default_factory=lambda: ['__pycache__', 'node_modules', 'build', 'dist', 'venv', '.venv', '.git'], description="List of directory names to always exclude.")
    excluded_files: List[str] = Field(default_factory=list, description="List of file names to always exclude.")

# --- Git Ingestion Config --- (MODIFIED)
class IngestionGitConfig(BaseModel):
    default_ref: str = Field("HEAD", description="Default Git reference (branch, tag, commit) to ingest if not specified via CLI.")
    commit_message_filter_regex: List[str] = Field(default_factory=list, description="List of regex patterns to filter commit messages (skip storage/analysis if match).")
    enable_commit_llm_analysis: bool = Field(False, description="Enable LLM analysis (e.g., summarization) of commit messages.")
    commit_llm_provider_key: Optional[str] = Field(None, description="Key of the LLM provider (from [llm.providers]) to use for commit analysis.")
    # --- Updated Field ---
    ingestion_mode: Literal['snapshot', 'historical', 'historical_delta', 'incremental'] = Field(
        "snapshot",
        description="Mode for ingestion: 'snapshot', 'historical' (full snapshot per commit), 'historical_delta' (changed files per commit), 'incremental' (new commits)."
    )
    # --- End Updated Field ---
    historical_start_ref: Optional[str] = Field(
        None,
        description="Optional starting Git reference (commit hash) for 'historical' or 'historical_delta' modes. If None, starts from the beginning or last ingested commit."
    )

    @model_validator(mode='after')
    def check_llm_analysis_config(self) -> 'IngestionGitConfig':
        if self.enable_commit_llm_analysis and not self.commit_llm_provider_key:
            raise ValueError("If 'enable_commit_llm_analysis' is true, 'commit_llm_provider_key' must be set.")
        return self

# --- Ingestion Config --- (MODIFIED)
class IngestionConfig(BaseModel):
    git: IngestionGitConfig = Field(default_factory=IngestionGitConfig)
    # --- New Field ---
    embedding_workers: int = Field(
        default_factory=get_default_worker_count,
        gt=0,
        description="Number of parallel worker threads for embedding generation."
    )
    # --- End New Field ---
    # Add other ingestion settings here if needed, e.g., batch sizes

# --- Main App Config --- (MODIFIED)
class AppConfig(BaseModel):
    database: DatabaseConfig = Field(default_factory=DatabaseConfig)
    metadata_store: MetadataStoreConfig = Field(default_factory=MetadataStoreConfig)
    embeddings: EmbeddingsConfig = Field(default_factory=EmbeddingsConfig)
    chunking: ChunkingConfig = Field(default_factory=ChunkingConfig)
    ingestion: IngestionConfig = Field(default_factory=IngestionConfig) # Updated IngestionConfig
    llm: LLMConfig = Field(default_factory=LLMConfig)
    retrieval: RetrievalConfig = Field(default_factory=RetrievalConfig)
    logging: LoggingConfig = Field(default_factory=LoggingConfig)
    discovery: DiscoveryConfig = Field(default_factory=DiscoveryConfig)

    @model_validator(mode='after')
    def check_commit_llm_provider_exists(self) -> 'AppConfig':
        if self.ingestion.git.enable_commit_llm_analysis:
            provider_key = self.ingestion.git.commit_llm_provider_key
            if provider_key and provider_key not in self.llm.providers:
                raise ValueError(f"LLM provider key '{provider_key}' specified for commit analysis is not defined in [llm.providers].")
        return self

    @model_validator(mode='after')
    def check_enrichment_requires_store(self) -> 'AppConfig':
        if self.retrieval.enrich_with_external_metadata and not self.metadata_store.enable:
            raise ValueError("Cannot enable 'enrich_with_external_metadata' in [retrieval] if [metadata_store] is not enabled.")
        return self

    # --- Updated Validator ---
    @model_validator(mode='after')
    def check_historical_delta_requires_metadata_store(self) -> 'AppConfig':
        """Ensure metadata store is enabled if using historical/incremental/historical_delta modes."""
        required_modes = ['historical', 'historical_delta', 'incremental']
        mode = self.ingestion.git.ingestion_mode
        if mode in required_modes and not self.metadata_store.enable:
            raise ValueError(f"Ingestion mode '{mode}' requires the external metadata store to be enabled (metadata_store.enable = true) for state tracking.")
        return self
    # --- End Updated Validator ---
