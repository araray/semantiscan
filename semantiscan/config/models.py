from pydantic import BaseModel, Field, field_validator, model_validator, DirectoryPath, FilePath
from typing import List, Dict, Any, Optional

# --- Logging Config ---
# (LoggingConfig remains the same)
class LoggingConfig(BaseModel):
    log_level_console: str = Field("INFO", description="Default console log level (INFO, DEBUG, WARNING, ERROR, CRITICAL). Overridden by CLI verbosity.")
    log_file_enabled: bool = Field(True, description="Enable logging to a file.")
    log_directory: DirectoryPath = Field("./semantiscan_logs", description="Directory to store log files.")
    log_filename_template: str = Field("semantiscan_run_{timestamp:%Y%m%d_%H%M%S}.log", description="Template for log filenames. Supports {timestamp} with format codes.")
    log_level_file: str = Field("DEBUG", description="Log level for the file (INFO, DEBUG, WARNING, ERROR, CRITICAL).")
    log_format: str = Field("%(asctime)s [%(levelname)-8s] %(name)-25s - %(message)s (%(filename)s:%(lineno)d)", description="Python logging format string for file logs.")

    @field_validator('log_level_console', 'log_level_file')
    @classmethod
    def check_log_level(cls, v):
        allowed_levels = ["DEBUG", "INFO", "VERBOSE", "WARNING", "ERROR", "CRITICAL"]
        level_upper = v.upper()
        if level_upper not in allowed_levels:
            raise ValueError(f"Invalid log level: {v}. Must be one of {allowed_levels}")
        return level_upper

# --- Database Config ---
# (DatabaseConfig remains the same)
class DatabaseConfig(BaseModel):
    type: str = Field("chromadb", description="Type of vector database (only chromadb supported).")
    path: DirectoryPath = Field("./semantiscan_db", description="Path to the directory where ChromaDB stores its data.")
    collection_name: str = Field("codebase_default", description="Name of the collection within ChromaDB.")

# --- Embedding Config ---
# (EmbeddingModelConfig and EmbeddingsConfig remain the same)
class EmbeddingModelConfig(BaseModel):
    provider: str = Field(..., description="Embedding provider (e.g., 'sentence-transformers', 'openai', 'ollama').")
    model_name: str = Field(..., description="Name of the specific model to use.")
    device: Optional[str] = Field("cpu", description="Device for local models ('cpu', 'cuda', 'mps').")
    api_key_env: Optional[str] = Field(None, description="Environment variable name holding the API key.")
    max_request_tokens: Optional[int] = Field(8000, description="Max tokens per API request batch & for sub-chunking limit.")
    base_url: Optional[str] = Field("http://localhost:11434", description="Base URL for Ollama API.")
    tokenizer_name: Optional[str] = Field(None, description="Specific tokenizer name (e.g., 'cl100k_base') for token estimation.")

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

# --- Chunking Config (Validation Fix) ---
class ChunkingStrategyConfig(BaseModel):
    extensions: List[str] = Field(default_factory=list, description="File extensions this strategy applies to.")
    # ANTLR specific
    grammar: Optional[str] = Field(None, description="Name of the ANTLR grammar (must match generated parser package).")
    entry_points: Optional[List[str]] = Field(None, description="ANTLR rule names to treat as chunk boundaries.")
    # Format specific
    parser: Optional[str] = Field(None, description="Name of the format-specific parser (e.g., 'PyYAML', 'JSON', 'TOML').")
    # Agnostic specific
    method: Optional[str] = Field(None, description="Name of the agnostic chunking method (e.g., 'RecursiveSplitter', 'LineSplitter', 'WholeFile').")

    # --- Use model_validator for cross-field checks ---
    @model_validator(mode='after')
    def check_strategy_definition(self) -> 'ChunkingStrategyConfig':
        # Check that only one strategy type is defined
        defined_types = sum(1 for field in [self.grammar, self.parser, self.method] if field is not None)
        if defined_types == 0:
             # Allow empty strategy definition? Or raise error?
             # Assuming an empty strategy might be valid if it's just holding extensions for a default fallback?
             # If a strategy *must* define one type, raise error here.
             # raise ValueError("Chunking strategy must define one of: 'grammar', 'parser', or 'method'.")
             pass # Allow empty for now, maybe default strategy handles it
        elif defined_types > 1:
            raise ValueError("Chunking strategy must define only one of: 'grammar', 'parser', or 'method'.")

        # Check grammar/entry_points dependency
        # This check runs *after* grammar and entry_points fields have been individually validated/assigned.
        if self.grammar is not None and not self.entry_points:
            # Check if entry_points is None or an empty list
            raise ValueError("Chunking strategy with 'grammar' must also specify a non-empty list of 'entry_points'.")

        return self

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

# --- LLM Config ---
# (LLMProviderConfig and LLMConfig remain the same)
class LLMProviderConfig(BaseModel):
    provider: str = Field(..., description="LLM provider (e.g., 'ollama', 'openai').")
    model_name: str = Field(..., description="Name of the specific LLM model.")
    base_url: Optional[str] = Field("http://localhost:11434", description="Base URL for Ollama API.")
    api_key_env: Optional[str] = Field(None, description="Environment variable name holding the API key.")
    parameters: Dict[str, Any] = Field(default_factory=dict, description="Parameters passed to the LLM API (e.g., temperature, num_ctx, max_tokens).")
    tokenizer_name: Optional[str] = Field(None, description="Specific tokenizer name for LLM context estimation.")
    context_buffer: int = Field(200, ge=0, description="Safety buffer (in tokens) below the LLM's context window limit.")

class LLMConfig(BaseModel):
    default_provider: str = Field("ollama_default", description="Key of the default LLM provider configuration to use.")
    providers: Dict[str, LLMProviderConfig] = Field(default_factory=dict, description="Dictionary of available LLM provider configurations.")

    @field_validator('providers')
    @classmethod
    def check_default_provider_exists(cls, v, info):
        values = info.data
        default_key = values.get('default_provider')
        if default_key and default_key not in v:
            raise ValueError(f"Default LLM provider '{default_key}' is not defined in the 'providers' dictionary.")
        return v

# --- Retrieval Config ---
# (RetrievalConfig remains the same)
class RetrievalConfig(BaseModel):
    top_k: int = Field(5, gt=0, description="Max number of chunks to retrieve.")
    enable_hybrid_search: bool = Field(False, description="Enable hybrid search (Vector + BM25). Requires 'rank-bm25'.")

# --- File Discovery Config ---
# (DiscoveryConfig remains the same)
class DiscoveryConfig(BaseModel):
    use_gitignore: bool = Field(True, description="Whether to respect .gitignore files during file discovery. Requires 'gitignorefile'.")
    excluded_dirs: List[str] = Field(default_factory=lambda: ['__pycache__', 'node_modules', 'build', 'dist', 'venv', '.venv'], description="List of directory names to always exclude.")
    excluded_files: List[str] = Field(default_factory=list, description="List of file names to always exclude.")

# --- Main App Config ---
# (AppConfig remains the same)
class AppConfig(BaseModel):
    database: DatabaseConfig = Field(default_factory=DatabaseConfig)
    embeddings: EmbeddingsConfig = Field(default_factory=EmbeddingsConfig)
    chunking: ChunkingConfig = Field(default_factory=ChunkingConfig)
    llm: LLMConfig = Field(default_factory=LLMConfig)
    retrieval: RetrievalConfig = Field(default_factory=RetrievalConfig)
    logging: LoggingConfig = Field(default_factory=LoggingConfig)
    discovery: DiscoveryConfig = Field(default_factory=DiscoveryConfig)
