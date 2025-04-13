from pydantic import BaseModel, Field, field_validator
from typing import List, Dict, Any, Optional

# --- Logging Config ---
class LoggingConfig(BaseModel):
    # Console logging level controlled by CLI verbosity flags primarily
    log_level_console: str = Field("INFO", description="Default console log level (INFO, DEBUG, WARNING, ERROR, CRITICAL). Overridden by CLI verbosity.")
    log_file_enabled: bool = Field(True, description="Enable logging to a file.")
    log_directory: str = Field("./semantiscan_logs", description="Directory to store log files.")
    # Example template: semantiscan_run_{timestamp:%Y%m%d_%H%M%S}.log
    log_filename_template: str = Field("semantiscan_run_{timestamp:%Y%m%d_%H%M%S}.log", description="Template for log filenames. Supports {timestamp} with format codes.")
    log_level_file: str = Field("DEBUG", description="Log level for the file (INFO, DEBUG, WARNING, ERROR, CRITICAL).")
    # Example format: %(asctime)s - %(name)s - %(levelname)s - %(message)s
    log_format: str = Field("%(asctime)s - %(name)-25s - %(levelname)-8s - %(message)s", description="Python logging format string for file logs.")
    # Rich handler manages console format/colors

    @field_validator('log_level_console', 'log_level_file')
    @classmethod
    def check_log_level(cls, v):
        allowed_levels = ["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"]
        if v.upper() not in allowed_levels:
            raise ValueError(f"Invalid log level: {v}. Must be one of {allowed_levels}")
        return v.upper()

# --- Database Config ---
class DatabaseConfig(BaseModel):
    type: str = "chromadb"
    path: str = "./semantiscan_db"
    collection_name: str = "codebase_default"

# --- Embedding Config ---
class EmbeddingModelConfig(BaseModel):
    provider: str # e.g., "sentence-transformers", "openai", "ollama"
    model_name: str
    # For sentence-transformers
    device: Optional[str] = "cpu"
    # For OpenAI / other APIs
    api_key_env: Optional[str] = None
    # Optional: Max tokens per API request (mainly for OpenAI)
    # Used for batching *and* for triggering sub-chunking if a single chunk exceeds this
    max_request_tokens: Optional[int] = 8000 # Default to a reasonable value if not set?
    # For Ollama
    base_url: Optional[str] = "http://localhost:11434"
    # Optional: Specify tokenizer for embedding token estimation (e.g., "cl100k_base" for OpenAI)
    # If None, fallback estimation will be used for sub-chunking checks.
    tokenizer_name: Optional[str] = None

class EmbeddingsConfig(BaseModel):
    default_model: str = "local_default"
    models: Dict[str, EmbeddingModelConfig] = Field(default_factory=dict)

# --- Chunking Config ---
class ChunkingStrategyConfig(BaseModel):
    extensions: List[str] = Field(default_factory=list)
    grammar: Optional[str] = None
    entry_points: Optional[List[str]] = None
    parser: Optional[str] = None
    method: Optional[str] = None

    @field_validator('entry_points')
    @classmethod
    def check_antlr_fields(cls, v, info):
        values = info.data
        grammar = values.get('grammar')
        if grammar and not v:
            raise ValueError("Chunking strategy with 'grammar' must also specify 'entry_points'")
        return v

    @field_validator('grammar', 'parser', 'method')
    @classmethod
    def check_exclusive_strategy_type(cls, v, info):
        # Placeholder for potential future validation if needed
        return v


class RecursiveSplitterParams(BaseModel):
    chunk_size: int = 1000
    chunk_overlap: int = 150

class LineSplitterParams(BaseModel):
    lines_per_chunk: int = 50

# --- Added Config for Sub-Chunking Oversized Chunks ---
class SubChunkRecursiveSplitterParams(BaseModel):
    # Chunk size should be comfortably smaller than embedding model token limits
    chunk_size: int = 500
    chunk_overlap: int = 50

class ChunkingParameters(BaseModel):
    RecursiveSplitter: RecursiveSplitterParams = Field(default_factory=RecursiveSplitterParams)
    LineSplitter: LineSplitterParams = Field(default_factory=LineSplitterParams)
    # Define parameters for the secondary splitter used on oversized chunks
    SubChunker: SubChunkRecursiveSplitterParams = Field(default_factory=SubChunkRecursiveSplitterParams)


class ChunkingConfig(BaseModel):
    default_strategy: str = "RecursiveSplitter"
    strategies: Dict[str, ChunkingStrategyConfig] = Field(default_factory=dict)
    parameters: ChunkingParameters = Field(default_factory=ChunkingParameters)

# --- LLM Config ---
class LLMProviderConfig(BaseModel):
    provider: str # e.g., "ollama", "openai"
    model_name: str
    base_url: Optional[str] = "http://localhost:11434"
    api_key_env: Optional[str] = None
    parameters: Dict[str, Any] = Field(default_factory=dict)
    tokenizer_name: Optional[str] = None
    context_buffer: int = 200

class LLMConfig(BaseModel):
    default_provider: str = "ollama_default"
    providers: Dict[str, LLMProviderConfig] = Field(default_factory=dict)

# --- Retrieval Config ---
class RetrievalConfig(BaseModel):
    top_k: int = 5

# --- Main Config ---
class AppConfig(BaseModel):
    database: DatabaseConfig = Field(default_factory=DatabaseConfig)
    embeddings: EmbeddingsConfig = Field(default_factory=EmbeddingsConfig)
    chunking: ChunkingConfig = Field(default_factory=ChunkingConfig)
    llm: LLMConfig = Field(default_factory=LLMConfig)
    retrieval: RetrievalConfig = Field(default_factory=RetrievalConfig)
    logging: LoggingConfig = Field(default_factory=LoggingConfig) # Added Logging config
