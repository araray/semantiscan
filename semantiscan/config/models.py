from pydantic import BaseModel, Field, field_validator
from typing import List, Dict, Any, Optional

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
    api_key_env: Optional[str] = None # Env var name for API key
    # For Ollama (Added)
    base_url: Optional[str] = "http://localhost:11434" # Default Ollama URL

class EmbeddingsConfig(BaseModel):
    default_model: str = "local_default"
    models: Dict[str, EmbeddingModelConfig] = Field(default_factory=dict)

# --- Chunking Config ---
class ChunkingStrategyConfig(BaseModel):
    extensions: List[str] = Field(default_factory=list)
    # For ANTLR (Phase 3)
    grammar: Optional[str] = None
    entry_points: Optional[List[str]] = None
    # For Format-specific
    parser: Optional[str] = None
    # For Agnostic
    method: Optional[str] = None

    @field_validator('entry_points')
    @classmethod
    def check_antlr_fields(cls, v, info):
        """Ensure entry_points is provided if grammar is specified."""
        values = info.data
        grammar = values.get('grammar')
        if grammar and not v:
            raise ValueError("Chunking strategy with 'grammar' must also specify 'entry_points'")
        return v

    @field_validator('grammar', 'parser', 'method')
    @classmethod
    def check_exclusive_strategy_type(cls, v, info):
        """Ensure only one strategy type (antlr, format, agnostic) is defined."""
        # Note: This validation might need refinement as currently it allows multiple fields
        # if checked individually. A model-level validator might be better.
        return v


class RecursiveSplitterParams(BaseModel):
    chunk_size: int = 1000
    chunk_overlap: int = 150

class LineSplitterParams(BaseModel):
    lines_per_chunk: int = 50

class ChunkingParameters(BaseModel):
    RecursiveSplitter: RecursiveSplitterParams = Field(default_factory=RecursiveSplitterParams)
    LineSplitter: LineSplitterParams = Field(default_factory=LineSplitterParams)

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
