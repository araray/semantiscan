from pydantic import BaseModel, Field, validator
from typing import List, Dict, Any, Optional

# --- Database Config ---
class DatabaseConfig(BaseModel):
    type: str = "chromadb"
    path: str = "./semantiscan_db"
    collection_name: str = "codebase_default"

# --- Embedding Config ---
class EmbeddingModelConfig(BaseModel):
    provider: str
    model_name: str
    device: Optional[str] = "cpu" # Default to CPU
    api_key_env: Optional[str] = None # For potential future remote models

class EmbeddingsConfig(BaseModel):
    default_model: str = "local_default"
    models: Dict[str, EmbeddingModelConfig] = Field(default_factory=dict)

# --- Chunking Config ---
class ChunkingStrategyConfig(BaseModel):
    extensions: List[str] = Field(default_factory=list)
    # For ANTLR (Phase 3)
    # grammar: Optional[str] = None
    # entry_points: Optional[List[str]] = None
    # For Format-specific
    parser: Optional[str] = None # e.g., "PyYAML", "JSON", "TOML"
    # For Agnostic
    method: Optional[str] = None # e.g., "RecursiveSplitter", "LineSplitter", "WholeFile"

class RecursiveSplitterParams(BaseModel):
    chunk_size: int = 1000
    chunk_overlap: int = 150
    # separators: Optional[List[str]] = None # Let Langchain use defaults for now

class LineSplitterParams(BaseModel):
    lines_per_chunk: int = 50

class ChunkingParameters(BaseModel):
    RecursiveSplitter: RecursiveSplitterParams = Field(default_factory=RecursiveSplitterParams)
    LineSplitter: LineSplitterParams = Field(default_factory=LineSplitterParams)
    # WholeFile doesn't need parameters

class ChunkingConfig(BaseModel):
    default_strategy: str = "RecursiveSplitter" # Method name for fallback
    strategies: Dict[str, ChunkingStrategyConfig] = Field(default_factory=dict)
    parameters: ChunkingParameters = Field(default_factory=ChunkingParameters)

# --- Main Config ---
class AppConfig(BaseModel):
    database: DatabaseConfig = Field(default_factory=DatabaseConfig)
    embeddings: EmbeddingsConfig = Field(default_factory=EmbeddingsConfig)
    chunking: ChunkingConfig = Field(default_factory=ChunkingConfig)
    # llm: LLMConfig = Field(default_factory=LLMConfig) # Phase 4
    # retrieval: RetrievalConfig = Field(default_factory=RetrievalConfig) # Phase 5
