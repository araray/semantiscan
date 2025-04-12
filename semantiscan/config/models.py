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
    grammar: Optional[str] = None # Name of the grammar (e.g., "Python3", "Java")
    entry_points: Optional[List[str]] = None # List of parser rule names (e.g., ["functionDef", "classDef"])
    # For Format-specific
    parser: Optional[str] = None # e.g., "PyYAML", "JSON", "TOML"
    # For Agnostic
    method: Optional[str] = None # e.g., "RecursiveSplitter", "LineSplitter", "WholeFile"

    @validator('entry_points', pre=True, always=True)
    def check_antlr_fields(cls, v, values):
        """Ensure entry_points is provided if grammar is specified."""
        grammar = values.get('grammar')
        if grammar and not v:
            raise ValueError("Chunking strategy with 'grammar' must also specify 'entry_points'")
        return v

    @validator('parser', 'method', pre=True, always=True)
    def check_exclusive_strategy_type(cls, v, values):
        """Ensure only one strategy type (antlr, format, agnostic) is defined."""
        defined_fields = [
            field for field in ['grammar', 'parser', 'method'] if values.get(field)
        ]
        if len(defined_fields) > 1:
            raise ValueError(f"Chunking strategy cannot define more than one of 'grammar', 'parser', 'method'. Found: {defined_fields}")
        return v


class RecursiveSplitterParams(BaseModel):
    chunk_size: int = 1000
    chunk_overlap: int = 150

class LineSplitterParams(BaseModel):
    lines_per_chunk: int = 50

class ChunkingParameters(BaseModel):
    RecursiveSplitter: RecursiveSplitterParams = Field(default_factory=RecursiveSplitterParams)
    LineSplitter: LineSplitterParams = Field(default_factory=LineSplitterParams)
    # ANTLR doesn't have generic parameters here; specific ones are grammar/entry_points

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
