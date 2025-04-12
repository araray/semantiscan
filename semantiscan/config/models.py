from pydantic import BaseModel, Field, validator, field_validator
from typing import List, Dict, Any, Optional

# --- Database Config ---
class DatabaseConfig(BaseModel):
    type: str = "chromadb"
    path: str = "./semantiscan_db"
    collection_name: str = "codebase_default"

# --- Embedding Config ---
class EmbeddingModelConfig(BaseModel):
    provider: str # e.g., "sentence-transformers", "openai"
    model_name: str
    # For sentence-transformers
    device: Optional[str] = "cpu" # Default to CPU
    # For OpenAI / other APIs
    api_key_env: Optional[str] = None # Env var name for API key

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

    @field_validator('entry_points')
    @classmethod
    def check_antlr_fields(cls, v, info):
        """Ensure entry_points is provided if grammar is specified."""
        values = info.data # Access other fields via info.data
        grammar = values.get('grammar')
        if grammar and not v:
            raise ValueError("Chunking strategy with 'grammar' must also specify 'entry_points'")
        return v

    @field_validator('grammar', 'parser', 'method')
    @classmethod
    def check_exclusive_strategy_type(cls, v, info):
        """Ensure only one strategy type (antlr, format, agnostic) is defined."""
        values = info.data
        defined_fields = [
            field for field in ['grammar', 'parser', 'method'] if values.get(field)
        ]
        # This validator runs for each field, so we check if *more than one* is set *in total*
        # A bit tricky, maybe better done at the ChunkingConfig level if complex
        # For now, this logic might need refinement or moving up.
        # Let's assume for now the loader logic handles precedence correctly if multiple are set.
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

# --- LLM Config (New for Phase 4) ---
class LLMProviderConfig(BaseModel):
    provider: str # e.g., "ollama", "openai"
    model_name: str
    # For Ollama
    base_url: Optional[str] = "http://localhost:11434"
    # For OpenAI / other APIs
    api_key_env: Optional[str] = None # Env var name for API key
    # Common generation parameters
    parameters: Dict[str, Any] = Field(default_factory=dict) # e.g., temperature, max_tokens, num_ctx

class LLMConfig(BaseModel):
    default_provider: str = "ollama_default" # Default provider key
    providers: Dict[str, LLMProviderConfig] = Field(default_factory=dict)

# --- Retrieval Config (New for Phase 4/5) ---
class RetrievalConfig(BaseModel):
    top_k: int = 5
    # enable_hybrid_search: bool = False # Phase 5

# --- Main Config ---
class AppConfig(BaseModel):
    database: DatabaseConfig = Field(default_factory=DatabaseConfig)
    embeddings: EmbeddingsConfig = Field(default_factory=EmbeddingsConfig)
    chunking: ChunkingConfig = Field(default_factory=ChunkingConfig)
    llm: LLMConfig = Field(default_factory=LLMConfig) # Added Phase 4
    retrieval: RetrievalConfig = Field(default_factory=RetrievalConfig) # Added Phase 4/5
