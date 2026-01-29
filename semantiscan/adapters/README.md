# SemantiScan Adapters

The adapters module provides a clean abstraction layer between SemantiScan's core functionality and backend implementations. This allows SemantiScan to operate either integrated with llmcore (recommended for production) or standalone with direct API calls.

## Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                     SemantiScan Core                            │
│  (chunking, retrieval, code analysis, git integration)          │
└───────────────────────────┬─────────────────────────────────────┘
                            │
                   Adapter Layer
          ┌─────────────────┼─────────────────┐
          ▼                 ▼                 ▼
┌─────────────────┐ ┌─────────────────┐ ┌─────────────────┐
│ EmbeddingAdapter│ │ StorageAdapter  │ │   LLMAdapter    │
│    Protocol     │ │    Protocol     │ │    Protocol     │
└────────┬────────┘ └────────┬────────┘ └────────┬────────┘
         │                   │                   │
    ┌────┴────┐         ┌────┴────┐         ┌────┴────┐
    │         │         │         │         │         │
┌───▼───┐ ┌───▼───┐ ┌───▼───┐ ┌───▼───┐ ┌───▼───┐ ┌───▼───┐
│LLMCore│ │ Stand-│ │LLMCore│ │ Stand-│ │LLMCore│ │ Stand-│
│Adapter│ │ alone │ │Adapter│ │ alone │ │Adapter│ │ alone │
└───────┘ └───────┘ └───────┘ └───────┘ └───────┘ └───────┘
    │         │         │         │         │         │
    ▼         ▼         ▼         ▼         ▼         ▼
┌───────────────────────────────────────────────────────────────┐
│               Backend Infrastructure                          │
│  llmcore (multi-provider)  │  OpenAI API  │  ChromaDB        │
└───────────────────────────────────────────────────────────────┘
```

## Quick Start

### With llmcore (Recommended)

```python
from llmcore import LLMCore
from semantiscan.adapters import (
    get_embedding_adapter,
    get_storage_adapter,
    get_llm_adapter,
)

# Initialize llmcore
core = LLMCore.from_config("llmcore.toml")

# Get adapters
embedding_adapter = get_embedding_adapter(llmcore_instance=core)
storage_adapter = get_storage_adapter(llmcore_instance=core)
llm_adapter = get_llm_adapter(llmcore_instance=core)

# Use adapters
embedding = embedding_adapter.embed("Hello world")
storage_adapter.add_documents("my_collection", ["doc1"], [embedding])
response = llm_adapter.generate("Summarize this code...")
```

### Standalone Mode

```python
import os
from semantiscan.adapters import (
    get_embedding_adapter,
    get_storage_adapter,
    get_llm_adapter,
)

# Set API key (or use env var OPENAI_API_KEY)
os.environ["OPENAI_API_KEY"] = "sk-..."

# Get standalone adapters
embedding_adapter = get_embedding_adapter()  # Uses OpenAI
storage_adapter = get_storage_adapter()       # Uses ChromaDB
llm_adapter = get_llm_adapter()               # Uses OpenAI

# Same interface as with llmcore!
embedding = embedding_adapter.embed("Hello world")
```

## Adapters

### EmbeddingAdapter

Generates text embeddings for semantic search.

**LLMCoreEmbeddingAdapter**: Uses llmcore's EmbeddingManager with caching, cost tracking, and multiple provider support.

**StandaloneEmbeddingAdapter**: Direct OpenAI API calls for simple deployments.

```python
# Protocol interface
class EmbeddingAdapterProtocol(Protocol):
    def embed(self, text: str) -> List[float]: ...
    def embed_batch(self, texts: List[str], batch_size: int = 100) -> List[List[float]]: ...
    @property
    def dimension(self) -> int: ...
    @property
    def model_info(self) -> Dict[str, Any]: ...
```

### StorageAdapter

Manages vector storage for document chunks.

**LLMCoreStorageAdapter**: Delegates to llmcore's storage system (ChromaDB, pgvector, etc.)

**StandaloneStorageAdapter**: Direct ChromaDB usage with in-memory or persistent storage.

```python
# Protocol interface
class StorageAdapterProtocol(Protocol):
    def create_collection(self, name: str, metadata: Optional[Dict] = None) -> bool: ...
    def delete_collection(self, name: str) -> bool: ...
    def list_collections(self) -> List[str]: ...
    def add_documents(self, collection: str, texts: List[str], 
                     embeddings: List[List[float]], metadata: Optional[List[Dict]] = None) -> List[str]: ...
    def query(self, collection: str, query_embedding: List[float], 
             top_k: int = 10) -> List[Dict[str, Any]]: ...
    def delete_documents(self, collection: str, ids: Optional[List[str]] = None) -> int: ...
    def get_collection_stats(self, collection: str) -> Dict[str, Any]: ...
```

### LLMAdapter

Generates text responses (for query synthesis, summarization, etc.)

**LLMCoreLLMAdapter**: Uses llmcore's multi-provider system with streaming support.

**StandaloneLLMAdapter**: Direct OpenAI API calls with support for custom base URLs.

```python
# Protocol interface
class LLMAdapterProtocol(Protocol):
    def generate(self, prompt: str, system_prompt: Optional[str] = None,
                max_tokens: int = 1024, temperature: float = 0.7) -> str: ...
    def generate_with_messages(self, messages: List[Dict[str, str]],
                              max_tokens: int = 1024, temperature: float = 0.7) -> str: ...
    @property
    def model_name(self) -> str: ...
    @property
    def provider_name(self) -> str: ...
```

## Configuration

Adapters use the unified configuration from `semantiscan.config.loader`:

```toml
# semantiscan.toml

[embedding]
model = "text-embedding-3-small"
dimensions = 1536
batch_size = 100

[storage]
backend = "chromadb"
persist_directory = "~/.semantiscan/data"
in_memory = false

[llm]
model = "gpt-4o-mini"
temperature = 0.7
max_tokens = 2048
```

Environment variables are also supported:

```bash
export SEMANTISCAN_EMBEDDING__MODEL=text-embedding-3-large
export SEMANTISCAN_LLM__TEMPERATURE=0.5
```

## Why This Architecture?

1. **Decoupling**: SemantiScan doesn't depend directly on specific APIs or libraries.

2. **Testability**: Adapters are easily mocked for unit testing.

3. **Flexibility**: Switch between llmcore (production) and standalone (development) without code changes.

4. **Single Interface**: Consistent API regardless of backend.

5. **Progressive Enhancement**: Start standalone, upgrade to llmcore for caching/observability.

## Performance Considerations

- **llmcore adapters** leverage embedding cache (in-memory + disk) for significant cost savings
- **Standalone adapters** make direct API calls - consider implementing client-side caching
- **Batch operations** (`embed_batch`) are more efficient than individual calls
- **Lazy imports** prevent heavy dependencies from slowing startup

## Dependencies

**Core** (always installed):
- `typing-extensions` (for Protocol support in older Python)

**Standalone extras** (`pip install semantiscan[standalone]`):
- `openai` - For embedding and LLM adapters
- `chromadb` - For storage adapter

**llmcore integration**:
- `llmcore` - Full infrastructure support
