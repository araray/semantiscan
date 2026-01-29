# SemantiScan Configuration System

The configuration system provides unified, hierarchical configuration management with multiple sources and validation.

## Configuration Sources (Priority Order)

Configuration is merged in this order (later sources override earlier):

1. **Built-in Defaults** - Sensible defaults for all settings
2. **Auto-discovered Config File** - Found by searching upward from CWD
3. **Explicit Config File** - Passed to `load_config(config_file=...)`
4. **llmcore Config** - Extracted from llmcore's `[semantiscan]` section
5. **Environment Variables** - `SEMANTISCAN_SECTION__KEY=value`
6. **Runtime Overrides** - Passed to `load_config(overrides={...})`

## Quick Start

```python
from semantiscan.config import load_config, validate_config

# Load with all defaults and auto-discovery
config = load_config()

# Load from specific file
config = load_config(config_file="./my_config.toml")

# Load with runtime overrides
config = load_config(
    overrides={
        "chunking": {"chunk_size": 2000},
        "retrieval": {"top_k": 20},
    }
)

# Validate configuration
errors = validate_config(config)
if errors:
    print("Configuration errors:", errors)
```

## Configuration File Format

SemantiScan looks for configuration in these files (searched upward from CWD):

- `semantiscan.toml`
- `.semantiscan.toml`
- `pyproject.toml` (under `[tool.semantiscan]`)

### Full Configuration Reference

```toml
# semantiscan.toml

[chunking]
chunk_size = 1500           # Target chunk size in tokens
chunk_overlap = 200         # Overlap between chunks
min_chunk_size = 100        # Minimum chunk size
max_chunk_size = 4000       # Maximum chunk size
strategy = "recursive"      # recursive, semantic, ast
respect_boundaries = true   # Respect code boundaries
include_metadata = true     # Include file/line metadata

[retrieval]
top_k = 10                  # Number of results
similarity_threshold = 0.5  # Minimum similarity score
rerank = false              # Enable reranking
rerank_model = ""           # Reranking model
hybrid_search = true        # Use hybrid search
bm25_weight = 0.3           # BM25 weight in hybrid
vector_weight = 0.7         # Vector weight in hybrid
context_window = 2          # Surrounding chunks to include

[indexing]
batch_size = 100            # Documents per batch
parallel_workers = 4        # Parallel workers
skip_hidden = true          # Skip hidden files
skip_binary = true          # Skip binary files
max_file_size_mb = 10       # Max file size

# Supported file extensions
supported_extensions = [
    ".py", ".js", ".ts", ".jsx", ".tsx",
    ".java", ".c", ".cpp", ".h", ".hpp",
    ".go", ".rs", ".rb", ".php", ".cs",
    ".md", ".txt", ".rst", ".json", ".yaml",
]

# Patterns to exclude
exclude_patterns = [
    "__pycache__", "node_modules", ".git",
    "venv", ".venv", "build", "dist",
]

[git]
respect_gitignore = true    # Honor .gitignore
include_git_metadata = true # Include commit info
track_history = false       # Track file history
max_history_depth = 10      # Max commits per file

[discovery]
follow_symlinks = false     # Follow symbolic links
max_depth = 20              # Max directory depth
include_hidden = false      # Include hidden files
detect_encoding = true      # Auto-detect encoding
fallback_encoding = "utf-8" # Fallback encoding

[embedding]
model = "text-embedding-3-small"
dimensions = 1536
batch_size = 100
retry_count = 3
retry_delay = 1.0

[storage]
backend = "chromadb"        # chromadb, pgvector
persist_directory = ""      # Persistent storage dir
collection_name = "semantiscan"
in_memory = true

[llm]
model = "gpt-4o-mini"
temperature = 0.7
max_tokens = 2048
timeout = 60

[logging]
level = "INFO"
format = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
file = ""                   # Log file path

[cache]
enabled = true
directory = "~/.cache/semantiscan"
max_size_mb = 500
ttl_hours = 168             # 1 week
```

## Environment Variables

Use the `SEMANTISCAN_` prefix with double underscore for section separation:

```bash
# Chunking settings
export SEMANTISCAN_CHUNKING__CHUNK_SIZE=2000
export SEMANTISCAN_CHUNKING__STRATEGY=semantic

# Retrieval settings
export SEMANTISCAN_RETRIEVAL__TOP_K=20
export SEMANTISCAN_RETRIEVAL__HYBRID_SEARCH=true

# LLM settings
export SEMANTISCAN_LLM__MODEL=gpt-4o
export SEMANTISCAN_LLM__TEMPERATURE=0.5

# Boolean values
export SEMANTISCAN_INDEXING__SKIP_HIDDEN=true
export SEMANTISCAN_CACHE__ENABLED=false
```

Type conversion is automatic:
- `true`, `yes`, `1` → `True`
- `false`, `no`, `0` → `False`
- Integers → `int`
- Decimals → `float`
- Everything else → `str`

## llmcore Integration

When using llmcore, add a `[semantiscan]` section to your llmcore config:

```toml
# llmcore.toml

[semantiscan]
chunking.chunk_size = 2000
retrieval.top_k = 15

[semantiscan.indexing]
batch_size = 50
parallel_workers = 8
```

Then pass it to load_config:

```python
llmcore_semantiscan_config = llmcore.get_config().get("semantiscan", {})
config = load_config(llmcore_config=llmcore_semantiscan_config)
```

## Validation

The `validate_config` function checks for common errors:

```python
from semantiscan.config import load_config, validate_config

config = load_config()
errors = validate_config(config)

# Validated constraints:
# - chunk_size in [min_chunk_size, max_chunk_size]
# - chunk_overlap < chunk_size
# - strategy in ["recursive", "semantic", "ast"]
# - top_k in [1, 1000]
# - similarity_threshold in [0.0, 1.0]
# - temperature in [0.0, 2.0]
# - Various numeric fields > 0
```

## API Reference

### `load_config(...) -> Dict[str, Any]`

Load configuration from multiple sources.

**Parameters:**
- `config_file`: Path to explicit config file
- `llmcore_config`: Config dict from llmcore
- `overrides`: Runtime override dict
- `auto_discover`: Whether to search for config files (default: True)
- `include_env`: Whether to read environment variables (default: True)

**Returns:** Merged configuration dict

### `validate_config(config) -> List[str]`

Validate configuration values.

**Returns:** List of error messages (empty if valid)

### `get_default_config() -> Dict[str, Any]`

Get a copy of the default configuration.

### `find_config_file(...) -> Optional[Path]`

Find a config file by searching upward from a directory.
