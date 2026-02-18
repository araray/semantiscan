# Chunking Strategies in Semantiscan (Beyond ANTLR)

> **Applies to:** semantiscan ≥ 0.23.x

While semantiscan's ANTLR-based chunking provides deep syntax-aware parsing for
supported programming languages, a production RAG system [^1] needs effective
processing of *all* files in a codebase — including languages without ANTLR grammars,
configuration files, documentation, logs, and other text formats.

Semantiscan addresses this with a layered chunking architecture:

1. **Tree-sitter** — AST-aware chunking for 100+ languages (no grammar setup required)
2. **Format-specific parsers** — dedicated parsers for YAML, JSON, TOML, XML
3. **Agnostic strategies** — text-splitting algorithms for any file type
4. **Protocol-based chunking** — the higher-level `ChunkerProtocol` abstraction layer
5. **Contextual enrichment** — LLM-generated situating summaries per chunk
6. **Sub-chunking** — safety net for oversized chunks before embedding

This guide covers items 1–6 in depth.  For ANTLR-based chunking, see
[adding_antlr4_parsers.md](adding_antlr4_parsers.md).


## Table of Contents

1. [Architecture Overview](#1-architecture-overview)
2. [Tree-sitter Strategy (Recommended)](#2-tree-sitter-strategy-recommended)
3. [The ChunkingEngine (Core Orchestration)](#3-the-chunkingengine-core-orchestration)
4. [Format-Specific Strategies](#4-format-specific-strategies)
5. [Agnostic Strategies](#5-agnostic-strategies)
6. [Sub-Chunking Safety Net](#6-sub-chunking-safety-net)
7. [Protocol-Based Chunking Layer](#7-protocol-based-chunking-layer)
8. [Contextual Chunk Enrichment](#8-contextual-chunk-enrichment)
9. [Customization & Extension](#9-customization--extension)
10. [Choosing the Right Strategy](#10-choosing-the-right-strategy)


## 1. Architecture Overview

Semantiscan has two chunking layers that serve different integration points:

```
┌─────────────────────────────────────────────────────────────────┐
│  Protocol Layer (semantiscan/chunking/)                         │
│  ChunkerProtocol → TextChunker, TreeSitterAdapter, Markdown     │
│  Used by: semantiscan.api, new CLI (ask, index)                 │
├─────────────────────────────────────────────────────────────────┤
│  Core Engine (semantiscan/core/chunking/)                       │
│  ChunkingEngine → format_strategy, agnostic_strategy,           │
│                   antlr_strategy, treesitter                    │
│  Used by: IngestionPipeline (pipelines/ingest.py)               │
└─────────────────────────────────────────────────────────────────┘
```

Both layers ultimately produce chunk objects ready for embedding.  The protocol
layer (`semantiscan/chunking/`) provides the modern, integration-friendly API.
The core engine (`semantiscan/core/chunking/`) handles the full configuration-driven
strategy dispatch used during batch ingestion.

### Key source files

| File | Purpose |
|------|---------|
| `semantiscan/core/chunking/engine.py` | `ChunkingEngine` — strategy dispatch for ingestion |
| `semantiscan/core/chunking/strategies/treesitter.py` | `TreeSitterChunker` — AST-aware chunking via tree-sitter |
| `semantiscan/core/chunking/strategies/format_strategy.py` | YAML, JSON, TOML parsers |
| `semantiscan/core/chunking/strategies/agnostic_strategy.py` | RecursiveSplitter, LineSplitter, WholeFile |
| `semantiscan/chunking/__init__.py` | `get_chunker()` factory, `detect_language()` |
| `semantiscan/chunking/base.py` | `ChunkerProtocol` definition |
| `semantiscan/chunking/text.py` | `TextChunker` (recursive text splitter) |
| `semantiscan/chunking/contextual.py` | Contextual chunk enrichment |
| `semantiscan/config_models.py` | Configuration Pydantic models (`ChunkingParameters`, etc.) |
| `semantiscan/data_models.py` | Data models (`Chunk`, etc.) |
| `semantiscan/config/loader.py` | Configuration loading |


## 2. Tree-sitter Strategy (Recommended)

**Added in v0.17.x.** Tree-sitter is the recommended chunking strategy for
programming languages.  It provides AST-aware parsing for 100+ languages
out of the box, with no grammar files to build and no JRE dependency.

**Code:** `semantiscan/core/chunking/strategies/treesitter.py`

**Dependency:** `pip install tree-sitter-languages` (or `pip install semantiscan[tree-sitter]`)

### How it works

1. The `TreeSitterChunker` parses source code into an Abstract Syntax Tree (AST)
   using the `tree-sitter-languages` package
2. It identifies semantic node types per language (functions, classes, methods,
   interfaces, structs, etc.) using a language-specific configuration in
   `LANGUAGE_NODE_TYPES`
3. It extracts these logical units as chunks, preserving code boundaries — never
   splitting mid-function
4. Docstrings and decorators are included with their associated definitions
5. Nested structures (methods within classes) are handled correctly

### Supported languages

Tree-sitter has explicit node-type configuration for 14 languages:

Python, JavaScript, TypeScript, TSX, Go, Rust, Java, C, C++, C#, Ruby, PHP,
Kotlin, Scala

For an additional 25+ languages, tree-sitter falls back to `DEFAULT_NODE_TYPES`
which recognize common patterns (`function_definition`, `class_declaration`, etc.).

The full extension → language mapping covers 45+ extensions including shell
scripts, SQL, Swift, Dart, Elixir, Haskell, OCaml, Markdown, and more.

### Usage

```python
from semantiscan.core.chunking.strategies.treesitter import TreeSitterChunker

chunker = TreeSitterChunker(
    max_chunk_size=512,
    min_chunk_size=50,
    chunk_overlap=30,
)

# Chunk a file
chunks = chunker.chunk_file(Path("src/main.py"))

# Or chunk content directly
chunks = chunker.chunk_content(content, "src/main.py", language="python")
```

### Configuration

```toml
[semantiscan.chunking]
default_strategy = "tree_sitter"  # Use tree-sitter as the default

[semantiscan.chunking.parameters.TreeSitter]
max_chunk_size = 512
min_chunk_size = 50
chunk_overlap = 30
```

### Graceful fallback

If `tree-sitter-languages` is not installed, the `TreeSitterChunker` detects
this at import time (`TSL_AVAILABLE = False`) and the factory falls back to
`TextChunker`.  A log message advises installing the dependency.

### When to use tree-sitter vs. ANTLR

| Factor | Tree-sitter | ANTLR |
|--------|-------------|-------|
| Setup effort | `pip install tree-sitter-languages` | JRE + ANTLR JAR + grammar build |
| Language coverage | 100+ built-in | ~10 (must add grammars manually) |
| Granularity | Function/class level | Function/class + hybrid content chunks |
| Custom grammars | Not supported | Full custom grammar support |
| Best for | Broad coverage, quick setup | Deep parsing of specific languages |

**Recommendation:** Use tree-sitter as the default strategy for broad language
coverage.  Use ANTLR for languages where you need custom hybrid content chunks
or very fine-grained AST control.


## 3. The ChunkingEngine (Core Orchestration)

The `ChunkingEngine` is the central strategy dispatcher used by the ingestion
pipeline.

**Code:** `semantiscan/core/chunking/engine.py`

### Workflow

```
Config → ChunkingEngine → Strategy Function → Chunk objects
```

1. **Initialization (`__init__`):** Reads the `[chunking]` (or
   `[semantiscan.chunking]` in unified mode) configuration section.

2. **Building the extension map (`_build_extension_map`):** Creates an internal
   lookup table mapping file extensions to strategy functions and their parameters.

3. **Strategy selection (`get_strategy`):** For each file, looks up the extension
   in the map.  If found, returns the matching function and parameters.  If not,
   falls back to `default_strategy`.

4. **Execution (`chunk_file`):** Reads the file content, calls `get_strategy`,
   executes the strategy function, and returns a list of `Chunk` objects (defined
   in `semantiscan/data_models.py`).


## 4. Format-Specific Strategies

These strategies handle files with well-defined, non-code structures.  They use
the `parser` key in configuration.

**Code:** `semantiscan/core/chunking/strategies/format_strategy.py`

**Registration:** Each function is mapped to a key in the `format_strategy_map`
dictionary at the bottom of the file.

### a) YAML (`parser = "PyYAML"`)

**Function:** `chunk_yaml`

**Library:** [PyYAML](https://pyyaml.org/) (`yaml.safe_load_all`)

YAML supports multiple documents in one file, separated by `---`.  This strategy
respects that structure — each document becomes a separate `Chunk`.  Documents are
re-serialized with `yaml.dump(sort_keys=False)` to preserve formatting.

On parse error, falls back to `chunk_as_whole_file`.

```toml
[chunking.strategies.yaml_config]
extensions = [".yaml", ".yml"]
parser = "PyYAML"
```

### b) JSON (`parser = "JSON"`)

**Function:** `chunk_json`

**Library:** Python's built-in `json` module

Validates the JSON structure, then re-serializes with `json.dumps(indent=2)` as
a single chunk.  This whole-file approach ensures the entire configuration or data
structure is indexed together.

For very large JSON files, the chunk may exceed embedding token limits and trigger
sub-chunking (see [Section 6](#6-sub-chunking-safety-net)).

On parse error, falls back to `chunk_as_whole_file`.

```toml
[chunking.strategies.json_data]
extensions = [".json"]
parser = "JSON"
```

### c) TOML (`parser = "TOML"`)

**Function:** `chunk_toml`

**Library:** `toml` (`toml.loads`)

Validates the TOML structure, then creates a single chunk with the **original raw
content** (not re-serialized).  This preserves comments and formatting that are
critical for configuration file readability.

On parse error, falls back to `chunk_as_whole_file`.

```toml
[chunking.strategies.toml_config]
extensions = [".toml"]
parser = "TOML"
```


## 5. Agnostic Strategies

These strategies apply general text-splitting algorithms regardless of file format.
They use the `method` key in configuration.

**Code:** `semantiscan/core/chunking/strategies/agnostic_strategy.py`

**Registration:** Functions mapped to keys in `agnostic_strategy_map`.

**Parameters:** Configured under `[chunking.parameters]` and accessed via Pydantic
models in `semantiscan/config_models.py` (`ChunkingParameters` class with nested
models like `RecursiveSplitterParams`).

### a) Recursive Character Splitting (`method = "RecursiveSplitter"`)

**Function:** `chunk_with_recursive_splitter`

The most sophisticated agnostic method.  Recursively tries to split text using a
hierarchy of separators: `"\n\n"` → `"\n"` → `" "` → `""`, preferring larger
boundaries.  Produces chunks close to `chunk_size` characters with `chunk_overlap`
characters of context overlap.

This is the recommended default for unstructured text, Markdown, READMEs, and
any file type without a dedicated parser [^3].

```toml
[chunking.strategies.markdown_docs]
extensions = [".md", ".mkd", ".mdx"]
method = "RecursiveSplitter"

[chunking.parameters.RecursiveSplitter]
chunk_size = 800      # Target size. Balance vs. embedding limits.
chunk_overlap = 100   # Context overlap. Typically 10-20% of chunk_size.
```

### b) Line Splitting (`method = "LineSplitter"`)

**Function:** `chunk_with_line_splitter`

Splits content into lines and groups them into chunks of `lines_per_chunk` lines.
Best for data where the semantic unit is a line or fixed group of lines — log
files, stack traces, tabular text.

No context overlap between chunks.

```toml
[chunking.strategies.log_files]
extensions = [".log", ".trace"]
method = "LineSplitter"

[chunking.parameters.LineSplitter]
lines_per_chunk = 50
```

### c) Whole File (`method = "WholeFile"`)

**Function:** `chunk_as_whole_file`

Creates exactly one chunk containing the entire file content.  Use for small
files where splitting would destroy context (`.gitignore`, `.env`, short configs).
Also used as the fallback when format-specific parsers encounter errors.

For large files, this relies entirely on sub-chunking — use deliberately.

```toml
[chunking.strategies.small_configs]
extensions = [".cfg", ".ini", ".env", ".properties"]
method = "WholeFile"
```

### d) Default Strategy (`default_strategy`)

The strategy applied when no extension-specific rule matches:

```toml
[chunking]
default_strategy = "RecursiveSplitter"  # Good general default
```

The engine uses the parameters from `[chunking.parameters.<MethodName>]` for
the chosen default method.


## 6. Sub-Chunking Safety Net

After any primary strategy produces chunks, the ingestion pipeline performs a
size check against the embedding model's token limit.

**Code:** `semantiscan/pipelines/ingest.py` (within the `run` method)

### Process

1. **Token estimation:** Estimates token count using a tokenizer appropriate for
   the embedding model (typically [tiktoken](https://github.com/openai/tiktoken)
   [^4]).  Falls back to a character-count heuristic if tiktoken is unavailable.

2. **Size check:** Compares estimated tokens against `max_request_tokens` from
   the embedding model configuration (`[embeddings.models.<key>]`).

3. **Sub-chunking:** Oversized chunks are split using a secondary
   `RecursiveCharacterTextSplitter` configured via `[chunking.parameters.SubChunker]`.

```toml
[chunking.parameters.SubChunker]
chunk_size = 500     # Target size for sub-chunks (MUST be < max_request_tokens)
chunk_overlap = 50   # Overlap for sub-chunks
```

Sub-chunks replace the original oversized chunk before embedding.  Metadata is
inherited from the parent chunk with an added sub-chunk index.

This is a safety net, not a primary strategy.  If you frequently see sub-chunking
in logs, consider adjusting your primary strategy's `chunk_size` parameter.


## 7. Protocol-Based Chunking Layer

The higher-level chunking abstraction in `semantiscan/chunking/` provides a
clean protocol-based API used by the modern code paths (API layer, new CLI).

**Code:** `semantiscan/chunking/`

### ChunkerProtocol

```python
# semantiscan/chunking/base.py

@runtime_checkable
class ChunkerProtocol(Protocol):
    def chunk(
        self,
        content: str,
        language: str,
        file_path: str,
    ) -> list[ProcessedChunk]:
        ...
```

All chunkers implementing this protocol accept raw text content, a language name,
and a file path, and return a list of `ProcessedChunk` objects ready for embedding.

### Available implementations

| Chunker | Strategy name | Description |
|---------|---------------|-------------|
| `TextChunker` | `"text"` / `"recursive"` | Recursive text splitting with separator hierarchy |
| Tree-sitter adapter | `"tree_sitter"` | Wraps `TreeSitterChunker` to satisfy `ChunkerProtocol` |
| Markdown chunker | `"markdown"` | TextChunker with markdown-aware separators (`## `, `### `, etc.) |
| Hybrid chunker | `"hybrid"` | Per-file-type dispatch (delegates to appropriate chunker) |

### Factory function

```python
from semantiscan.chunking import get_chunker, detect_language

# Create a chunker by strategy name
chunker = get_chunker(
    "tree_sitter",
    chunk_size=1500,
    min_chunk_size=50,
    overlap=50,
)

# Detect language from file extension
lang = detect_language(Path("src/main.py"))  # "python"

# Chunk content
chunks = chunker.chunk(content, lang, "src/main.py")
```

### Language detection

`detect_language()` maps file extensions to language names using a configurable
language map.  The built-in map covers 40+ extensions.  Override it from
configuration:

```python
from semantiscan.chunking import configure_language_map

configure_language_map({
    "python": {"extensions": [".py", ".pyw"]},
    "typescript": {"extensions": [".ts", ".tsx"]},
    # ...
})
```

This integrates with the `[semantiscan.chunking.languages.*]` configuration section.


## 8. Contextual Chunk Enrichment

Semantiscan implements Anthropic's contextual retrieval technique to improve
retrieval quality by prepending a short situating summary to each chunk before
embedding.

**Code:** `semantiscan/chunking/contextual.py`

### Why it matters

A chunk like `return self.users[id]` is semantically meaningless without knowing
it's inside an authentication module.  Contextual enrichment addresses this by
using an LLM to generate a brief summary (50–100 tokens) that places the chunk
in the context of its parent document.

Anthropic reports a 49% reduction in failed retrievals from contextual retrieval
alone, and 67% when combined with hybrid search and reranking — the full pipeline
semantiscan implements.

### How it works

```python
from semantiscan.chunking.contextual import enrich_chunk

enriched = await enrich_chunk(
    chunk,
    document_content=full_file_content,
    llm=llm_protocol_instance,
    max_context_tokens=100,
)
```

1. The full document content (truncated to ~8000 characters) and the target chunk
   are assembled into a structured prompt
2. The LLM generates a concise situating context
3. The context is prepended to the chunk content
4. On failure, the original chunk is returned unchanged (graceful degradation)

### The prompt

```
<document>
{document_content}
</document>

Here is the chunk we want to situate within the whole document:

<chunk>
{chunk_content}
</chunk>

Please give a short succinct context to situate this chunk within the overall
document for the purposes of improving search retrieval of the chunk.
Answer only with the succinct context and nothing else.
```

### Tradeoffs

| Benefit | Cost |
|---------|------|
| Significant retrieval accuracy improvement | LLM call per chunk during indexing |
| No impact on query-time latency | Increased indexing time and cost |
| Graceful degradation on failure | Requires an LLM protocol implementation |

Contextual enrichment is optional and configured per-ingestion.  It is most
impactful for codebases with many small, contextually dependent functions.


## 9. Customization & Extension

### Adding a new format-specific parser

1. **Add the function** in `semantiscan/core/chunking/strategies/format_strategy.py`:

   ```python
   def chunk_xml(content: str, file_path: str, **params) -> list[Chunk]:
       """Parse XML into element-level chunks."""
       # ... implementation ...
   ```

2. **Register** in `format_strategy_map` at the bottom of the file:

   ```python
   format_strategy_map = {
       "PyYAML": chunk_yaml,
       "JSON": chunk_json,
       "TOML": chunk_toml,
       "XML": chunk_xml,        # ← new
   }
   ```

3. **Configure** in `config.toml`:

   ```toml
   [chunking.strategies.xml_files]
   extensions = [".xml", ".xsl", ".xslt"]
   parser = "XML"
   ```

### Adding a new agnostic strategy

1. **Add the function** in `semantiscan/core/chunking/strategies/agnostic_strategy.py`:

   ```python
   def chunk_with_regex_splitter(content: str, file_path: str, **params) -> list[Chunk]:
       """Split text by regex pattern."""
       # ... implementation ...
   ```

2. **Register** in `agnostic_strategy_map`.

3. **Define parameters** (if needed) in `semantiscan/config_models.py`:

   ```python
   class RegexSplitterParams(BaseModel):
       regex_pattern: str = r"\n###\n"
       min_chunk_length: int = 30
   ```

   Add a field to `ChunkingParameters`:

   ```python
   RegexSplitter: RegexSplitterParams = Field(default_factory=RegexSplitterParams)
   ```

4. **Configure**:

   ```toml
   [chunking.strategies.sectioned_docs]
   extensions = [".sec"]
   method = "RegexSplitter"

   [chunking.parameters.RegexSplitter]
   regex_pattern = "\\n###\\n"
   min_chunk_length = 30
   ```

### Modifying existing strategies

Directly modifying standard functions (`chunk_json`, `chunk_with_recursive_splitter`,
etc.) is **discouraged**.  It can break configurations that depend on standard
behavior and complicates upgrades.

**Prefer extension:** Add a new strategy (e.g., `JsonByKeyParser`) and configure
`config.toml` to use it for `.json` files.  The original strategies remain as
fallbacks.

### Implementing ChunkerProtocol

For the protocol-based layer, implement the `ChunkerProtocol` interface and
register it in the `get_chunker()` factory:

```python
from semantiscan.chunking.base import ChunkerProtocol
from semantiscan.models.chunks import ProcessedChunk

class MyCustomChunker:
    def chunk(self, content: str, language: str, file_path: str) -> list[ProcessedChunk]:
        # ... your implementation ...
        pass
```


## 10. Choosing the Right Strategy

| File type | Recommended strategy | Rationale |
|-----------|---------------------|-----------|
| Source code (Python, JS, Go, Rust, etc.) | `tree_sitter` | AST-aware, 100+ languages, zero setup |
| Source code (need hybrid content chunks) | ANTLR | Deep grammar control, custom chunk composition |
| YAML, JSON, TOML | Format-specific parsers | Respects file structure semantics |
| Markdown, README, plain text | `RecursiveSplitter` | Splits at paragraph/line boundaries |
| Log files, stack traces | `LineSplitter` | Preserves line-based structure |
| Small config files (.env, .ini) | `WholeFile` | Too small to split meaningfully |
| Unknown / fallback | `RecursiveSplitter` | Robust default with overlap |

### Decision tree

```
Is a tree-sitter parser available?
├─ Yes → Use tree_sitter
├─ No → Is an ANTLR grammar available?
│       ├─ Yes → Use ANTLR
│       └─ No → Is it a known format (YAML/JSON/TOML)?
│               ├─ Yes → Use format-specific parser
│               └─ No → Use RecursiveSplitter (default)
```


---

### Further Reading and References

[^1]: Lewis, P., Perez, E., Piktus, A., et al. (2020). Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks. *arXiv:2005.11401*. [Link](https://arxiv.org/abs/2005.11401)
[^2]: Anthropic (2024). Introducing Contextual Retrieval. [Link](https://www.anthropic.com/news/contextual-retrieval)
[^3]: Pinecone Learning Center: Chunking Strategies for LLM Applications. [Link](https://www.pinecone.io/learn/chunking-strategies/)
[^4]: OpenAI: What are tokens? Tiktoken GitHub. [Link](https://github.com/openai/tiktoken)
[^5]: Gao, Y., Xiong, Y., et al. (2023). Retrieval-Augmented Generation for Large Language Models: A Survey. *arXiv:2312.10997*. [Link](https://arxiv.org/abs/2312.10997)
[^6]: tree-sitter: An incremental parsing system. [Link](https://tree-sitter.github.io/tree-sitter/)
[^7]: tree-sitter-languages Python package. [Link](https://github.com/grantjenks/py-tree-sitter-languages)
