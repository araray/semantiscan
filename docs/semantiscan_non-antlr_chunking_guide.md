## Format-Specific and Agnostic Chunking in Semantiscan

While `semantiscan`'s strength lies in its ANTLR-based, syntax-aware chunking for supported programming languages, a robust Retrieval-Augmented Generation (RAG)[^1] system requires effective processing of *all* relevant files within a codebase. This includes configuration files, documentation, logs, and other text-based formats. `semantiscan` employs a flexible system of format-specific and agnostic chunking strategies to handle these diverse file types, orchestrated by the `ChunkingEngine`.

This guide provides an in-depth exploration of these non-ANTLR strategies, detailing their implementation within the codebase, the rationale behind them, configuration options, concrete steps for customization and extension, and references to relevant concepts and tools.

### 1. Orchestration: The `ChunkingEngine`

The core component responsible for selecting and applying the correct chunking strategy is the `ChunkingEngine` class.

- **Code:** `./semantiscan/core/chunking/engine.py`

This engine acts as the central dispatcher. When the ingestion pipeline encounters a file, it asks the `ChunkingEngine` for the appropriate strategy.

- **`Initialization (__init__)`**: When `semantiscan` starts, the `ChunkingEngine` is initialized with the `chunking` section of your configuration (loaded via `semantiscan.config.loaders.py` and defined by models in `semantiscan.config.models.py`).
- **`Building the Map (_build_extension_map)`**: During initialization, the engine reads your `[chunking.strategies]` configuration. It creates an internal lookup table (`self.extension_map`) that maps file extensions (like `.json`, `.md`) to the specific Python function responsible for handling that type (e.g., `chunk_json`, `chunk_with_recursive_splitter`) and any parameters associated with that strategy. This map allows for efficient strategy selection during ingestion.
- **`Selecting a Strategy (get_strategy)`**: For each file, this method looks up the file's extension in the `extension_map`. If a specific strategy is found, it returns the corresponding function and parameters. If no specific rule matches, it falls back to the function defined by the `default_strategy` setting in your `config.toml` and its associated parameters.
- **`Executing Chunking (chunk_file)`**: This method takes the file path, reads the content, calls `get_strategy` to find the right function, and then executes that function with the file content and parameters, ultimately returning a list of `Chunk` objects (defined in `semantiscan.data_models.py`).

Understanding this workflow—Config -> Engine -> Strategy Function -> Chunks—is crucial for effective configuration and customization.

### 2. Format-Specific Strategies (`parser`)

These strategies are designed for files with well-defined, non-code structures like JSON, YAML, and TOML. They leverage existing Python libraries to parse the content accurately according to the format's specification.

- **Code:** Implemented as functions within `./semantiscan/core/chunking/strategies/format_strategy.py`.
- **Registration:** Each function is mapped to a key (e.g., `"PyYAML"`, `"JSON"`) in the `format_strategy_map` dictionary at the bottom of that file. This key is what you use as the `parser` value in your `config.toml`.

#### a) YAML (`parser = "PyYAML"`)

- **Function:** `chunk_yaml`

- **Library:** [PyYAML](https://pyyaml.org/) (specifically `yaml.safe_load_all`)

- **Logic:** YAML allows multiple "documents" within a single file, separated by `---`. This strategy respects that structure. It uses `yaml.safe_load_all` to parse the entire file into a list of Python objects (one per document). Then, for each document, it converts the parsed object back into a YAML string using `yaml.dump(..., sort_keys=False, default_flow_style=None)` to try and preserve original structure and block formatting. Each of these strings becomes a separate `Chunk`.

- **Rationale:** Chunking by document aligns with a common way YAML is used for multiple configurations or data entries in one file. Using `PyYAML` ensures parsing adheres to the [YAML specification](https://yaml.org/spec/1.2.2/). This approach provides semantically meaningful chunks based on the explicit document separators.

- **Error Handling:** If the file contains invalid YAML syntax, `yaml.safe_load_all` raises a `yaml.YAMLError`. The strategy catches this, logs the error, and falls back to the `chunk_as_whole_file` agnostic strategy, treating the raw, unparsed content as a single chunk.

- **`Configuration (config.toml):`**

    ```
    [chunking.strategies.yaml_config]
    extensions = [".yaml", ".yml"]
    parser = "PyYAML" # Key in format_strategy_map
    ```

#### b) JSON (`parser = "JSON"`)

- **Function:** `chunk_json`

- **Library:** Python's built-in `json` module (`json.loads`, `json.dumps`)

- **Logic:** This strategy currently treats the entire valid JSON file as a single unit. It first validates the structure by parsing with `json.loads`. If successful, it re-serializes the entire parsed structure back into a formatted string using `json.dumps(..., indent=2)` for consistent indentation and readability. This formatted string becomes the content of one `Chunk`.

- **Rationale:** JSON files typically represent a single, coherent data structure or configuration set ([RFC 8259](https://datatracker.ietf.org/doc/html/rfc8259)). The current whole-file approach ensures this entire context is indexed together. Validation via parsing catches structural errors early. Re-serialization ensures the stored chunk is well-formatted.

- **Limitations & Trade-offs:** The primary limitation is granularity. For very large JSON files, this single chunk might exceed embedding token limits (triggering sub-chunking, see Section 4) and make it harder for the RAG system to retrieve only the most relevant *part* of the JSON. An alternative (requiring custom implementation) could be to chunk by top-level keys or recursively chunk nested objects, but this adds complexity.

- **Error Handling:** If `json.loads` fails due to invalid syntax (`json.JSONDecodeError`), the error is logged, and the strategy falls back to `chunk_as_whole_file`.

- **`Configuration (config.toml):`**

    ```
    [chunking.strategies.json_data]
    extensions = [".json"]
    parser = "JSON" # Key in format_strategy_map
    ```

#### c) TOML (`parser = "TOML"`)

- **Function:** `chunk_toml`

- **Library:** `toml` library (`toml.loads`)

- **Logic:** Similar to JSON, this strategy validates the TOML structure using `toml.loads`. If valid according to the [TOML specification](https://toml.io/en/), it creates a single `Chunk` containing the *original, raw file content*.

- **Rationale:** TOML is primarily for configuration. Preserving the original content is vital because TOML heavily relies on comments (`#`) and specific formatting/ordering for human readability, which would be lost if the parsed data were re-serialized. Validation ensures basic correctness.

- **Limitations & Trade-offs:** Shares the same limitations as the JSON strategy regarding granularity and potential size issues for very large TOML files.

- **Error Handling:** If `toml.loads` fails (`toml.TomlDecodeError`), the error is logged, and the strategy falls back to `chunk_as_whole_file`.

- **`Configuration (config.toml):`**

    ```
    [chunking.strategies.toml_config]
    extensions = [".toml"]
    parser = "TOML" # Key in format_strategy_map
    ```

### 3. Agnostic Strategies (`method`)

These strategies don't rely on specific file formats. They apply general text-splitting algorithms based on characters or lines. They are configured using the `method` key.

- **Code:** Implemented as functions within `./semantiscan/core/chunking/strategies/agnostic_strategy.py`.
- **Registration:** Functions mapped to keys in the `agnostic_strategy_map` dictionary within this file.
- **Parameters:** Configured globally under `[chunking.parameters]` in `config.toml` and accessed via Pydantic models defined in `semantiscan.config.models.py` (specifically the `ChunkingParameters` class and nested models like `RecursiveSplitterParams`).

#### a) Recursive Character Splitting (`method = "RecursiveSplitter"`)

- **Function:** `chunk_with_recursive_splitter`

- **Library:** `langchain_text_splitters.RecursiveCharacterTextSplitter`

- **Logic:** This is the most sophisticated agnostic method. It works by recursively trying to split the text using a list of separators. By default, it tries `"\n\n"` (paragraph break), then `"\n"` (line break), then `" "` (space), and finally `""` (character by character) if needed to enforce the `chunk_size` limit. It aims to create chunks close to `chunk_size` characters long, adding `chunk_overlap` characters from the previous chunk to the beginning of the next one.

- **Rationale:** This strategy attempts to preserve semantic meaning by prioritizing splitting at larger boundaries (paragraphs, lines) first. The overlap is crucial for maintaining context across chunk boundaries, which is vital for effective RAG performance [^3]. It's a robust default for unstructured or semi-structured text like Markdown, READMEs, or even source code comments if ANTLR isn't used.

- **`Configuration (config.toml):`**

    ```
    [chunking.strategies.markdown_docs]
    extensions = [".md", ".mkd", ".mdx"]
    method = "RecursiveSplitter" # Key in agnostic_strategy_map
    
    [chunking.parameters.RecursiveSplitter] # Params read via ChunkingParameters model
    chunk_size = 800    # Target size. Balance vs. embedding limits.
    chunk_overlap = 100 # Context overlap. Typically 10-20% of chunk_size.
    ```

#### b) Line Splitting (`method = "LineSplitter"`)

- **Function:** `chunk_with_line_splitter`

- **Logic:** A straightforward approach. It splits the input content into lines using `content.splitlines()` and then groups these lines into chunks, each containing `lines_per_chunk` lines.

- **Rationale:** Best suited for data where the primary semantic unit is a line or a fixed group of lines, such as log files, stack traces, or simple tabular text data. It's predictable and easy to configure based on the expected line structure.

- **Limitations:** Does not consider line length; very long lines could still create large chunks. Provides no context overlap between chunks.

- **`Configuration (config.toml):`**

    ```
    [chunking.strategies.log_files]
    extensions = [".log", ".trace"]
    method = "LineSplitter" # Key in agnostic_strategy_map
    
    [chunking.parameters.LineSplitter] # Params read via ChunkingParameters model
    lines_per_chunk = 50 # Number of lines per chunk.
    ```

#### c) Whole File (`method = "WholeFile"`)

- **Function:** `chunk_as_whole_file`

- **Logic:** The simplest strategy: creates exactly one chunk containing the entire, unmodified file content.

- **Rationale:** Necessary for:

    - **Small Files:** Where splitting would destroy context (e.g., `.gitignore`, `.env`, short config files).
    - **Fallback:** Used when format-specific parsers encounter errors, ensuring *something* is indexed even if the structure is invalid.

- **Risk:** Using this for large files is detrimental. It guarantees oversized chunks, relies heavily on sub-chunking (Section 4) which might be suboptimal, and offers zero retrieval granularity. Use deliberately for small files or accept it as a fallback consequence.

- **`Configuration (config.toml):`**

    ```
    [chunking.strategies.small_configs]
    extensions = [".cfg", ".ini", ".env", ".properties"]
    method = "WholeFile" # Key in agnostic_strategy_map
    
    # No parameters needed in [chunking.parameters]
    ```

#### d) Default Strategy (`default_strategy`)

- **Purpose:** The strategy applied when a file's extension doesn't match any specific rule in `[chunking.strategies]`. This ensures all non-excluded text files are processed somehow.

- **`Configuration (config.toml):`**

    ```
    [chunking]
    # Value must be a key from agnostic_strategy_map (e.g., "RecursiveSplitter")
    default_strategy = "RecursiveSplitter"
    ```

- **Parameters:** The `ChunkingEngine` uses the parameters defined in `[chunking.parameters.<MethodName>]` for the chosen default method. `RecursiveSplitter` is often a good default choice due to its balance of size control and semantic splitting attempts.

### 4. Sub-Chunking Interaction

A critical aspect is the interaction with the sub-chunking mechanism, handled within the `IngestionPipeline`:

- **Code:** `./semantiscan/pipelines/ingest.py` (within the `run` method)

Regardless of which primary strategy (ANTLR, Format, Agnostic) produced a chunk, the pipeline performs these steps:

1. **Token Estimation:** It estimates the number of tokens in the chunk's content using a tokenizer relevant to the selected embedding model (see `get_embedding_token_estimator` in `ingest.py`, often using [Tiktoken][^4]).

2. **Size Check:** It compares the estimated token count against the `max_request_tokens` value configured for the embedding model (`[embeddings.models.<model_key>]`).

3. **Sub-Chunking:** If the chunk exceeds the limit, it's deemed "oversized". The pipeline then uses *another* `RecursiveCharacterTextSplitter` (configured via `[chunking.parameters.SubChunker]`) to break the oversized chunk into smaller pieces.

    ```
    [chunking.parameters.SubChunker]
    chunk_size = 500   # Target size for sub-chunks (MUST be < max_request_tokens)
    chunk_overlap = 50 # Overlap for sub-chunks
    ```

4. **Result:** The original oversized chunk is replaced by its smaller sub-chunks in the list of chunks to be embedded.

This mechanism acts as a crucial safety net, especially when using strategies like `WholeFile` or when dealing with unexpectedly large elements (long lines, large YAML documents), preventing errors during the embedding process.

### 5. Customization and Extension (Enhanced)

`semantiscan`'s design allows for significant customization of chunking behavior.

#### a) Tweaking Existing Parameters

- **Action:** Modify values in `[chunking.parameters]` in `config.toml`.
- **Impact:** Directly controls the behavior of `RecursiveSplitter`, `LineSplitter`, and the crucial `SubChunker`.
- **Guidance:** This is the first place to look for tuning. If `RecursiveSplitter` chunks feel too large or small, adjust `chunk_size`. If context seems lost at boundaries, increase `chunk_overlap`. If sub-chunking happens too often or fails, ensure `SubChunker.chunk_size` is appropriate for your embedding model's true limit.

#### b) Adding a New Format-Specific Parser

1. **Write the Parser Function:**

    - **File:** `./semantiscan/core/chunking/strategies/format_strategy.py`

    - **Imports:** Add imports for necessary parsing libraries (e.g., `csv`, `xml.etree.ElementTree`) and ensure standard imports are present:

        ```
        from semantiscan.data_models import Chunk
        from .agnostic_strategy import chunk_as_whole_file
        import logging
        from typing import List, Dict, Any
        # Your specific library imports here
        ```

    - **Function Definition:** Follow the required signature `(content: str, file_path: str, params: Dict[str, Any]) -> List[Chunk]`. Implement parsing, chunk extraction, `Chunk` object creation (with unique IDs and relevant metadata), and error handling (falling back to `chunk_as_whole_file`). Use `logging` for informative messages. (See the CSV example in the previous response).

2. **Register the Function:**

    - **File:** `./semantiscan/core/chunking/strategies/format_strategy.py`

    - **Action:** Add a unique key (e.g., `"MyCustomParser"`) and your function name to the `format_strategy_map` dictionary.

        ```
        format_strategy_map = {
            # ... existing ...
            "MyCustomParser": chunk_my_custom_format,
        }
        ```

3. **`Configure in config.toml:`**

    - Add a rule under `[chunking.strategies]` mapping relevant extensions to your new parser key:

        ```
        [chunking.strategies.my_custom_files]
        extensions = [".custom"]
        parser = "MyCustomParser" # Matches the key in the map
        ```

4. **Test:** Ingest `.custom` files and check logs/results.

#### c) Adding a New Agnostic Method

1. **Write the Method Function:**

    - **File:** `./semantiscan/core/chunking/strategies/agnostic_strategy.py`
    - **Imports:** Add necessary library imports (e.g., `nltk`, `re`) and `Chunk`.
    - **Function Definition:** Define your function with the signature `(content: str, file_path: str, params: Dict[str, Any]) -> List[Chunk]`.
    - **Access Parameters:** Retrieve any configuration values needed from the `params` dictionary (e.g., `pattern = params.get("regex_pattern", DEFAULT_PATTERN)`). These parameters will be populated from `config.toml` via the Pydantic models.
    - **Implement Logic:** Write your text splitting algorithm.
    - **Create Chunks:** Generate `Chunk` objects with unique IDs and metadata, including `chunk_method` set to your method's name (e.g., `"RegexSplitter"`).

2. **Register the Function:**

    - **File:** `./semantiscan/core/chunking/strategies/agnostic_strategy.py`

    - **Action:** Add a unique key (e.g., `"RegexSplitter"`) and your function name to the `agnostic_strategy_map`.

        ```
        agnostic_strategy_map = {
            # ... existing ...
            "RegexSplitter": chunk_by_regex,
        }
        ```

3. **Define Parameters (If needed):**

    - **File:** `./semantiscan/config/models.py`

    - **Action:**

        1. Define a new `BaseModel` subclass for your parameters (e.g., `RegexSplitterParams(BaseModel): ...`).
        2. Add a field of this new type to the `ChunkingParameters` class, providing a `default_factory` (e.g., `RegexSplitter: RegexSplitterParams = Field(default_factory=RegexSplitterParams)`).

    - **File:** `config.toml`

    - **Action:** Add a corresponding section under `[chunking.parameters]` to set default values:

        ```
        [chunking.parameters.RegexSplitter] # Section name matches field name in ChunkingParameters
        regex_pattern = "\\n###\\n" # Example: Split by ### sections
        min_chunk_length = 30
        ```

4. **`Configure in config.toml:`**

    - Use the `method` key in a strategy rule or set it as the `default_strategy`:

        ```
        [chunking.strategies.sectioned_docs]
        extensions = [".sec"]
        method = "RegexSplitter" # Matches the key in the map
        ```

5. **Test:** Ingest relevant files.

#### d) Modifying Existing Strategies

- **Files:**
    - `./semantiscan/core/chunking/strategies/format_strategy.py`
    - `./semantiscan/core/chunking/strategies/agnostic_strategy.py`
- **Guidance:** While possible, **`directly modifying the standard functions (chunk_json, chunk_with_recursive_splitter, etc.) is generally discouraged`** unless you fully understand the implications. It can lead to unexpected behavior if other parts of your configuration rely on the standard functionality and makes updating `semantiscan` harder.
- **Prefer Extension:** If you need different behavior (e.g., chunk JSON by keys), it's almost always better to ***add a new strategy*** (e.g., `JsonByKeyParser`) following the steps above and configure `config.toml` to use your new strategy for `.json` files instead of the default `"JSON"` parser. This keeps the original strategies intact as fallbacks or for other use cases.
- **If You Must Modify:** Target specific logic blocks. For instance, to change recursive splitting separators, modify the `RecursiveCharacterTextSplitter` instantiation within `chunk_with_recursive_splitter`. To change JSON output, modify the `json.dumps` call in `chunk_json`. Test rigorously.

### 6. Conclusion

`semantiscan` provides a robust and extensible framework for handling diverse file types beyond formally structured code. Its combination of format-specific parsers and configurable agnostic methods, managed by the `ChunkingEngine` and backed by a sub-chunking safety net, allows for effective processing of configurations, documentation, logs, and more. By understanding the implementation details (in `engine.py`, `strategies/*.py`, `pipelines/ingest.py`, and `config/`) and following the extension patterns outlined here, you can fine-tune `semantiscan`'s chunking to perfectly match the nuances of your specific codebase, leading to more relevant context retrieval and more accurate RAG results [^5].

### Further Reading and References

[^1]: Lewis, P., Perez, E., Piktus, A., Petroni, F., Karpukhin, V., Goyal, N., ... & Kiela, D. (2020). Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks. arXiv preprint arXiv:2005.11401. Link
[^2]: LangChain Blog: "The Art of the Chunk: Strategies for Optimal RAG Performance"
[^3]: Pinecone Learning Center: "Chunking Strategies for LLM Applications"
[^4]: OpenAI: "What are tokens and how to count them?". Tiktoken GitHub.
[^5]: Gao, Y., Xiong, Y., Gao, X., Jia, K., Pan, J., Bi, Y., ... & Sun, M. (2023). Retrieval-Augmented Generation for Large Language Models: A Survey. arXiv preprint arXiv:2312.10997. Link