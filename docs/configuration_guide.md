# Semantiscan Configuration Guide

`semantiscan` uses a layered configuration system designed for flexibility, allowing you to tailor its behavior to your specific needs and environment. Understanding these settings is key to optimizing performance, controlling costs (especially with cloud APIs), and achieving the best possible results for your codebase queries.

Settings are loaded and applied in the following order of precedence (highest precedence first, meaning later steps override earlier ones):

1. **Command-Line Arguments:** Flags provided directly when running `semantiscan` (e.g., `--db-path`, `--top-k`). These offer quick, temporary overrides for specific runs.
2. **Environment Variables:** System environment variables (e.g., `SEMANTISCAN_DATABASE_PATH`, `OPENAI_API_KEY`). Useful for deployment, CI/CD pipelines, or managing secrets without hardcoding them in files.
3. **Configuration File:** A TOML file (`config.toml` or `semantiscan.toml`) located in the current working directory or, as a fallback, `config.toml` in `~/.config/semantiscan/`. This is the recommended place for persistent project-specific or user-specific settings.
4. **Default Values:** Sensible, hardcoded defaults within the application, designed to provide a working setup out-of-the-box, often prioritizing local execution where possible.

This guide details the settings available primarily through the **`Configuration File (config.toml)`**, while also noting the corresponding Environment Variables and CLI Flags.

## Configuration File (`config.toml`) Structure

The configuration file uses the TOML format for readability. Settings are organized into logical sections.

### 1. `[database]`

This section configures the vector database where `semantiscan` stores the numerical representations (embeddings) of your code chunks and their associated metadata.

- **`type`**
    - **Purpose:** Specifies the underlying vector database technology to use.
    - **What it Does:** Determines which database client code (`ChromaDBClient`) is instantiated.
    - **Possible Values:** String. Currently, only `"chromadb"` is implemented and supported.
    - **Default Value:** `"chromadb"`
    - **Rationale for Default:** ChromaDB is a popular, open-source, and easy-to-set-up vector database suitable for local development and moderate scale.
    - **Impact:** Changing this (if other types were supported) would fundamentally alter the storage backend. Sticking to `"chromadb"` is required for now.
- **`path`**
    - **Purpose:** Defines the location on your filesystem where the persistent vector database will be stored.
    - **What it Does:** Provides the storage path to the ChromaDB client. If the directory doesn't exist, ChromaDB will attempt to create it. The application requires write permissions to this location.
    - **Possible Values:** String representing a valid filesystem path (absolute or relative). Pydantic validates this as a `DirectoryPath`.
    - **Default Value:** `"./semantiscan_db"`
    - **Rationale for Default:** Creates the database in the current working directory for easy discovery and cleanup during initial testing. **Crucially, for persistent storage across different runs or locations, you MUST override this default with a stable, absolute path.**
    - **Impact:** Determines where your indexed data lives. Using the default relative path means the database is tied to where you run the command. Changing the path effectively switches to a different database instance. Essential for reusing ingested data between runs.
    - **Environment Variable:** `SEMANTISCAN_DATABASE_PATH`
    - **CLI Flag:** `--db-path <PATH>`
- **`collection_name`**
    - **Purpose:** Allows you to organize data within a single ChromaDB instance. You can use different collection names for different codebases or experiments stored within the same `path`.
    - **What it Does:** Specifies the name of the ChromaDB collection to interact with. If it doesn't exist, it will be created.
    - **Possible Values:** String. Choose a descriptive name (e.g., `"my_project_main_branch"`, `"linux_kernel_embeddings"`). Follow ChromaDB naming conventions (e.g., length limits, allowed characters).
    - **Default Value:** `"codebase_default"`
    - **Rationale for Default:** Provides a simple starting point.
    - **Impact:** Isolates data. Changing the name means `semantiscan` will interact with a different set of ingested data within the same database directory. Essential for managing multiple projects or embedding types.
    - **Environment Variable:** `SEMANTISCAN_DB_COLLECTION_NAME`

### 2. `[embeddings]`

This section controls the crucial process of converting text chunks into numerical vectors (embeddings), which enables semantic similarity searching. The quality of embeddings directly impacts retrieval relevance.

- **`default_model`**
    - **Purpose:** Selects which specific embedding model configuration (defined below under `[embeddings.models]`) will be used for generating embeddings during ingestion (`ingest` command) and for embedding user queries (`ask` command).
    - **What it Does:** Acts as a key to look up the detailed model configuration in the `models` table. Ensures consistency between ingested data and queries.
    - **Possible Values:** String, must exactly match one of the keys defined in the `[embeddings.models]` table (e.g., `"local_minilm"`, `"openai_large"`).
    - **Default Value:** `"local_minilm"`
    - **Rationale for Default:** Prioritizes a local, free, and easy-to-use model (`all-MiniLM-L6-v2` via `sentence-transformers`) that doesn't require API keys or external services, making initial setup simpler.
    - **Impact:** This is a critical setting affecting retrieval quality, performance, and potentially cost. Different models have different dimensionalities, performance characteristics, and semantic understanding capabilities. **Changing this setting after ingesting data will likely cause errors during querying unless you use a different database path or collection name, as the vector dimensions won't match.** Higher quality models (like OpenAI's newer ones or larger local models) generally yield better results but may incur costs or require more computational resources.
    - **Environment Variable:** `SEMANTISCAN_EMBEDDING_MODEL`
    - **CLI Flag:** `--embedding-model <MODEL_KEY>`
- **`[embeddings.models]`** (Table)
    - **Purpose:** Defines one or more available embedding model configurations that can be selected using `default_model`. Allows easy switching between different models for experimentation or different projects.
    - **What it Does:** Acts as a dictionary where you define named configurations (e.g., `local_minilm`, `openai_large`).
    - **Structure:** Contains nested tables, where each table key is your chosen name for the configuration.
- **`[embeddings.models.<MODEL_KEY>]`** (Table - e.g., `[embeddings.models.openai_large]`)
    - Defines the settings for a specific named embedding model configuration.
    - **`provider`**
        - **Purpose:** Specifies the backend or library responsible for providing the embedding model.
        - **What it Does:** Selects the appropriate internal client (SentenceTransformer, OpenAI API client, Ollama client) and associated logic.
        - **Possible Values:** String. Supported: `"sentence-transformers"`, `"openai"`, `"ollama"`.
        - **Required:** Yes.
        - **Impact:** Dictates dependencies (`sentence-transformers`, `openai`, `ollama` Python libraries), setup requirements (local models need downloading, API keys needed for OpenAI, Ollama service must be running), performance characteristics (local vs. network latency), and cost (API calls).
    - **`model_name`**
        - **Purpose:** Identifies the specific embedding model to be loaded or accessed via the provider.
        - **What it Does:** Passed to the provider's library/API to load the correct model weights or call the correct API endpoint.
        - **Possible Values:** String. Examples: `"all-MiniLM-L6-v2"`, `"BAAI/bge-large-en-v1.5"` (for sentence-transformers); `"text-embedding-ada-002"`, `"text-embedding-3-small"`, `"text-embedding-3-large"` (for OpenAI); `"nomic-embed-text"`, `"mxbai-embed-large"` (for Ollama). Check provider documentation for available models.
        - **Required:** Yes.
        - **Impact:** Directly affects embedding quality (semantic understanding), vector dimensionality (storage size, search performance), computational requirements (for local models), and API costs. Ensure the specified model is compatible with the chosen provider and available (installed/pulled/accessible via API).
    - **`device`**
        - **Purpose:** (For `sentence-transformers` provider only) Specifies the hardware device (CPU or GPU) to run local embedding models on.
        - **What it Does:** Tells the `sentence-transformers` library where to load and execute the model.
        - **Possible Values:** String. `"cpu"`, `"cuda"` (for NVIDIA GPUs with CUDA installed), `"mps"` (for Apple Silicon GPUs on macOS).
        - **Default Value:** `"cpu"`
        - **Rationale for Default:** Works universally without requiring specific hardware or drivers.
        - **Impact:** Significantly affects embedding generation speed during ingestion. Using `"cuda"` or `"mps"` (if available and dependencies like PyTorch with GPU support are correctly installed) will be dramatically faster than `"cpu"` for large codebases but requires appropriate hardware and setup.
    - **`api_key_env`**
        - **Purpose:** (For API providers like `openai`) Specifies the *name* of the environment variable that contains the required API key. This avoids hardcoding secrets in the configuration file.
        - **What it Does:** Tells `semantiscan` which environment variable (e.g., `OPENAI_API_KEY`) to read at runtime to get the actual API key value for authentication.
        - **Possible Values:** String (name of an environment variable).
        - **Default Value:** `None`
        - **Required:** Yes, for providers needing API keys (like `openai`).
        - **Impact:** Essential for authenticating with paid API services. If the specified environment variable is not set or the key it contains is invalid, API calls will fail.
    - **`max_request_tokens`**
        - **Purpose:** Defines a token limit relevant for API interactions and internal chunk processing, preventing errors and ensuring embeddability.
        - **What it Does:**
            1. For API providers (like OpenAI), it limits the total tokens sent in a single batch request to avoid exceeding the API's payload size limit.
            2. During the ingestion pipeline, it acts as a threshold. If the estimated token count of an initial chunk (generated by any strategy) exceeds this value, that chunk is automatically split into smaller pieces using the `SubChunker` before embedding.
        - **Possible Values:** Integer > 0.
        - **Default Value:** `8000`
        - **Rationale for Default:** Aligns with the common context/request limit for older OpenAI embedding models like `text-embedding-ada-002`. Consult your chosen model's documentation for its specific limits.
        - **Impact:** Prevents API errors due to oversized requests. Influences how very large functions or files are broken down – smaller values lead to more sub-chunking, potentially splitting semantically coherent blocks. Setting it too low might unnecessarily split chunks; setting it too high (above the model's actual limit) might cause API errors or silent truncation by the API. Requires reasonably accurate token estimation (see `tokenizer_name`).
    - **`base_url`**
        - **Purpose:** (For `ollama` only) Specifies the network address where the Ollama API service is listening.
        - **What it Does:** Tells the Ollama Python client where to send API requests.
        - **Possible Values:** String representing a valid URL (including `http://` or `https://`).
        - **Default Value:** `"http://localhost:11434"`
        - **Rationale for Default:** Standard address for a default local Ollama installation.
        - **Impact:** Needs to be changed if your Ollama service runs on a different host, port, or network path. An incorrect URL will lead to connection errors.
    - **`tokenizer_name`**
        - **Purpose:** Allows specifying a precise tokenizer (from the `tiktoken` library) for calculating token counts, primarily used for the `max_request_tokens` check during ingestion.
        - **What it Does:** If provided (and `tiktoken` is installed), `semantiscan` uses this specific tokenizer for estimating chunk sizes. If `None`, it falls back to heuristics (like character count / 4) or tries to infer a tokenizer based on the provider/model (e.g., `cl100k_base` for OpenAI).
        - **Possible Values:** String representing a valid `tiktoken` encoding name (e.g., `"cl100k_base"`, `"p50k_base"`).
        - **Default Value:** `None`
        - **Rationale for Default:** Avoids a hard dependency on `tiktoken` if not installed or needed, and allows fallback estimation.
        - **Impact:** Using the correct tokenizer (especially for OpenAI models) ensures more accurate token counting for the `max_request_tokens` check, leading to more appropriate sub-chunking decisions. Fallback estimation is less precise and might lead to unnecessary sub-chunking or (less likely) failure to sub-chunk when needed. Requires `tiktoken` library to be installed for the specified tokenizer to be used.

### 3. `[chunking]`

This section defines how `semantiscan` breaks down your source files into smaller, manageable pieces (chunks) before they are embedded. Effective chunking is crucial for retrieval relevance, as you want chunks to contain coherent, self-contained information relevant to potential queries.

- **`default_strategy`**
    - **Purpose:** Specifies the fallback chunking method to use when a file's extension doesn't match any specific rule defined in `[chunking.strategies]`.
    - **What it Does:** Selects one of the *agnostic* methods (whose parameters are defined in `[chunking.parameters]`, e.g., `RecursiveSplitter`, `LineSplitter`, `WholeFile`).
    - **Possible Values:** String, must match a key for an agnostic method defined in `[chunking.parameters]`.
    - **Default Value:** `"RecursiveSplitter"`
    - **Rationale for Default:** Recursive splitting attempts to respect semantic boundaries (paragraphs, lines) while enforcing size limits, making it a reasonable general-purpose fallback for unknown text-based files like READMEs or generic text documents.
    - **Impact:** Determines how files without specific rules (e.g., `.txt`, `.log`, or custom/uncommon file types) are processed. Choosing `"WholeFile"` might be suitable for many small config files but detrimental for large text files (exceeding embedding limits). `"LineSplitter"` is good for line-oriented data like logs.
- **`[chunking.strategies]`** (Table)
    - **Purpose:** Defines specific rules for chunking different types of files based on their extensions. Allows using syntax-aware (ANTLR), format-aware (YAML, JSON), or specific agnostic methods tailored to different file types within your project.
    - **What it Does:** Creates a mapping from file extensions to specific chunking logic and parameters. The first rule matching a file's extension is used.
    - **Structure:** Contains nested tables, where each table key is your chosen descriptive name for the strategy rule (e.g., `python_code`, `yaml_config`, `markdown_docs`).
- **`[chunking.strategies.<STRATEGY_KEY>]`** (Table - e.g., `[chunking.strategies.python_code]`)
    - Defines a specific chunking rule.
    - **`extensions`**
        - **Purpose:** Links this rule to specific file types based on their extension.
        - **What it Does:** Provides a list of file extensions (strings, case-insensitive comparison is used internally, should include the leading dot, e.g., `[".py", ".pyw"]`). When a file with one of these extensions is encountered, this strategy rule is applied.
        - **Possible Values:** List of strings.
        - **Required:** Yes.
        - **Impact:** Determines which files are processed by this specific rule. Ensure comprehensive coverage for your project's important file types to apply the most appropriate chunking logic. Overlapping extensions between rules might lead to unpredictable behavior (last one defined might win, check implementation details).
    - **Strategy Definition (Choose ONE per rule):** You must define exactly one of the following keys (`grammar`, `parser`, or `method`) within each strategy rule.
        - **`grammar`** (String, Optional)
            - **Purpose:** Enables syntax-aware chunking using Abstract Syntax Trees (ASTs) generated by ANTLR parsers. This is the most sophisticated method for code.
            - **What it Does:** Specifies the name of the ANTLR grammar (must correspond to a generated parser package name, e.g., `"Python3"`, `"Java"`). Triggers the ANTLR chunking logic, which extracts code blocks based on the specified `entry_points`. **`Requires entry_points to also be set.`**
            - **Impact:** Provides high-quality, semantically meaningful chunks (like entire functions, classes, methods) for supported programming languages. This significantly improves the relevance of retrieved context for code-related questions. Requires ANTLR setup (Java Runtime Environment, ANTLR JAR, running `scripts/build_antlr_parsers.py` for the required grammars).
        - **`parser`** (String, Optional)
            - **Purpose:** Enables format-aware chunking for specific structured data files (YAML, JSON, TOML).
            - **What it Does:** Specifies which built-in format parser to use. The chunking logic depends on the format (e.g., YAML chunks by document, JSON/TOML currently chunk the whole file).
            - **Possible Values:** `"PyYAML"`, `"JSON"`, `"TOML"`.
            - **Impact:** Uses dedicated libraries (`PyYAML`, `json`, `toml`) for potentially better handling and representation of these structured formats compared to generic text splitting.
        - **`method`** (String, Optional)
            - **Purpose:** Applies a specific *agnostic* chunking method (like text splitting or line splitting) to files matching the extensions, overriding the `default_strategy` for these specific file types.
            - **What it Does:** Selects an agnostic method by name (e.g., `"RecursiveSplitter"`, `"LineSplitter"`, `"WholeFile"`). Uses parameters defined in `[chunking.parameters]` for that method.
            - **Impact:** Allows applying different *non-syntax-aware* strategies to specific file types. For example, you could use `"LineSplitter"` for `.log` files and `"RecursiveSplitter"` for `.md` files, while using ANTLR for `.py` files.
    - **`entry_points`** (List of Strings, Optional)
        - **Purpose:** (Required only when `grammar` is set) Defines which specific syntax elements in the source code (as recognized by the ANTLR parser) should be treated as the boundaries of a chunk.
        - **What it Does:** Provides a list of ANTLR rule names (case-sensitive, must match rule names in the corresponding `.g4` grammar file). The ANTLR chunking strategy extracts the complete text span covered by these rules as individual chunks.
        - **Possible Values:** List of strings, e.g., `["classDef", "functionDef", "decorated"]` for Python, `["methodDeclaration", "classDeclaration", "interfaceDeclaration"]` for Java. Consult the relevant ANTLR grammar (`.g4` file) to identify appropriate rule names for desired chunk types (functions, classes, methods, interfaces, etc.).
        - **Required:** Yes, and must be non-empty, if `grammar` is specified.
        - **Impact:** Directly determines the granularity and semantic type of code chunks. Selecting appropriate entry points is crucial for getting meaningful code snippets as context. Chunking at the function/method level is often a good balance.
- **`[chunking.parameters]`** (Table)
    - **Purpose:** Centralizes the configuration parameters for the reusable *agnostic* chunking methods (`RecursiveSplitter`, `LineSplitter`) and the internal `SubChunker` used for handling oversized chunks.
    - **What it Does:** Provides parameter values referenced by strategies using the `method` key or by the internal sub-chunking logic in the ingestion pipeline.
    - **`RecursiveSplitter`** (Table)
        - **Purpose:** Configures the `RecursiveCharacterTextSplitter` from LangChain, used when `method = "RecursiveSplitter"` is specified or as the default strategy.
        - **`chunk_size`** (Integer): The approximate target size for chunks in characters. The splitter tries to split on separators (like `\n\n`, `\n`, ` `) to stay below this size. *Default:* `800`. *Impact:* Directly influences the size of text chunks. Smaller values create more, smaller chunks (potentially more targeted but may lose context). Larger values create fewer, larger chunks (more context but riskier for embedding limits and may contain more noise).
        - **`chunk_overlap`** (Integer): The number of characters from the end of the previous chunk to include at the beginning of the next chunk. *Default:* `100`. *Impact:* Helps maintain context continuity across chunk boundaries. Reduces the chance of relevant information being split exactly at a boundary. Increases the total amount of data stored and processed.
    - **`LineSplitter`** (Table)
        - **Purpose:** Configures the simple line-based splitter, used when `method = "LineSplitter"` is specified.
        - **`lines_per_chunk`** (Integer): The number of lines grouped into each chunk. *Default:* `50`. *Impact:* Determines chunk size based purely on line count. Suitable for log files or other line-oriented data where character count might be less meaningful.
    - **`SubChunker`** (Table)
        - **Purpose:** Configures the secondary `RecursiveCharacterTextSplitter` used *only* when an initial chunk (generated by *any* strategy - ANTLR, Format, or Agnostic) is found to exceed the `max_request_tokens` limit of the selected embedding model during the ingestion pipeline.
        - **`chunk_size`** (Integer): Target size for these *sub-chunks*. *Default:* `500`. *Rationale:* Should be set significantly smaller than typical `max_request_tokens` to ensure the resulting sub-chunks reliably fit within the embedding limit.
        - **`chunk_overlap`** (Integer): Overlap for these *sub-chunks*. *Default:* `50`. *Rationale:* Maintain some context even when an oversized chunk had to be forcefully split.

### 4. `[llm]`

This section configures the Large Language Model (LLM) used by the `ask` command to synthesize answers based on the retrieved context and the user's query.

- **`default_provider`**
    - **Purpose:** Selects which specific LLM provider configuration (defined below under `[llm.providers]`) will be used by default to generate answers for the `ask` command.
    - **What it Does:** Acts as a key to look up the detailed provider configuration in the `providers` table.
    - **Possible Values:** String, must exactly match one of the keys defined in the `[llm.providers]` table (e.g., `"ollama_llama3"`, `"openai_gpt4o"`).
    - **Default Value:** `"ollama_llama3"`
    - **Rationale for Default:** Prioritizes using a locally running Ollama model (assuming `llama3:8b` is a common default users might pull), avoiding immediate need for API keys or cloud service costs.
    - **Impact:** Determines which LLM generates the final answer, significantly impacting response quality, reasoning ability, style, speed, and potential cost. Different LLMs have varying strengths and weaknesses.
    - **Environment Variable:** `SEMANTISCAN_LLM_PROVIDER`
    - **CLI Flag:** `--llm-provider <PROVIDER_KEY>`
- **`[llm.providers]`** (Table)
    - **Purpose:** Defines one or more available LLM provider configurations that can be selected using `default_provider`. Allows configuring multiple LLMs (e.g., a local one for testing, a powerful cloud one for best results) and switching between them easily.
    - **What it Does:** Acts as a dictionary where you define named configurations (e.g., `ollama_llama3`, `openai_gpt4o`).
    - **Structure:** Contains nested tables, where each table key is your chosen name for the configuration.
- **`[llm.providers.<PROVIDER_KEY>]`** (Table - e.g., `[llm.providers.openai_gpt4o]`)
    - Defines the settings for a specific named LLM provider configuration.
    - **`provider`**
        - **Purpose:** Specifies the backend or library responsible for providing the LLM service.
        - **What it Does:** Determines which internal client (Ollama API client, OpenAI API client) is used to interact with the LLM.
        - **Possible Values:** String. Supported: `"ollama"`, `"openai"`.
        - **Required:** Yes.
        - **Impact:** Dictates dependencies, setup requirements (API keys for OpenAI, Ollama service running), performance (network latency vs. local processing), and cost model (per-token API charges vs. local hardware usage).
    - **`model_name`**
        - **Purpose:** Identifies the specific LLM model to be used for generation via the selected provider.
        - **What it Does:** Passed to the provider's library/API to select the desired generative model.
        - **Possible Values:** String. Examples: `"llama3:8b"`, `"mistral:latest"`, `"codellama:13b"` (for Ollama); `"gpt-4o"`, `"gpt-4-turbo"`, `"gpt-3.5-turbo"` (for OpenAI). Check provider documentation for available and compatible models.
        - **Required:** Yes.
        - **Impact:** This is the most significant factor influencing the quality, coherence, accuracy, and style of the generated answers. More powerful models generally provide better results but may be slower or more expensive. Ensure the model is available through the chosen provider.
    - **`base_url`**
        - **Purpose:** (For `ollama` only) Specifies the network address of the running Ollama API service.
        - **What it Does:** Tells the Ollama Python client where to send generation requests.
        - **Possible Values:** String representing a valid URL.
        - **Default Value:** `"http://localhost:11434"`
        - **Rationale for Default:** Standard address for a default local Ollama installation.
        - **Impact:** Must match your Ollama setup. An incorrect URL will prevent communication with the local LLM.
    - **`api_key_env`**
        - **Purpose:** (For API providers like `openai`) Specifies the *name* of the environment variable containing the API key needed to authenticate with the service.
        - **What it Does:** Tells `semantiscan` which environment variable to read at runtime to get the API key value.
        - **Possible Values:** String (name of an environment variable, e.g., `"OPENAI_API_KEY"`).
        - **Default Value:** `None`
        - **Required:** Yes, for providers needing API keys.
        - **Impact:** Essential for using paid cloud LLM services. Missing or invalid keys will result in authentication failures.
    - **`parameters`**
        - **Purpose:** Allows passing specific generation parameters to the underlying LLM API to control its behavior.
        - **What it Does:** Provides a way to customize aspects like the randomness/creativity of the output (`temperature`), the maximum number of tokens to generate (`max_tokens` for OpenAI), or the context window size considered by the model (`num_ctx` for Ollama).
        - **Possible Values:** Table (dictionary) of key-value pairs. The valid keys and value types depend entirely on the specific LLM provider and model being used. Consult the documentation for your chosen LLM (Ollama API or OpenAI API).
        - **Default Value:** `{}` (empty table, meaning provider/model defaults are used).
        - **Impact:** Can significantly alter the LLM's output.
            - `temperature` (typically 0.0 to 1.0+): Lower values (~0.2) make output more focused and deterministic; higher values (~0.8) increase randomness and creativity.
            - `num_ctx` (Ollama): Explicitly sets the context window size (in tokens) the model should consider. Crucial for ensuring enough context fits.
            - `max_tokens` (OpenAI): Limits the length of the *generated response*, not the input context size. Prevents overly long answers and controls cost.
            - Other parameters might control things like top-p sampling, repetition penalties, etc.
    - **`tokenizer_name`**
        - **Purpose:** Allows specifying a precise tokenizer (from the `tiktoken` library) for calculating the number of tokens in the prompt *before* sending it to the LLM, primarily for context window management.
        - **What it Does:** If provided (and `tiktoken` is installed), the query pipeline uses this tokenizer to estimate the prompt size and truncate the retrieved context if necessary to fit within the LLM's limit (minus the `context_buffer`). If `None`, it falls back to heuristics or model name inference (e.g., trying `cl100k_base` for OpenAI models).
        - **Possible Values:** String representing a valid `tiktoken` encoding name (e.g., `"cl100k_base"`).
        - **Default Value:** `None`
        - **Rationale for Default:** Avoids hard dependency, allows fallback.
        - **Impact:** Using the correct tokenizer ensures accurate prompt size calculation, preventing errors from exceeding the context limit and allowing the maximum amount of relevant context to be included. Essential for reliable operation, especially with models having large but fixed context windows. Requires `tiktoken` library.
    - **`context_buffer`**
        - **Purpose:** Creates a safety margin when constructing the prompt to avoid exceeding the LLM's absolute context token limit.
        - **What it Does:** The query pipeline calculates the available token space by subtracting this buffer from the LLM's theoretical maximum context limit (determined via `num_ctx` or model inference). The retrieved context chunks are then added until this reduced limit is reached.
        - **Possible Values:** Integer >= 0.
        - **Default Value:** `200`
        - **Rationale for Default:** Provides a reasonable safety net (~50-100 words) to account for potential small inaccuracies in token counting between `tiktoken` and the LLM's internal counter, or slight variations in prompt formatting.
        - **Impact:** A larger buffer makes context limit errors less likely but reduces the amount of retrieved information sent to the LLM (potentially omitting relevant chunks). A smaller buffer allows more context but increases the risk of hitting the hard limit if token counting isn't perfect. Adjust based on observed behavior and model.

### 5. `[retrieval]`

This section configures the process of finding and ranking relevant chunks from the database to answer a query. This involves vector search and optionally keyword search.

- **`top_k`**
    - **Purpose:** Controls the maximum number of potentially relevant chunks retrieved from the database *before* they are potentially filtered by the LLM's context window limit.
    - **What it Does:** Specifies the number of results (`n_results`) requested from the ChromaDB vector search and influences the number requested from BM25 if hybrid search is enabled.
    - **Possible Values:** Integer > 0.
    - **Default Value:** `7`
    - **Rationale for Default:** Provides a moderate amount of context (~a few pages of text/code), often sufficient for many queries without overwhelming smaller LLM context windows or incurring excessive retrieval overhead.
    - **Impact:** Higher `k` increases the chance of retrieving all relevant chunks but also increases retrieval computation time slightly and makes it more likely that the LLM context limit will be exceeded (requiring truncation of less relevant retrieved chunks). Lower `k` is faster but might miss relevant information if it's not ranked within the top results by the retrieval method(s). Finding the optimal `k` often involves balancing context needs with LLM limits.
    - **Environment Variable:** `SEMANTISCAN_RETRIEVAL_TOP_K`
    - **CLI Flag:** `--top-k <NUMBER>`
- **`enable_hybrid_search`**
    - **Purpose:** Augments semantic vector search (good for finding conceptually similar text) with traditional keyword-based search (BM25, good for finding exact terms or identifiers) to potentially improve retrieval relevance and recall.
    - **What it Does:** If `true` and the `rank-bm25` Python library is installed, `semantiscan` will:
        1. Build an in-memory BM25 index from all documents in the collection upon initialization.
        2. For each query, perform *both* a vector similarity search and a BM25 keyword search.
        3. Fuse the results from both searches using Reciprocal Rank Fusion (RRF) to create a combined relevance score.
        4. Return the top `k` results based on the fused score. If `false` or if `rank-bm25` is not installed, only vector search is performed.
    - **Possible Values:** `true`, `false`.
    - **Default Value:** `false`
    - **Rationale for Default:** Vector search is the core RAG component. Hybrid search adds an extra dependency (`rank-bm25`) and computational overhead (index building, extra search, fusion). It's provided as an optional enhancement for potentially better results in some cases (e.g., queries relying on specific variable names or acronyms).
    - **Impact:** Can improve retrieval recall by finding documents that match keywords even if semantically slightly different, or vice-versa. Adds overhead: requires fetching all documents to build the index initially (can be memory-intensive for very large collections) and performs an extra search + fusion step per query. Requires `rank-bm25` library to be installed (`pip install rank-bm25`).
    - **Environment Variable:** `SEMANTISCAN_ENABLE_HYBRID_SEARCH`
    - **CLI Flag:** `--hybrid-search` / `--no-hybrid-search`
- **`bm25_k1`**
    - **Purpose:** Tunes the BM25 algorithm's term frequency (TF) scaling component. Only relevant if `enable_hybrid_search` is `true`.
    - **What it Does:** Passed as the `k1` parameter when initializing the `BM25Okapi` object. It controls how quickly the score contribution of a query term levels off as that term appears more frequently in a document. Higher `k1` means frequency continues to boost the score more significantly.
    - **Possible Values:** Float > 0. Typical values range from 1.2 to 2.0.
    - **Default Value:** `1.5`
    - **Rationale for Default:** A widely used, empirically effective value in many information retrieval scenarios.
    - **Impact:** Fine-tunes the BM25 keyword scoring. Lower values might favor documents that simply *mention* a term, while higher values favor documents where the term appears *repeatedly*. Optimal values can be corpus-dependent and usually require experimentation and evaluation if the defaults aren't sufficient.
    - **Environment Variable:** `SEMANTISCAN_BM25_K1`
    - **CLI Flag:** `--bm25-k1 <VALUE>`
- **`bm25_b`**
    - **Purpose:** Tunes the BM25 algorithm's document length normalization component. Only relevant if `enable_hybrid_search` is `true`.
    - **What it Does:** Passed as the `b` parameter when initializing `BM25Okapi`. It controls the degree to which longer documents are penalized compared to shorter documents containing the same query terms. `b=0` means no penalty, `b=1` means full normalization.
    - **Possible Values:** Float between 0.0 and 1.0 inclusive.
    - **Default Value:** `0.75`
    - **Rationale for Default:** A standard, widely used value that provides significant normalization, generally preventing very long documents from dominating results simply due to having more words.
    - **Impact:** Adjusts the influence of chunk length on the BM25 keyword score. If relevant code snippets tend to be very short, slightly increasing `b` might help. If relevant context is often found in longer chunks, slightly decreasing `b` might be beneficial. Tuning typically requires experimentation.
    - **Environment Variable:** `SEMANTISCAN_BM25_B`
    - **CLI Flag:** `--bm25-b <VALUE>`

### 6. `[logging]`

This section controls how `semantiscan` logs information about its operations, essential for monitoring progress, diagnosing issues, and understanding internal behavior.

- **`log_level_console`**
    - **Purpose:** Sets the *default* minimum severity level for messages displayed on the console (stdout/stderr) during runtime.
    - **What it Does:** Filters messages shown directly to the user. Note: This default is typically overridden by the `--verbosity` CLI flag (`debug`, `verbose`, `normal`, `silent`), which provides more direct control over console output.
    - **Possible Values:** String: `"DEBUG"`, `"INFO"`, `"WARNING"`, `"ERROR"`, `"CRITICAL"`. Levels are inclusive (e.g., `INFO` shows `INFO`, `WARNING`, `ERROR`, `CRITICAL`).
    - **Default Value:** `"INFO"`
    - **Rationale for Default:** Provides a good balance, showing key status messages (`INFO`) and problems (`WARNING`, `ERROR`, `CRITICAL`) without overwhelming the user with low-level details (`DEBUG`).
    - **Impact:** Controls the default runtime output verbosity when no `--verbosity` flag is used.
- **`log_file_enabled`**
    - **Purpose:** Enables or disables writing detailed logs to a persistent file, separate from console output.
    - **What it Does:** If `true`, the application configures a file handler that writes log messages (typically at a more verbose level like `DEBUG`) to a specified file.
    - **Possible Values:** `true`, `false`.
    - **Default Value:** `true`
    - **Rationale for Default:** Ensures that detailed diagnostic information is captured and saved, which is invaluable for troubleshooting complex issues that might not be obvious from console output alone.
    - **Impact:** Determines if persistent log files are created. Disabling this (`false`) means losing detailed trace information unless console verbosity is set to `DEBUG`.
    - **Environment Variable:** `SEMANTISCAN_LOG_FILE_ENABLED`
    - **CLI Flag:** `--no-log-file` (sets this to `false`)
- **`log_directory`**
    - **Purpose:** Specifies the filesystem directory where log files will be saved if file logging is enabled.
    - **What it Does:** Sets the target directory for the file logging handler. The application process needs write permissions to this directory.
    - **Possible Values:** String representing a valid filesystem path. Pydantic validates as `DirectoryPath`.
    - **Default Value:** `"./semantiscan_logs"`
    - **Rationale for Default:** Creates logs locally relative to where the command is run, making them easy to find during development or testing. Should ideally be overridden with a stable, absolute path (e.g., `/var/log/semantiscan`) for production or shared environments.
    - **Impact:** Determines the storage location of log files. Ensure the path is appropriate and writable.
    - **Environment Variable:** `SEMANTISCAN_LOG_DIRECTORY`
    - **CLI Flag:** `--log-dir <PATH>`
- **`log_filename_template`**
    - **Purpose:** Defines the naming pattern for log files, allowing for unique names based on timestamps or other criteria.
    - **What it Does:** Uses standard Python string formatting. A special `{timestamp}` variable (which is a `datetime.datetime` object) is available. You can use Python's `strftime` format codes after a colon within the braces to format the timestamp (e.g., `{timestamp:%Y-%m-%d_%H-%M-%S}`).
    - **Possible Values:** String template.
    - **Default Value:** `"semantiscan_run_{timestamp:%Y%m%d_%H%M%S}.log"`
    - **Rationale for Default:** Creates a unique log file for each individual run of the application, timestamped down to the second, preventing logs from being overwritten and making it easy to isolate logs from specific runs.
    - **Impact:** Controls how log files are named. You could change it for daily logs (`semantiscan_{timestamp:%Y%m%d}.log`), hourly logs, or include other variables if the logging setup were extended.
    - **Environment Variable:** `SEMANTISCAN_LOG_FILENAME_TEMPLATE`
    - **CLI Flag:** `--log-filename <TEMPLATE>`
- **`log_level_file`**
    - **Purpose:** Sets the minimum severity level for messages written specifically to the log *file*, independent of the console level.
    - **What it Does:** Filters messages saved to the file. This is often set to a more verbose level (like `DEBUG`) than the console to capture maximum detail for later analysis, even if the console output is kept clean (`INFO` or `WARNING`).
    - **Possible Values:** String: `"DEBUG"`, `"INFO"`, `"WARNING"`, `"ERROR"`, `"CRITICAL"`.
    - **Default Value:** `"DEBUG"`
    - **Rationale for Default:** Captures the maximum amount of available information in the log file, which is essential for effective troubleshooting and understanding the application's internal steps.
    - **Impact:** Controls the verbosity and consequently the size of the log files. Setting it higher reduces log file size but omits potentially useful debugging information.
    - **Environment Variable:** `SEMANTISCAN_LOG_LEVEL_FILE`
    - **CLI Flag:** `--log-level-file <LEVEL>`
- **`log_format`**
    - **Purpose:** Defines the layout and content of each log message written to the *file*.
    - **What it Does:** Uses Python's standard `logging.Formatter` format codes to structure the log entries. See Python's logging documentation for all available codes.
    - **Possible Values:** String containing valid Python logging format codes. Common codes include:
        - `%(asctime)s`: Timestamp.
        - `%(levelname)s`: Log level name (e.g., DEBUG, INFO).
        - `%(name)s`: Name of the logger (usually the module path).
        - `%(message)s`: The actual log message.
        - `%(filename)s`: Source file where the log occurred.
        - `%(lineno)d`: Line number in the source file.
        - `%(funcName)s`: Function name where the log occurred.
    - **Default Value:** `"%(asctime)s [%(levelname)-8s] %(name)-25s - %(message)s (%(filename)s:%(lineno)d)"`
    - **Rationale for Default:** Provides a comprehensive set of information for each log entry: when it happened, its severity, which part of the code generated it, the message itself, and the precise source location. The formatting (`-8s`, `-25s`) helps align columns for readability.
    - **Impact:** Changes the appearance and information content of log file entries. You can customize it to be simpler or include different details based on your needs.

### 7. `[discovery]`

This section configures how `semantiscan` finds files to process during the `ingest` command, including how to handle standard and custom exclusions.

- **`use_gitignore`**
    - **Purpose:** Allows `semantiscan` to automatically respect the exclusion rules defined in standard `.gitignore` files found within the codebase directory being scanned.
    - **What it Does:** If `true` and the `gitignorefile` Python library is installed, the file discovery process will parse `.gitignore` files encountered during the directory walk and skip any files or directories that match the ignore patterns.
    - **Possible Values:** `true`, `false`.
    - **Default Value:** `true`
    - **Rationale for Default:** This behavior aligns with the common expectations of developers and tools operating on Git repositories. It prevents the accidental ingestion of files explicitly ignored by the project maintainers (like build artifacts, dependencies, local configurations, sensitive files).
    - **Impact:** Significantly affects which files are included in the ingestion process. Setting to `false` will likely include many irrelevant files, potentially polluting the vector store and increasing processing time/cost. Requires the `gitignorefile` library (`pip install gitignorefile`).
    - **Environment Variable:** `SEMANTISCAN_USE_GITIGNORE`
    - **CLI Flag:** `--use-gitignore` / `--no-gitignore`
- **`excluded_dirs`**
    - **Purpose:** Provides a mechanism to explicitly exclude specific directory *names* globally during file discovery, regardless of their location in the directory tree and in addition to `.gitignore` rules.
    - **What it Does:** The file discovery process checks the name of each directory encountered against this list. If a directory's name matches any string in the list, that directory (and all its contents) will be skipped and not traversed further.
    - **Possible Values:** List of strings (directory names, case-sensitive match on the name itself, not the full path).
    - **Default Value:** `['__pycache__', 'node_modules', 'build', 'dist', 'venv', '.venv']`
    - **Rationale for Default:** Includes common directory names associated with Python bytecode, Node.js dependencies, build outputs, and Python virtual environments, which are generally not useful for codebase understanding via RAG.
    - **Impact:** Prevents specified directories and their contents from being scanned or ingested. Useful for ensuring certain standard (or project-specific) directories containing non-source material are always ignored, even if not listed in `.gitignore`.
    - **Environment Variable:** `SEMANTISCAN_EXCLUDED_DIRS` (Provide as a comma-separated string, e.g., `"dir1,dir2,target"`)
- **`excluded_files`**
    - **Purpose:** Provides a mechanism to explicitly exclude specific file *names* globally during file discovery, regardless of their location and in addition to `.gitignore` rules.
    - **What it Does:** The file discovery process checks the name of each file encountered against this list. If a file's name matches any string in the list, that file will be skipped.
    - **Possible Values:** List of strings (file names, case-sensitive match on the name itself, not the full path).
    - **Default Value:** `[]` (empty list)
    - **Rationale for Default:** By default, no specific files are excluded via this mechanism; exclusion primarily relies on `.gitignore` and `excluded_dirs`. This allows users to add specific file exclusions if needed without overriding the defaults.
    - **Impact:** Prevents specific, named files from being ingested, wherever they might appear in the scanned directory tree. Useful for ignoring particular configuration files, temporary files, or system files (like `.DS_Store`) that might not be covered by `.gitignore` or `excluded_dirs`.
    - **Environment Variable:** `SEMANTISCAN_EXCLUDED_FILES` (Provide as a comma-separated string, e.g., `".DS_Store,config.local"`)

