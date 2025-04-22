# Understanding Embeddings and Metadata Handling in Semantiscan

## 1. Introduction: The Foundation of Semantic Code Understanding

Semantiscan is designed to provide intelligent, context-aware answers about your codebases. At its heart lies the powerful concept of **embeddings**, combined with a sophisticated **metadata handling** system. This combination moves beyond simple keyword searching, enabling Semantiscan to understand the *meaning* behind your code and its history, retrieve truly relevant information, and provide insightful answers.

This document provides an in-depth exploration of text embeddings, explains how Semantiscan generates and utilizes them, and details its hybrid approach to managing the crucial metadata associated with each piece of code. Understanding these core mechanics is key to leveraging Semantiscan's full potential for codebase exploration and analysis.

## 2. What are Embeddings? Turning Text into Meaningful Numbers

In essence, **embeddings are numerical representations of text (like code snippets, documentation paragraphs, or commit messages) in a high-dimensional vector space**. Think of them as coordinates on a complex map where the position of each piece of text reflects its semantic meaning.

* **Semantic Similarity:** The core idea is that texts with similar meanings will have embeddings (vectors) that are "close" to each other in this vector space. "Closeness" is typically measured using metrics like cosine similarity or Euclidean distance.
* **Capturing Meaning:** Unlike traditional methods like TF-IDF which focus on word frequency, modern embedding models (often based on deep learning architectures like Transformers) capture deeper contextual relationships, syntax, and semantics within the text. A code snippet dealing with database connections will have an embedding distinct from one handling user interface rendering, even if they share some common keywords.
* **High Dimensionality:** These vectors usually have hundreds or even thousands of dimensions (e.g., 384 for `all-MiniLM-L6-v2`, 768, 1024, or more for larger models). While impossible to visualize directly, this high dimensionality allows the model to encode nuanced semantic information.

## 3. Why Use Embeddings in Semantiscan? Beyond Keyword Search

Traditional code search often relies on keywords or regular expressions. While useful, this approach has limitations:

* It misses relevant code that uses different terminology for the same concept.
* It doesn't understand the underlying logic or purpose of a code block.
* It struggles with natural language queries.

Semantiscan uses embeddings generated from your code chunks to overcome these limitations:

* **Semantic Search:** When you ask a question ("ask" command), Semantiscan embeds your query into the same vector space. It then searches the vector database (ChromaDB ) to find code chunks whose embeddings are semantically closest to your query embedding. This allows finding relevant code even if it doesn't contain the exact keywords from your query.
* **Contextual Retrieval:** By retrieving chunks based on semantic meaning, Semantiscan provides the Large Language Model (LLM) with highly relevant context. This context includes the actual code snippets, enabling the LLM to generate accurate, grounded answers about your specific codebase, rather than relying solely on its general knowledge.
* **Natural Language Understanding:** Embedding models excel at understanding natural language, allowing you to query your codebase using plain English questions instead of precise code syntax or keywords.

## 4. The Embedding Process in Semantiscan: From Code to Vectors

Generating effective embeddings involves several crucial steps orchestrated by Semantiscan's ingestion pipeline (`semantiscan/pipelines/ingest.py`).

### 4.1. Chunking: Breaking Down the Code

Before embedding, source files must be broken down into smaller, meaningful units called **chunks**. Embedding entire large files is often inefficient and can dilute the semantic signal. Semantiscan employs a flexible `ChunkingEngine` (`semantiscan/core/chunking/engine.py`) that selects the appropriate strategy based on file type and configuration:

* **ANTLR-based:** For supported programming languages, uses ANTLR grammars to extract logical units like functions, classes, or methods. This provides semantically rich chunks.
* **Format-Specific:** Uses dedicated parsers for structured data like YAML, JSON, TOML.
* **Agnostic:** Uses text-splitting techniques (like recursive character splitting or line splitting) for documentation, logs, or other file types.

### 4.2. Model Selection and Configuration

Semantiscan allows you to choose the embedding model that best suits your needs (balancing performance, accuracy, cost, and privacy). This is configured in the `[embeddings]` section of your `config.toml` file.

* **Providers:** Supports different sources for embedding models:
    * `sentence-transformers`: For using locally run, open-source models like `all-MiniLM-L6-v2` or BGE variants.
    * `openai`: For using OpenAI's API-based models like `text-embedding-ada-002` or newer versions. Requires an API key.
    * `ollama`: For using models served locally via the Ollama framework.
* **Configuration:** You define named model configurations under `[embeddings.models.<your_key>]` and select the default using `embeddings.default_model`. Each configuration specifies:
    * `provider`
    * `model_name`
    * `device` (for local models: "cpu", "cuda", "mps")
    * `api_key_env` (for API providers)
    * `base_url` (for Ollama)
    * Prefix settings (see below) 
    * Token limit settings (see below)

### 4.3. The `EmbeddingManager`

The core logic for handling different providers and generating embeddings resides in the `EmbeddingManager` class (`semantiscan/core/embedding/manager.py`).

* **Initialization:** When the pipeline starts, it initializes the `EmbeddingManager` with the configuration for the selected `default_model`.
* **Model Loading:** The manager loads the specified local model using `sentence-transformers` or initializes the API client (OpenAI, Ollama) based on the configured provider. It performs checks to ensure the model or service is accessible.
* **Embedding Generation:** It provides two main methods:
    * `get_embedding(text)`: For embedding single strings, typically user queries.
    * `get_embeddings(texts)`: For embedding batches of strings, typically document chunks.

### 4.4. Prefix Handling

As discussed previously, some models require specific prefixes.

* **Configuration:** Enabled via `uses_doc_query_prefixes = true` in the model's config, along with specifying `query_prefix` and `document_prefix` strings.
* **Implementation:** The `EmbeddingManager` checks this configuration. Before sending text to the embedding model, it prepends the `document_prefix` within `get_embeddings`  and the `query_prefix` within `get_embedding`.

### 4.5. Token Limits and Sub-Chunking

Embedding models have limits on the maximum number of tokens they can process in a single input. Similarly, API providers often have limits on the total tokens per request batch.

* **`max_request_tokens`:** This configuration setting (`[embeddings.models.<key>].max_request_tokens`) serves two purposes:
    1.  **API Batching:** For API providers like OpenAI, it helps the `EmbeddingManager` batch requests to avoid exceeding the API's payload limit.
    2.  **Sub-Chunking Trigger:** During the ingestion pipeline (`pipelines/ingest.py` ), *after* initial chunking (ANTLR, Format, Agnostic), the pipeline estimates the token count of each resulting chunk. If a chunk's estimated tokens exceed `max_request_tokens`, it's considered oversized.
* **Token Estimation:** The pipeline uses a tokenizer (ideally `tiktoken`, configured via `tokenizer_name`  or inferred) to estimate chunk size. A fallback heuristic (character count) is used if `tiktoken` is unavailable or fails.
* **Sub-Chunking:** Oversized chunks are automatically split into smaller pieces using a secondary `RecursiveCharacterTextSplitter` configured via `[chunking.parameters.SubChunker]`. These smaller sub-chunks replace the original oversized chunk before embedding. This acts as a safety net to ensure all content can be embedded without errors.

### 4.6. Batching for Efficiency

Embedding large numbers of chunks one by one can be slow, especially when using APIs.

* **SentenceTransformers:** The library handles batching internally when you pass a list of texts to `model.encode()`.
* **API Providers (OpenAI):** The `EmbeddingManager` implements batching logic. It groups texts into batches that respect the `max_request_tokens` limit (if token estimation is available) or a default count limit, sending multiple texts in each API call for better throughput. It includes retry logic for transient issues like rate limits.
* **Ollama:** The current `ollama` library version used might not have explicit batch embedding support in the same way, so the manager currently iterates and calls the embedding endpoint for each chunk in a loop.

## 5. Metadata Handling in Semantiscan: Contextualizing the Vectors

An embedding vector itself only captures semantic meaning. To make it truly useful, it needs to be associated with **metadata** – information *about* the chunk it represents. Semantiscan v2 employs a flexible **hybrid metadata storage approach** to balance efficient retrieval filtering with the ability to store rich, detailed context.

### 5.1. The Need for Metadata

Metadata provides essential context:

* **Source Tracking:** Where did this chunk come from? (File path, repository, commit hash).
* **Filtering:** Allowing users to narrow searches to specific repositories, files, or commits.
* **Context Enrichment:** Providing additional details (like commit messages, author names) to the LLM alongside the retrieved code.
* **Understanding:** Helping users interpret the retrieved results (e.g., knowing if a chunk is a function definition or a comment).

### 5.2. Core Metadata: Filtering Essentials

This is essential, filterable information stored directly alongside the embeddings in the vector database (ChromaDB).

* **What's Stored:** Fields crucial for retrieval filtering and basic identification, such as:
    * `file_path` (relative to repo root) 
    * `repo_name` 
    * `commit_hash` 
    * `start_line`, `end_line` (where applicable) 
    * `language` (often grammar name) 
    * `chunk_type` (e.g., "functionDef", "classDeclaration", "RecursiveSplitter") 
* **Why Store Here:** Storing these in ChromaDB allows efficient filtering using its `where` clause capabilities during the `query` operation. This lets users ask questions like "search for 'database connection' only in the 'api-service' repository".
* **Implementation:** The `IngestionPipeline` extracts these core fields  and passes them to the `ChromaDBClient.add_chunks` method, which includes them in the `metadatas` parameter during the `collection.add` call.

### 5.3. Rich Metadata: Deeper Context

This includes more detailed, potentially larger, or less frequently filtered information.

* **What's Stored:** Examples include:
    * Full commit messages 
    * Author and committer names/emails 
    * Commit dates 
    * Results from custom metadata enhancers (e.g., linting results, complexity scores)  - stored as a JSON blob.
    * (Future) File history, blame information.
* **Why Store Separately:**
    * Keeps the primary vector index smaller and potentially faster for core filtering.
    * Avoids potential limitations of vector databases in handling very large text fields or complex relational data.
    * Allows easier updates or additions to rich metadata without modifying the vector store.
* **Implementation:**
    * **Configuration:** Enabled via `[metadata_store].enable = true` in `config.toml`, specifying the type (currently `sqlite`) and path/connection details.
    * **Storage:** The `IngestionPipeline` gathers this rich information. If the external store is enabled, it passes this data (linked by `chunk_id`) to the `MetadataStoreClient` (`semantiscan/core/metadata/store_client.py`), which inserts/updates records in the configured SQLite database. Custom metadata is serialized into a JSON string for storage.
    * **Retrieval:** The `QueryPipeline` (`semantiscan/pipelines/query.py`), if enrichment is enabled (`[retrieval].enrich_with_external_metadata = true` ), fetches this rich metadata from the `MetadataStoreClient` for the chunks retrieved from ChromaDB.

### 5.4. How Metadata is Used

* **Filtering (`ask --filter`):** The `where_filter` provided to the `ask` command  is passed directly to `ChromaDBClient.query`, filtering results based on the **core metadata** stored there.
* **Context Enrichment:** During the `ask` process, after retrieving chunks based on vector similarity (and core metadata filtering), the `QueryPipeline` optionally fetches the corresponding **rich metadata** from the external store.
* **Prompting:** Both core and enriched metadata are used to format the context provided to the LLM. This gives the LLM information about the source file, commit, author, etc., alongside the code snippet, allowing for more informed answers. The source attribution in the final output also relies heavily on this metadata.

## 6. Configuration Deep Dive

Effective embedding and metadata handling relies on proper configuration in `config.toml`:

* **`[database]`**: Configures ChromaDB (path, collection name). Essential for storing embeddings and core metadata.
* **`[metadata_store]`**: Enables and configures the *optional* external store (SQLite path) for rich metadata.
* **`[embeddings]`**: Defines available models, selects the default, and configures provider details (API keys, URLs), device, token limits (`max_request_tokens`), and prefix settings (`uses_doc_query_prefixes`, etc.).
* **`[chunking].parameters.SubChunker`**: Defines the parameters for the fallback chunker used when initial chunks exceed embedding token limits.
* **`[retrieval].enrich_with_external_metadata`**: Controls whether the query pipeline attempts to fetch rich metadata from the external store to enrich the context sent to the LLM. Requires `[metadata_store].enable = true`.

Refer to the `config.toml.example` and the `Configuration Guide` for detailed examples and explanations of all options.