# semantiscan/pipelines/query.py

import logging
import json
import re # Import regex for placeholder finding
import os # For CWD
from typing import Optional, Dict, Any, List, Callable, Tuple # Added Tuple
from datetime import datetime # Import datetime for formatting
from pathlib import Path # Import Path

# Import necessary components
from semantiscan.config.models import AppConfig, LLMProviderConfig
from semantiscan.core.embedding.manager import EmbeddingManager
from semantiscan.core.llm.manager import LLMManager
from semantiscan.core.vector_db.chromadb_client import ChromaDBClient
from semantiscan.core.retrieval.retriever import Retriever
from semantiscan.core.metadata.store_client import MetadataStoreClient
# Import placeholder helpers
from semantiscan.cli.prompt_cmd import BUILTIN_PLACEHOLDERS, get_builtin_placeholder_values

# Import tokenizer library (optional)
try:
    import tiktoken
except ImportError:
    tiktoken = None

logger = logging.getLogger(__name__)

# Default Prompt Template String
DEFAULT_PROMPT_TEMPLATE = """
You are an AI assistant specialized in answering questions about codebases based on provided context.
Use ONLY the following pieces of retrieved context to answer the user's question.
If the answer is not found in the context, state that you cannot answer based on the provided information.
Do not make up an answer or use external knowledge. Keep the answer concise and relevant to the question.
Include relevant source file paths and line numbers if possible, based *only* on the provided context metadata.

Context:
---------------------
{context}
---------------------

Question: {question}

Answer:
"""

# Default Query Rewrite Prompt
DEFAULT_REWRITE_PROMPT_TEMPLATE = """
Rewrite the following user query to be more effective for searching a codebase using semantic search.
Focus on extracting key technical terms, concepts, function names, or class names mentioned.
Keep the rewritten query concise and directly related to the user's intent.

User Query: "{original_query}"

Rewritten Query:
"""
# Default template filename to look for
DEFAULT_TEMPLATE_FILENAME = "default_rag.tmpl"


# Tokenizer function
def get_tokenizer(tokenizer_name: Optional[str], model_name: Optional[str] = None) -> Optional[Callable[[str], int]]:
    """
    Gets a tokenizer function for estimating token counts, preferring tiktoken if available.

    This function attempts to load a tokenizer in the following order:
    1. The specific tokenizer name provided in the configuration (`tokenizer_name`).
    2. Inferring the tokenizer based on the LLM model name (`model_name`), common for OpenAI models.
    3. Falling back to a standard tokenizer like "cl100k_base".
    4. If tiktoken is unavailable or all loading attempts fail, it uses a simple character count heuristic.

    Args:
        tokenizer_name: The specific name of the tokenizer to load (e.g., "cl100k_base").
        model_name: The name of the LLM model, used for inferring the tokenizer if `tokenizer_name` is not provided.

    Returns:
        A callable function that takes a string and returns an estimated integer token count,
        or None if tokenization is completely unavailable (which shouldn't happen with the fallback).
    """
    if not tiktoken:
        logger.debug("tiktoken library not available, using fallback token estimation (char count / 4).")
        # Simple heuristic: average token length is ~4 characters. Ensure at least 1 token.
        return lambda text: max(1, len(text) // 4)

    encoding = None
    # 1. Try explicit tokenizer name first
    if tokenizer_name:
        try:
            encoding = tiktoken.get_encoding(tokenizer_name)
            logger.info(f"Using specified tiktoken tokenizer: {tokenizer_name}")
            # Return the encoding function, handling disallowed special tokens
            return lambda text: len(encoding.encode(text, disallowed_special=()))
        except Exception as e:
            logger.warning(f"Could not load specified tiktoken tokenizer '{tokenizer_name}': {e}. Trying model name inference.")

    # 2. Try inferring from model name
    if model_name:
        try:
            encoding = tiktoken.encoding_for_model(model_name)
            logger.info(f"Using tiktoken tokenizer inferred from model: {model_name}")
            return lambda text: len(encoding.encode(text, disallowed_special=()))
        except KeyError:
            # Model name not recognized by tiktoken for direct mapping
            logger.warning(f"No specific tiktoken tokenizer found for model '{model_name}'. Falling back to 'cl100k_base'.")
        except Exception as e:
                # Other errors during model-based loading
                logger.warning(f"Error loading tiktoken tokenizer based on model '{model_name}': {e}. Falling back.")

    # 3. Fallback to cl100k_base (common for many models)
    try:
        encoding = tiktoken.get_encoding("cl100k_base")
        logger.info("Using fallback tiktoken tokenizer: cl100k_base")
        return lambda text: len(encoding.encode(text, disallowed_special=()))
    except Exception as e:
        # 4. Final fallback if cl100k_base also fails
        logger.warning(f"Could not load 'cl100k_base' tokenizer: {e}. Using fallback token estimation (char count / 4).")
        return lambda text: max(1, len(text) // 4)

# Context Limit function
def get_llm_context_limit(llm_config: LLMProviderConfig) -> int:
    """
    Determines the LLM's context window size (maximum number of tokens).

    It checks for the limit in the following order of precedence:
    1. An explicitly set `max_context_tokens` field in the LLM provider configuration.
    2. Common parameter names (like `num_ctx`, `max_position_embeddings`) within the
       `parameters` dictionary of the LLM provider configuration.
    3. Inference based on known context sizes for common model names (e.g., "gpt-4", "llama3").
    4. A default fallback value (currently 4096).

    Args:
        llm_config: The configuration object for the specific LLM provider.

    Returns:
        The determined context window size in tokens.
    """
    # 1. Explicit config field `max_context_tokens`
    if llm_config.max_context_tokens and llm_config.max_context_tokens > 0:
        logger.info(f"Using explicit context limit from config field 'max_context_tokens': {llm_config.max_context_tokens}")
        return llm_config.max_context_tokens

    # 2. Known parameters within the `parameters` dictionary
    if llm_config.parameters:
        # Check common parameter names used by different models/frameworks
        # Order matters slightly if multiple are present, but usually only one is used.
        for param_name in ['num_ctx', 'max_position_embeddings', 'context_window', 'n_ctx', 'max_context_length']:
            if param_name in llm_config.parameters:
                try:
                    # Attempt to parse the value as an integer
                    limit = int(llm_config.parameters[param_name])
                    if limit > 0:
                        logger.info(f"Using context limit from config parameter '{param_name}': {limit}")
                        return limit
                    else:
                        # Log if the value is present but not positive
                        logger.warning(f"Ignoring non-positive context limit parameter '{param_name}': {limit}")
                except (ValueError, TypeError):
                    # Log if the value cannot be parsed as an integer
                    logger.warning(f"Could not parse context limit parameter '{param_name}' value: {llm_config.parameters[param_name]}")

    # 3. Inference based on model name (case-insensitive matching)
    # Add more known models and their typical context sizes as needed.
    model_name = llm_config.model_name.lower() if llm_config.model_name else ""
    inferred_limit: Optional[int] = None
    if 'gpt-4' in model_name:
        if '32k' in model_name: inferred_limit = 32768
        elif 'turbo' in model_name or 'o' in model_name: inferred_limit = 128000 # Updated for GPT-4o/Turbo
        else: inferred_limit = 8192
    elif 'gpt-3.5-turbo' in model_name:
        if '16k' in model_name: inferred_limit = 16385
        else: inferred_limit = 4096
    elif 'llama3' in model_name: inferred_limit = 8192 # Common Llama3 size
    elif 'mistral' in model_name: inferred_limit = 8192 # Common Mistral size
    elif 'claude-3' in model_name: inferred_limit = 200000 # Large context for Claude 3
    elif 'o4-mini' in model_name: inferred_limit = 128000 # Example for a hypothetical model

    if inferred_limit:
        logger.debug(f"Inferred context limit for {llm_config.model_name}: {inferred_limit}")
        return inferred_limit

    # 4. Default fallback if no other method determines the limit
    default_limit = 4096
    logger.warning(f"Could not determine context limit for LLM '{llm_config.model_name}' from config or model name inference. Using default: {default_limit}")
    return default_limit


class QueryPipeline:
    """
    Orchestrates the process of answering a user query using Retrieval-Augmented Generation (RAG).

    This pipeline handles:
    - Optional query rewriting using an LLM.
    - Retrieving relevant document chunks from a vector store (ChromaDB).
    - Optional hybrid search combining vector similarity and keyword (BM25) search.
    - Optional enrichment of retrieved chunks with detailed metadata from an external store.
    - Building a context string for the final LLM, respecting token limits.
    - Rendering a prompt template with the context, query, and other dynamic values.
    - Generating a final answer using the primary LLM.
    - Formatting the output (text or JSON) including source attribution.
    """

    def __init__(self, config: AppConfig, config_file_path: Optional[Path] = None):
        """
        Initializes the QueryPipeline with all necessary components based on the configuration.

        Args:
            config: The application configuration object (`AppConfig`).
            config_file_path: The path to the loaded configuration file (if any). This is used
                              as the base directory for resolving relative paths specified
                              within the configuration, such as the prompt template path.

        Raises:
            ValueError: If essential configuration components (like default embedding model
                        or LLM provider) are missing or improperly configured.
            RuntimeError: If required libraries (like `openai`, `ollama`) for selected
                          providers are not installed.
        """
        self.config = config
        self.config_file_path = config_file_path # Store config path for resolving relative paths

        # Initialize Embedding Manager
        # Retrieves the configuration for the default embedding model.
        default_emb_key = config.embeddings.default_model
        if default_emb_key not in config.embeddings.models:
            # Configuration error if the specified default model isn't defined.
            raise ValueError(f"Default embedding model '{default_emb_key}' not defined in [embeddings.models].")
        emb_config = config.embeddings.models[default_emb_key]
        # Creates the manager instance responsible for generating embeddings.
        self.embedding_manager = EmbeddingManager(emb_config)

        # Initialize Answering LLM Manager
        # Retrieves the configuration for the default LLM provider used for generating the final answer.
        default_llm_key = config.llm.default_provider
        if default_llm_key not in config.llm.providers:
            # Configuration error if the specified default provider isn't defined.
            raise ValueError(f"Default LLM provider '{default_llm_key}' not defined in [llm.providers].")
        self.llm_config = config.llm.providers[default_llm_key]
        # Creates the manager instance for interacting with the answering LLM.
        self.llm_manager = LLMManager(self.llm_config)

        # Initialize Query Rewriting LLM Manager (if enabled)
        # Handles the optional step of using an LLM to refine the user's query before retrieval.
        self.rewrite_llm_manager: Optional[LLMManager] = None
        if config.llm.enable_query_rewriting:
            rewrite_provider_key = config.llm.query_rewrite_provider_key
            if not rewrite_provider_key:
                # If rewriting is enabled but no specific LLM is configured for it, disable rewriting.
                logger.warning("Query rewriting enabled but 'query_rewrite_provider_key' not set in [llm] config. Disabling rewrite.")
                self.config.llm.enable_query_rewriting = False # Modify config state for consistency
            elif rewrite_provider_key not in config.llm.providers:
                # If the specified rewrite LLM key doesn't exist in the defined providers, disable rewriting.
                logger.warning(f"Query rewrite provider '{rewrite_provider_key}' not found in [llm.providers] config. Disabling rewrite.")
                self.config.llm.enable_query_rewriting = False
            else:
                # If configured correctly, initialize the rewrite LLM manager.
                try:
                    rewrite_llm_config = config.llm.providers[rewrite_provider_key]
                    self.rewrite_llm_manager = LLMManager(rewrite_llm_config)
                    logger.info(f"Initialized LLM for query rewriting: {rewrite_llm_config.model_name} ({rewrite_llm_config.provider})")
                except Exception as e:
                    # If initialization fails (e.g., API key issue, model not found), disable rewriting.
                    logger.error(f"Failed to initialize LLM manager for query rewriting ('{rewrite_provider_key}'): {e}", exc_info=True)
                    logger.warning("Disabling query rewriting due to initialization error.")
                    self.config.llm.enable_query_rewriting = False

        # Initialize Vector DB Client (ChromaDB)
        # Creates the client responsible for interacting with the vector database.
        self.db_client = ChromaDBClient(
            path=config.database.path,
            collection_name=config.database.collection_name
        )

        # Initialize Retriever
        # Creates the component responsible for finding relevant chunks.
        self.retriever = Retriever(
            db_client=self.db_client,
            embedding_manager=self.embedding_manager,
            enable_hybrid_search=config.retrieval.enable_hybrid_search, # Use hybrid search if configured & library available
            bm25_k1=config.retrieval.bm25_k1, # Pass BM25 parameters
            bm25_b=config.retrieval.bm25_b
        )

        # Initialize Metadata Store Client (if enabled and configured for enrichment)
        # Handles fetching detailed metadata (commit messages, authors, etc.) if enabled.
        self.metadata_store_client: Optional[MetadataStoreClient] = None
        if config.metadata_store.enable and config.retrieval.enrich_with_external_metadata:
            # Only initialize if the store is enabled AND enrichment is requested.
            if config.metadata_store.type == "sqlite" and config.metadata_store.path:
                # Currently only SQLite is supported.
                try:
                    self.metadata_store_client = MetadataStoreClient(
                        db_path=config.metadata_store.path,
                        chunk_table_name=config.metadata_store.table_name,
                        log_table_name=config.metadata_store.ingestion_log_table_name,
                        file_history_table_name=config.metadata_store.file_history_table_name
                    )
                    logger.info(f"Initialized SQLite metadata store for context enrichment from: {config.metadata_store.path}")
                except Exception as e:
                    # If store initialization fails, disable enrichment for this run.
                    logger.error(f"Failed to initialize SQLite metadata store for enrichment: {e}", exc_info=True)
                    logger.warning("Disabling context enrichment due to metadata store initialization error.")
                    self.metadata_store_client = None # Ensure it's None if init fails
            else:
                 # Log warning if enrichment is on but config is wrong (e.g., type not sqlite, path missing).
                 logger.warning(f"Metadata enrichment enabled but store type '{config.metadata_store.type}' or required config (path for sqlite) is invalid. Enrichment disabled.")
        elif config.retrieval.enrich_with_external_metadata and not config.metadata_store.enable:
             # Log warning if enrichment is requested but the store itself is disabled.
             logger.warning("Metadata enrichment requested but external store ([metadata_store].enable) is disabled in config. Enrichment disabled.")

        # Get tokenizer for the *answering* LLM to manage context window size.
        self.llm_tokenizer = get_tokenizer(self.llm_config.tokenizer_name, self.llm_config.model_name)
        # Load the content of the prompt template file (or use default).
        self.prompt_template_content = self._load_prompt_template()

        # Log key settings after initialization for clarity.
        logger.info("Query Pipeline initialized.")
        logger.info(f"Using Embedding Model: {self.embedding_manager.config.model_name} ({self.embedding_manager.config.provider})")
        logger.info(f"Using Answering LLM: {self.llm_manager.config.model_name} ({self.llm_manager.config.provider})")
        logger.info(f"Query Rewriting Enabled: {self.config.llm.enable_query_rewriting}")
        if self.config.llm.enable_query_rewriting and self.rewrite_llm_manager:
             logger.info(f"Using Rewrite LLM: {self.rewrite_llm_manager.config.model_name} ({self.rewrite_llm_manager.config.provider})")
        logger.info(f"Retrieval top_k: {self.config.retrieval.top_k}")
        logger.info(f"Retriever Hybrid Search Active: {self.retriever.enable_hybrid_search}")
        if self.retriever.enable_hybrid_search:
                logger.info(f"Retriever BM25 Params: k1={self.retriever.bm25_k1}, b={self.retriever.bm25_b}")
        logger.info(f"Context Enrichment Enabled: {self.metadata_store_client is not None}")
        logger.info(f"Using {'custom template file' if self.config.llm.prompt_template_path else ('default template file' if DEFAULT_TEMPLATE_FILENAME in self.prompt_template_content else 'built-in default template string')} prompt.")
        logger.info(f"Show Sources in Text Output: {self.config.llm.show_sources_in_text}")

    def _load_prompt_template(self) -> str:
        """
        Loads the prompt template content from a file or uses the default.

        Resolution order:
        1. Path specified in `config.llm.prompt_template_path` (relative to config file dir or CWD).
        2. Default file (`default_rag.tmpl`) in standard locations (`./prompts`, `~/.config/semantiscan/prompts`).
        3. Built-in `DEFAULT_PROMPT_TEMPLATE` string.

        Returns:
            The content of the loaded or default prompt template as a string.
        """
        template_path_config = self.config.llm.prompt_template_path

        # 1. Try loading from the explicitly configured path
        if template_path_config:
            try:
                # Determine base directory: config file's directory if available, otherwise current working directory.
                base_dir = self.config_file_path.parent if self.config_file_path and self.config_file_path.is_file() else Path.cwd()
                # Combine base directory with the configured relative/absolute path and resolve it.
                template_path_obj = (base_dir / template_path_config).resolve()
                if template_path_obj.is_file():
                    # Read the template file content.
                    template = template_path_obj.read_text(encoding='utf-8')
                    logger.info(f"Loaded custom prompt template from configured path: {template_path_obj}")
                    # Basic validation: check if mandatory placeholders seem present.
                    if "{context}" not in template or "{question}" not in template:
                         logger.warning(f"Custom prompt template '{template_path_obj}' might be missing mandatory '{{context}}' or '{{question}}' placeholders.")
                    return template
                else:
                    # Log if the resolved path doesn't exist or isn't a file.
                    logger.warning(f"Configured prompt template file not found at resolved path: {template_path_obj}. Trying default locations.")
            except Exception as e:
                # Catch potential errors during path resolution or file reading.
                logger.error(f"Failed to load configured prompt template from '{template_path_config}': {e}. Trying default locations.", exc_info=True)

        # 2. Try loading the default template file from standard locations
        logger.debug(f"No valid template path configured or load failed. Searching for default '{DEFAULT_TEMPLATE_FILENAME}'...")
        # Define potential directories to search for the default template.
        search_dirs = []
        # If a config file was loaded, check for a 'prompts' subdirectory next to it.
        if self.config_file_path and self.config_file_path.is_file():
            search_dirs.append(self.config_file_path.parent / "prompts")
        # Check for a 'prompts' subdirectory in the current working directory.
        search_dirs.append(Path.cwd() / "prompts")
        # Check for a 'prompts' subdirectory in the user's config directory.
        search_dirs.append(Path.home() / ".config" / "semantiscan" / "prompts")

        # Iterate through the search directories.
        for prompts_dir in search_dirs:
            default_file_path = (prompts_dir / DEFAULT_TEMPLATE_FILENAME).resolve()
            if default_file_path.is_file():
                try:
                    # If the default file is found, read its content.
                    template = default_file_path.read_text(encoding='utf-8')
                    logger.info(f"Loaded default prompt template file from standard location: {default_file_path}")
                    # Basic validation.
                    if "{context}" not in template or "{question}" not in template:
                         logger.warning(f"Default prompt template file '{default_file_path}' might be missing mandatory '{{context}}' or '{{question}}' placeholders.")
                    return template
                except Exception as e:
                    # Log errors reading the default file but continue searching other locations.
                    logger.warning(f"Failed to load default template file {default_file_path}: {e}. Continuing search.")

        # 3. Fallback to the built-in default string if no file was found.
        logger.info(f"No prompt template file found in config or default locations. Using built-in default prompt template string.")
        return DEFAULT_PROMPT_TEMPLATE

    def _rewrite_query(self, original_query: str) -> str:
        """
        Uses the configured rewrite LLM to potentially improve the user query for semantic search.

        Args:
            original_query: The user's original input query.

        Returns:
            The rewritten query string, or the original query if rewriting is disabled,
            fails, or the LLM returns an empty response.
        """
        # Check if the rewrite manager was successfully initialized.
        if not self.rewrite_llm_manager:
            logger.warning("Rewrite LLM manager not available, cannot rewrite query.")
            return original_query

        # Format the prompt for the rewrite LLM.
        rewrite_prompt = DEFAULT_REWRITE_PROMPT_TEMPLATE.format(original_query=original_query)
        logger.info(f"Attempting query rewrite using model: {self.rewrite_llm_manager.config.model_name}")
        logger.debug(f"Rewrite prompt: {rewrite_prompt}")

        try:
            # Call the rewrite LLM's generation method.
            rewritten_query = self.rewrite_llm_manager.generate(rewrite_prompt)
            if rewritten_query:
                # Basic cleanup of the rewritten query: remove leading/trailing whitespace,
                # quotes, and common prefixes LLMs might add.
                rewritten_query = rewritten_query.strip().strip('"').strip("'")
                # Remove potential prefix like "Rewritten Query:" case-insensitively
                if rewritten_query.lower().startswith("rewritten query:"):
                     rewritten_query = rewritten_query[len("rewritten query:"):].strip()

                logger.info(f"Original query: '{original_query}'")
                logger.info(f"Rewritten query: '{rewritten_query}'")
                return rewritten_query
            else:
                # Handle cases where the LLM returns an empty response.
                logger.warning("Query rewriting LLM returned an empty response. Using original query.")
                return original_query
        except Exception as e:
            # Catch any errors during the LLM call.
            logger.error(f"Error during query rewriting: {e}", exc_info=True)
            logger.warning("Using original query due to rewriting error.")
            return original_query

    def _render_prompt_template(
        self,
        template_content: str,
        context_str: str,
        question: str,
        prompt_template_values: Dict[str, str],
        run_metadata: Dict[str, Any]
    ) -> str:
        """
        Renders the final prompt string by substituting placeholders safely.

        This method avoids using `string.format()` directly on the entire template
        to prevent errors if the `{context}` string contains literal curly braces
        (e.g., `{var}` in f-strings within code snippets). It uses `string.replace()`
        for all substitutions.

        Args:
            template_content: The raw template string (loaded from file or default).
            context_str: The formatted string containing the retrieved context chunks.
            question: The final question string for the LLM (potentially rewritten).
            prompt_template_values: Dictionary of key-value pairs provided by the user
                                    via `--set` or `--values-file` for custom placeholders.
            run_metadata: Dictionary containing automatically gathered runtime information
                          (e.g., original query, repo name, git ref).

        Returns:
            The fully rendered prompt string ready to be sent to the LLM.

        Raises:
            ValueError: If the template contains custom placeholders (not built-in,
                        not `{context}`, not `{question}`) for which no value was
                        provided in `prompt_template_values`.
        """
        # 1. Find all placeholders in the *original* template content.
        # This ensures we only try to substitute placeholders intended by the template author.
        placeholder_pattern = re.compile(r"\{([a-zA-Z0-9_]+)\}")
        original_placeholders = set(placeholder_pattern.findall(template_content))
        logger.debug(f"Placeholders found in original template: {original_placeholders}")

        # 2. Start with the raw template content for rendering.
        rendered_prompt = template_content

        # 3. Substitute mandatory placeholders {context} and {question} first using replace().
        # This is done before substituting other placeholders to prevent issues if the
        # context or question strings themselves contain patterns that look like other placeholders.
        rendered_prompt = rendered_prompt.replace("{context}", str(context_str))
        rendered_prompt = rendered_prompt.replace("{question}", str(question))

        # 4. Gather all available placeholder values (built-in and user-provided custom).
        builtin_values = get_builtin_placeholder_values(
            repo_name=run_metadata.get("repo_name"),
            git_ref=run_metadata.get("git_ref"),
            query_original=run_metadata.get("query_original"),
            query_rewritten=run_metadata.get("query_rewritten")
        )
        # Combine values: custom values override built-ins if names clash. Ensure all are strings.
        all_values = {str(k): str(v) for k, v in builtin_values.items()}
        all_values.update({str(k): str(v) for k, v in prompt_template_values.items()})

        # 5. Iterate through placeholders found in the *original* template
        #    (excluding context/question which are already handled).
        missing_custom_placeholders = []
        # Define the set of placeholders we need to attempt substitution for.
        placeholders_to_substitute = original_placeholders - {"context", "question"}

        for placeholder in placeholders_to_substitute:
            placeholder_tag = f"{{{placeholder}}}" # e.g., "{current_date}"
            # Check if we have a value for this placeholder.
            if placeholder in all_values:
                # Substitute using string.replace(). This is safe for braces in context.
                rendered_prompt = rendered_prompt.replace(placeholder_tag, all_values[placeholder])
            else:
                # If it was in the original template but has no value now, it's a missing custom placeholder.
                # We don't need to check against BUILTIN_PLACEHOLDERS here, because if it were
                # a built-in, it would have been present in `builtin_values` and thus `all_values`.
                missing_custom_placeholders.append(placeholder)

        # 6. Error Handling: Raise an error if any custom placeholders identified in the
        #    original template were not provided with values.
        if missing_custom_placeholders:
            missing_sorted = sorted(list(missing_custom_placeholders))
            error_msg = f"Missing values for custom placeholders in prompt template: {missing_sorted}. " \
                        f"Provide them using --set or --values-file."
            logger.error(error_msg)
            # Log the partially rendered prompt for debugging before raising the error.
            logger.debug(f"Partially rendered prompt before error: {rendered_prompt[:500]}...")
            # Raising ValueError will stop the query pipeline execution.
            raise ValueError(error_msg)

        logger.debug("Successfully rendered prompt template with all placeholders.")
        return rendered_prompt

    # --- run method ---
    def run(
        self,
        query: str,
        output_format: str = "text",
        where_filter: Optional[Dict[str, Any]] = None,
        prompt_template_values: Optional[Dict[str, str]] = None
    ) -> Optional[str]:
        """
        Executes the full query pipeline.

        Steps:
        1. Optional: Rewrite the input query using an LLM.
        2. Retrieve relevant document chunks using vector search (and optional hybrid search).
        3. Optional: Enrich retrieved chunks with detailed metadata from the external store.
        4. Build the context string to be passed to the LLM, respecting token limits.
        5. Render the final prompt using the loaded template and gathered values.
        6. Generate the answer using the primary LLM.
        7. Format the final response (answer + sources) as text or JSON.

        Args:
            query: The original user query string.
            output_format: The desired output format ('text' or 'json'). Defaults to 'text'.
            where_filter: An optional dictionary for filtering retrieval results based on
                          core metadata stored in the vector database.
            prompt_template_values: An optional dictionary containing values for custom
                                    placeholders defined in the prompt template. These are typically
                                    provided via `--set` or `--values-file` CLI options.

        Returns:
            A string containing the formatted response (text or JSON), or None if a
            critical error occurred during the pipeline execution. Includes error messages
            in the formatted output if applicable.
        """
        original_query = query
        rewritten_query = original_query # Initialize rewritten query to original
        # Ensure prompt_template_values is a dictionary for safe access later
        if prompt_template_values is None:
             prompt_template_values = {}

        # Log initial parameters
        logger.info(f"Processing query: '{original_query}'")
        if where_filter:
            logger.info(f"Applying metadata filter: {where_filter}")
        if prompt_template_values:
             logger.info(f"Using custom prompt values: {prompt_template_values}")

        # === Step 1: Query Rewriting (Optional) ===
        if self.config.llm.enable_query_rewriting:
            rewritten_query = self._rewrite_query(original_query)
        # Use the rewritten query for subsequent steps (retrieval and prompt)
        query_for_retrieval = rewritten_query
        query_for_prompt = rewritten_query

        # === Step 2: Retrieval ===
        top_k = self.config.retrieval.top_k
        retrieved_chunks_core: List[Dict[str, Any]] = [] # Holds results with core metadata
        try:
            if top_k > 0:
                # Call the retriever component
                retrieved_chunks_core = self.retriever.retrieve(
                    query=query_for_retrieval,
                    top_k=top_k,
                    where_filter=where_filter
                )
            else:
                # Handle case where retrieval is effectively disabled by config
                logger.warning(f"Retrieval skipped because retrieval.top_k is configured to {top_k}.")

            # Handle case where no relevant chunks are found
            if not retrieved_chunks_core:
                logger.warning("No relevant chunks found for the query (or matching the filter).")
                # Construct a user-friendly message
                no_context_message = "Could not find relevant context in the database matching the query"
                if where_filter: no_context_message += " and filter"
                no_context_message += "."
                # Format the output indicating no context was found (sources will be empty)
                return self._format_output(
                    llm_response=no_context_message,
                    used_chunks_core=[],
                    used_rich_metadata=[],
                    format=output_format,
                    query_original=original_query,
                    query_rewritten=rewritten_query
                )

        except Exception as e:
            # Handle unexpected errors during the retrieval process
            logger.error(f"Error during retrieval step: {e}", exc_info=True)
            # Format an error response for the user
            return self._format_error_response(
                error_message="An error occurred during context retrieval.",
                format=output_format,
                query_original=original_query,
                query_rewritten=rewritten_query
            )

        # === Step 3: Metadata Enrichment (Optional) ===
        # Start with the retrieved chunks (containing core metadata)
        enriched_chunks: List[Dict[str, Any]] = retrieved_chunks_core
        rich_metadata_map: Dict[str, Dict[str, Any]] = {} # To store fetched rich metadata
        # Check if the metadata store client was successfully initialized during setup
        if self.metadata_store_client:
            # Extract the unique IDs of the retrieved chunks
            chunk_ids_to_fetch = [chunk['id'] for chunk in retrieved_chunks_core if 'id' in chunk]
            if chunk_ids_to_fetch:
                try:
                    # Fetch the rich metadata for these IDs in a batch
                    rich_metadata_map = self.metadata_store_client.get_metadata_batch(chunk_ids_to_fetch)
                    logger.info(f"Fetched rich metadata for {len(rich_metadata_map)} out of {len(chunk_ids_to_fetch)} retrieved chunks.")
                    # Merge the fetched rich metadata into the corresponding chunk dictionaries
                    for chunk in enriched_chunks:
                        chunk_id = chunk.get('id')
                        if chunk_id in rich_metadata_map:
                            # Add the rich metadata as a nested dictionary for clarity
                            chunk['rich_metadata'] = rich_metadata_map[chunk_id]
                except Exception as e:
                    # Log errors during enrichment but proceed without rich data
                    logger.error(f"Error fetching rich metadata from external store: {e}", exc_info=True)
                    logger.warning("Proceeding with core metadata only due to enrichment error.")

        # === Step 4: Build Context String ===
        # This step formats the retrieved (and potentially enriched) chunks into a single
        # string suitable for the LLM prompt, while respecting token limits.
        try:
            final_context_str, used_chunks_enriched = self._build_llm_context(
                enriched_chunks=enriched_chunks, # Pass the potentially enriched chunks
                query=query_for_prompt # Pass the query used for the prompt {question} placeholder
            )
            # Handle case where no chunks fit within the context window
            if not used_chunks_enriched:
                logger.warning("No retrieved/enriched chunks fit within the LLM context window after truncation.")
                no_fit_message = "Retrieved context was too long to fit into the LLM's context window."
                # Format output indicating the issue. Provide original retrieved chunks for source info.
                used_chunks_core_on_fail = [
                    {k: v for k, v in chunk.items() if k != 'rich_metadata'}
                    for chunk in retrieved_chunks_core # Use original list before enrichment/truncation
                ]
                # Provide the rich metadata that *was* fetched, even if not used in prompt
                used_rich_metadata_on_fail = list(rich_metadata_map.values())
                return self._format_output(
                    llm_response=no_fit_message,
                    used_chunks_core=used_chunks_core_on_fail,
                    used_rich_metadata=used_rich_metadata_on_fail,
                    format=output_format,
                    query_original=original_query,
                    query_rewritten=rewritten_query
                )

        except Exception as e:
            # Handle errors during context building (e.g., tokenization issues)
            logger.error(f"Error building LLM context string: {e}", exc_info=True)
            return self._format_error_response(
                error_message="Error preparing context for LLM.",
                format=output_format,
                query_original=original_query,
                query_rewritten=rewritten_query
            )

        # === Step 5: Render Final Prompt ===
        try:
            # Prepare metadata about the run itself for potential use in the prompt
            run_meta = {
                "query_original": original_query,
                "query_rewritten": query_for_prompt,
                "repo_name": None, # Initialize as None
                "git_ref": None,   # Initialize as None
            }
            # Try to extract repo_name and commit_hash from the *first chunk that was actually used*
            if used_chunks_enriched:
                 first_chunk_meta = used_chunks_enriched[0].get('metadata', {})
                 run_meta["repo_name"] = first_chunk_meta.get('repo_name')
                 run_meta["git_ref"] = first_chunk_meta.get('commit_hash') # Use commit hash as the ref

            # Render the template using the safe substitution method
            final_prompt = self._render_prompt_template(
                template_content=self.prompt_template_content,
                context_str=final_context_str,
                question=query_for_prompt,
                prompt_template_values=prompt_template_values, # Pass user-provided values
                run_metadata=run_meta # Pass runtime info
            )
        except ValueError as e:
             # Catch the specific error raised by _render_prompt_template for missing placeholders
             logger.error(f"Error rendering prompt: {e}") # Log the specific error message
             # Format the error response using the message from the exception
             return self._format_error_response(
                 error_message=f"{e}", # Pass the detailed error message
                 format=output_format,
                 query_original=original_query,
                 query_rewritten=rewritten_query
             )
        except Exception as e:
             # Catch any other unexpected errors during rendering
             logger.error(f"Unexpected error rendering prompt template: {e}", exc_info=True)
             return self._format_error_response(
                 error_message="An unexpected error occurred while rendering the prompt template.",
                 format=output_format,
                 query_original=original_query,
                 query_rewritten=rewritten_query
             )

        # === Step 6: LLM Generation ===
        try:
            # Call the LLM manager to generate the answer based on the final prompt
            llm_response = self.llm_manager.generate(final_prompt)
            # Handle case where LLM fails or returns nothing
            if llm_response is None:
                logger.error("LLM generation failed or returned None.")
                return self._format_error_response(
                    error_message="Failed to generate response from LLM.",
                    format=output_format,
                    query_original=original_query,
                    query_rewritten=rewritten_query
                )
        except Exception as e:
            # Handle errors during the LLM call
            logger.error(f"Error during LLM generation: {e}", exc_info=True)
            return self._format_error_response(
                error_message="An error occurred during LLM generation.",
                format=output_format,
                query_original=original_query,
                query_rewritten=rewritten_query
            )

        # === Step 7: Format Output ===
        # Prepare the final output string (text or JSON) including the LLM's answer
        # and detailed information about the source chunks that were *actually used* in the prompt.

        # Separate core and rich metadata from the *used* chunks for formatting clarity
        used_chunks_core = [
            {k: v for k, v in chunk.items() if k != 'rich_metadata'}
            for chunk in used_chunks_enriched
        ]
        # Extract the rich metadata dictionaries associated with the used chunks
        used_rich_metadata = [
            chunk.get('rich_metadata', {}) for chunk in used_chunks_enriched # Use .get() for safety
        ]
        # Call the formatting helper
        return self._format_output(
            llm_response=llm_response,
            used_chunks_core=used_chunks_core,
            used_rich_metadata=used_rich_metadata,
            format=output_format,
            query_original=original_query,
            query_rewritten=rewritten_query
        )


    def _build_llm_context(self, enriched_chunks: List[Dict[str, Any]], query: str) -> tuple[str, List[Dict[str, Any]]]:
        """
        Builds the context string to be included in the LLM prompt.

        Iterates through the retrieved (and potentially enriched) chunks, formats them,
        and adds them to the context string until the available token limit for the
        LLM (minus buffers and prompt overhead) is reached.

        Args:
            enriched_chunks: A list of chunk dictionaries, potentially including a
                             'rich_metadata' key if enrichment was successful. Chunks
                             should ideally be sorted by relevance (e.g., by the retriever).
            query: The query string that will be part of the final prompt (used for
                   calculating available token space).

        Returns:
            A tuple containing:
            - The final formatted context string.
            - A list containing only the chunk dictionaries that were actually included
              in the final context string (respecting the token limit).
        """
        # Check if a tokenizer is available for limit calculation.
        if not self.llm_tokenizer:
                # If no tokenizer, we cannot reliably truncate based on tokens.
                # Warn the user and return all chunks, potentially exceeding the limit.
                logger.warning("LLM Tokenizer not available, cannot perform context truncation based on tokens. Using all retrieved chunks.")
                # Format all chunks without checking size.
                context_str = self._format_context_simple(enriched_chunks)
                return context_str, enriched_chunks

        # Determine the LLM's context limit and calculate available space.
        context_limit = get_llm_context_limit(self.llm_config)
        buffer = self.llm_config.context_buffer # Safety margin
        # Calculate the target token count for context chunks.
        target_context_tokens = context_limit - buffer

        # Estimate tokens needed for the base prompt template (excluding context/question)
        # and the query itself.
        # Use the raw template content for base token calculation.
        # Remove placeholders that will be filled *after* context selection.
        base_prompt_template_no_context = self.prompt_template_content.replace("{context}", "").replace("{question}", "")
        # Estimate tokens needed for other placeholders (approximate).
        # We don't have the final values yet, but can estimate based on keys.
        placeholder_keys = set(re.findall(r"\{([a-zA-Z0-9_]+)\}", base_prompt_template_no_context))
        other_placeholder_text = " ".join(placeholder_keys) # Rough estimate of placeholder content length

        try:
            # Tokenize the base template parts and the query.
            base_tokens = self.llm_tokenizer(base_prompt_template_no_context + other_placeholder_text)
            query_tokens = self.llm_tokenizer(query)
        except Exception as e:
             # If tokenization fails here, we can't calculate limits accurately.
             logger.error(f"Failed to tokenize base prompt or query for context limit calculation: {e}. Proceeding without truncation.", exc_info=True)
             # Fallback to using all chunks.
             context_str = self._format_context_simple(enriched_chunks)
             return context_str, enriched_chunks

        # Calculate the remaining tokens available specifically for the context chunks.
        available_tokens = target_context_tokens - base_tokens - query_tokens
        logger.debug(f"LLM context limit: {context_limit}, Buffer: {buffer}")
        logger.debug(f"Base prompt + placeholders (estimated) tokens: {base_tokens}, Query tokens: {query_tokens}")
        logger.debug(f"Available tokens for context chunks: {available_tokens}")

        # If the base prompt and query already exceed the limit, no context can be added.
        if available_tokens <= 0:
                logger.warning("Query and base prompt template exceed the calculated LLM context limit ({target_context_tokens} tokens) even before adding any retrieved chunks.")
                return "", [] # Return empty context string and empty list of used chunks

        # Build the context string iteratively.
        final_context_chunks_enriched = [] # List to store the chunks actually used.
        current_tokens = 0 # Track tokens used by the context being built.
        added_chunk_ids = set() # Keep track of added chunk IDs to avoid duplicates.

        # Iterate through retrieved chunks (assumed to be sorted by relevance).
        for chunk in enriched_chunks:
            chunk_id = chunk.get('id')
            # Skip if this chunk ID has already been added (e.g., from hybrid search overlaps).
            if chunk_id in added_chunk_ids:
                logger.debug(f"Skipping duplicate chunk ID: {chunk_id}")
                continue

            # Format the chunk exactly as it will appear in the prompt.
            # This ensures the token count is accurate for the final prompt structure.
            formatted_chunk_str = self._format_single_chunk_for_prompt(chunk, len(final_context_chunks_enriched))
            try:
                # Estimate the token count for this formatted chunk.
                chunk_tokens = self.llm_tokenizer(formatted_chunk_str)
            except Exception as e:
                    # If tokenization fails for a specific chunk, skip it.
                    logger.warning(f"Token estimation failed for chunk {chunk_id}. Skipping chunk. Error: {e}")
                    continue

            # Check if adding this chunk would exceed the available token limit.
            if current_tokens + chunk_tokens <= available_tokens:
                # If it fits, add the chunk (with its full enriched data) to the list of used chunks.
                final_context_chunks_enriched.append(chunk)
                # Add its token count to the running total.
                current_tokens += chunk_tokens
                # Record the ID to prevent duplicates.
                if chunk_id: added_chunk_ids.add(chunk_id)
                logger.debug(f"Added chunk {chunk_id} ({chunk_tokens} tokens). Total context tokens: {current_tokens}/{available_tokens}")
            else:
                # If the chunk doesn't fit, stop adding more chunks.
                logger.debug(f"Stopping context building. Chunk {chunk_id} ({chunk_tokens} tokens) exceeds remaining tokens ({available_tokens - current_tokens}).")
                break # Exit the loop

        # Format the final context string using only the selected chunks.
        final_context_str = self._format_context_simple(final_context_chunks_enriched)
        logger.info(f"Built final LLM context string with {len(final_context_chunks_enriched)} chunks ({current_tokens} tokens used).")
        # Return the formatted string and the list of chunk dictionaries that were included.
        return final_context_str, final_context_chunks_enriched


    def _format_single_chunk_for_prompt(self, chunk_enriched: Dict[str, Any], index: int) -> str:
            """
            Formats a single enriched chunk into a string suitable for the LLM prompt context.
            Includes metadata like source file, commit, author, date, score/distance.

            Args:
                chunk_enriched: The dictionary representing the chunk, potentially including
                                'metadata' (core) and 'rich_metadata' keys.
                index: The zero-based index of this chunk in the list of chunks being formatted.

            Returns:
                A formatted string representation of the chunk for the prompt.
            """
            # Extract core and rich metadata safely, providing empty dicts as defaults.
            core_metadata = chunk_enriched.get('metadata', {})
            rich_metadata = chunk_enriched.get('rich_metadata', {})
            if rich_metadata is None: rich_metadata = {} # Ensure it's a dict even if enrichment failed

            # Extract key information with fallbacks.
            file_path = core_metadata.get('file_path', 'Unknown Source')
            start_line = core_metadata.get('start_line') # Might be None
            chunk_type = core_metadata.get('chunk_type') # e.g., 'functionDef', 'RecursiveSplitter'
            score = chunk_enriched.get('score') # RRF score from hybrid search (higher is better)
            distance = chunk_enriched.get('distance') # Cosine distance from vector search (lower is better)
            commit_hash = core_metadata.get('commit_hash') # From core metadata
            repo_name = core_metadata.get('repo_name', '') # From core metadata

            # --- Build the header string ---
            # Start with source number and path (include repo name if available).
            header = f"Source {index+1}: {repo_name}/{file_path}" if repo_name else f"Source {index+1}: {file_path}"

            # Add line number if available.
            if start_line: header += f" (Line approx {start_line})"
            # Add chunk type if it's semantically meaningful (e.g., 'functionDef', not just a splitter method).
            if chunk_type and chunk_type not in ["RecursiveSplitter", "LineSplitter", "WholeFile", "SubChunker"]:
                header += f" (Type: {chunk_type})"
            # Add short commit hash if available.
            if commit_hash: header += f" (Commit: {commit_hash[:7]})" # Show only the first 7 chars

            # Add relevance score/distance. Prefer RRF score if available (from hybrid search).
            if score is not None: header += f" (Score: {score:.4f})"
            elif distance is not None: header += f" (Distance: {distance:.4f})"

            # --- Add details from rich metadata if available ---
            author = rich_metadata.get('author_name')
            if author: header += f" (Author: {author})"
            commit_date = rich_metadata.get('commit_date')
            # Format datetime object nicely, handle potential strings/None from DB conversion issues.
            if isinstance(commit_date, datetime):
                 # Format as YYYY-MM-DD for readability in the prompt.
                 header += f" (Date: {commit_date.strftime('%Y-%m-%d')})"
            elif commit_date: # If it's some other type (e.g., string), just include it.
                 header += f" (Date: {commit_date})"
            # Optionally add commit message preview if needed (might add too many tokens)
            # commit_msg_preview = (rich_metadata.get('commit_message') or '')[:50] + "..."
            # if commit_msg_preview != "...": header += f" (Msg: {commit_msg_preview})"

            # Get the actual code/text content of the chunk.
            document_content = chunk_enriched.get('document', '')
            # Return the formatted string: header followed by the content in a code block.
            # Using ``` without a language hint is generally safe for LLMs.
            return f"{header}\n```\n{document_content}\n```"

    def _format_context_simple(self, enriched_chunks: List[Dict[str, Any]]) -> str:
        """
        Formats a list of enriched chunks into a single string for the LLM context block.

        Args:
            enriched_chunks: The list of chunk dictionaries to format.

        Returns:
            A string with each chunk formatted and separated by double newlines.
        """
        # Format each chunk using the helper function.
        context_parts = [self._format_single_chunk_for_prompt(chunk, i) for i, chunk in enumerate(enriched_chunks)]
        # Join the formatted chunk strings with double newlines for separation.
        return "\n\n".join(context_parts)

    def _format_output(
        self,
        llm_response: str,
        used_chunks_core: List[Dict[str, Any]],
        used_rich_metadata: List[Dict[str, Any]], # Pass rich metadata separately
        format: str,
        query_original: str,
        query_rewritten: str
    ) -> str:
        """
        Formats the final output string for the user in either text or JSON format.

        Includes the LLM's generated answer and detailed information about the source
        chunks that were actually used to generate the response (after potential truncation).

        Args:
            llm_response: The answer generated by the LLM.
            used_chunks_core: A list of dictionaries representing the core data (ID, content,
                              core metadata, distance/score) of the chunks used in the prompt.
            used_rich_metadata: A list of dictionaries containing the rich metadata corresponding
                                to the `used_chunks_core` list (order should match).
            format: The desired output format ('text' or 'json').
            query_original: The original query entered by the user.
            query_rewritten: The query after potential rewriting (same as original if disabled/failed).

        Returns:
            A formatted string (either plain text or a JSON string).
        """
        sources_data = [] # List to hold structured source information
        # Prepare structured source data first, used by both text and JSON formats.
        for i, core_chunk in enumerate(used_chunks_core):
            # Get core metadata safely.
            core_metadata = core_chunk.get('metadata', {})
            # Get corresponding rich metadata, handling potential index mismatch if lists differ.
            rich_meta = used_rich_metadata[i] if i < len(used_rich_metadata) else {}

            # Build a dictionary for this source, extracting relevant fields.
            source_info = {
                "id": core_chunk.get('id'),
                "repo_name": core_metadata.get('repo_name'),
                "file_path": core_metadata.get('file_path'),
                "start_line": core_metadata.get('start_line'),
                "end_line": core_metadata.get('end_line'),
                "chunk_type": core_metadata.get('chunk_type'),
                "commit_hash": core_metadata.get('commit_hash'),
                "distance": core_chunk.get('distance'), # Vector search distance
                "score": core_chunk.get('score'),       # Hybrid search RRF score
                # Fields from rich metadata
                "commit_author_name": rich_meta.get('author_name'),
                "commit_author_email": rich_meta.get('author_email'),
                "commit_date": rich_meta.get('commit_date'), # Keep original type (e.g., datetime) for JSON
                # Provide a preview of the commit message for context.
                "commit_message_preview": (rich_meta.get('commit_message') or '')[:100] + ("..." if len(rich_meta.get('commit_message') or '') > 100 else ""),
                # Include custom metadata if it exists (assuming it's already a dict or serializable).
                "custom_metadata": rich_meta.get('custom_metadata'),
                # Provide a preview of the chunk's content.
                "content_preview": core_chunk.get('document', '')[:150] + ("..." if len(core_chunk.get('document', '')) > 150 else "")
            }
            # Clean up None values from the source_info dict before adding to the list.
            sources_data.append({k: v for k, v in source_info.items() if v is not None})

        # --- JSON Output Formatting ---
        if format == "json":
            output_data = {
                "answer": llm_response,
                "query_original": query_original,
                # Include rewritten query only if it's different from the original.
                "query_rewritten": query_rewritten if query_original != query_rewritten else None,
                "sources": sources_data # Include the structured source data.
            }
            try:
                # Serialize the dictionary to a JSON string.
                # Use default=str to handle potential non-serializable types like datetime gracefully.
                return json.dumps(output_data, indent=2, default=str)
            except Exception as e:
                # Handle potential errors during JSON serialization.
                logger.error(f"Failed to serialize response to JSON: {e}")
                # Fallback to text error format if JSON fails.
                return self._format_error_response("Failed to format response as JSON.", "text", query_original, query_rewritten)

        # --- Text Output Formatting ---
        else: # Default to text format
            # Start with the LLM's answer.
            response_text = f"Answer:\n{llm_response}\n"

            # Conditionally add the "Sources Used" section based on configuration.
            if self.config.llm.show_sources_in_text:
                if sources_data:
                    response_text += "\nSources Used:\n"
                    # Iterate through the structured source data.
                    for i, source in enumerate(sources_data):
                        # Build the main source line (File path, line, commit, score/distance).
                        line = f"  {i+1}. {source.get('repo_name', '')}/{source.get('file_path', 'Unknown source')}"
                        if source.get('start_line'): line += f":{source['start_line']}" # Append line number
                        if source.get('commit_hash'): line += f" (Commit: {source['commit_hash'][:7]})" # Append short commit hash
                        # Append relevance metric (prefer score).
                        if source.get('score') is not None: line += f" (Score: {source['score']:.4f})"
                        elif source.get('distance') is not None: line += f" (Distance: {source['distance']:.4f})"
                        response_text += line + "\n"

                        # Build the secondary info line (Author, Date).
                        extra_info = []
                        if source.get('commit_author_name'): extra_info.append(f"Author: {source['commit_author_name']}")
                        # Format date nicely for text output if available.
                        commit_date_val = source.get('commit_date')
                        if commit_date_val:
                             try:
                                 # Attempt to parse if it's a string (e.g., from JSON default=str) or use if datetime.
                                 dt_obj = datetime.fromisoformat(str(commit_date_val).replace('Z', '+00:00')) if isinstance(commit_date_val, str) else commit_date_val
                                 if isinstance(dt_obj, datetime):
                                      # Format as YYYY-MM-DD.
                                      extra_info.append(f"Date: {dt_obj.strftime('%Y-%m-%d')}")
                                 else: extra_info.append(f"Date: {commit_date_val}") # Fallback if not datetime
                             except (TypeError, ValueError): extra_info.append(f"Date: {commit_date_val}") # Fallback on parse error

                        # Add the secondary info line if any info was found.
                        if extra_info: response_text += f"     [{', '.join(extra_info)}]\n"
                else:
                    # Only add "Sources Used: None" if sources are enabled but none were applicable
                    # (e.g., if the LLM response itself indicates no context was used).
                    # Avoid adding if the response already states no context was found/used.
                    if "Could not find relevant context" not in llm_response and "context was too long" not in llm_response:
                        response_text += "\nSources Used: None\n"

            return response_text

    def _format_error_response(self, error_message: str, format: str, query_original: str, query_rewritten: str) -> str:
        """
        Formats an error message consistently for either text or JSON output.

        Args:
            error_message: The description of the error that occurred.
            format: The desired output format ('text' or 'json').
            query_original: The original user query.
            query_rewritten: The query after potential rewriting.

        Returns:
            A formatted error string (plain text or JSON).
        """
        if format == "json":
            # Structure the error as JSON.
            output_data = {
                "error": error_message,
                "answer": None, # Indicate no answer was generated.
                "query_original": query_original,
                "query_rewritten": query_rewritten if query_original != query_rewritten else None,
                "sources": [] # No sources were successfully used.
            }
            # Serialize to JSON string.
            return json.dumps(output_data, indent=2)
        else:
            # Format as plain text, ensuring a leading newline for visibility.
            return f"\nError: {error_message}"
