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
    """Gets a tokenizer function, preferring tiktoken if available."""
    if not tiktoken:
        logger.debug("tiktoken not available, using fallback token estimation.")
        return lambda text: len(text) // 4 + 1 # Simple fallback

    encoding = None
    if tokenizer_name:
        try:
            encoding = tiktoken.get_encoding(tokenizer_name)
            logger.info(f"Using specified tiktoken tokenizer: {tokenizer_name}")
            return lambda text: len(encoding.encode(text, disallowed_special=()))
        except Exception as e:
            logger.warning(f"Could not load specified tiktoken tokenizer '{tokenizer_name}': {e}. Trying model name.")

    if model_name:
        try:
            encoding = tiktoken.encoding_for_model(model_name)
            logger.info(f"Using tiktoken tokenizer inferred from model: {model_name}")
            return lambda text: len(encoding.encode(text, disallowed_special=()))
        except KeyError:
            logger.warning(f"No specific tiktoken tokenizer found for model '{model_name}'. Falling back to 'cl100k_base'.")
        except Exception as e:
                logger.warning(f"Error loading tiktoken tokenizer for model '{model_name}': {e}. Falling back.")

    # Fallback to cl100k_base or simple estimation
    try:
        encoding = tiktoken.get_encoding("cl100k_base")
        logger.info("Using fallback tiktoken tokenizer: cl100k_base")
        return lambda text: len(encoding.encode(text, disallowed_special=()))
    except Exception as e:
        logger.warning(f"Could not load 'cl100k_base' tokenizer: {e}. Using fallback token estimation.")
        return lambda text: len(text) // 4 + 1

# Context Limit function
def get_llm_context_limit(llm_config: LLMProviderConfig) -> int:
    """Determines the LLM context window size with updated precedence."""
    # 1. Explicit config field
    if llm_config.max_context_tokens and llm_config.max_context_tokens > 0:
        logger.info(f"Using explicit context limit from config field 'max_context_tokens': {llm_config.max_context_tokens}")
        return llm_config.max_context_tokens

    # 2. Known parameters in the 'parameters' dict
    if llm_config.parameters:
        # Check common parameter names used by different models/frameworks
        for param_name in ['num_ctx', 'max_position_embeddings', 'context_window', 'n_ctx', 'max_context_length']:
            if param_name in llm_config.parameters:
                try:
                    limit = int(llm_config.parameters[param_name])
                    if limit > 0:
                        logger.info(f"Using context limit from config parameter '{param_name}': {limit}")
                        return limit
                    else:
                        logger.warning(f"Ignoring non-positive context limit parameter '{param_name}': {limit}")
                except (ValueError, TypeError):
                    logger.warning(f"Could not parse context limit parameter '{param_name}' value: {llm_config.parameters[param_name]}")

    # 3. Inference based on model name (add more known models as needed)
    model_name = llm_config.model_name.lower() if llm_config.model_name else ""
    if 'gpt-4' in model_name:
        if '32k' in model_name: limit = 32768
        elif 'turbo' in model_name or 'o' in model_name: limit = 128000 # Updated for GPT-4o/Turbo
        else: limit = 8192
        logger.debug(f"Inferred context limit for {llm_config.model_name}: {limit}")
        return limit
    if 'gpt-3.5-turbo' in model_name:
        if '16k' in model_name: limit = 16385
        else: limit = 4096
        logger.debug(f"Inferred context limit for {llm_config.model_name}: {limit}")
        return limit
    if 'llama3' in model_name: limit = 8192; logger.debug(f"Inferred context limit for {llm_config.model_name}: {limit}"); return limit
    if 'mistral' in model_name: limit = 8192; logger.debug(f"Inferred context limit for {llm_config.model_name}: {limit}"); return limit
    if 'claude-3' in model_name: limit = 200000; logger.debug(f"Inferred context limit for {llm_config.model_name}: {limit}"); return limit
    if 'o4-mini' in model_name: limit = 128000; logger.debug(f"Inferred context limit for {llm_config.model_name}: {limit}"); return limit


    # 4. Default fallback
    default_limit = 4096
    logger.warning(f"Could not determine context limit for LLM '{llm_config.model_name}' from config or model name. Using default: {default_limit}")
    return default_limit


class QueryPipeline:
    """Orchestrates the process of answering a user query using RAG."""

    def __init__(self, config: AppConfig, config_file_path: Optional[Path] = None):
        """
        Initializes the QueryPipeline.

        Args:
            config: The application configuration.
            config_file_path: The path to the loaded config file (if any),
                              used for resolving relative template paths.
        """
        self.config = config
        self.config_file_path = config_file_path # Store config path

        # Initialize Embedding Manager
        default_emb_key = config.embeddings.default_model
        if default_emb_key not in config.embeddings.models:
            raise ValueError(f"Default embedding model '{default_emb_key}' not defined.")
        emb_config = config.embeddings.models[default_emb_key]
        self.embedding_manager = EmbeddingManager(emb_config)

        # Initialize Answering LLM Manager
        default_llm_key = config.llm.default_provider
        if default_llm_key not in config.llm.providers:
            raise ValueError(f"Default LLM provider '{default_llm_key}' not defined.")
        self.llm_config = config.llm.providers[default_llm_key]
        self.llm_manager = LLMManager(self.llm_config)

        # Initialize Query Rewriting LLM Manager (if enabled)
        self.rewrite_llm_manager: Optional[LLMManager] = None
        if config.llm.enable_query_rewriting:
            rewrite_provider_key = config.llm.query_rewrite_provider_key
            if not rewrite_provider_key:
                logger.warning("Query rewriting enabled but no provider key specified. Disabling rewrite.")
                self.config.llm.enable_query_rewriting = False
            elif rewrite_provider_key not in config.llm.providers:
                logger.warning(f"Query rewrite provider '{rewrite_provider_key}' not found in config. Disabling rewrite.")
                self.config.llm.enable_query_rewriting = False
            else:
                try:
                    rewrite_llm_config = config.llm.providers[rewrite_provider_key]
                    self.rewrite_llm_manager = LLMManager(rewrite_llm_config)
                    logger.info(f"Initialized LLM for query rewriting: {rewrite_llm_config.model_name} ({rewrite_llm_config.provider})")
                except Exception as e:
                    logger.error(f"Failed to initialize LLM manager for query rewriting: {e}", exc_info=True)
                    logger.warning("Disabling query rewriting due to initialization error.")
                    self.config.llm.enable_query_rewriting = False

        # Initialize Vector DB Client
        self.db_client = ChromaDBClient(
            path=config.database.path,
            collection_name=config.database.collection_name
        )

        # Initialize Retriever
        self.retriever = Retriever(
            db_client=self.db_client,
            embedding_manager=self.embedding_manager,
            enable_hybrid_search=config.retrieval.enable_hybrid_search,
            bm25_k1=config.retrieval.bm25_k1,
            bm25_b=config.retrieval.bm25_b
        )

        # Initialize Metadata Store Client (if enabled and configured for enrichment)
        self.metadata_store_client: Optional[MetadataStoreClient] = None
        if config.metadata_store.enable and config.retrieval.enrich_with_external_metadata:
            if config.metadata_store.type == "sqlite" and config.metadata_store.path:
                try:
                    # --- FIX: Pass correct argument names ---
                    self.metadata_store_client = MetadataStoreClient(
                        db_path=config.metadata_store.path,
                        chunk_table_name=config.metadata_store.table_name, # Use chunk_table_name
                        log_table_name=config.metadata_store.ingestion_log_table_name,
                        file_history_table_name=config.metadata_store.file_history_table_name
                    )
                    # --- END FIX ---
                    logger.info(f"Initialized SQLite metadata store for context enrichment.")
                except Exception as e:
                    logger.error(f"Failed to initialize SQLite metadata store for enrichment: {e}", exc_info=True)
                    logger.warning("Disabling context enrichment due to metadata store error.")
                    self.metadata_store_client = None # Ensure it's None if init fails
            else:
                 logger.warning(f"Metadata enrichment enabled but store type '{config.metadata_store.type}' or required config (path/conn_string) is invalid. Enrichment disabled.")
        elif config.retrieval.enrich_with_external_metadata and not config.metadata_store.enable:
             logger.warning("Metadata enrichment requested but external store is disabled in config. Enrichment disabled.")

        # Get tokenizer and load prompt template content
        self.llm_tokenizer = get_tokenizer(self.llm_config.tokenizer_name, self.llm_config.model_name)
        self.prompt_template_content = self._load_prompt_template()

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
        logger.info(f"Using {'custom' if self.config.llm.prompt_template_path else ('default file' if DEFAULT_TEMPLATE_FILENAME in self.prompt_template_content else 'default string')} prompt template.")
        logger.info(f"Show Sources in Text Output: {self.config.llm.show_sources_in_text}")

    def _load_prompt_template(self) -> str:
        """
        Loads the prompt template content.
        Uses config path if set, otherwise checks default locations,
        then falls back to the default string.
        """
        template_path_config = self.config.llm.prompt_template_path

        # 1. Try loading from the configured path
        if template_path_config:
            try:
                # Resolve relative to config file dir if possible, else CWD
                base_dir = self.config_file_path.parent if self.config_file_path else Path.cwd()
                template_path_obj = (base_dir / template_path_config).resolve() # Resolve immediately
                if template_path_obj.is_file():
                    template = template_path_obj.read_text(encoding='utf-8')
                    logger.info(f"Loaded custom prompt template from configured path: {template_path_obj}")
                    if "{context}" not in template or "{question}" not in template:
                         logger.warning(f"Custom prompt template '{template_path_obj}' might be missing '{{context}}' or '{{question}}' placeholders.")
                    return template
                else:
                    logger.warning(f"Configured prompt template file not found at resolved path: {template_path_obj}. Trying default locations.")
            except Exception as e:
                logger.error(f"Failed to load configured prompt template from {template_path_config}: {e}. Trying default locations.", exc_info=True)

        # 2. Try loading default file from standard locations
        logger.debug(f"No valid template path configured. Searching for default '{DEFAULT_TEMPLATE_FILENAME}'...")
        search_dirs = []
        if self.config_file_path:
            search_dirs.append(self.config_file_path.parent / "prompts")
        search_dirs.append(Path.cwd() / "prompts")
        search_dirs.append(Path.home() / ".config" / "semantiscan" / "prompts")

        for prompts_dir in search_dirs:
            default_file_path = prompts_dir.resolve() / DEFAULT_TEMPLATE_FILENAME
            if default_file_path.is_file():
                try:
                    template = default_file_path.read_text(encoding='utf-8')
                    logger.info(f"Loaded default prompt template file from: {default_file_path}")
                    if "{context}" not in template or "{question}" not in template:
                         logger.warning(f"Default prompt template file '{default_file_path}' might be missing '{{context}}' or '{{question}}' placeholders.")
                    return template
                except Exception as e:
                    logger.warning(f"Failed to load default template file {default_file_path}: {e}. Continuing search.")

        # 3. Fallback to default string
        logger.info(f"No template file found in config or default locations. Using built-in default prompt template string.")
        return DEFAULT_PROMPT_TEMPLATE

    def _rewrite_query(self, original_query: str) -> str:
        """Uses the configured rewrite LLM to rewrite the user query."""
        if not self.rewrite_llm_manager:
            logger.warning("Rewrite LLM manager not available, cannot rewrite query.")
            return original_query

        rewrite_prompt = DEFAULT_REWRITE_PROMPT_TEMPLATE.format(original_query=original_query)
        logger.info(f"Rewriting query using model: {self.rewrite_llm_manager.config.model_name}")
        logger.debug(f"Rewrite prompt: {rewrite_prompt}")

        try:
            rewritten_query = self.rewrite_llm_manager.generate(rewrite_prompt)
            if rewritten_query:
                # Clean up common LLM additions like quotes or prefixes
                rewritten_query = rewritten_query.strip().strip('"').strip("'")
                rewritten_query = rewritten_query.removeprefix("Rewritten Query:").strip()
                logger.info(f"Original query: '{original_query}'")
                logger.info(f"Rewritten query: '{rewritten_query}'")
                return rewritten_query
            else:
                logger.warning("Query rewriting LLM returned an empty response. Using original query.")
                return original_query
        except Exception as e:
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
        Renders the prompt template by substituting placeholders.

        Args:
            template_content: The raw template string.
            context_str: The formatted context string.
            question: The final question string for the LLM.
            prompt_template_values: User-provided values from --set and --values-file.
            run_metadata: Dictionary containing info like repo_name, git_ref, original/rewritten query.

        Returns:
            The fully rendered prompt string ready for the LLM.

        Raises:
            ValueError: If a custom placeholder is missing a value.
        """
        # 1. Initial format with context and question (handle potential missing keys)
        try:
            rendered_prompt = template_content.format(context=context_str, question=question)
        except KeyError as e:
            logger.warning(f"Template might be missing mandatory placeholder {e}. Attempting manual replacement.")
            rendered_prompt = template_content.replace("{context}", context_str).replace("{question}", question)

        # 2. Find remaining placeholders
        placeholder_pattern = re.compile(r"\{([a-zA-Z0-9_]+)\}")
        placeholders_found = set(placeholder_pattern.findall(rendered_prompt))

        if not placeholders_found:
            return rendered_prompt # No other placeholders to fill

        logger.debug(f"Found placeholders to render: {placeholders_found}")

        # 3. Gather values
        builtin_values = get_builtin_placeholder_values(
            repo_name=run_metadata.get("repo_name"),
            git_ref=run_metadata.get("git_ref"),
            query_original=run_metadata.get("query_original"),
            query_rewritten=run_metadata.get("query_rewritten")
        )

        # Combine values (CLI/file values override built-ins)
        all_values = {str(k): str(v) for k, v in builtin_values.items()}
        all_values.update({str(k): str(v) for k, v in prompt_template_values.items()})

        # 4. Substitute and check for missing values
        missing_placeholders = []
        for placeholder in placeholders_found:
            if placeholder in all_values:
                # Use replace for robustness against multiple occurrences or formatting issues
                rendered_prompt = rendered_prompt.replace(f"{{{placeholder}}}", all_values[placeholder])
            else:
                # Check if it's a known built-in that just wasn't applicable (e.g., repo_name)
                # or an internal one like context/question (already handled)
                if placeholder not in BUILTIN_PLACEHOLDERS and placeholder not in ["context", "question"]:
                     missing_placeholders.append(placeholder)

        # 5. Error Handling for missing custom placeholders
        if missing_placeholders:
            error_msg = f"Missing values for custom placeholders in prompt template: {missing_placeholders}. " \
                        f"Provide them using --set or --values-file."
            logger.error(f"Rendered prompt: {rendered_prompt}")
            logger.error(error_msg)
            raise ValueError(error_msg) # Raise error to stop processing

        logger.debug("Successfully rendered prompt template with placeholders.")
        return rendered_prompt

    def run(
        self,
        query: str,
        output_format: str = "text",
        where_filter: Optional[Dict[str, Any]] = None,
        prompt_template_values: Optional[Dict[str, str]] = None
    ) -> Optional[str]:
        """
        Executes the query pipeline: rewrite (optional), retrieve, enrich, build context, render prompt, generate response, format output.

        Args:
            query: The original user query string.
            output_format: The desired output format ('text' or 'json').
            where_filter: Optional metadata filter for retrieval.
            prompt_template_values: Optional dictionary of values for custom placeholders in the prompt template.

        Returns:
            The formatted response string (text or JSON), or None if a critical error occurred.
        """
        original_query = query
        rewritten_query = original_query
        if prompt_template_values is None:
             prompt_template_values = {} # Ensure it's a dict

        logger.info(f"Processing query: '{original_query}'")
        if where_filter:
            logger.info(f"Applying metadata filter: {where_filter}")
        if prompt_template_values:
             logger.info(f"Using custom prompt values: {prompt_template_values}")

        # --- Query Rewriting ---
        if self.config.llm.enable_query_rewriting:
            rewritten_query = self._rewrite_query(original_query)

        query_for_retrieval = rewritten_query
        query_for_prompt = rewritten_query # Use rewritten query for the {question} placeholder

        # --- Retrieval ---
        top_k = self.config.retrieval.top_k
        retrieved_chunks_core: List[Dict[str, Any]] = []
        try:
            if top_k > 0:
                retrieved_chunks_core = self.retriever.retrieve(query_for_retrieval, top_k, where_filter=where_filter)
            else:
                logger.warning(f"Retrieval skipped because top_k is {top_k}.")

            if not retrieved_chunks_core:
                logger.warning("No relevant chunks found for the query (or matching filter).")
                no_context_message = "Could not find relevant context in the database matching the query"
                if where_filter: no_context_message += " and filter"
                no_context_message += "."
                return self._format_output(no_context_message, [], [], output_format, original_query, rewritten_query)

        except Exception as e:
            logger.error(f"Error during retrieval: {e}", exc_info=True)
            return self._format_error_response("Error during context retrieval.", output_format, original_query, rewritten_query)

        # --- Metadata Enrichment ---
        enriched_chunks: List[Dict[str, Any]] = retrieved_chunks_core
        rich_metadata_map: Dict[str, Dict[str, Any]] = {}
        if self.metadata_store_client: # Check if client was successfully initialized
            chunk_ids_to_fetch = [chunk['id'] for chunk in retrieved_chunks_core if 'id' in chunk]
            if chunk_ids_to_fetch:
                try:
                    rich_metadata_map = self.metadata_store_client.get_metadata_batch(chunk_ids_to_fetch)
                    logger.info(f"Fetched rich metadata for {len(rich_metadata_map)} chunks.")
                    # Merge rich metadata into the chunk dictionaries
                    for chunk in enriched_chunks:
                        chunk_id = chunk.get('id')
                        if chunk_id in rich_metadata_map:
                            # Add as a nested dictionary for clarity
                            chunk['rich_metadata'] = rich_metadata_map[chunk_id]
                except Exception as e:
                    logger.error(f"Error fetching rich metadata: {e}", exc_info=True)
                    logger.warning("Proceeding with core metadata only due to enrichment error.")

        # --- Build Context ---
        try:
            final_context_str, used_chunks_enriched = self._build_llm_context(enriched_chunks, query_for_prompt)
            if not used_chunks_enriched:
                logger.warning("No retrieved/enriched chunks fit within the LLM context window.")
                no_fit_message = "Retrieved context was too long to fit into the LLM's context window."
                # Pass back the original retrieved chunks (core) and the fetched rich metadata (if any)
                used_chunks_core_on_fail = [
                    {k: v for k, v in chunk.items() if k != 'rich_metadata'}
                    for chunk in retrieved_chunks_core # Use original list
                ]
                used_rich_metadata_on_fail = list(rich_metadata_map.values())
                return self._format_output(no_fit_message, used_chunks_core_on_fail, used_rich_metadata_on_fail, output_format, original_query, rewritten_query)

        except Exception as e:
            logger.error(f"Error building LLM context: {e}", exc_info=True)
            return self._format_error_response("Error preparing context for LLM.", output_format, original_query, rewritten_query)

        # --- Render Prompt with Placeholders ---
        try:
            # Extract repo_name and git_ref from the *first used chunk* if available
            run_meta = {
                "query_original": original_query,
                "query_rewritten": query_for_prompt,
                "repo_name": None,
                "git_ref": None,
            }
            if used_chunks_enriched:
                 first_chunk_meta = used_chunks_enriched[0].get('metadata', {})
                 run_meta["repo_name"] = first_chunk_meta.get('repo_name')
                 run_meta["git_ref"] = first_chunk_meta.get('commit_hash') # Use commit hash as ref

            final_prompt = self._render_prompt_template(
                template_content=self.prompt_template_content,
                context_str=final_context_str,
                question=query_for_prompt,
                prompt_template_values=prompt_template_values,
                run_metadata=run_meta
            )
        except ValueError as e: # Catch missing placeholder error
             return self._format_error_response(f"{e}", output_format, original_query, rewritten_query) # Pass error message directly
        except Exception as e:
             logger.error(f"Unexpected error rendering prompt template: {e}", exc_info=True)
             return self._format_error_response("Unexpected error rendering prompt template.", output_format, original_query, rewritten_query)

        # --- LLM Generation ---
        try:
            llm_response = self.llm_manager.generate(final_prompt)
            if llm_response is None:
                logger.error("LLM generation failed or returned None.")
                return self._format_error_response("Failed to generate response from LLM.", output_format, original_query, rewritten_query)
        except Exception as e:
            logger.error(f"Error during LLM generation: {e}", exc_info=True)
            return self._format_error_response("Error during LLM generation.", output_format, original_query, rewritten_query)

        # --- Format Output ---
        # Separate core and rich metadata from the *used* chunks for formatting
        used_chunks_core = [
            {k: v for k, v in chunk.items() if k != 'rich_metadata'}
            for chunk in used_chunks_enriched
        ]
        used_rich_metadata = [
            chunk.get('rich_metadata', {}) for chunk in used_chunks_enriched
        ]
        return self._format_output(llm_response, used_chunks_core, used_rich_metadata, output_format, original_query, rewritten_query)


    def _build_llm_context(self, enriched_chunks: List[Dict[str, Any]], query: str) -> tuple[str, List[Dict[str, Any]]]:
        """Builds the context string for the LLM, respecting token limits."""
        if not self.llm_tokenizer:
                logger.warning("LLM Tokenizer not available, cannot perform context truncation. Using all retrieved chunks.")
                context_str = self._format_context_simple(enriched_chunks)
                return context_str, enriched_chunks

        context_limit = get_llm_context_limit(self.llm_config)
        buffer = self.llm_config.context_buffer
        target_context_tokens = context_limit - buffer

        # Use the raw template content for base token calculation
        # Remove placeholders that will be filled *after* context selection
        base_prompt_template_no_context = self.prompt_template_content.replace("{context}", "").replace("{question}", "")
        # Estimate tokens needed for other placeholders (approximate)
        # We don't have the final values yet, but can estimate based on keys
        placeholder_keys = set(re.findall(r"\{([a-zA-Z0-9_]+)\}", base_prompt_template_no_context))
        other_placeholder_text = " ".join(placeholder_keys) # Rough estimate

        try:
            base_tokens = self.llm_tokenizer(base_prompt_template_no_context + other_placeholder_text)
            query_tokens = self.llm_tokenizer(query)
        except Exception as e:
             logger.error(f"Failed to tokenize base prompt or query for context limit calculation: {e}. Proceeding without truncation.", exc_info=True)
             context_str = self._format_context_simple(enriched_chunks)
             return context_str, enriched_chunks


        available_tokens = target_context_tokens - base_tokens - query_tokens
        logger.debug(f"LLM context limit: {context_limit}, Buffer: {buffer}")
        logger.debug(f"Base prompt + placeholders (estimated) tokens: {base_tokens}, Query tokens: {query_tokens}")
        logger.debug(f"Available tokens for context chunks: {available_tokens}")

        if available_tokens <= 0:
                logger.warning("Query and base prompt exceed LLM context limit even before adding chunks.")
                return "", []

        final_context_chunks_enriched = []
        current_tokens = 0
        added_chunk_ids = set() # Prevent adding duplicates if retriever returned overlapping results

        # Iterate through retrieved chunks (already sorted by relevance by retriever)
        for chunk in enriched_chunks:
            chunk_id = chunk.get('id')
            if chunk_id in added_chunk_ids: continue # Skip duplicates

            # Format the chunk exactly as it will appear in the prompt for accurate token count
            formatted_chunk = self._format_single_chunk_for_prompt(chunk, len(final_context_chunks_enriched))
            try:
                chunk_tokens = self.llm_tokenizer(formatted_chunk)
            except Exception as e:
                    logger.warning(f"Token estimation failed for chunk {chunk_id}. Skipping chunk. Error: {e}")
                    continue

            # Check if adding this chunk exceeds the available token limit
            if current_tokens + chunk_tokens <= available_tokens:
                final_context_chunks_enriched.append(chunk) # Add the full enriched chunk object
                current_tokens += chunk_tokens
                added_chunk_ids.add(chunk_id)
                logger.debug(f"Added chunk {chunk_id} ({chunk_tokens} tokens). Total context tokens: {current_tokens}/{available_tokens}")
            else:
                # Stop adding chunks if the next one doesn't fit
                logger.debug(f"Stopping context building. Chunk {chunk_id} ({chunk_tokens} tokens) exceeds remaining tokens ({available_tokens - current_tokens}).")
                break

        # Format the final context string using only the selected chunks
        final_context_str = self._format_context_simple(final_context_chunks_enriched)
        logger.info(f"Built final LLM context with {len(final_context_chunks_enriched)} chunks ({current_tokens} tokens).")
        return final_context_str, final_context_chunks_enriched


    def _format_single_chunk_for_prompt(self, chunk_enriched: Dict[str, Any], index: int) -> str:
            """Formats a single enriched chunk for accurate token estimation and inclusion in prompt."""
            # Extract core and rich metadata safely
            core_metadata = chunk_enriched.get('metadata', {})
            rich_metadata = chunk_enriched.get('rich_metadata', {}) # This might be None if enrichment failed/disabled
            if rich_metadata is None: rich_metadata = {}

            # Get common fields, providing defaults
            file_path = core_metadata.get('file_path', 'Unknown Source')
            start_line = core_metadata.get('start_line')
            chunk_type = core_metadata.get('chunk_type')
            score = chunk_enriched.get('score') # RRF score from hybrid search
            distance = chunk_enriched.get('distance') # Distance from vector search
            commit_hash = core_metadata.get('commit_hash')
            repo_name = core_metadata.get('repo_name', '')

            # Build the header string
            header = f"Source {index+1}: {repo_name}/{file_path}" if repo_name else f"Source {index+1}: {file_path}"

            if start_line: header += f" (Line approx {start_line})"
            # Add chunk type if it's meaningful (not just a splitter method name)
            if chunk_type and chunk_type not in ["RecursiveSplitter", "LineSplitter", "WholeFile", "SubChunker"]:
                header += f" (Type: {chunk_type})"
            if commit_hash: header += f" (Commit: {commit_hash[:7]})" # Show short hash

            # Show score or distance for relevance indication
            if score is not None: header += f" (Score: {score:.4f})"
            elif distance is not None: header += f" (Distance: {distance:.4f})"

            # Add info from rich metadata if available
            author = rich_metadata.get('author_name')
            if author: header += f" (Author: {author})"
            commit_date = rich_metadata.get('commit_date')
            # Format datetime object nicely, handle potential strings/None
            if isinstance(commit_date, datetime):
                 header += f" (Date: {commit_date.strftime('%Y-%m-%d')})"
            elif commit_date: # If it's some other type (e.g., string), just include it
                 header += f" (Date: {commit_date})"

            # Get the actual content
            document_content = chunk_enriched.get('document', '')
            # Return formatted string with code block markers
            return f"{header}\n```\n{document_content}\n```"

    def _format_context_simple(self, enriched_chunks: List[Dict[str, Any]]) -> str:
        """Formats a list of enriched chunks into a string for the LLM context."""
        context_parts = [self._format_single_chunk_for_prompt(chunk, i) for i, chunk in enumerate(enriched_chunks)]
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
        """Formats the final output in text or JSON, including detailed sources."""
        sources_data = []
        # Prepare sources data regardless of output format
        for i, core_chunk in enumerate(used_chunks_core):
            core_metadata = core_chunk.get('metadata', {})
            # Get corresponding rich metadata (handle potential index out of bounds if lists mismatch)
            rich_meta = used_rich_metadata[i] if i < len(used_rich_metadata) else {}

            # Build source info dictionary, handling potential None values
            source_info = {
                "id": core_chunk.get('id'),
                "repo_name": core_metadata.get('repo_name'),
                "file_path": core_metadata.get('file_path'),
                "start_line": core_metadata.get('start_line'),
                "end_line": core_metadata.get('end_line'),
                "chunk_type": core_metadata.get('chunk_type'),
                "commit_hash": core_metadata.get('commit_hash'),
                "distance": core_chunk.get('distance'),
                "score": core_chunk.get('score'),
                # Fields from rich metadata
                "commit_author_name": rich_meta.get('author_name'),
                "commit_author_email": rich_meta.get('author_email'),
                "commit_date": rich_meta.get('commit_date'), # Keep original type for JSON
                "commit_message_preview": (rich_meta.get('commit_message') or '')[:100] + "...",
                "custom_metadata": rich_meta.get('custom_metadata'), # Assuming this is already dict or serializable
                # Core document content preview
                "content_preview": core_chunk.get('document', '')[:150] + "..."
            }
            # Clean up None values before adding to list
            sources_data.append({k: v for k, v in source_info.items() if v is not None})

        if format == "json":
            output_data = {
                "answer": llm_response,
                "query_original": query_original,
                "query_rewritten": query_rewritten if query_original != query_rewritten else None,
                "sources": sources_data
            }
            try:
                # Use default=str to handle non-serializable types like datetime
                return json.dumps(output_data, indent=2, default=str)
            except Exception as e:
                logger.error(f"Failed to serialize response to JSON: {e}")
                # Fallback to text error format if JSON fails
                return self._format_error_response("Failed to format response as JSON.", "text", query_original, query_rewritten)
        else: # Text format
            response_text = f"Answer:\n{llm_response}\n"

            # Conditionally add sources based on config
            if self.config.llm.show_sources_in_text:
                if sources_data:
                    response_text += "\nSources Used:\n"
                    for i, source in enumerate(sources_data):
                        # Build the main source line
                        line = f"  {i+1}. {source.get('repo_name', '')}/{source.get('file_path', 'Unknown source')}"
                        if source.get('start_line'): line += f":{source['start_line']}"
                        if source.get('commit_hash'): line += f" (Commit: {source['commit_hash'][:7]})"
                        if source.get('score') is not None: line += f" (Score: {source['score']:.4f})"
                        elif source.get('distance') is not None: line += f" (Distance: {source['distance']:.4f})"
                        response_text += line + "\n"

                        # Build the secondary info line (author, date)
                        extra_info = []
                        if source.get('commit_author_name'): extra_info.append(f"Author: {source['commit_author_name']}")
                        # Format date nicely for text output if available
                        commit_date_val = source.get('commit_date')
                        if commit_date_val:
                             try:
                                 # Attempt to parse if it's a string (e.g., from JSON default=str)
                                 dt_obj = datetime.fromisoformat(commit_date_val.replace('Z', '+00:00')) if isinstance(commit_date_val, str) else commit_date_val
                                 if isinstance(dt_obj, datetime):
                                      extra_info.append(f"Date: {dt_obj.strftime('%Y-%m-%d')}")
                                 else: extra_info.append(f"Date: {commit_date_val}") # Fallback
                             except (TypeError, ValueError): extra_info.append(f"Date: {commit_date_val}") # Fallback on parse error

                        if extra_info: response_text += f"     [{', '.join(extra_info)}]\n"
                else:
                    # Only add "Sources Used: None" if sources are enabled but none were used
                    # Avoid adding if the response itself indicates no context was found/used
                    if "Could not find relevant context" not in llm_response and "context was too long" not in llm_response:
                        response_text += "\nSources Used: None\n"

            return response_text

    def _format_error_response(self, error_message: str, format: str, query_original: str, query_rewritten: str) -> str:
        """Formats an error message in text or JSON."""
        if format == "json":
            output_data = {
                "error": error_message,
                "answer": None,
                "query_original": query_original,
                "query_rewritten": query_rewritten if query_original != query_rewritten else None,
                "sources": []
            }
            return json.dumps(output_data, indent=2)
        else:
            # Ensure newline before error for better visibility
            return f"\nError: {error_message}"
