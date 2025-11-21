# semantiscan/pipelines/query.py
"""
Query Pipeline for RAG-based code query answering.

This module orchestrates the complete RAG query flow:
1. Optional query rewriting
2. Retrieval of relevant code chunks
3. Context formatting
4. LLM answer generation
5. Response formatting

Phase 2 Note: This pipeline is in transition. LLMManager has been removed.
Step 2.2 will add llmcore_instance injection for LLM operations.
"""

import logging
from typing import Optional, Dict, Any, List
from pathlib import Path

# Import Pydantic models and configuration
from semantiscan.config_models import AppConfig

# Import core components
from semantiscan.core.embedding.manager import EmbeddingManager
from semantiscan.core.vector_db.chromadb_client import ChromaDBClient
from semantiscan.core.retrieval.retriever import Retriever
from semantiscan.core.metadata.store_client import MetadataStoreClient

# Import refactored utility modules
from semantiscan.pipelines.query_utils import (
    get_tokenizer,
    estimate_tokens_heuristic
)
from semantiscan.pipelines.query_prompts import (
    load_prompt_template,
    render_prompt_template,
    DEFAULT_REWRITE_PROMPT_TEMPLATE
)
from semantiscan.pipelines.query_formatting import (
    format_retrieved_context,
    format_response_text,
    format_response_json,
    format_error_response,
    prepare_sources_for_output,
    truncate_context_to_token_limit
)

logger = logging.getLogger(__name__)


class QueryPipeline:
    """
    Orchestrates the RAG query workflow for code search and question answering.

    This pipeline handles:
    - Query embedding generation
    - Vector similarity search
    - Optional metadata enrichment
    - Context preparation
    - Response formatting

    Attributes:
        config: Application configuration
        embedding_manager: Manager for embedding generation
        db_client: Vector database client
        retriever: Hybrid retrieval component
        metadata_store_client: Optional external metadata store
        prompt_template_content: The loaded prompt template string
        token_estimator: Function for estimating token counts

    Notes:
        Phase 2 Transition: LLM functionality is disabled pending llmcore integration.
        Query rewriting and answer generation will be restored in Step 2.2.
    """

    def __init__(self, config: AppConfig):
        """
        Initializes the Query Pipeline with the provided configuration.

        Args:
            config: The application configuration (AppConfig instance).

        Raises:
            ValueError: If essential configuration is missing (e.g., default embedding model).
            RuntimeError: If initialization of critical components fails.
        """
        self.config = config

        # NOTE [Phase 2]: This pipeline is in transition. LLMManager has been removed.
        # Step 2.2 will add llmcore_instance injection for LLM operations.

        logger.info("Initializing Query Pipeline...")

        # --- Embedding Manager Initialization ---
        default_emb_key = config.embeddings.default_model
        if default_emb_key not in config.embeddings.models:
            raise ValueError(
                f"Default embedding model '{default_emb_key}' not defined in configuration."
            )

        embedding_config = config.embeddings.models[default_emb_key]
        self.embedding_manager = EmbeddingManager(embedding_config)
        logger.info(f"Embedding Manager initialized with model: {embedding_config.model_name}")

        # --- Vector Database Client Initialization ---
        self.db_client = ChromaDBClient(config.database)
        logger.info(
            f"ChromaDB Client initialized. Collection: {config.database.collection_name}"
        )

        # --- Metadata Store Client Initialization (Optional) ---
        self.metadata_store_client: Optional[MetadataStoreClient] = None
        if config.metadata_store.enable:
            try:
                self.metadata_store_client = MetadataStoreClient(config.metadata_store)
                logger.info("Metadata Store Client initialized.")
            except Exception as e:
                logger.warning(
                    f"Failed to initialize Metadata Store Client: {e}. "
                    f"Retrieval will proceed without rich metadata enrichment."
                )

        # --- Retriever Initialization ---
        self.retriever = Retriever(
            config=config.retrieval,
            db_client=self.db_client,
            embedding_manager=self.embedding_manager,
            metadata_store_client=self.metadata_store_client
        )
        logger.info("Retriever initialized.")

        # --- Prompt Template Loading ---
        llm_config = config.llm
        prompt_template_path = llm_config.prompt_template_path if llm_config else None
        self.prompt_template_content = load_prompt_template(prompt_template_path)
        logger.info("Prompt template loaded.")

        # --- Tokenizer Setup ---
        # Get tokenizer configuration from LLM settings
        tokenizer_name = llm_config.tokenizer_name if llm_config else None
        model_name = None
        if llm_config and llm_config.default_provider:
            provider_config = llm_config.providers.get(llm_config.default_provider)
            if provider_config:
                model_name = provider_config.model_name

        # Initialize tokenizer (may return None if tiktoken unavailable)
        self.token_estimator = get_tokenizer(tokenizer_name, model_name)
        if not self.token_estimator:
            # Fall back to heuristic estimation
            self.token_estimator = estimate_tokens_heuristic
            logger.info("Using heuristic token estimation (tiktoken unavailable).")

        logger.info("Query Pipeline initialization complete.")

    def run(
        self,
        query: str,
        output_format: str = "text",
        where_filter: Optional[Dict[str, Any]] = None,
        prompt_template_values: Optional[Dict[str, Any]] = None
    ) -> Optional[str]:
        """
        Executes the complete query pipeline.

        Args:
            query: The original user query string.
            output_format: The desired output format ('text' or 'json'). Defaults to 'text'.
            where_filter: An optional dictionary for filtering retrieval results based on
                          core metadata stored in the vector database.
            prompt_template_values: An optional dictionary containing values for custom
                                    placeholders defined in the prompt template.

        Returns:
            A string containing the formatted response (text or JSON), or None if a
            critical error occurred during the pipeline execution.
        """
        original_query = query
        rewritten_query = original_query  # Initialize rewritten query to original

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
        if self.config.llm and self.config.llm.enable_query_rewriting:
            rewritten_query = self._rewrite_query(original_query)

        # Use the rewritten query for subsequent steps
        query_for_retrieval = rewritten_query
        query_for_prompt = rewritten_query

        # === Step 2: Retrieval ===
        top_k = self.config.retrieval.top_k
        retrieved_chunks_core: List[Dict[str, Any]] = []

        try:
            if top_k > 0:
                # Call the retriever component
                retrieved_chunks_core = self.retriever.retrieve(
                    query=query_for_retrieval,
                    top_k=top_k,
                    where_filter=where_filter
                )
            else:
                logger.warning(f"Retrieval skipped because retrieval.top_k is configured to {top_k}.")

            # Handle case where no relevant chunks are found
            if not retrieved_chunks_core:
                logger.warning("No relevant chunks found for the query (or matching the filter).")
                no_context_message = "Could not find relevant context in the database matching the query"
                if where_filter:
                    no_context_message += " and filter"
                no_context_message += "."

                return format_error_response(
                    error_message=no_context_message,
                    format=output_format,
                    query_original=original_query,
                    query_rewritten=rewritten_query
                )

        except Exception as e:
            logger.error(f"Retrieval failed: {e}", exc_info=True)
            return format_error_response(
                error_message=f"Retrieval error: {str(e)}",
                format=output_format,
                query_original=original_query,
                query_rewritten=rewritten_query
            )

        # === Step 3: Metadata Enrichment (Optional) ===
        # If metadata store is enabled and retriever supports enrichment
        enrich_enabled = (
            self.config.retrieval.enrich_with_external_metadata and
            self.metadata_store_client is not None
        )

        if enrich_enabled:
            logger.info("Enriching retrieved chunks with external metadata...")
            # The retriever should have already handled this, but we log it here
            # retrieved_chunks_core should already contain enriched metadata

        # === Step 4: Context Preparation ===
        # Format the retrieved chunks into a context string
        show_sources = self.config.llm.show_sources_in_text if self.config.llm else True
        final_context_str = format_retrieved_context(
            retrieved_chunks_core,
            show_sources_in_text=show_sources
        )

        # Keep track of chunks used for source listing
        used_chunks_enriched = retrieved_chunks_core

        # Optional: Truncate context if it exceeds token limits
        if self.config.llm:
            # Get model's context window and buffer settings
            default_provider_key = self.config.llm.default_provider
            if default_provider_key and default_provider_key in self.config.llm.providers:
                provider_config = self.config.llm.providers[default_provider_key]
                # Estimate available tokens for context
                # This is a simplified approach - in production you'd want more sophisticated handling
                max_context_tokens = provider_config.parameters.get('num_ctx', 4096)
                context_buffer = self.config.llm.context_buffer or 200

                final_context_str = truncate_context_to_token_limit(
                    final_context_str,
                    max_context_tokens,
                    self.token_estimator,
                    context_buffer
                )

        # === Step 5: Render Final Prompt ===
        try:
            # Prepare metadata about the run
            run_meta = {
                "query_original": original_query,
                "query_rewritten": query_for_prompt,
                "repo_name": None,
                "git_ref": None,
            }

            # Try to extract repo_name and commit_hash from the first chunk
            if used_chunks_enriched:
                first_chunk_meta = used_chunks_enriched[0].get('metadata', {})
                run_meta["repo_name"] = first_chunk_meta.get('repo_name')
                run_meta["git_ref"] = first_chunk_meta.get('commit_hash')

            # Render the template
            final_prompt = render_prompt_template(
                template_content=self.prompt_template_content,
                context_str=final_context_str,
                question=query_for_prompt,
                prompt_template_values=prompt_template_values,
                run_metadata=run_meta
            )
        except ValueError as e:
            logger.error(f"Error rendering prompt: {e}")
            return format_error_response(
                error_message=f"{e}",
                format=output_format,
                query_original=original_query,
                query_rewritten=rewritten_query
            )
        except Exception as e:
            logger.error(f"Unexpected error rendering prompt template: {e}", exc_info=True)
            return format_error_response(
                error_message="An unexpected error occurred while rendering the prompt template.",
                format=output_format,
                query_original=original_query,
                query_rewritten=rewritten_query
            )

        # === Step 6: LLM Generation ===
        llm_response = self._generate_answer(final_prompt)

        # Handle LLM failure
        if llm_response is None or "ERROR:" in llm_response:
            return format_error_response(
                error_message=llm_response if llm_response else "LLM generation failed.",
                format=output_format,
                query_original=original_query,
                query_rewritten=rewritten_query
            )

        # === Step 7: Format and Return Response ===
        # Prepare sources for output
        sources = prepare_sources_for_output(used_chunks_enriched)

        # Format based on requested output format
        if output_format == "json":
            return format_response_json(
                answer=llm_response,
                query_original=original_query,
                query_rewritten=rewritten_query if rewritten_query != original_query else None,
                sources=sources
            )
        else:
            return format_response_text(
                answer=llm_response,
                query_original=original_query,
                query_rewritten=rewritten_query if rewritten_query != original_query else None,
                sources=sources,
                show_sources=show_sources
            )

    def _rewrite_query(self, original_query: str) -> str:
        """
        Uses the configured rewrite LLM to potentially improve the user query for semantic search.

        Args:
            original_query: The user's original input query.

        Returns:
            The rewritten query string, or the original query if rewriting fails or is disabled.

        Notes:
            Phase 2.2 TODO: This method will be updated to use llmcore.chat() once integration is complete.
        """
        # TODO [Phase 2, Step 2.2]: Replace with llmcore.chat() call
        # For now, query rewriting is disabled until llmcore integration
        logger.warning("Query rewriting requested but LLM integration pending (Phase 2.2). Returning original query.")
        return original_query

    def _generate_answer(self, prompt: str) -> str:
        """
        Generates an answer using the configured LLM.

        Args:
            prompt: The complete prompt to send to the LLM.

        Returns:
            The LLM's generated response text, or an error message if generation fails.

        Notes:
            Phase 2.2 TODO: This method will be updated to use llmcore.chat() once integration is complete.
        """
        # TODO [Phase 2, Step 2.2]: Replace with llmcore.chat() call
        # For now, return a placeholder response
        logger.error("LLM answer generation not yet integrated with llmcore (Phase 2.2).")
        return "ERROR: LLM integration pending. This pipeline requires llmcore integration (Phase 2, Step 2.2)."
