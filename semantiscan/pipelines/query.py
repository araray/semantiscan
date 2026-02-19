# semantiscan/pipelines/query.py
"""
Query Pipeline for RAG-based code query answering.

This module orchestrates the complete RAG query flow:
1. Optional query rewriting
2. Retrieval of relevant code chunks
3. Context formatting
4. LLM answer generation
5. Response formatting

Phase 2, Step 2.2: Integrated with llmcore for all LLM operations.
"""

import asyncio
import logging
import warnings
from typing import Any

# Import Pydantic models and configuration
from semantiscan.config_models import AppConfig

# Import core components
from semantiscan.core.embedding.manager import EmbeddingManager
from semantiscan.core.metadata.store_client import MetadataStoreClient
from semantiscan.core.retrieval.retriever import Retriever

# Phase 3 (SYMBIOSIS): Use client factory for backend flexibility
from semantiscan.core.vector_db.client_factory import (
    create_vector_client,
)
from semantiscan.data_models import RetrievedChunk
from semantiscan.pipelines.query_formatting import (
    format_error_response,
    format_response_json,
    format_response_text,
    prepare_sources_for_output,
    truncate_context_to_token_limit,
)
from semantiscan.pipelines.query_prompts import (
    DEFAULT_REWRITE_PROMPT_TEMPLATE,
    load_prompt_template,
    render_prompt_template,
)

# Import refactored utility modules
from semantiscan.pipelines.query_utils import estimate_tokens_heuristic, get_tokenizer

# Type hint for LLMCore - using Protocol for loose coupling
try:
    from llmcore.api import LLMCoreProtocol

    LLMCoreType = LLMCoreProtocol
except ImportError:
    # Fallback if llmcore not installed - for type checking only
    from collections.abc import AsyncGenerator
    from typing import Protocol

    class LLMCoreType(Protocol):
        """Protocol defining the minimal LLMCore interface needed by semantiscan."""

        async def chat(
            self,
            message: str,
            *,
            session_id: str | None = None,
            provider_name: str | None = None,
            model_name: str | None = None,
            enable_rag: bool = False,
            **kwargs,
        ) -> str | AsyncGenerator[str, None]: ...


logger = logging.getLogger(__name__)


class QueryPipeline:
    """
    Orchestrates the RAG query workflow for code search and question answering.

    This pipeline handles:
    - Query embedding generation
    - Vector similarity search
    - Optional metadata enrichment
    - Context preparation
    - LLM answer generation (via llmcore)
    - Response formatting

    Attributes:
        config: Application configuration
        llmcore_instance: LLMCore instance for all LLM operations
        embedding_manager: Manager for embedding generation
        db_client: Vector database client
        retriever: Hybrid retrieval component
        metadata_store_client: Optional external metadata store
        prompt_template_content: The loaded prompt template string
        token_estimator: Function for estimating token counts

    Notes:
        Phase 2, Step 2.2: All LLM operations now delegated to injected llmcore_instance.
        semantiscan performs only RAG retrieval and context preparation.
    """

    def __init__(self, config: dict[str, Any], llmcore_instance: LLMCoreType):
        """
        Initializes the Query Pipeline with configuration and llmcore instance.

        Args:
            config: Configuration dictionary conforming to AppConfig schema.
            llmcore_instance: Initialized LLMCore instance for LLM operations.

        Raises:
            ValueError: If essential configuration is missing (e.g., default embedding model).
            RuntimeError: If initialization of critical components fails.
            TypeError: If llmcore_instance is None or invalid.
        """
        # Validate llmcore_instance
        if llmcore_instance is None:
            raise TypeError("llmcore_instance cannot be None")

        warnings.warn(
            "QueryPipeline is deprecated and will be removed in v1.0.0. "
            "Use semantiscan.api.ask() or semantiscan.api.retrieve() instead. "
            "See https://github.com/your-org/semantiscan/blob/main/docs/migration.md",
            DeprecationWarning,
            stacklevel=2,
        )

        self.llmcore_instance = llmcore_instance

        # Validate and parse configuration
        self.config = AppConfig.model_validate(config)

        logger.info("Initializing Query Pipeline with llmcore integration...")

        # --- Embedding Manager Initialization ---
        default_emb_key = self.config.embeddings.default_model
        if default_emb_key not in self.config.embeddings.models:
            raise ValueError(
                f"Default embedding model '{default_emb_key}' not defined in configuration."
            )

        embedding_config = self.config.embeddings.models[default_emb_key]
        self.embedding_manager = EmbeddingManager(embedding_config)
        logger.info(f"Embedding Manager initialized with model: {embedding_config.model_name}")

        # --- Vector Database Client Initialization ---
        # Phase 3 (SYMBIOSIS): Use factory for backend flexibility
        self.db_client = create_vector_client(
            self.config.database, llmcore_instance=self.llmcore_instance
        )
        backend = getattr(self.config.database, "vector_backend", "chromadb")
        logger.info(
            f"Vector client initialized (backend={backend}). "
            f"Collection: {self.config.database.collection_name}"
        )

        # --- Metadata Store Client Initialization (Optional) ---
        self.metadata_store_client: MetadataStoreClient | None = None
        if self.config.metadata_store.enable:
            try:
                self.metadata_store_client = MetadataStoreClient(self.config.metadata_store)
                logger.info("Metadata Store Client initialized.")
            except Exception as e:
                logger.warning(
                    f"Failed to initialize Metadata Store Client: {e}. "
                    f"Retrieval will proceed without rich metadata enrichment."
                )

        # --- Retriever Initialization ---
        retrieval_cfg = self.config.retrieval
        self.retriever = Retriever(
            db_client=self.db_client,
            embedding_manager=self.embedding_manager,
            enable_hybrid_search=retrieval_cfg.enable_hybrid_search,
            bm25_k1=retrieval_cfg.bm25_k1,
            bm25_b=retrieval_cfg.bm25_b,
        )
        logger.info("Retriever initialized.")

        # --- Prompt Template Loading ---
        llm_config = self.config.llm
        prompt_template_path = llm_config.prompt_template_path if llm_config else None
        self.prompt_template_content = load_prompt_template(prompt_template_path)
        logger.info("Prompt template loaded.")

        # --- Tokenizer Setup ---
        # Get tokenizer configuration from LLM provider settings
        tokenizer_name = None
        model_name = None
        if llm_config and llm_config.default_provider:
            provider_config = llm_config.providers.get(llm_config.default_provider)
            if provider_config:
                model_name = provider_config.model_name
                tokenizer_name = getattr(provider_config, "tokenizer_name", None)

        # Initialize tokenizer (may return None if tiktoken unavailable)
        self.token_estimator = get_tokenizer(tokenizer_name, model_name)
        if not self.token_estimator:
            # Fall back to heuristic estimation
            self.token_estimator = estimate_tokens_heuristic
            logger.info("Using heuristic token estimation (tiktoken unavailable).")

        logger.info("Query Pipeline initialization complete with llmcore integration.")

    def retrieve(
        self,
        query: str,
        top_k: int | None = None,
        where_filter: dict[str, Any] | None = None,
        enable_query_rewriting: bool = None,
        strategy: str | None = None,
    ) -> list[RetrievedChunk]:
        """
        Retrieves relevant chunks for a query without generating an LLM answer.

        This method is designed for integration with llmchat, allowing the REPL
        to retrieve chunks and manage LLM interaction separately.

        Phase 4, Step 4.3: New method to support REPL-friendly RAG orchestration.
        Phase 5: Added support for advanced retrieval strategies.

        Args:
            query: The search query string.
            top_k: Number of chunks to retrieve (overrides config if provided).
            where_filter: Optional metadata filters for the retrieval.
            enable_query_rewriting: Whether to rewrite the query (overrides config if provided).
            strategy: Retrieval strategy override (dense, sparse, hybrid, hyde, multiquery).

        Returns:
            List of RetrievedChunk objects containing:
            - content: The chunk's text
            - file_path: Source file location
            - start_line, end_line: Line numbers in source file
            - score: Relevance score
            - Additional metadata fields (chunk_type, language, etc.)

        Examples:
            ```python
            # Get chunks for a query
            chunks = query_pipeline.retrieve("How does authentication work?")

            # Use chunks to build context string
            context = "\\n\\n".join(chunk.to_context_string() for chunk in chunks)

            # Or map to llmcore's explicitly_staged_items
            staged_items = [
                {
                    "type": "text",
                    "content": chunk.content,
                    "source": chunk.file_path
                }
                for chunk in chunks
            ]
            ```

        Notes:
            - Returns empty list if no relevant chunks found
            - Applies query rewriting if enabled in config or via parameter
            - All metadata from vector DB and external store (if enabled) is included
        """
        # Apply parameter overrides
        effective_top_k = top_k if top_k is not None else self.config.retrieval.top_k
        effective_enable_rewriting = (
            enable_query_rewriting
            if enable_query_rewriting is not None
            else (self.config.llm and self.config.llm.enable_query_rewriting)
        )
        effective_strategy = strategy if strategy is not None else self.config.retrieval.strategy

        logger.info(f"Retrieving chunks for query: '{query}'")
        logger.info(
            f"top_k={effective_top_k}, rewriting={effective_enable_rewriting}, strategy={effective_strategy}"
        )
        if where_filter:
            logger.info(f"Applying filter: {where_filter}")

        # Step 1: Optional query rewriting
        query_for_retrieval = query
        if effective_enable_rewriting:
            try:
                rewritten = self._rewrite_query_sync(query)
                if rewritten and rewritten != query:
                    logger.info(f"Query rewritten to: '{rewritten}'")
                    query_for_retrieval = rewritten
            except Exception as e:
                logger.warning(f"Query rewriting failed: {e}. Using original query.")

        # Step 2: Retrieve chunks using appropriate strategy
        try:
            retrieved_chunks_raw = self._retrieve_with_strategy(
                query=query_for_retrieval,
                top_k=effective_top_k,
                where_filter=where_filter,
                strategy=effective_strategy,
            )
        except Exception as e:
            logger.error(f"Retrieval failed: {e}", exc_info=True)
            return []

        if not retrieved_chunks_raw:
            logger.info("No relevant chunks found.")
            return []

        logger.info(f"Retrieved {len(retrieved_chunks_raw)} chunks.")

        # Step 3: Convert raw dicts to RetrievedChunk objects
        retrieved_chunks: list[RetrievedChunk] = []

        for i, chunk_dict in enumerate(retrieved_chunks_raw):
            try:
                # Extract core fields
                content = chunk_dict.get(
                    "content", chunk_dict.get("document", chunk_dict.get("text", ""))
                )
                metadata = chunk_dict.get("metadata", {})
                score = chunk_dict.get("score", 0.0)

                # Extract metadata fields with sensible defaults
                file_path = metadata.get("file_path", "unknown")
                start_line = metadata.get("line_start", metadata.get("start_line", 0))
                end_line = metadata.get("line_end", metadata.get("end_line", 0))
                chunk_type = metadata.get("chunk_type")
                language = metadata.get("language")
                repo_name = metadata.get("repo_name")
                commit_hash = metadata.get("commit_hash")

                # Create RetrievedChunk instance
                retrieved_chunk = RetrievedChunk(
                    content=content,
                    file_path=file_path,
                    start_line=start_line,
                    end_line=end_line,
                    score=score,
                    chunk_type=chunk_type,
                    language=language,
                    repo_name=repo_name,
                    commit_hash=commit_hash,
                )

                retrieved_chunks.append(retrieved_chunk)

            except Exception as e:
                logger.warning(f"Failed to convert chunk {i} to RetrievedChunk: {e}. Skipping.")
                continue

        logger.info(
            f"Successfully converted {len(retrieved_chunks)} chunks to RetrievedChunk objects."
        )

        # Step 4: Optional reranking
        if self.config.retrieval.rerank and retrieved_chunks:
            retrieved_chunks = self._rerank_chunks_sync(
                query=query_for_retrieval,
                chunks=retrieved_chunks,
                top_k=effective_top_k,
            )

        return retrieved_chunks

    def _rerank_chunks_sync(
        self,
        query: str,
        chunks: list[RetrievedChunk],
        top_k: int,
    ) -> list[RetrievedChunk]:
        """Rerank retrieved chunks using the best available strategy.

        Converts RetrievedChunk objects to RetrievalResult for the reranker,
        runs the async reranker in a sync wrapper, then maps scores back.

        Args:
            query: The search query used for relevance scoring.
            chunks: Retrieved chunks to rerank.
            top_k: Maximum number of results to return after reranking.

        Returns:
            Reranked list of RetrievedChunk (length ≤ top_k).
        """
        try:
            from semantiscan.core.retrieval.reranker import rerank_results
            from semantiscan.models.retrieval import RetrievalResult

            # Convert RetrievedChunk → RetrievalResult
            retrieval_results = [
                RetrievalResult(
                    id=f"chunk-{i}",
                    content=chunk.content,
                    score=chunk.score,
                    metadata={
                        "file_path": chunk.file_path,
                        "start_line": chunk.start_line,
                        "end_line": chunk.end_line,
                        "chunk_type": chunk.chunk_type,
                        "language": chunk.language,
                    },
                )
                for i, chunk in enumerate(chunks)
            ]

            # Build reranker kwargs from config
            rerank_kwargs: dict[str, Any] = {}
            if self.config.retrieval.rerank_model:
                rerank_kwargs["model"] = self.config.retrieval.rerank_model

            # Run async reranker in sync context
            reranked = asyncio.run(
                rerank_results(
                    query,
                    retrieval_results,
                    top_k=top_k,
                    **rerank_kwargs,
                )
            )

            # Map back: match by chunk-{i} id to reconstruct RetrievedChunk
            result_map = {r.id: r for r in reranked}
            reranked_chunks: list[RetrievedChunk] = []
            for i, chunk in enumerate(chunks):
                chunk_id = f"chunk-{i}"
                if chunk_id in result_map:
                    # Update score with reranking score
                    chunk.score = result_map[chunk_id].score
                    reranked_chunks.append(chunk)

            logger.info(
                "Reranked %d → %d chunks (model=%s)",
                len(chunks),
                len(reranked_chunks),
                self.config.retrieval.rerank_model or "auto",
            )
            return reranked_chunks

        except Exception as e:
            logger.warning("Reranking failed (%s), returning original order", e)
            return chunks[:top_k]

    def _retrieve_with_strategy(
        self,
        query: str,
        top_k: int,
        where_filter: dict[str, Any] | None,
        strategy: str,
    ) -> list[dict[str, Any]]:
        """
        Retrieve chunks using the specified strategy.

        Phase 5: Support for advanced retrieval strategies (dense, sparse, hybrid, hyde, multiquery).

        Args:
            query: The search query string.
            top_k: Number of chunks to retrieve.
            where_filter: Optional metadata filters.
            strategy: Retrieval strategy to use.

        Returns:
            List of chunk dictionaries with content, metadata, and scores.
        """
        # For dense strategy, use existing retriever
        if strategy == "dense":
            return self.retriever.retrieve(query=query, top_k=top_k, where_filter=where_filter)

        # For advanced strategies, use Phase 5 components
        try:
            from semantiscan.adapters import (
                get_embedding_adapter,
                get_llm_adapter,
                get_storage_adapter,
            )

            # Get adapters
            embedding_adapter = get_embedding_adapter(llmcore_instance=self.llmcore_instance)
            storage_adapter = get_storage_adapter(llmcore_instance=self.llmcore_instance)
            collection_name = self.config.database.collection_name

            if strategy == "sparse":
                from semantiscan.core.retrieval.strategies.sparse import SparseRetriever

                retriever = SparseRetriever(
                    storage_adapter=storage_adapter,
                    collection_name=collection_name,
                )
                # Build index from storage (simplified - in production would cache this)
                results = retriever.retrieve_sync(query=query, top_k=top_k)
                return self._convert_retrieval_results(results)

            elif strategy == "hybrid":
                from semantiscan.core.retrieval.strategies.hybrid import HybridRetriever

                retriever = HybridRetriever(
                    embedding_adapter=embedding_adapter,
                    storage_adapter=storage_adapter,
                    collection_name=collection_name,
                    dense_weight=self.config.retrieval.hybrid_dense_weight,
                )
                results = retriever.retrieve_sync(query=query, top_k=top_k)
                return self._convert_retrieval_results(results)

            elif strategy == "hyde":
                from semantiscan.core.retrieval.strategies.hyde import HyDERetriever

                llm_adapter = get_llm_adapter(llmcore_instance=self.llmcore_instance)
                retriever = HyDERetriever(
                    embedding_adapter=embedding_adapter,
                    llm_adapter=llm_adapter,
                    storage_adapter=storage_adapter,
                    collection_name=collection_name,
                    num_hypothetical_docs=self.config.retrieval.hyde_num_hypothetical_docs,
                )
                results = retriever.retrieve_sync(query=query, top_k=top_k)
                return self._convert_retrieval_results(results)

            elif strategy == "multiquery":
                from semantiscan.core.retrieval.strategies.hyde import MultiQueryRetriever

                llm_adapter = get_llm_adapter(llmcore_instance=self.llmcore_instance)
                retriever = MultiQueryRetriever(
                    embedding_adapter=embedding_adapter,
                    llm_adapter=llm_adapter,
                    storage_adapter=storage_adapter,
                    collection_name=collection_name,
                    num_queries=self.config.retrieval.multiquery_num_queries,
                    aggregation=self.config.retrieval.multiquery_aggregation,
                )
                results = retriever.retrieve_sync(query=query, top_k=top_k)
                return self._convert_retrieval_results(results)

            else:
                logger.warning(f"Unknown retrieval strategy '{strategy}', falling back to dense")
                return self.retriever.retrieve(query=query, top_k=top_k, where_filter=where_filter)

        except ImportError as e:
            logger.warning(
                f"Could not import retrieval strategy components: {e}. Falling back to dense."
            )
            return self.retriever.retrieve(query=query, top_k=top_k, where_filter=where_filter)
        except Exception as e:
            logger.error(f"Strategy '{strategy}' failed: {e}. Falling back to dense.")
            return self.retriever.retrieve(query=query, top_k=top_k, where_filter=where_filter)

    def _convert_retrieval_results(self, results) -> list[dict[str, Any]]:
        """Convert Phase 5 RetrievalResult objects to dict format."""
        converted = []
        for r in results:
            converted.append(
                {
                    "content": r.content,
                    "document": r.content,
                    "text": r.content,
                    "metadata": r.metadata,
                    "score": r.score,
                    "id": r.id,
                }
            )
        return converted

    def run(
        self,
        query: str,
        output_format: str = "text",
        where_filter: dict[str, Any] | None = None,
        prompt_template_values: dict[str, Any] | None = None,
    ) -> str | None:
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
            rewritten_query = self._rewrite_query_sync(original_query)

        # Use the rewritten query for subsequent steps
        query_for_retrieval = rewritten_query
        query_for_prompt = rewritten_query

        # === Step 2: Retrieval ===
        top_k = self.config.retrieval.top_k
        retrieved_chunks_core: list[dict[str, Any]] = []

        try:
            if top_k > 0:
                # Call the retriever component
                retrieved_chunks_core = self.retriever.retrieve(
                    query=query_for_retrieval, top_k=top_k, where_filter=where_filter
                )
            else:
                logger.warning(
                    f"Retrieval skipped because retrieval.top_k is configured to {top_k}."
                )

            # Handle case where no relevant chunks are found
            if not retrieved_chunks_core:
                logger.warning("No relevant chunks found for the query (or matching the filter).")
                no_context_message = (
                    "Could not find relevant context in the database matching the query"
                )
                if where_filter:
                    no_context_message += " and filter"
                no_context_message += "."
                return format_error_response(
                    error_message=no_context_message,
                    format=output_format,
                    query_original=original_query,
                    query_rewritten=rewritten_query,
                )

            logger.info(f"Retrieved {len(retrieved_chunks_core)} relevant chunks.")

        except Exception as e:
            logger.error(f"Retrieval failed: {e}", exc_info=True)
            return format_error_response(
                error_message=f"Retrieval error: {str(e)}",
                format=output_format,
                query_original=original_query,
                query_rewritten=rewritten_query,
            )

        # === Step 3: Prepare Context for LLM ===
        # Format retrieved context will be done during truncation
        # Get token limit from LLM config if available
        context_token_limit = None
        show_sources = True  # For text output

        if self.config.llm and self.config.llm.default_provider:
            provider_config = self.config.llm.providers.get(self.config.llm.default_provider)
            if provider_config:
                # Calculate available tokens for context
                # Typical breakdown: model_context_window - buffer - query_tokens - completion_tokens
                # For safety, we'll use a conservative estimate
                if hasattr(provider_config, "context_buffer"):
                    context_token_limit = 4000  # Conservative default
                    # Could be refined based on actual model context window

        # Truncate context if needed
        used_chunks_enriched, final_context_string = truncate_context_to_token_limit(
            chunks_with_metadata=retrieved_chunks_core,
            token_estimator=self.token_estimator,
            token_limit=context_token_limit,
            show_sources_in_text=show_sources,
        )

        logger.info(f"Using {len(used_chunks_enriched)} chunks after context truncation.")

        # === Step 4: Build Final Prompt ===
        # Prepare placeholder values for template rendering
        template_values = {
            "context": final_context_string,
            "question": query_for_prompt,
            "query_original": original_query,
            "query_rewritten": rewritten_query,
            **prompt_template_values,  # Include any custom user-provided values
        }

        # Render the prompt template
        try:
            final_prompt = render_prompt_template(
                template_content=self.prompt_template_content,
                context_str=final_context_string,
                question=query_for_prompt,
                prompt_template_values=prompt_template_values,
                run_metadata={
                    "query_original": original_query,
                    "query_rewritten": rewritten_query,
                },
            )
        except Exception as e:
            logger.error(f"Failed to render prompt template: {e}", exc_info=True)
            return format_error_response(
                error_message=f"Prompt template error: {str(e)}",
                format=output_format,
                query_original=original_query,
                query_rewritten=rewritten_query,
            )

        # === Step 5: Generate Answer via LLMCore ===
        llm_response = self._generate_answer_sync(final_prompt)

        # Handle LLM failure
        if llm_response is None or llm_response.startswith("ERROR:"):
            return format_error_response(
                error_message=llm_response if llm_response else "LLM generation failed.",
                format=output_format,
                query_original=original_query,
                query_rewritten=rewritten_query,
            )

        # === Step 6: Format and Return Response ===
        # Prepare sources for output
        sources = prepare_sources_for_output(used_chunks_enriched)

        # Format based on requested output format
        if output_format == "json":
            return format_response_json(
                answer=llm_response,
                query_original=original_query,
                query_rewritten=rewritten_query if rewritten_query != original_query else None,
                sources=sources,
            )
        else:
            return format_response_text(
                answer=llm_response,
                query_original=original_query,
                query_rewritten=rewritten_query if rewritten_query != original_query else None,
                sources=sources,
                show_sources=show_sources,
            )

    def _rewrite_query_sync(self, original_query: str) -> str:
        """
        Synchronous wrapper for query rewriting using llmcore.

        Args:
            original_query: The user's original input query.

        Returns:
            The rewritten query string, or the original query if rewriting fails.
        """
        try:
            # Run the async rewriting in a sync context
            return asyncio.run(self._rewrite_query(original_query))
        except Exception as e:
            logger.error(f"Query rewriting failed: {e}", exc_info=True)
            return original_query

    async def _rewrite_query(self, original_query: str) -> str:
        """
        Uses llmcore to rewrite the user query for improved semantic search.

        Args:
            original_query: The user's original input query.

        Returns:
            The rewritten query string, or the original query if rewriting fails.

        Notes:
            Phase 2, Step 2.2: Now uses llmcore.chat() for query rewriting.
            The LLM is called with enable_rag=False to prevent double-RAG scenarios.
        """
        if not self.config.llm or not self.config.llm.enable_query_rewriting:
            logger.debug("Query rewriting is disabled in configuration.")
            return original_query

        # Get rewrite provider configuration
        rewrite_provider_key = self.config.llm.query_rewrite_provider_key
        if not rewrite_provider_key:
            logger.warning(
                "Query rewriting enabled but no provider key specified. Using original query."
            )
            return original_query

        provider_config = self.config.llm.providers.get(rewrite_provider_key)
        if not provider_config:
            logger.warning(
                f"Query rewrite provider '{rewrite_provider_key}' not found in configuration. "
                f"Using original query."
            )
            return original_query

        # Build rewrite prompt
        rewrite_prompt = DEFAULT_REWRITE_PROMPT_TEMPLATE.format(original_query=original_query)

        try:
            logger.info(
                f"Rewriting query using provider '{provider_config.provider}' "
                f"model '{provider_config.model_name}'..."
            )

            # Call llmcore.chat() with enable_rag=False
            rewritten = await self.llmcore_instance.chat(
                message=rewrite_prompt,
                provider_name=provider_config.provider,
                model_name=provider_config.model_name,
                enable_rag=False,  # CRITICAL: Prevent double-RAG
                stream=False,
                save_session=False,  # Don't save rewrite operations to session
                **provider_config.parameters,  # Pass through provider-specific parameters
            )

            # Clean up the rewritten query (remove quotes, extra whitespace)
            rewritten_clean = rewritten.strip().strip('"').strip("'").strip()

            if rewritten_clean and rewritten_clean != original_query:
                logger.info(f"Query rewritten: '{original_query}' -> '{rewritten_clean}'")
                return rewritten_clean
            else:
                logger.info("Query rewriting returned no change or empty result.")
                return original_query

        except Exception as e:
            logger.error(f"Query rewriting failed with error: {e}", exc_info=True)
            return original_query

    def _generate_answer_sync(self, prompt: str) -> str:
        """
        Synchronous wrapper for answer generation using llmcore.

        Args:
            prompt: The complete prompt to send to the LLM.

        Returns:
            The LLM's generated response text, or an error message if generation fails.
        """
        try:
            # Run the async generation in a sync context
            return asyncio.run(self._generate_answer(prompt))
        except Exception as e:
            logger.error(f"LLM answer generation failed: {e}", exc_info=True)
            return f"ERROR: {str(e)}"

    async def _generate_answer(self, prompt: str) -> str:
        """
        Generates an answer using llmcore with the constructed prompt.

        Args:
            prompt: The complete prompt to send to the LLM (includes context and query).

        Returns:
            The LLM's generated response text, or an error message if generation fails.

        Notes:
            Phase 2, Step 2.2: Now uses llmcore.chat() for answer generation.
            The LLM is called with enable_rag=False since semantiscan has already
            performed retrieval and included context in the prompt.
        """
        if not self.config.llm or not self.config.llm.default_provider:
            error_msg = "LLM configuration missing. Cannot generate answer."
            logger.error(error_msg)
            return f"ERROR: {error_msg}"

        # Get default answering provider configuration
        default_provider_key = self.config.llm.default_provider
        provider_config = self.config.llm.providers.get(default_provider_key)

        if not provider_config:
            error_msg = f"Default LLM provider '{default_provider_key}' not found in configuration."
            logger.error(error_msg)
            return f"ERROR: {error_msg}"

        try:
            logger.info(
                f"Generating answer using provider '{provider_config.provider}' "
                f"model '{provider_config.model_name}'..."
            )

            # Call llmcore.chat() with the complete prompt (context + query)
            # CRITICAL: enable_rag=False to prevent llmcore from doing its own RAG
            answer = await self.llmcore_instance.chat(
                message=prompt,
                provider_name=provider_config.provider,
                model_name=provider_config.model_name,
                enable_rag=False,  # CRITICAL: Semantiscan has already done RAG
                stream=False,
                save_session=False,  # Don't save internal semantiscan queries
                **provider_config.parameters,  # Pass through provider-specific parameters
            )

            logger.info("Answer generated successfully.")
            return answer

        except Exception as e:
            error_msg = f"LLM generation failed: {str(e)}"
            logger.error(error_msg, exc_info=True)
            return f"ERROR: {error_msg}"


# ============================================================================
# Helper Functions for Backward Compatibility
# ============================================================================


def chunks_to_context_string(chunks: list[RetrievedChunk], include_sources: bool = True) -> str:
    """
        Convert a list of RetrievedChunk objects to a formatted context string.

        This is a convenience function for llmchat integration.

        Args:
            chunks: List of retrieved chunks.
            include_sources: Whether to include source file information.

        Returns:
            Formatted context string suitable for LLM prompts.

        Example:
    ```python
            chunks = pipeline.retrieve("authentication")
            context = chunks_to_context_string(chunks)
            answer = await llmcore.chat(
                message=f"Context:\\n{context}\\n\\nQuestion: {query}",
                enable_rag=False
            )
    ```
    """
    if not chunks:
        return "[No relevant context found]"

    return "\n\n".join(
        chunk.to_context_string(include_source_info=include_sources) for chunk in chunks
    )
