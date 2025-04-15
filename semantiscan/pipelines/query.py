import logging
import json
from typing import Optional, Dict, Any, List, Callable
from datetime import datetime # Import datetime for formatting
from pathlib import Path # Import Path

# Import necessary components
from semantiscan.config.models import AppConfig, LLMProviderConfig
from semantiscan.core.embedding.manager import EmbeddingManager
from semantiscan.core.llm.manager import LLMManager
from semantiscan.core.vector_db.chromadb_client import ChromaDBClient
from semantiscan.core.retrieval.retriever import Retriever
from semantiscan.core.metadata.store_client import MetadataStoreClient

# Import tokenizer library (optional)
try:
    import tiktoken
except ImportError:
    tiktoken = None

logger = logging.getLogger(__name__)

# --- Default Prompt Template String ---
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

# Tokenizer and context limit functions (remain the same)
def get_tokenizer(tokenizer_name: Optional[str], model_name: Optional[str] = None) -> Optional[Callable[[str], int]]:
    # ... (implementation unchanged) ...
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

def get_llm_context_limit(llm_config: LLMProviderConfig) -> int:
    # ... (implementation unchanged) ...
    if llm_config.parameters and 'num_ctx' in llm_config.parameters:
        limit = int(llm_config.parameters['num_ctx'])
        logger.debug(f"Using num_ctx from config: {limit}")
        return limit
    if llm_config.parameters and 'max_position_embeddings' in llm_config.parameters:
        limit = int(llm_config.parameters['max_position_embeddings'])
        logger.debug(f"Using max_position_embeddings from config: {limit}")
        return limit
    model_name = llm_config.model_name.lower()
    if 'gpt-4' in model_name:
        if '32k' in model_name: limit = 32768
        elif 'turbo' in model_name or 'gpt-4o' in model_name: limit = 128000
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
    default_limit = 4096
    logger.warning(f"Could not determine context limit for LLM '{llm_config.model_name}'. Using default: {default_limit}")
    return default_limit


class QueryPipeline:
    """Orchestrates the process of answering a user query using RAG."""

    def __init__(self, config: AppConfig):
        self.config = config
        # Initialize Embedding Manager (unchanged)
        default_emb_key = config.embeddings.default_model
        if default_emb_key not in config.embeddings.models: raise ValueError(f"Default embedding model '{default_emb_key}' not defined.")
        emb_config = config.embeddings.models[default_emb_key]
        self.embedding_manager = EmbeddingManager(emb_config)

        # Initialize LLM Manager (unchanged)
        default_llm_key = config.llm.default_provider
        if default_llm_key not in config.llm.providers: raise ValueError(f"Default LLM provider '{default_llm_key}' not defined.")
        self.llm_config = config.llm.providers[default_llm_key]
        self.llm_manager = LLMManager(self.llm_config)

        # Initialize DB Client (unchanged)
        self.db_client = ChromaDBClient(
            path=config.database.path,
            collection_name=config.database.collection_name
        )

        # Initialize Retriever (unchanged)
        self.retriever = Retriever(
            db_client=self.db_client,
            embedding_manager=self.embedding_manager,
            enable_hybrid_search=config.retrieval.enable_hybrid_search,
            bm25_k1=config.retrieval.bm25_k1,
            bm25_b=config.retrieval.bm25_b
        )

        # Initialize Metadata Store Client (unchanged)
        self.metadata_store_client: Optional[MetadataStoreClient] = None
        if config.metadata_store.enable and config.retrieval.enrich_with_external_metadata:
            if config.metadata_store.type == "sqlite" and config.metadata_store.path:
                try:
                    self.metadata_store_client = MetadataStoreClient(
                        db_path=config.metadata_store.path,
                        table_name=config.metadata_store.table_name
                    )
                    logger.info(f"Initialized SQLite metadata store for context enrichment.")
                except Exception as e:
                    logger.error(f"Failed to initialize SQLite metadata store for enrichment: {e}", exc_info=True)
                    logger.warning("Disabling context enrichment due to metadata store error.")
            else:
                 logger.warning(f"Metadata enrichment enabled but store type '{config.metadata_store.type}' or required config (path/conn_string) is invalid. Enrichment disabled.")
        elif config.retrieval.enrich_with_external_metadata and not config.metadata_store.enable:
             logger.warning("Metadata enrichment requested but external store is disabled in config. Enrichment disabled.")

        # Load tokenizer for LLM context estimation (unchanged)
        self.llm_tokenizer = get_tokenizer(self.llm_config.tokenizer_name, self.llm_config.model_name)

        # --- Load Prompt Template ---
        self.prompt_template = self._load_prompt_template()

        logger.info("Query Pipeline initialized.")
        logger.info(f"Using Embedding Model: {self.embedding_manager.config.model_name} ({self.embedding_manager.config.provider})")
        logger.info(f"Using LLM Provider: {self.llm_manager.config.model_name} ({self.llm_manager.config.provider})")
        logger.info(f"Retrieval top_k: {self.config.retrieval.top_k}")
        logger.info(f"Retriever Hybrid Search Active: {self.retriever.enable_hybrid_search}")
        if self.retriever.enable_hybrid_search:
                logger.info(f"Retriever BM25 Params: k1={self.retriever.bm25_k1}, b={self.retriever.bm25_b}")
        logger.info(f"Context Enrichment Enabled: {self.metadata_store_client is not None}")
        logger.info(f"Using {'custom' if self.config.llm.prompt_template_path else 'default'} prompt template.")


    def _load_prompt_template(self) -> str:
        """Loads the prompt template from file or uses the default."""
        template_path = self.config.llm.prompt_template_path
        if template_path:
            try:
                template_path_obj = Path(template_path)
                # Check if file exists before reading
                if template_path_obj.is_file():
                    template = template_path_obj.read_text(encoding='utf-8')
                    logger.info(f"Loaded custom prompt template from: {template_path}")
                    # Basic validation for placeholders
                    if "{context}" not in template or "{question}" not in template:
                         logger.warning(f"Custom prompt template '{template_path}' might be missing '{{context}}' or '{{question}}' placeholders.")
                    return template
                else:
                    logger.warning(f"Custom prompt template file not found at: {template_path}. Using default template.")
            except Exception as e:
                logger.error(f"Failed to load custom prompt template from {template_path}: {e}. Using default template.", exc_info=True)
        # Fallback to default if path is None or loading failed
        logger.info("Using default prompt template.")
        return DEFAULT_PROMPT_TEMPLATE

    def run(
        self,
        query: str,
        output_format: str = "text",
        where_filter: Optional[Dict[str, Any]] = None
    ) -> Optional[str]:
        """Executes the query pipeline."""
        # (Rest of the run method logic remains the same, but uses self.prompt_template)
        logger.info(f"Processing query: '{query}'")
        if where_filter:
            logger.info(f"Applying metadata filter: {where_filter}")

        # 1. Retrieve relevant chunks
        top_k = self.config.retrieval.top_k
        retrieved_chunks_core: List[Dict[str, Any]] = []
        try:
            if top_k > 0:
                retrieved_chunks_core = self.retriever.retrieve(query, top_k, where_filter=where_filter)
            else:
                logger.warning(f"Retrieval skipped because top_k is {top_k}.")

            if not retrieved_chunks_core:
                logger.warning("No relevant chunks found for the query (or matching filter).")
                no_context_message = "Could not find relevant context in the database matching the query"
                if where_filter: no_context_message += " and filter"
                no_context_message += "."
                return self._format_output(no_context_message, [], [], output_format)

        except Exception as e:
            logger.error(f"Error during retrieval: {e}", exc_info=True)
            return self._format_error_response("Error during context retrieval.", output_format)

        # 2. Enrich with Rich Metadata
        enriched_chunks: List[Dict[str, Any]] = retrieved_chunks_core
        rich_metadata_map: Dict[str, Dict[str, Any]] = {}
        if self.metadata_store_client:
            chunk_ids_to_fetch = [chunk['id'] for chunk in retrieved_chunks_core if 'id' in chunk]
            if chunk_ids_to_fetch:
                try:
                    rich_metadata_map = self.metadata_store_client.get_metadata_batch(chunk_ids_to_fetch)
                    logger.info(f"Fetched rich metadata for {len(rich_metadata_map)} chunks.")
                    for chunk in enriched_chunks:
                        chunk_id = chunk.get('id')
                        if chunk_id in rich_metadata_map:
                            chunk['rich_metadata'] = rich_metadata_map[chunk_id]
                except Exception as e:
                    logger.error(f"Error fetching rich metadata: {e}", exc_info=True)
                    logger.warning("Proceeding with core metadata only due to enrichment error.")

        # 3. Build LLM context
        try:
            final_context_str, used_chunks_enriched = self._build_llm_context(enriched_chunks, query)
            if not used_chunks_enriched:
                logger.warning("No retrieved/enriched chunks fit within the LLM context window.")
                no_fit_message = "Retrieved context was too long to fit into the LLM's context window."
                return self._format_output(no_fit_message, retrieved_chunks_core, list(rich_metadata_map.values()), output_format)

        except Exception as e:
            logger.error(f"Error building LLM context: {e}", exc_info=True)
            return self._format_error_response("Error preparing context for LLM.", output_format)

        # 4. Construct prompt (using loaded template)
        prompt = self.prompt_template.format(context=final_context_str, question=query)

        # 5. Generate response using LLM
        try:
            llm_response = self.llm_manager.generate(prompt)
            if llm_response is None:
                logger.error("LLM generation failed or returned None.")
                return self._format_error_response("Failed to generate response from LLM.", output_format)
        except Exception as e:
            logger.error(f"Error during LLM generation: {e}", exc_info=True)
            return self._format_error_response("Error during LLM generation.", output_format)

        # 6. Format and return response
        used_chunks_core = [
            {k: v for k, v in chunk.items() if k != 'rich_metadata'}
            for chunk in used_chunks_enriched
        ]
        used_rich_metadata = [
            chunk.get('rich_metadata', {}) for chunk in used_chunks_enriched
        ]
        return self._format_output(llm_response, used_chunks_core, used_rich_metadata, output_format)

    # _build_llm_context (Update to use self.prompt_template for base token calculation)
    def _build_llm_context(self, enriched_chunks: List[Dict[str, Any]], query: str) -> tuple[str, List[Dict[str, Any]]]:
        """Builds the context string for the LLM, respecting token limits."""
        if not self.llm_tokenizer:
                logger.warning("LLM Tokenizer not available, cannot perform context truncation. Using all retrieved chunks.")
                context_str = self._format_context_simple(enriched_chunks)
                return context_str, enriched_chunks

        context_limit = get_llm_context_limit(self.llm_config)
        buffer = self.llm_config.context_buffer
        target_context_tokens = context_limit - buffer

        # --- Use self.prompt_template for calculation ---
        base_prompt_template_no_placeholders = self.prompt_template.replace("{context}", "").replace("{question}", "")
        base_tokens = self.llm_tokenizer(base_prompt_template_no_placeholders)
        query_tokens = self.llm_tokenizer(query)

        available_tokens = target_context_tokens - base_tokens - query_tokens
        logger.debug(f"LLM context limit: {context_limit}, Buffer: {buffer}")
        logger.debug(f"Base prompt tokens: {base_tokens}, Query tokens: {query_tokens}")
        logger.debug(f"Available tokens for context chunks: {available_tokens}")

        if available_tokens <= 0:
                logger.warning("Query and base prompt exceed LLM context limit even before adding chunks.")
                return "", []

        # (Rest of context building logic remains the same)
        final_context_chunks_enriched = []
        current_tokens = 0
        added_chunk_ids = set()

        for chunk in enriched_chunks:
            chunk_id = chunk.get('id')
            if chunk_id in added_chunk_ids: continue

            formatted_chunk = self._format_single_chunk_for_prompt(chunk, len(final_context_chunks_enriched))
            try:
                chunk_tokens = self.llm_tokenizer(formatted_chunk)
            except Exception as e:
                    logger.warning(f"Token estimation failed for chunk {chunk_id}. Skipping chunk. Error: {e}")
                    continue

            if current_tokens + chunk_tokens <= available_tokens:
                final_context_chunks_enriched.append(chunk)
                current_tokens += chunk_tokens
                added_chunk_ids.add(chunk_id)
                logger.debug(f"Added chunk {chunk_id} ({chunk_tokens} tokens). Total context tokens: {current_tokens}/{available_tokens}")
            else:
                logger.debug(f"Stopping context building. Chunk {chunk_id} ({chunk_tokens} tokens) exceeds remaining tokens ({available_tokens - current_tokens}).")
                break

        final_context_str = self._format_context_simple(final_context_chunks_enriched)
        logger.info(f"Built final LLM context with {len(final_context_chunks_enriched)} chunks ({current_tokens} tokens).")
        return final_context_str, final_context_chunks_enriched


    # _format_single_chunk_for_prompt (unchanged)
    def _format_single_chunk_for_prompt(self, chunk_enriched: Dict[str, Any], index: int) -> str:
            """Formats a single enriched chunk for accurate token estimation and inclusion in prompt."""
            core_metadata = chunk_enriched.get('metadata', {})
            rich_metadata = chunk_enriched.get('rich_metadata', {})
            file_path = core_metadata.get('file_path', 'Unknown source')
            start_line = core_metadata.get('start_line')
            chunk_type = core_metadata.get('chunk_type')
            score = chunk_enriched.get('score')
            distance = chunk_enriched.get('distance')
            commit_hash = core_metadata.get('commit_hash')
            header = f"Source {index+1}: {file_path}"
            if start_line: header += f" (Line approx {start_line})"
            if chunk_type and chunk_type not in ["RecursiveSplitter", "LineSplitter", "WholeFile", "SubChunker"]:
                header += f" (Type: {chunk_type})"
            if commit_hash: header += f" (Commit: {commit_hash[:7]})"
            if score is not None: header += f" (Score: {score:.4f})"
            elif distance is not None: header += f" (Distance: {distance:.4f})"
            author = rich_metadata.get('author_name')
            if author: header += f" (Author: {author})"
            commit_date = rich_metadata.get('commit_date')
            if commit_date: header += f" (Date: {commit_date.strftime('%Y-%m-%d') if isinstance(commit_date, datetime) else commit_date})"
            document_content = chunk_enriched.get('document', '')
            return f"{header}\n```\n{document_content}\n```"

    # _format_context_simple (unchanged)
    def _format_context_simple(self, enriched_chunks: List[Dict[str, Any]]) -> str:
        """Formats a list of enriched chunks into a string for the LLM context."""
        context_parts = [self._format_single_chunk_for_prompt(chunk, i) for i, chunk in enumerate(enriched_chunks)]
        return "\n\n".join(context_parts)

    # _format_output (unchanged)
    def _format_output(
        self,
        llm_response: str,
        used_chunks_core: List[Dict[str, Any]],
        used_rich_metadata: List[Dict[str, Any]],
        format: str
    ) -> str:
        """Formats the final output in text or JSON, including detailed sources."""
        sources_data = []
        for i, core_chunk in enumerate(used_chunks_core):
            core_metadata = core_chunk.get('metadata', {})
            rich_meta = used_rich_metadata[i] if i < len(used_rich_metadata) else {}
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
                "commit_author_name": rich_meta.get('author_name'),
                "commit_author_email": rich_meta.get('author_email'),
                "commit_date": rich_meta.get('commit_date').isoformat() if isinstance(rich_meta.get('commit_date'), datetime) else rich_meta.get('commit_date'),
                "commit_message_preview": (rich_meta.get('commit_message') or '')[:100] + "...",
                "custom_metadata": rich_meta.get('custom_metadata'),
                "content_preview": core_chunk.get('document', '')[:150] + "..."
            }
            sources_data.append({k: v for k, v in source_info.items() if v is not None})

        if format == "json":
            output_data = {"answer": llm_response, "sources": sources_data}
            try:
                return json.dumps(output_data, indent=2, default=str)
            except Exception as e:
                logger.error(f"Failed to serialize response to JSON: {e}")
                return self._format_error_response("Failed to format response as JSON.", "text")
        else: # Text format
            response_text = f"Answer:\n{llm_response}\n\n"
            if sources_data:
                response_text += "Sources Used:\n"
                for i, source in enumerate(sources_data):
                    line = f"  {i+1}. {source.get('repo_name', '')}/{source.get('file_path', 'Unknown source')}"
                    if source.get('start_line'): line += f":{source['start_line']}"
                    if source.get('commit_hash'): line += f" (Commit: {source['commit_hash'][:7]})"
                    if source.get('score') is not None: line += f" (Score: {source['score']:.4f})"
                    elif source.get('distance') is not None: line += f" (Distance: {source['distance']:.4f})"
                    response_text += line + "\n"
                    extra_info = []
                    if source.get('commit_author_name'): extra_info.append(f"Author: {source['commit_author_name']}")
                    if source.get('commit_date'): extra_info.append(f"Date: {source['commit_date']}")
                    if extra_info: response_text += f"     [{', '.join(extra_info)}]\n"
            else:
                if "Could not find relevant context" not in llm_response and "context was too long" not in llm_response:
                    response_text += "Sources Used: None\n"
            return response_text

    # _format_error_response (unchanged)
    def _format_error_response(self, error_message: str, format: str) -> str:
        """Formats an error message in text or JSON."""
        if format == "json":
            return json.dumps({"error": error_message, "answer": None, "sources": []}, indent=2)
        else:
            return f"Error: {error_message}"
