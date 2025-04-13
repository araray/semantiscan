import logging
import json
from typing import Optional, Dict, Any, List, Callable

# Import necessary components
from semantiscan.config.models import AppConfig, LLMProviderConfig
from semantiscan.core.embedding.manager import EmbeddingManager
from semantiscan.core.llm.manager import LLMManager
from semantiscan.core.vector_db.chromadb_client import ChromaDBClient
from semantiscan.core.retrieval.retriever import Retriever # Ensure Retriever is imported

# Import tokenizer library (optional)
try:
    import tiktoken
except ImportError:
    tiktoken = None
    # Warning logged elsewhere if needed

logger = logging.getLogger(__name__)

DEFAULT_PROMPT_TEMPLATE = """
You are an AI assistant specialized in answering questions about codebases based on provided context.
Use ONLY the following pieces of retrieved context to answer the user's question.
If the answer is not found in the context, state that you cannot answer based on the provided information.
Do not make up an answer or use external knowledge. Keep the answer concise and relevant to the question.

Context:
---------------------
{context}
---------------------

Question: {question}

Answer:
"""

# --- Token Estimation --- (Function remains the same)
def get_tokenizer(tokenizer_name: Optional[str], model_name: Optional[str] = None) -> Optional[Callable[[str], int]]:
    """Gets a tokenizer function based on name or model, falling back to estimation."""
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
    """Gets the context limit for the LLM, checking config and defaults."""
    # 1. Check configured parameters
    if llm_config.parameters and 'num_ctx' in llm_config.parameters:
        limit = int(llm_config.parameters['num_ctx'])
        logger.debug(f"Using num_ctx from config: {limit}")
        return limit
    if llm_config.parameters and 'max_position_embeddings' in llm_config.parameters: # Some models use this
        limit = int(llm_config.parameters['max_position_embeddings'])
        logger.debug(f"Using max_position_embeddings from config: {limit}")
        return limit

    # 2. Infer from model name (add more known models as needed)
    model_name = llm_config.model_name.lower()
    if 'gpt-4' in model_name:
        if '32k' in model_name: limit = 32768
        elif 'turbo' in model_name or 'gpt-4o' in model_name: limit = 128000 # gpt-4-turbo and gpt-4o have large windows
        else: limit = 8192 # Older GPT-4
        logger.debug(f"Inferred context limit for {llm_config.model_name}: {limit}")
        return limit
    if 'gpt-3.5-turbo' in model_name:
        if '16k' in model_name: limit = 16385
        else: limit = 4096 # Older GPT-3.5
        logger.debug(f"Inferred context limit for {llm_config.model_name}: {limit}")
        return limit
    if 'llama3' in model_name: # Common Llama3 context size
        limit = 8192
        logger.debug(f"Inferred context limit for {llm_config.model_name}: {limit}")
        return limit
    if 'mistral' in model_name: # Common Mistral context size
        limit = 8192 # Or 32k for some variants, check config first
        logger.debug(f"Inferred context limit for {llm_config.model_name}: {limit}")
        return limit


    # 3. Default fallback
    default_limit = 4096
    logger.warning(f"Could not determine context limit for LLM '{llm_config.model_name}'. Using default: {default_limit}")
    return default_limit


class QueryPipeline:
    """Orchestrates the process of answering a user query using RAG."""

    def __init__(self, config: AppConfig):
        self.config = config
        # Initialize Embedding Manager
        default_emb_key = config.embeddings.default_model
        if default_emb_key not in config.embeddings.models: raise ValueError(f"Default embedding model '{default_emb_key}' not defined.")
        emb_config = config.embeddings.models[default_emb_key]
        self.embedding_manager = EmbeddingManager(emb_config)

        # Initialize LLM Manager
        default_llm_key = config.llm.default_provider
        if default_llm_key not in config.llm.providers: raise ValueError(f"Default LLM provider '{default_llm_key}' not defined.")
        self.llm_config = config.llm.providers[default_llm_key] # Store LLM config
        self.llm_manager = LLMManager(self.llm_config)

        # Initialize DB Client
        self.db_client = ChromaDBClient(
            path=config.database.path, # Pass Path object is fine here
            collection_name=config.database.collection_name
        )

        # --- FIX: Pass enable_hybrid_search to Retriever ---
        self.retriever = Retriever(
            db_client=self.db_client,
            embedding_manager=self.embedding_manager,
            enable_hybrid_search=config.retrieval.enable_hybrid_search # Pass the value from config
        )
        # --- END FIX ---

        # Load tokenizer for LLM context estimation
        self.llm_tokenizer = get_tokenizer(self.llm_config.tokenizer_name, self.llm_config.model_name)

        logger.info("Query Pipeline initialized.")
        logger.info(f"Using Embedding Model: {self.embedding_manager.config.model_name} ({self.embedding_manager.config.provider})")
        logger.info(f"Using LLM Provider: {self.llm_manager.config.model_name} ({self.llm_manager.config.provider})")
        logger.info(f"Retrieval top_k: {self.config.retrieval.top_k}")
        # Log the state of the retriever's hybrid search setting AFTER initialization
        logger.info(f"Retriever Hybrid Search Active: {self.retriever.enable_hybrid_search}")


    def run(self, query: str, output_format: str = "text") -> Optional[str]:
        logger.info(f"Processing query: '{query}'")

        # 1. Retrieve relevant chunks
        top_k = self.config.retrieval.top_k
        retrieved_chunks = []
        try:
            if top_k > 0:
                # Retriever now uses its configured hybrid search setting internally
                retrieved_chunks = self.retriever.retrieve(query, top_k)
            else:
                 logger.warning(f"Retrieval skipped because top_k is {top_k}.")

            if not retrieved_chunks:
                logger.warning("No relevant chunks found for the query.")
                no_context_message = "Could not find relevant context in the database to answer the query."
                return self._format_output(no_context_message, [], output_format)

        except Exception as e:
            logger.error(f"Error during retrieval: {e}", exc_info=True)
            return self._format_error_response("Error during context retrieval.", output_format)

        # 2. Build LLM context (token aware)
        try:
            final_context_str, used_chunks = self._build_llm_context(retrieved_chunks, query)
            if not used_chunks:
                 logger.warning("No retrieved chunks fit within the LLM context window.")
                 # Optionally, still ask LLM without context, or return specific message
                 no_fit_message = "Retrieved context was too long to fit into the LLM's context window."
                 # Pass original retrieved chunks here so user sees what was found, even if not used
                 return self._format_output(no_fit_message, retrieved_chunks, output_format)

        except Exception as e:
            logger.error(f"Error building LLM context: {e}", exc_info=True)
            return self._format_error_response("Error preparing context for LLM.", output_format)


        # 3. Construct prompt
        prompt = DEFAULT_PROMPT_TEMPLATE.format(context=final_context_str, question=query)

        # 4. Generate response using LLM
        try:
            llm_response = self.llm_manager.generate(prompt)
            if llm_response is None:
                logger.error("LLM generation failed or returned None.")
                return self._format_error_response("Failed to generate response from LLM.", output_format)
        except Exception as e:
            logger.error(f"Error during LLM generation: {e}", exc_info=True)
            return self._format_error_response("Error during LLM generation.", output_format)

        # 5. Format and return response
        return self._format_output(llm_response, used_chunks, output_format) # Show only used sources

    # _build_llm_context, _format_single_chunk_for_prompt, _format_context_simple,
    # _format_output, _format_error_response methods remain the same as before.
    def _build_llm_context(self, retrieved_chunks: List[Dict[str, Any]], query: str) -> tuple[str, List[Dict[str, Any]]]:
        """Builds the context string for the LLM, respecting token limits."""
        if not self.llm_tokenizer:
             logger.warning("LLM Tokenizer not available, cannot perform context truncation. Using all retrieved chunks.")
             context_str = self._format_context_simple(retrieved_chunks)
             return context_str, retrieved_chunks

        context_limit = get_llm_context_limit(self.llm_config)
        buffer = self.llm_config.context_buffer
        target_context_tokens = context_limit - buffer

        # Estimate tokens for the static parts of the prompt
        base_prompt_template = DEFAULT_PROMPT_TEMPLATE.format(context="{context}", question="{question}")
        # Remove placeholders to estimate base template length accurately
        base_template_no_placeholders = base_prompt_template.replace("{context}", "").replace("{question}", "")
        base_tokens = self.llm_tokenizer(base_template_no_placeholders)
        query_tokens = self.llm_tokenizer(query)

        available_tokens = target_context_tokens - base_tokens - query_tokens
        logger.debug(f"LLM context limit: {context_limit}, Buffer: {buffer}")
        logger.debug(f"Base prompt tokens: {base_tokens}, Query tokens: {query_tokens}")
        logger.debug(f"Available tokens for context chunks: {available_tokens}")

        if available_tokens <= 0:
             logger.warning("Query and base prompt exceed LLM context limit even before adding chunks.")
             return "", [] # No space for any context

        final_context_chunks = []
        current_tokens = 0
        added_chunk_ids = set() # Prevent duplicates if retrieval returns them

        # Assume retrieved_chunks are sorted by relevance (distance ASC or score DESC)
        for chunk in retrieved_chunks:
            chunk_id = chunk.get('id')
            if chunk_id in added_chunk_ids: continue # Skip duplicates

            chunk_text = chunk.get('document', '')
            # Format the chunk as it would appear in the context to estimate tokens accurately
            formatted_chunk = self._format_single_chunk_for_prompt(chunk, len(final_context_chunks))
            try:
                chunk_tokens = self.llm_tokenizer(formatted_chunk)
            except Exception as e:
                 logger.warning(f"Token estimation failed for chunk {chunk_id}. Skipping chunk. Error: {e}")
                 continue # Skip chunk if token estimation fails

            if current_tokens + chunk_tokens <= available_tokens:
                final_context_chunks.append(chunk)
                current_tokens += chunk_tokens
                added_chunk_ids.add(chunk_id)
                logger.debug(f"Added chunk {chunk_id} ({chunk_tokens} tokens). Total context tokens: {current_tokens}/{available_tokens}")
            else:
                logger.debug(f"Stopping context building. Chunk {chunk_id} ({chunk_tokens} tokens) exceeds remaining tokens ({available_tokens - current_tokens}).")
                break # Stop adding chunks

        # Format the final context string using only the selected chunks
        final_context_str = self._format_context_simple(final_context_chunks)
        logger.info(f"Built final LLM context with {len(final_context_chunks)} chunks ({current_tokens} tokens).")
        return final_context_str, final_context_chunks


    def _format_single_chunk_for_prompt(self, chunk: Dict[str, Any], index: int) -> str:
         """Formats a single chunk for accurate token estimation and inclusion in prompt."""
         metadata = chunk.get('metadata', {})
         file_path = metadata.get('file_path', 'Unknown source')
         start_line = metadata.get('start_line')
         chunk_type = metadata.get('chunk_type')
         # Add score/distance if available
         score = chunk.get('score') # From RRF fusion
         distance = chunk.get('distance') # From vector search

         header = f"Source {index+1}: {file_path}"
         if start_line: header += f" (Line approx {start_line})"
         if chunk_type and chunk_type not in ["RecursiveSplitter", "LineSplitter", "WholeFile", "SubChunker"]:
              header += f" (Type: {chunk_type})"
         # Add relevance metric to header
         if score is not None:
              header += f" (Score: {score:.4f})"
         elif distance is not None:
              header += f" (Distance: {distance:.4f})"


         return f"{header}\n```\n{chunk.get('document', '')}\n```"

    def _format_context_simple(self, chunks: List[Dict[str, Any]]) -> str:
        """Formats a list of chunks into a string for the LLM context (no token counting)."""
        context_parts = [self._format_single_chunk_for_prompt(chunk, i) for i, chunk in enumerate(chunks)]
        return "\n\n".join(context_parts)

    def _format_output(self, llm_response: str, used_chunks: List[Dict[str, Any]], format: str) -> str:
        """Formats the final output in text or JSON, showing used sources with relevance."""
        sources_data = []
        for chunk in used_chunks:
            metadata = chunk.get('metadata', {})
            source_info = {
                "id": chunk.get('id'),
                "file_path": metadata.get('file_path'),
                "start_line": metadata.get('start_line'),
                "chunk_type": metadata.get('chunk_type'),
                "distance": chunk.get('distance'),
                "score": chunk.get('score'), # Include fused score if available
                "content_preview": chunk.get('document', '')[:150] + "..."
            }
            # Remove None values for cleaner output
            sources_data.append({k: v for k, v in source_info.items() if v is not None})


        if format == "json":
            output_data = {
                "answer": llm_response,
                "sources": sources_data
            }
            try:
                return json.dumps(output_data, indent=2)
            except Exception as e:
                 logger.error(f"Failed to serialize response to JSON: {e}")
                 return self._format_error_response("Failed to format response as JSON.", "text")
        else: # Default to text format
            response_text = f"Answer:\n{llm_response}\n\n"
            if sources_data:
                response_text += "Sources Used:\n"
                for i, source in enumerate(sources_data):
                    response_text += f"  {i+1}. {source.get('file_path', 'Unknown source')}"
                    if source.get('start_line'): response_text += f":{source['start_line']}"
                    # Display score if available (hybrid), otherwise distance
                    if source.get('score') is not None:
                         response_text += f" (Score: {source['score']:.4f})"
                    elif source.get('distance') is not None:
                         response_text += f" (Distance: {source['distance']:.4f})"
                    response_text += "\n"
            else:
                 # Add sources none only if the answer wasn't a "no context" message
                 if "Could not find relevant context" not in llm_response and \
                    "context was too long" not in llm_response:
                    response_text += "Sources Used: None\n"
            return response_text

    def _format_error_response(self, error_message: str, format: str) -> str:
        """Formats an error message in text or JSON."""
        if format == "json":
            return json.dumps({"error": error_message, "answer": None, "sources": []}, indent=2)
        else:
            return f"Error: {error_message}"
