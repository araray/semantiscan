import logging
import json
from typing import Optional, Dict, Any, List

# Import necessary components
from semantiscan.config.models import AppConfig
from semantiscan.core.embedding.manager import EmbeddingManager
from semantiscan.core.llm.manager import LLMManager
from semantiscan.core.vector_db.chromadb_client import ChromaDBClient # Direct use for now
from semantiscan.core.retrieval.retriever import Retriever

logger = logging.getLogger(__name__)

DEFAULT_PROMPT_TEMPLATE = """
You are an AI assistant specialized in answering questions about codebases based on provided context.
Use the following pieces of retrieved context to answer the user's question.
If you don't know the answer or the context is insufficient, just say that you cannot answer based on the provided information.
Do not make up an answer. Keep the answer concise and relevant to the question.

Context:
---------------------
{context}
---------------------

Question: {question}

Answer:
"""

class QueryPipeline:
    """Orchestrates the process of answering a user query using RAG."""

    def __init__(self, config: AppConfig):
        """
        Initializes the query pipeline with application configuration.

        Args:
            config: The loaded application configuration.
        """
        self.config = config

        # Initialize Embedding Manager (using default model for query)
        default_emb_key = config.embeddings.default_model
        if default_emb_key not in config.embeddings.models:
            raise ValueError(f"Default embedding model '{default_emb_key}' not defined in configuration.")
        emb_config = config.embeddings.models[default_emb_key]
        self.embedding_manager = EmbeddingManager(emb_config)

        # Initialize LLM Manager (using default provider)
        default_llm_key = config.llm.default_provider
        if default_llm_key not in config.llm.providers:
             raise ValueError(f"Default LLM provider '{default_llm_key}' not defined in configuration.")
        llm_config = config.llm.providers[default_llm_key]
        self.llm_manager = LLMManager(llm_config)

        # Initialize DB Client and Retriever
        self.db_client = ChromaDBClient(
            path=config.database.path,
            collection_name=config.database.collection_name
        )
        self.retriever = Retriever(self.db_client, self.embedding_manager)

        logger.info("Query Pipeline initialized.")
        logger.info(f"Using Embedding Model: {self.embedding_manager.config.model_name} ({self.embedding_manager.config.provider})")
        logger.info(f"Using LLM Provider: {self.llm_manager.config.model_name} ({self.llm_manager.config.provider})")
        logger.info(f"Retrieval top_k: {self.config.retrieval.top_k}")


    def run(self, query: str, output_format: str = "text") -> Optional[str]:
        """
        Executes the query pipeline for a given user query.

        Args:
            query: The user's natural language query.
            output_format: The desired output format ('text' or 'json').

        Returns:
            The formatted response string (text or JSON), or None if an error occurs.
        """
        logger.info(f"Processing query: '{query}'")

        # 1. Retrieve relevant chunks
        top_k = self.config.retrieval.top_k
        retrieved_chunks = [] # Initialize
        try:
            # Proceed only if top_k is positive
            if top_k > 0:
                retrieved_chunks = self.retriever.retrieve(query, top_k)
            else:
                 logger.warning(f"Retrieval skipped because top_k is {top_k}.")

            # --- FIX ---
            # Handle case where no chunks are found more directly
            if not retrieved_chunks:
                logger.warning("No relevant chunks found for the query.")
                no_context_message = "Could not find relevant context in the database to answer the query."
                # Return the message directly, formatted as requested
                return self._format_output(no_context_message, [], output_format)
            # --- END FIX ---
            else:
                 # Format context for the LLM prompt
                 context_str = self._format_context(retrieved_chunks)

        except Exception as e:
            logger.error(f"Error during retrieval: {e}", exc_info=True)
            return self._format_error_response("Error during context retrieval.", output_format)

        # 2. Construct prompt (only if context was found)
        prompt = DEFAULT_PROMPT_TEMPLATE.format(context=context_str, question=query)

        # 3. Generate response using LLM
        try:
            llm_response = self.llm_manager.generate(prompt)
            if llm_response is None:
                logger.error("LLM generation failed or returned None.")
                return self._format_error_response("Failed to generate response from LLM.", output_format)
        except Exception as e:
            logger.error(f"Error during LLM generation: {e}", exc_info=True)
            return self._format_error_response("Error during LLM generation.", output_format)

        # 4. Format and return response
        return self._format_output(llm_response, retrieved_chunks, output_format)


    def _format_context(self, chunks: List[Dict[str, Any]]) -> str:
        """Formats retrieved chunks into a string for the LLM context."""
        context_parts = []
        for i, chunk in enumerate(chunks):
            metadata = chunk.get('metadata', {})
            file_path = metadata.get('file_path', 'Unknown source')
            start_line = metadata.get('start_line')
            chunk_type = metadata.get('chunk_type') # e.g., 'functionDef', 'classDef'

            header = f"Source {i+1}: {file_path}"
            # Add line number if available
            if start_line:
                 header += f" (Line approx {start_line})" # ANTLR line numbers might be start of block
            # Add chunk type if available and informative
            if chunk_type and chunk_type not in ["RecursiveSplitter", "LineSplitter", "WholeFile"]:
                 header += f" (Type: {chunk_type})"

            context_parts.append(f"{header}\n```\n{chunk.get('document', '')}\n```")
        return "\n\n".join(context_parts)

    def _format_output(self, llm_response: str, retrieved_chunks: List[Dict[str, Any]], format: str) -> str:
        """Formats the final output in text or JSON."""
        if format == "json":
            output_data = {
                "answer": llm_response,
                "sources": [
                    {
                        "id": chunk.get('id'),
                        "file_path": chunk.get('metadata', {}).get('file_path'),
                        "start_line": chunk.get('metadata', {}).get('start_line'),
                        "chunk_type": chunk.get('metadata', {}).get('chunk_type'),
                        "distance": chunk.get('distance'),
                        "content_preview": chunk.get('document', '')[:150] + "..." # Short preview
                    }
                    for chunk in retrieved_chunks # Will be empty if no context was found
                ]
            }
            try:
                return json.dumps(output_data, indent=2)
            except Exception as e:
                 logger.error(f"Failed to serialize response to JSON: {e}")
                 # Fallback to text representation of the error
                 return self._format_error_response("Failed to format response as JSON.", "text")
        else: # Default to text format
            response_text = f"Answer:\n{llm_response}\n\n"
            if retrieved_chunks:
                response_text += "Sources:\n"
                for i, chunk in enumerate(retrieved_chunks):
                    metadata = chunk.get('metadata', {})
                    file_path = metadata.get('file_path', 'Unknown source')
                    start_line = metadata.get('start_line')
                    distance = chunk.get('distance')
                    response_text += f"  {i+1}. {file_path}"
                    if start_line: response_text += f":{start_line}"
                    if distance is not None: response_text += f" (distance: {distance:.4f})"
                    response_text += "\n"
            else:
                # If llm_response was the "no context" message, don't add "Sources: None"
                if "Could not find relevant context" not in llm_response:
                     response_text += "Sources: None\n"
            return response_text

    def _format_error_response(self, error_message: str, format: str) -> str:
        """Formats an error message in text or JSON."""
        if format == "json":
            return json.dumps({"error": error_message, "answer": None, "sources": []}, indent=2)
        else:
            return f"Error: {error_message}"
