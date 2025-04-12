import logging
from typing import List, Dict, Any

# Import necessary components
from semantiscan.core.vector_db.chromadb_client import ChromaDBClient
from semantiscan.core.embedding.manager import EmbeddingManager

logger = logging.getLogger(__name__)

class Retriever:
    """Handles retrieving relevant chunks from the vector database."""

    def __init__(self, db_client: ChromaDBClient, embedding_manager: EmbeddingManager):
        """
        Initializes the Retriever.

        Args:
            db_client: An initialized ChromaDB client instance.
            embedding_manager: An initialized Embedding Manager instance.
        """
        self.db_client = db_client
        self.embedding_manager = embedding_manager
        logger.info("Retriever initialized.")

    def retrieve(self, query: str, top_k: int) -> List[Dict[str, Any]]:
        """
        Retrieves the top_k most relevant chunks for a given query.

        Args:
            query: The user's natural language query.
            top_k: The maximum number of chunks to retrieve.

        Returns:
            A list of retrieved chunks (dictionaries with metadata, content, distance).
            Returns an empty list if retrieval fails.
        """
        logger.info(f"Retrieving top {top_k} chunks for query: '{query[:50]}...'")

        # 1. Get query embedding
        query_embedding: Optional[List[float]] = None # Initialize
        try:
            query_embedding = self.embedding_manager.get_embedding(query)
            # --- FIX ---
            # Explicitly check if the list is empty or None, avoid truthiness check on potential Tensor
            if query_embedding is None or len(query_embedding) == 0:
            # --- END FIX ---
                logger.error("Failed to generate query embedding (returned None or empty list).")
                return [] # Return empty list if embedding failed
        except Exception as e:
            # Catch potential errors during embedding generation itself
            logger.error(f"Error generating query embedding: {e}", exc_info=True)
            return [] # Return empty list on exception

        # 2. Query the vector database (only if embedding was successful)
        try:
            results = self.db_client.query(query_embedding=query_embedding, top_k=top_k)
            logger.info(f"Retrieved {len(results)} chunks from vector DB.")
            return results
        except Exception as e:
            logger.error(f"Error querying vector database: {e}", exc_info=True)
            return []

    # --- Placeholder for Phase 5: Hybrid Search ---
    # def hybrid_retrieve(self, query: str, top_k: int) -> List[Dict[str, Any]]:
    #     """Combines vector search and keyword search (e.g., BM25)."""
    #     logger.info(f"Performing hybrid retrieval for: '{query}' (top_k={top_k})")
    #     # 1. Vector Search (as above)
    #     vector_results = self.retrieve(query, top_k * 2) # Retrieve more initially
    #
    #     # 2. Keyword Search (BM25 - requires index)
    #     # bm25_results = self._perform_bm25_search(query, top_k * 2)
    #     bm25_results = [] # Placeholder
    #
    #     # 3. Fuse Results (e.g., Reciprocal Rank Fusion - RRF)
    #     # fused_results = self._fuse_results(vector_results, bm25_results)
    #     fused_results = vector_results # Placeholder - just use vector for now
    #
    #     # 4. Rank and return top_k
    #     # ranked_results = sorted(fused_results, key=lambda x: x['score'], reverse=True)
    #     ranked_results = sorted(fused_results, key=lambda x: x.get('distance', float('inf'))) # Sort by distance ASC
    #
    #     return ranked_results[:top_k]
