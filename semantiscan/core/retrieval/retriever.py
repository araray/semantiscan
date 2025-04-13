import logging
from typing import List, Dict, Any, Optional

# Import necessary components
from semantiscan.core.vector_db.chromadb_client import ChromaDBClient
from semantiscan.core.embedding.manager import EmbeddingManager
from semantiscan.data_models import Chunk # Assuming Chunk model is accessible

# Import for BM25 (Phase 5)
try:
    from rank_bm25 import BM25Okapi
    RANK_BM25_AVAILABLE = True
except ImportError:
    BM25Okapi = None
    RANK_BM25_AVAILABLE = False
    logging.warning("rank-bm25 library not installed. Hybrid search (BM25) will not be available. Run 'pip install rank-bm25'")

logger = logging.getLogger(__name__)

class Retriever:
    """Handles retrieving relevant chunks from the vector database, optionally using hybrid search."""

    def __init__(self, db_client: ChromaDBClient, embedding_manager: EmbeddingManager, enable_hybrid_search: bool = False):
        """
        Initializes the Retriever.

        Args:
            db_client: An initialized ChromaDB client instance.
            embedding_manager: An initialized Embedding Manager instance.
            enable_hybrid_search: Flag to enable BM25 alongside vector search (Phase 5).
        """
        self.db_client = db_client
        self.embedding_manager = embedding_manager
        self.enable_hybrid_search = enable_hybrid_search and RANK_BM25_AVAILABLE # Only enable if library exists
        self.bm25_index: Optional[BM25Okapi] = None
        self.bm25_corpus_ids: Optional[List[str]] = None # Store IDs corresponding to BM25 corpus order

        if self.enable_hybrid_search:
            logger.info("Hybrid search enabled. Attempting to build BM25 index...")
            self._build_bm25_index()
        else:
            logger.info("Retriever initialized (Vector search only).")

    def _build_bm25_index(self):
        """Builds the BM25 index from all documents in the ChromaDB collection."""
        if not self.enable_hybrid_search:
            return

        try:
            # Fetch all documents and their IDs from ChromaDB
            # Note: This might be memory-intensive for very large collections.
            # Consider batching or alternative strategies if needed.
            logger.info("Fetching all documents from ChromaDB for BM25 index...")
            # Use get() method to retrieve all items
            all_docs_data = self.db_client.collection.get(include=['documents']) # Only need documents and IDs

            if not all_docs_data or not all_docs_data.get('ids') or not all_docs_data.get('documents'):
                logger.warning("No documents found in ChromaDB collection to build BM25 index.")
                self.enable_hybrid_search = False # Disable if no data
                return

            self.bm25_corpus_ids = all_docs_data['ids']
            corpus_texts = all_docs_data['documents']

            if not self.bm25_corpus_ids or not corpus_texts or len(self.bm25_corpus_ids) != len(corpus_texts):
                 logger.error("Mismatch between IDs and documents fetched for BM25 index. Disabling hybrid search.")
                 self.enable_hybrid_search = False
                 self.bm25_index = None
                 self.bm25_corpus_ids = None
                 return

            # Tokenize the corpus (simple whitespace splitting for BM25)
            tokenized_corpus = [doc.lower().split() for doc in corpus_texts]

            logger.info(f"Building BM25 index for {len(tokenized_corpus)} documents...")
            self.bm25_index = BM25Okapi(tokenized_corpus)
            logger.info("BM25 index built successfully.")

        except Exception as e:
            logger.error(f"Failed to build BM25 index: {e}", exc_info=True)
            self.enable_hybrid_search = False # Disable hybrid search on error
            self.bm25_index = None
            self.bm25_corpus_ids = None

    def _perform_bm25_search(self, query: str, top_k: int) -> List[Dict[str, Any]]:
        """Performs BM25 search if the index is available."""
        if not self.bm25_index or not self.bm25_corpus_ids:
            logger.debug("BM25 index not available, skipping keyword search.")
            return []

        logger.debug(f"Performing BM25 search for query: '{query[:50]}...' (top_k={top_k})")
        try:
            tokenized_query = query.lower().split()
            # Get scores for all documents
            doc_scores = self.bm25_index.get_scores(tokenized_query)

            # Get top_k indices and scores
            top_indices = sorted(range(len(doc_scores)), key=lambda i: doc_scores[i], reverse=True)[:top_k]

            results = []
            for i in top_indices:
                results.append({
                    "id": self.bm25_corpus_ids[i],
                    "score": doc_scores[i] # BM25 score (higher is better)
                })
            logger.debug(f"BM25 search returned {len(results)} results.")
            return results
        except Exception as e:
            logger.error(f"Error during BM25 search: {e}", exc_info=True)
            return []

    def _fuse_results_rrf(self, vector_results: List[Dict[str, Any]], bm25_results: List[Dict[str, Any]], k: int = 60) -> Dict[str, float]:
        """
        Fuses results from vector search and BM25 using Reciprocal Rank Fusion (RRF).

        Args:
            vector_results: List of dicts from vector search, expected keys: 'id', 'distance'.
            bm25_results: List of dicts from BM25 search, expected keys: 'id', 'score'.
            k: RRF constant (default 60, as recommended in studies).

        Returns:
            A dictionary mapping document IDs to their fused RRF scores.
        """
        fused_scores: Dict[str, float] = {}

        # Process vector results (lower distance = higher rank)
        # Sort by distance ascending to get rank
        vector_results.sort(key=lambda x: x.get('distance', float('inf')))
        for rank, doc in enumerate(vector_results):
            doc_id = doc.get('id')
            if doc_id:
                # RRF score: 1 / (k + rank)
                rrf_score = 1.0 / (k + rank) # Rank starts at 0
                fused_scores[doc_id] = fused_scores.get(doc_id, 0) + rrf_score

        # Process BM25 results (higher score = higher rank)
        # Sort by score descending to get rank
        bm25_results.sort(key=lambda x: x.get('score', 0), reverse=True)
        for rank, doc in enumerate(bm25_results):
            doc_id = doc.get('id')
            if doc_id:
                rrf_score = 1.0 / (k + rank)
                fused_scores[doc_id] = fused_scores.get(doc_id, 0) + rrf_score

        return fused_scores


    def retrieve(self, query: str, top_k: int) -> List[Dict[str, Any]]:
        """
        Retrieves the top_k most relevant chunks for a given query.
        Uses hybrid search (Vector + BM25 with RRF fusion) if enabled and available.

        Args:
            query: The user's natural language query.
            top_k: The maximum number of chunks to retrieve.

        Returns:
            A list of retrieved chunks (dictionaries with metadata, content, and score/distance).
            Returns an empty list if retrieval fails.
        """
        logger.info(f"Retrieving top {top_k} chunks for query: '{query[:50]}...' (Hybrid: {self.enable_hybrid_search})")

        # 1. Get query embedding (always needed for vector search part)
        query_embedding: Optional[List[float]] = None
        try:
            query_embedding = self.embedding_manager.get_embedding(query)
            if query_embedding is None or len(query_embedding) == 0:
                logger.error("Failed to generate query embedding.")
                return []
        except Exception as e:
            logger.error(f"Error generating query embedding: {e}", exc_info=True)
            return []

        # 2. Perform Vector Search
        try:
            # Retrieve more results initially if fusing later
            vector_k = top_k * 2 if self.enable_hybrid_search else top_k
            vector_results_raw = self.db_client.query(query_embedding=query_embedding, top_k=vector_k)
            logger.info(f"Vector search retrieved {len(vector_results_raw)} chunks.")
        except Exception as e:
            logger.error(f"Error querying vector database: {e}", exc_info=True)
            vector_results_raw = [] # Continue if possible, maybe BM25 works

        # 3. Perform BM25 Search (if enabled)
        bm25_results = []
        if self.enable_hybrid_search:
            # Retrieve more results initially if fusing later
            bm25_k = top_k * 2
            bm25_results = self._perform_bm25_search(query, bm25_k)
            logger.info(f"BM25 search retrieved {len(bm25_results)} chunks.")

        # 4. Fuse and Rank Results (if hybrid) or just use Vector results
        final_results_map: Dict[str, Dict[str, Any]] = {}

        if self.enable_hybrid_search and (vector_results_raw or bm25_results):
            logger.info("Fusing Vector and BM25 results using RRF...")
            fused_scores = self._fuse_results_rrf(vector_results_raw, bm25_results)

            # Combine fused scores with original chunk data (needed for metadata/content)
            # Create a map of ID -> chunk data from vector results for easy lookup
            vector_data_map = {doc['id']: doc for doc in vector_results_raw if 'id' in doc}

            # Fetch data for BM25 results not present in vector results (if any)
            # This might require another DB lookup if BM25 found unique IDs
            # For simplicity now, we only use data from vector results map.
            # A more robust approach might fetch missing docs by ID.
            combined_results = []
            for doc_id, score in fused_scores.items():
                if doc_id in vector_data_map:
                    chunk_data = vector_data_map[doc_id].copy() # Get original data
                    chunk_data['score'] = score # Add fused score
                    combined_results.append(chunk_data)
                # else: # Handle case where BM25 found an ID not in vector results
                #     logger.debug(f"BM25 result ID {doc_id} not found in vector results data. Skipping for now.")

            # Sort by fused score (higher is better)
            combined_results.sort(key=lambda x: x['score'], reverse=True)
            final_results_map = {doc['id']: doc for doc in combined_results[:top_k]}
            logger.info(f"Hybrid retrieval finished. Returning {len(final_results_map)} fused results.")

        elif vector_results_raw: # Only vector search results
            logger.info("Using Vector search results only.")
            # Sort by distance (lower is better)
            vector_results_raw.sort(key=lambda x: x.get('distance', float('inf')))
            final_results_map = {doc['id']: doc for doc in vector_results_raw[:top_k]}
        else:
            logger.warning("No results from either Vector or BM25 search.")
            return []

        # Convert map back to list for consistent return type
        return list(final_results_map.values())
