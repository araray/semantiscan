import logging
from typing import List, Dict, Any, Optional

# Import necessary components
from semantiscan.core.vector_db.chromadb_client import ChromaDBClient
from semantiscan.core.embedding.manager import EmbeddingManager
from semantiscan.data_models import Chunk # Assuming Chunk model is accessible

# Import for BM25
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

    # --- Update __init__ to accept k1 and b ---
    def __init__(self,
                    db_client: ChromaDBClient,
                    embedding_manager: EmbeddingManager,
                    enable_hybrid_search: bool = False,
                    bm25_k1: float = 1.5, # Add k1 param with default
                    bm25_b: float = 0.75): # Add b param with default
        """
        Initializes the Retriever.

        Args:
            db_client: An initialized ChromaDB client instance.
            embedding_manager: An initialized Embedding Manager instance.
            enable_hybrid_search: Flag to enable BM25 alongside vector search.
            bm25_k1: BM25 k1 parameter.
            bm25_b: BM25 b parameter.
        """
        self.db_client = db_client
        self.embedding_manager = embedding_manager
        self.enable_hybrid_search = enable_hybrid_search and RANK_BM25_AVAILABLE
        # --- Store BM25 parameters ---
        self.bm25_k1 = bm25_k1
        self.bm25_b = bm25_b
        # ---
        self.bm25_index: Optional[BM25Okapi] = None
        self.bm25_corpus_ids: Optional[List[str]] = None

        if self.enable_hybrid_search:
            logger.info(f"Hybrid search enabled. Attempting to build BM25 index (k1={self.bm25_k1}, b={self.bm25_b})...")
            self._build_bm25_index()
        else:
            logger.info("Retriever initialized (Vector search only).")

    def _build_bm25_index(self):
        """Builds the BM25 index from all documents in the ChromaDB collection."""
        if not self.enable_hybrid_search:
            return

        try:
            logger.info("Fetching all documents from ChromaDB for BM25 index...")
            all_docs_data = self.db_client.collection.get(include=['documents'])

            if not all_docs_data or not all_docs_data.get('ids') or not all_docs_data.get('documents'):
                logger.warning("No documents found in ChromaDB collection to build BM25 index.")
                self.enable_hybrid_search = False
                return

            self.bm25_corpus_ids = all_docs_data['ids']
            corpus_texts = all_docs_data['documents']

            if not self.bm25_corpus_ids or not corpus_texts or len(self.bm25_corpus_ids) != len(corpus_texts):
                    logger.error("Mismatch between IDs and documents fetched for BM25 index. Disabling hybrid search.")
                    self.enable_hybrid_search = False
                    self.bm25_index = None
                    self.bm25_corpus_ids = None
                    return

            tokenized_corpus = [doc.lower().split() for doc in corpus_texts]

            logger.info(f"Building BM25 index for {len(tokenized_corpus)} documents (k1={self.bm25_k1}, b={self.bm25_b})...")
            # --- Pass k1 and b to BM25Okapi ---
            self.bm25_index = BM25Okapi(tokenized_corpus, k1=self.bm25_k1, b=self.bm25_b)
            logger.info("BM25 index built successfully.")

        except Exception as e:
            logger.error(f"Failed to build BM25 index: {e}", exc_info=True)
            self.enable_hybrid_search = False
            self.bm25_index = None
            self.bm25_corpus_ids = None

    # _perform_bm25_search, _fuse_results_rrf, retrieve methods remain the same as before
    def _perform_bm25_search(self, query: str, top_k: int) -> List[Dict[str, Any]]:
        """Performs BM25 search if the index is available."""
        if not self.bm25_index or not self.bm25_corpus_ids:
            logger.debug("BM25 index not available, skipping keyword search.")
            return []

        logger.debug(f"Performing BM25 search for query: '{query[:50]}...' (top_k={top_k})")
        try:
            tokenized_query = query.lower().split()
            doc_scores = self.bm25_index.get_scores(tokenized_query)
            top_indices = sorted(range(len(doc_scores)), key=lambda i: doc_scores[i], reverse=True)[:top_k]

            results = []
            for i in top_indices:
                # Check index bounds just in case corpus_ids somehow becomes mismatched
                if 0 <= i < len(self.bm25_corpus_ids):
                        results.append({
                            "id": self.bm25_corpus_ids[i],
                            "score": doc_scores[i]
                        })
                else:
                        logger.warning(f"BM25 search generated invalid index {i} for corpus size {len(self.bm25_corpus_ids)}. Skipping.")

            logger.debug(f"BM25 search returned {len(results)} results.")
            return results
        except Exception as e:
            logger.error(f"Error during BM25 search: {e}", exc_info=True)
            return []

    def _fuse_results_rrf(self, vector_results: List[Dict[str, Any]], bm25_results: List[Dict[str, Any]], k: int = 60) -> Dict[str, float]:
        """Fuses results using Reciprocal Rank Fusion (RRF)."""
        fused_scores: Dict[str, float] = {}

        vector_results.sort(key=lambda x: x.get('distance', float('inf')))
        for rank, doc in enumerate(vector_results):
            doc_id = doc.get('id')
            if doc_id:
                rrf_score = 1.0 / (k + rank)
                fused_scores[doc_id] = fused_scores.get(doc_id, 0) + rrf_score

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
        """
        logger.info(f"Retrieving top {top_k} chunks for query: '{query[:50]}...' (Hybrid: {self.enable_hybrid_search})")

        query_embedding: Optional[List[float]] = None
        try:
            query_embedding = self.embedding_manager.get_embedding(query)
            if query_embedding is None or len(query_embedding) == 0:
                logger.error("Failed to generate query embedding.")
                return []
        except Exception as e:
            logger.error(f"Error generating query embedding: {e}", exc_info=True)
            return []

        vector_results_raw = []
        try:
            vector_k = top_k * 2 if self.enable_hybrid_search else top_k
            vector_results_raw = self.db_client.query(query_embedding=query_embedding, top_k=vector_k)
            logger.info(f"Vector search retrieved {len(vector_results_raw)} chunks.")
        except Exception as e:
            logger.error(f"Error querying vector database: {e}", exc_info=True)
            # Allow proceeding if BM25 might still work

        bm25_results = []
        if self.enable_hybrid_search:
            bm25_k = top_k * 2
            bm25_results = self._perform_bm25_search(query, bm25_k)
            logger.info(f"BM25 search retrieved {len(bm25_results)} chunks.")

        final_results_map: Dict[str, Dict[str, Any]] = {}

        if self.enable_hybrid_search and (vector_results_raw or bm25_results):
            logger.info("Fusing Vector and BM25 results using RRF...")
            fused_scores = self._fuse_results_rrf(vector_results_raw, bm25_results)
            vector_data_map = {doc['id']: doc for doc in vector_results_raw if 'id' in doc}

            combined_results = []
            for doc_id, score in fused_scores.items():
                if doc_id in vector_data_map:
                    chunk_data = vector_data_map[doc_id].copy()
                    chunk_data['score'] = score # Add fused score
                    combined_results.append(chunk_data)
                # else: # Optionally fetch data for BM25-only results if needed

            combined_results.sort(key=lambda x: x['score'], reverse=True)
            # Ensure unique IDs in the final list
            seen_ids = set()
            final_fused_list = []
            for doc in combined_results:
                    if doc['id'] not in seen_ids:
                        final_fused_list.append(doc)
                        seen_ids.add(doc['id'])
                    if len(final_fused_list) >= top_k:
                        break
            final_results_map = {doc['id']: doc for doc in final_fused_list}
            logger.info(f"Hybrid retrieval finished. Returning {len(final_results_map)} fused results.")

        elif vector_results_raw:
            logger.info("Using Vector search results only.")
            vector_results_raw.sort(key=lambda x: x.get('distance', float('inf')))
            # Ensure unique IDs
            seen_ids = set()
            final_vector_list = []
            for doc in vector_results_raw:
                if doc['id'] not in seen_ids:
                    final_vector_list.append(doc)
                    seen_ids.add(doc['id'])
                if len(final_vector_list) >= top_k:
                    break
            final_results_map = {doc['id']: doc for doc in final_vector_list}
        else:
            logger.warning("No results from either Vector or BM25 search.")
            return []

        return list(final_results_map.values())
