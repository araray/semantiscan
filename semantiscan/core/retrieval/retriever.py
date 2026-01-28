# semantiscan/core/retrieval/retriever.py
import logging
from typing import Any, Dict, List, Optional

from semantiscan.core.embedding.manager import EmbeddingManager

# Import necessary components
# Phase 3 (SYMBIOSIS): Use protocol for backend-agnostic type hint
from semantiscan.core.vector_db.client_factory import VectorClientProtocol
from semantiscan.data_models import Chunk  # Assuming Chunk model is accessible

# Import for BM25
try:
    from rank_bm25 import BM25Okapi

    RANK_BM25_AVAILABLE = True
except ImportError:
    BM25Okapi = None
    RANK_BM25_AVAILABLE = False
    logging.warning(
        "rank-bm25 library not installed. Hybrid search (BM25) will not be available. Run 'pip install rank-bm25'"
    )

logger = logging.getLogger(__name__)


class Retriever:
    """Handles retrieving relevant chunks from the vector database, optionally using hybrid search."""

    def __init__(
        self,
        db_client: VectorClientProtocol,
        embedding_manager: EmbeddingManager,
        enable_hybrid_search: bool = False,
        bm25_k1: float = 1.5,
        bm25_b: float = 0.75,
    ):
        """
        Initializes the Retriever.

        Args:
            db_client: An initialized vector database client (ChromaDB or LLMCore).
            embedding_manager: An initialized Embedding Manager instance.
            enable_hybrid_search: Flag to enable BM25 alongside vector search.
            bm25_k1: BM25 k1 parameter.
            bm25_b: BM25 b parameter.
        """
        self.db_client = db_client
        self.embedding_manager = embedding_manager
        self.enable_hybrid_search = enable_hybrid_search and RANK_BM25_AVAILABLE
        self.bm25_k1 = bm25_k1
        self.bm25_b = bm25_b
        self.bm25_index: Optional[BM25Okapi] = None
        self.bm25_corpus_ids: Optional[List[str]] = None

        if self.enable_hybrid_search:
            logger.info(
                f"Hybrid search enabled. Attempting to build BM25 index (k1={self.bm25_k1}, b={self.bm25_b})..."
            )
            # --- Wrap index building in a try-except to handle potential errors gracefully ---
            try:
                self._build_bm25_index()
            except Exception as e:
                logger.error(
                    f"Caught exception during BM25 index build: {e}", exc_info=True
                )
                logger.warning("Disabling hybrid search due to index build failure.")
                self.enable_hybrid_search = False  # Ensure it's disabled if build fails
        else:
            logger.info("Retriever initialized (Vector search only).")

    def _build_bm25_index(self):
        """Builds the BM25 index from all documents in the vector store.

        Note: This uses ChromaDB-specific APIs. For LLMCore backend, the
        BM25 index cannot be built and hybrid search should be handled
        by LLMCore's native hybrid_search() method instead.
        """
        # This method might raise exceptions, handled by the caller (__init__)

        logger.info("Fetching all documents from vector store for BM25 index...")

        # Check if we have direct collection access (ChromaDB)
        if not hasattr(self.db_client, "collection"):
            logger.warning(
                "BM25 index requires direct collection access (ChromaDB). "
                "For LLMCore backend, use the native hybrid_search() method instead. "
                "Disabling local BM25 hybrid search."
            )
            raise ValueError("BM25 index not supported with current backend")

        # --- FIX: Remove 'ids' from include list ---
        # IDs are returned by default when other fields like 'documents' are requested.
        all_docs_data = self.db_client.collection.get(include=["documents"])

        if (
            not all_docs_data
            or not all_docs_data.get("ids")
            or not all_docs_data.get("documents")
        ):
            logger.warning(
                "No documents found in ChromaDB collection to build BM25 index."
            )
            # Signal failure by raising an exception or returning status?
            # For now, let __init__ handle disabling hybrid search if this happens.
            raise ValueError("No documents found in collection for BM25 index.")

        self.bm25_corpus_ids = all_docs_data["ids"]
        corpus_texts = all_docs_data["documents"]

        if (
            not self.bm25_corpus_ids
            or not corpus_texts
            or len(self.bm25_corpus_ids) != len(corpus_texts)
        ):
            logger.error("Mismatch between IDs and documents fetched for BM25 index.")
            # Signal failure
            raise ValueError("Mismatch between IDs and documents for BM25 index.")

        tokenized_corpus = [doc.lower().split() for doc in corpus_texts]

        logger.info(
            f"Building BM25 index for {len(tokenized_corpus)} documents (k1={self.bm25_k1}, b={self.bm25_b})..."
        )
        self.bm25_index = BM25Okapi(tokenized_corpus, k1=self.bm25_k1, b=self.bm25_b)
        logger.info("BM25 index built successfully.")

    # _perform_bm25_search (unchanged)
    def _perform_bm25_search(self, query: str, top_k: int) -> List[Dict[str, Any]]:
        """Performs BM25 search if the index is available."""
        if not self.bm25_index or not self.bm25_corpus_ids:
            logger.debug("BM25 index not available, skipping keyword search.")
            return []

        logger.debug(
            f"Performing BM25 search for query: '{query[:50]}...' (top_k={top_k})"
        )
        try:
            tokenized_query = query.lower().split()
            # Ensure index has documents before scoring
            if (
                not hasattr(self.bm25_index, "corpus_size")
                or self.bm25_index.corpus_size == 0
            ):
                logger.warning("BM25 index is empty, cannot perform search.")
                return []

            doc_scores = self.bm25_index.get_scores(tokenized_query)

            # Handle potential empty scores array if query has no overlap with corpus
            if len(doc_scores) == 0:
                logger.debug(
                    "BM25 search returned no scores (query likely has no overlap with corpus)."
                )
                return []

            # Ensure we don't request more indices than available scores
            num_results_to_sort = min(len(doc_scores), len(self.bm25_corpus_ids))
            top_indices = sorted(
                range(num_results_to_sort), key=lambda i: doc_scores[i], reverse=True
            )[:top_k]

            results = []
            for i in top_indices:
                # Check index bounds just in case corpus_ids somehow becomes mismatched
                if 0 <= i < len(self.bm25_corpus_ids):
                    results.append(
                        {"id": self.bm25_corpus_ids[i], "score": doc_scores[i]}
                    )
                else:
                    logger.warning(
                        f"BM25 search generated invalid index {i} for corpus size {len(self.bm25_corpus_ids)}. Skipping."
                    )

            logger.debug(f"BM25 search returned {len(results)} results.")
            return results
        except Exception as e:
            logger.error(f"Error during BM25 search: {e}", exc_info=True)
            return []

    # _fuse_results_rrf (unchanged)
    def _fuse_results_rrf(
        self,
        vector_results: List[Dict[str, Any]],
        bm25_results: List[Dict[str, Any]],
        k: int = 60,
    ) -> Dict[str, float]:
        """Fuses results using Reciprocal Rank Fusion (RRF)."""
        fused_scores: Dict[str, float] = {}

        # Sort vector results by distance (ascending)
        vector_results.sort(key=lambda x: x.get("distance", float("inf")))
        for rank, doc in enumerate(vector_results):
            doc_id = doc.get("id")
            if doc_id:
                rrf_score = 1.0 / (k + rank)
                fused_scores[doc_id] = fused_scores.get(doc_id, 0) + rrf_score

        # Sort BM25 results by score (descending)
        bm25_results.sort(key=lambda x: x.get("score", 0), reverse=True)
        for rank, doc in enumerate(bm25_results):
            doc_id = doc.get("id")
            if doc_id:
                rrf_score = 1.0 / (k + rank)
                fused_scores[doc_id] = fused_scores.get(doc_id, 0) + rrf_score

        return fused_scores

    # retrieve method (unchanged from previous fix)
    def retrieve(
        self, query: str, top_k: int, where_filter: Optional[Dict[str, Any]] = None
    ) -> List[Dict[str, Any]]:
        """
        Retrieves the top_k most relevant chunks for a given query.
        Uses hybrid search (Vector + BM25 with RRF fusion) if enabled and available.
        Applies metadata filtering if provided.
        """
        log_msg = f"Retrieving top {top_k} chunks for query: '{query[:50]}...' (Hybrid: {self.enable_hybrid_search})"
        if where_filter:
            log_msg += f" Filter: {where_filter}"
        logger.info(log_msg)

        query_embedding: Optional[List[float]] = None
        try:
            query_embedding = self.embedding_manager.get_embedding(query)
            if not query_embedding:
                logger.error("Failed to generate query embedding.")
                return []
        except Exception as e:
            logger.error(f"Error generating query embedding: {e}", exc_info=True)
            return []

        vector_results_raw = []
        try:
            vector_k = top_k * 2 if self.enable_hybrid_search else top_k
            vector_results_raw = self.db_client.query(
                query_embedding=query_embedding,
                top_k=vector_k,
                where_filter=where_filter,
            )
            logger.info(
                f"Vector search retrieved {len(vector_results_raw)} chunks matching filter."
            )
        except Exception as e:
            logger.error(f"Error querying vector database: {e}", exc_info=True)

        bm25_results = []
        if self.enable_hybrid_search:
            if where_filter:
                logger.warning(
                    "BM25 search in hybrid mode currently does not support metadata filtering. It searches the entire corpus."
                )
            bm25_k = top_k * 2
            bm25_results = self._perform_bm25_search(query, bm25_k)
            logger.info(
                f"BM25 search retrieved {len(bm25_results)} chunks (unfiltered)."
            )

        final_results_map: Dict[str, Dict[str, Any]] = {}

        if self.enable_hybrid_search and (vector_results_raw or bm25_results):
            logger.info("Fusing Vector and BM25 results using RRF...")
            fused_scores = self._fuse_results_rrf(vector_results_raw, bm25_results)
            vector_data_map = {
                doc["id"]: doc for doc in vector_results_raw if "id" in doc
            }

            combined_results = []
            for doc_id, score in fused_scores.items():
                if doc_id in vector_data_map:
                    chunk_data = vector_data_map[doc_id].copy()
                    chunk_data["score"] = score
                    combined_results.append(chunk_data)

            combined_results.sort(key=lambda x: x["score"], reverse=True)
            seen_ids = set()
            final_fused_list = []
            for doc in combined_results:
                doc_id = doc.get("id")
                if doc_id and doc_id not in seen_ids:
                    final_fused_list.append(doc)
                    seen_ids.add(doc_id)
                if len(final_fused_list) >= top_k:
                    break
            final_results_map = {
                doc["id"]: doc for doc in final_fused_list if "id" in doc
            }
            logger.info(
                f"Hybrid retrieval finished. Returning {len(final_results_map)} fused and filtered results."
            )

        elif vector_results_raw:
            logger.info("Using Vector search results only.")
            vector_results_raw.sort(key=lambda x: x.get("distance", float("inf")))
            seen_ids = set()
            final_vector_list = []
            for doc in vector_results_raw:
                doc_id = doc.get("id")
                if doc_id and doc_id not in seen_ids:
                    final_vector_list.append(doc)
                    seen_ids.add(doc_id)
                if len(final_vector_list) >= top_k:
                    break
            final_results_map = {
                doc["id"]: doc for doc in final_vector_list if "id" in doc
            }
        else:
            logger.warning("No results from vector search (or BM25 if enabled).")
            return []

        return list(final_results_map.values())
