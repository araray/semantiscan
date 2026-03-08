# semantiscan/core/vector_db/chromadb_client.py
import logging
from pathlib import Path

# from chromadb.config import Settings
from typing import Any

import chromadb

# Import the data model
from semantiscan.models.chunks import Chunk

logger = logging.getLogger(__name__)


class ChromaDBClient:
    """Client for interacting with a ChromaDB vector store."""

    def __init__(self, path: Path, collection_name: str):
        """
        Initializes the ChromaDB client.

        Args:
            path: Path object for the directory where ChromaDB should persist data.
                  Use ``":memory:"`` (or an empty string) for an ephemeral
                  in-memory store that does **not** touch the filesystem.
            collection_name: Name of the collection to use within ChromaDB.
        """
        raw = str(path)
        # ":memory:" and "" are sentinels for an ephemeral store.
        # chromadb.PersistentClient would create a literal `:memory:/`
        # directory on disk, so we must use the ephemeral Client instead.
        in_memory = raw in (":memory:", "")

        if in_memory:
            path_label = "<in-memory>"
        else:
            path_label = str(path.resolve())

        logger.info(
            f"Initializing ChromaDB client: path='{path_label}', collection='{collection_name}'"
        )
        try:
            if in_memory:
                self.client = chromadb.Client()
            else:
                self.client = chromadb.PersistentClient(path=path_label)
            self.collection = self.client.get_or_create_collection(
                name=collection_name, metadata={"hnsw:space": "cosine"}
            )
            logger.info(f"Connected to ChromaDB collection '{collection_name}' at '{path_label}'")
        except Exception as e:
            logger.error(
                f"Failed to initialize ChromaDB client at path '{path_label}': {e}", exc_info=True
            )
            raise

    def add_chunks(self, chunks: list[Chunk], embeddings: list[list[float]]):
        """Adds chunks and their embeddings to the ChromaDB collection."""
        if not chunks or not embeddings or len(chunks) != len(embeddings):
            logger.warning(
                "Mismatch between number of chunks and embeddings, or empty lists provided. Skipping add."
            )
            return

        logger.info(f"Adding {len(chunks)} chunks to collection '{self.collection.name}'...")

        try:
            ids = [chunk.id for chunk in chunks]
            documents = [chunk.content for chunk in chunks]
            # --- Extract CORE metadata for ChromaDB ---
            # We only store filterable, essential metadata here.
            core_metadatas = []
            required_core_keys = [
                "file_path",
                "repo_name",
                "commit_hash",
            ]  # Define keys expected for filtering
            for chunk in chunks:
                core_meta = {}
                for key in required_core_keys:
                    value = chunk.metadata.get(key)
                    if value is not None:
                        # Ensure basic types compatible with ChromaDB filtering
                        if isinstance(value, (str, int, float, bool)):
                            core_meta[key] = value
                        else:
                            logger.warning(
                                f"Core metadata key '{key}' has non-primitive type {type(value)} for chunk {chunk.id}. Converting to string."
                            )
                            core_meta[key] = str(value)
                    # else: # Optionally log if required key is missing
                    #     logger.debug(f"Required core metadata key '{key}' missing for chunk {chunk.id}")

                # Add other potentially useful, simple metadata if present
                simple_keys = ["start_line", "end_line", "language", "chunk_type", "chunk_method"]
                for key in simple_keys:
                    value = chunk.metadata.get(key)
                    if value is not None and isinstance(value, (str, int, float, bool)):
                        core_meta[key] = value

                core_metadatas.append(core_meta)
            # --- End Core Metadata Extraction ---

            self.collection.add(
                embeddings=embeddings,
                documents=documents,
                metadatas=core_metadatas,  # Use extracted core metadata
                ids=ids,
            )
            logger.info(f"Successfully added {len(chunks)} chunks.")

        except Exception as e:
            failed_ids_preview = ids[:5]
            logger.error(
                f"Failed to add chunks to ChromaDB (IDs starting with: {failed_ids_preview}): {e}",
                exc_info=True,
            )

    def query(
        self,
        query_embedding: list[float],
        top_k: int = 5,
        where_filter: dict[str, Any] | None = None,  # Added where_filter
    ) -> list[dict[str, Any]]:
        """
        Queries the collection for the most similar chunks, optionally filtering by metadata.

        Args:
            query_embedding: The embedding vector of the query.
            top_k: The number of top results to retrieve.
            where_filter: An optional dictionary for metadata filtering (ChromaDB format).
                          Example: {"repo_name": "my-repo", "commit_hash": "abc123ef"}
                          Or using operators: {"start_line": {"$gte": 10, "$lt": 50}}

        Returns:
            A list of dictionaries representing the query results.
        """
        collection_count = self.collection.count()
        if collection_count == 0:
            logger.warning(f"Collection '{self.collection.name}' is empty. Returning no results.")
            return []
        actual_top_k = min(top_k, collection_count)
        if actual_top_k < 1:
            actual_top_k = 1
        if actual_top_k != top_k:
            logger.debug(
                f"Adjusted top_k from {top_k} to {actual_top_k} due to collection size ({collection_count})."
            )

        log_msg = f"Querying collection '{self.collection.name}' with top_k={actual_top_k}"
        if where_filter:
            log_msg += f", filter={where_filter}"
        logger.info(log_msg)

        try:
            results = self.collection.query(
                query_embeddings=[query_embedding],
                n_results=actual_top_k,
                where=where_filter,  # Pass the filter dictionary
                include=["metadatas", "documents", "distances"],
            )

            if not results or not results.get("ids") or not results["ids"][0]:
                logger.warning(
                    f"ChromaDB query returned empty or unexpected results structure for collection '{self.collection.name}'. Filter: {where_filter}"
                )
                return []

            logger.info(f"Retrieved {len(results['ids'][0])} results matching filter.")

            formatted_results = []
            num_results = len(results["ids"][0])
            if all(
                len(results.get(key, [[]])[0]) == num_results
                for key in ["distances", "metadatas", "documents"]
            ):
                for i in range(num_results):
                    formatted_results.append(
                        {
                            "id": results["ids"][0][i],
                            "distance": results["distances"][0][i],
                            "metadata": results["metadatas"][0][
                                i
                            ],  # This is the CORE metadata stored
                            "document": results["documents"][0][i],
                        }
                    )
            else:
                logger.error(
                    "Mismatch in lengths of arrays returned by ChromaDB query. Cannot format results reliably."
                )
                return []

            return formatted_results

        except Exception as e:
            logger.error(
                f"Failed to query ChromaDB collection '{self.collection.name}': {e}", exc_info=True
            )
            return []
