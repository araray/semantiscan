import chromadb
# Make sure Settings is imported if you use it directly, or rely on chromadb defaults
# from chromadb.config import Settings
from typing import List, Dict, Any, Optional
import logging
from pathlib import Path # Import Path for type hinting

# Import the data model
from semantiscan.data_models import Chunk

logger = logging.getLogger(__name__)

class ChromaDBClient:
    """Client for interacting with a ChromaDB vector store."""

    # --- FIX: Accept Path object but convert to string for chromadb client ---
    def __init__(self, path: Path, collection_name: str):
        """
        Initializes the ChromaDB client.

        Args:
            path: Path object for the directory where ChromaDB should persist data.
            collection_name: Name of the collection to use within ChromaDB.
        """
        # Convert Path to string for ChromaDB client initialization
        path_str = str(path.resolve()) # Use resolved absolute path string
        logger.info(f"Initializing ChromaDB client: path='{path_str}', collection='{collection_name}'")
        try:
            # Configure ChromaDB for persistence using the string path
            self.client = chromadb.PersistentClient(
                path=path_str, # Pass the string representation
                # settings=Settings(...) # Add settings if needed, ensure they are compatible
            )

            # Get or create the collection
            self.collection = self.client.get_or_create_collection(
                name=collection_name,
                metadata={"hnsw:space": "cosine"} # Use cosine distance
            )
            logger.info(f"Connected to ChromaDB collection '{collection_name}' at '{path_str}'")

        except Exception as e:
            logger.error(f"Failed to initialize ChromaDB client at path '{path_str}': {e}", exc_info=True)
            raise

    def add_chunks(self, chunks: List[Chunk], embeddings: List[List[float]]):
        """
        Adds chunks and their embeddings to the ChromaDB collection.

        Args:
            chunks: A list of Chunk objects.
            embeddings: A list of corresponding vector embeddings.
        """
        if not chunks or not embeddings or len(chunks) != len(embeddings):
            logger.warning("Mismatch between number of chunks and embeddings, or empty lists provided. Skipping add.")
            return

        logger.info(f"Adding {len(chunks)} chunks to collection '{self.collection.name}'...")

        try:
            # Prepare data for ChromaDB's add method
            ids = [chunk.id for chunk in chunks]
            documents = [chunk.content for chunk in chunks]
            metadatas = [chunk.metadata for chunk in chunks]

            # Ensure metadata values are ChromaDB compatible (str, int, float, bool)
            compatible_metadatas = []
            for meta in metadatas:
                comp_meta = {}
                for k, v in meta.items():
                    if isinstance(v, (str, int, float, bool)):
                        comp_meta[k] = v
                    else:
                        # Convert other types to string or skip
                        comp_meta[k] = str(v)
                        logger.debug(f"Converted metadata value type {type(v)} to string for key '{k}' in chunk {ids[len(compatible_metadatas)]}")
                compatible_metadatas.append(comp_meta)


            self.collection.add(
                embeddings=embeddings,
                documents=documents,
                metadatas=compatible_metadatas, # Use compatible metadata
                ids=ids
            )
            logger.info(f"Successfully added {len(chunks)} chunks.")

        except Exception as e:
            # Log the first few IDs for easier debugging if add fails
            failed_ids_preview = ids[:5]
            logger.error(f"Failed to add chunks to ChromaDB (IDs starting with: {failed_ids_preview}): {e}", exc_info=True)
            # Decide if this should raise an exception or just log

    def query(self, query_embedding: List[float], top_k: int = 5) -> List[Dict[str, Any]]:
        """
        Queries the collection for the most similar chunks.

        Args:
            query_embedding: The embedding vector of the query.
            top_k: The number of top results to retrieve.

        Returns:
            A list of dictionaries representing the query results.
            ChromaDB's query result format includes ids, distances, metadatas, documents.
        """
        # Ensure top_k is at least 1 if the collection might be empty or smaller
        collection_count = self.collection.count()
        if collection_count == 0:
            logger.warning(f"Collection '{self.collection.name}' is empty. Returning no results.")
            return []
        actual_top_k = min(top_k, collection_count)
        if actual_top_k < 1: actual_top_k = 1 # Should not happen if count > 0, but safety check
        if actual_top_k != top_k:
             logger.debug(f"Adjusted top_k from {top_k} to {actual_top_k} due to collection size ({collection_count}).")


        logger.info(f"Querying collection '{self.collection.name}' with top_k={actual_top_k}")
        try:
            results = self.collection.query(
                query_embeddings=[query_embedding],
                n_results=actual_top_k,
                include=['metadatas', 'documents', 'distances'] # Specify what to include
            )

            # Basic check if results structure is as expected
            if not results or not results.get('ids') or not results['ids'][0]:
                 logger.warning(f"ChromaDB query returned empty or unexpected results structure for collection '{self.collection.name}'.")
                 return []

            logger.info(f"Retrieved {len(results['ids'][0])} results.")

            # Structure might be slightly different depending on chromadb version, adjust if needed
            formatted_results = []
            # Check lengths match before iterating
            num_results = len(results['ids'][0])
            if all(len(results.get(key, [[]])[0]) == num_results for key in ['distances', 'metadatas', 'documents']):
                for i in range(num_results):
                     formatted_results.append({
                         "id": results['ids'][0][i],
                         "distance": results['distances'][0][i],
                         "metadata": results['metadatas'][0][i],
                         "document": results['documents'][0][i]
                     })
            else:
                logger.error("Mismatch in lengths of arrays returned by ChromaDB query. Cannot format results reliably.")
                return []

            return formatted_results

        except Exception as e:
            logger.error(f"Failed to query ChromaDB collection '{self.collection.name}': {e}", exc_info=True)
            return []
