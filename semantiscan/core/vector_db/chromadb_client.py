import chromadb
from chromadb.config import Settings
from typing import List, Dict, Any, Optional
import logging

# Import the data model
from semantiscan.data_models import Chunk

logger = logging.getLogger(__name__)

class ChromaDBClient:
    """Client for interacting with a ChromaDB vector store."""

    def __init__(self, path: str, collection_name: str):
        """
        Initializes the ChromaDB client.

        Args:
            path: Path to the directory where ChromaDB should persist data.
            collection_name: Name of the collection to use within ChromaDB.
        """
        logger.info(f"Initializing ChromaDB client: path='{path}', collection='{collection_name}'")
        try:
            # Configure ChromaDB for persistence
            self.client = chromadb.PersistentClient(
                path=path,
                settings=Settings(
                    # Optional: Add anonymized telemetry setting if desired
                    # anonymized_telemetry=False
                )
            )

            # Get or create the collection
            self.collection = self.client.get_or_create_collection(
                name=collection_name,
                # Optional: Specify embedding function if you want Chroma to handle it
                # embedding_function=chromadb.utils.embedding_functions.SentenceTransformerEmbeddingFunction(model_name="all-MiniLM-L6-v2")
                # We will handle embeddings externally in this phase
                metadata={"hnsw:space": "cosine"} # Use cosine distance
            )
            logger.info(f"Connected to ChromaDB collection '{collection_name}'")

        except Exception as e:
            logger.error(f"Failed to initialize ChromaDB client: {e}", exc_info=True)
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

            self.collection.add(
                embeddings=embeddings,
                documents=documents,
                metadatas=metadatas,
                ids=ids
            )
            logger.info(f"Successfully added {len(chunks)} chunks.")

        except Exception as e:
            logger.error(f"Failed to add chunks to ChromaDB: {e}", exc_info=True)
            # Decide if this should raise an exception or just log

    def query(self, query_embedding: List[float], top_k: int = 5) -> List[Dict[str, Any]]:
        """
        Queries the collection for the most similar chunks. (Basic implementation for now)

        Args:
            query_embedding: The embedding vector of the query.
            top_k: The number of top results to retrieve.

        Returns:
            A list of dictionaries representing the query results.
            ChromaDB's query result format includes ids, distances, metadatas, documents, embeddings.
        """
        logger.info(f"Querying collection '{self.collection.name}' with top_k={top_k}")
        try:
            results = self.collection.query(
                query_embeddings=[query_embedding],
                n_results=top_k,
                include=['metadatas', 'documents', 'distances'] # Specify what to include
            )
            logger.info(f"Retrieved {len(results.get('ids', [[]])[0])} results.")
            # Structure might be slightly different depending on chromadb version, adjust if needed
            # Typically results is a dict with keys like 'ids', 'distances', 'metadatas', etc.
            # each containing a list (since multiple queries are possible, hence the [0])
            formatted_results = []
            if results and results.get('ids') and results['ids'][0]:
                 for i in range(len(results['ids'][0])):
                     formatted_results.append({
                         "id": results['ids'][0][i],
                         "distance": results['distances'][0][i],
                         "metadata": results['metadatas'][0][i],
                         "document": results['documents'][0][i]
                     })
            return formatted_results

        except Exception as e:
            logger.error(f"Failed to query ChromaDB: {e}", exc_info=True)
            return []
