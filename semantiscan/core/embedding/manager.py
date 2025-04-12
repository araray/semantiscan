from sentence_transformers import SentenceTransformer
from typing import List, Optional
import logging

# Import config models
from ...config.models import EmbeddingModelConfig

logger = logging.getLogger(__name__)

class EmbeddingManager:
    """Manages loading and using embedding models."""

    def __init__(self, config: EmbeddingModelConfig):
        """
        Initializes the EmbeddingManager with a specific model configuration.

        Args:
            config: The configuration for the embedding model to load.
        """
        self.config = config
        self.model: Optional[SentenceTransformer] = None
        self._load_model()

    def _load_model(self):
        """Loads the sentence-transformer model based on the configuration."""
        if self.config.provider == "sentence-transformers":
            model_name = self.config.model_name
            device = self.config.device
            logger.info(f"Loading sentence-transformer model: '{model_name}' on device: '{device}'")
            try:
                # You might want to add caching logic here if models are large
                self.model = SentenceTransformer(model_name_or_path=model_name, device=device)
                logger.info(f"Successfully loaded model '{model_name}'.")
            except Exception as e:
                logger.error(f"Failed to load sentence-transformer model '{model_name}': {e}", exc_info=True)
                # Decide how to handle failure: raise exception, fallback, etc.
                raise RuntimeError(f"Could not load embedding model: {model_name}") from e
        else:
            # Placeholder for future remote providers (Phase 4)
            logger.error(f"Unsupported embedding provider: {self.config.provider}")
            raise NotImplementedError(f"Provider '{self.config.provider}' not implemented yet.")

    def get_embedding(self, text: str) -> List[float]:
        """Generates embedding for a single piece of text."""
        if not self.model:
            raise RuntimeError("Embedding model is not loaded.")
        try:
            # The encode method returns a numpy array, convert to list
            embedding = self.model.encode(text, convert_to_numpy=False) # Get list directly
            # embedding = self.model.encode(text).tolist() # Alternative if getting numpy array
            return embedding
        except Exception as e:
            logger.error(f"Failed to generate embedding for text: {e}", exc_info=True)
            # Return an empty list or re-raise depending on desired error handling
            return []

    def get_embeddings(self, texts: List[str]) -> List[List[float]]:
            """Generates embeddings for a list of texts in batch."""
            if not self.model:
                raise RuntimeError("Embedding model is not loaded.")
            if not texts:
                return []
            logger.info(f"Generating embeddings for {len(texts)} texts...")
            try:
                # Ensure conversion to list of lists (works for both CPU/GPU tensors and numpy arrays)
                embeddings_output = self.model.encode(texts, show_progress_bar=False)
                # Check if the output is a tensor or numpy array and convert
                if hasattr(embeddings_output, "tolist"):
                    embeddings = embeddings_output.tolist() # Handles numpy arrays and tensors
                elif isinstance(embeddings_output, list) and embeddings_output and hasattr(embeddings_output[0], "tolist"):
                    # Handle list of tensors (less common, but possible)
                    embeddings = [emb.tolist() for emb in embeddings_output]
                else:
                    # Assume it's already a list of lists (e.g., from convert_to_numpy=False on CPU)
                    embeddings = embeddings_output

                logger.info(f"Finished generating {len(embeddings)} embeddings.")
                # Basic check for list of lists of floats/ints
                if not isinstance(embeddings, list) or not all(isinstance(sublist, list) for sublist in embeddings):
                    logger.error(f"Embeddings conversion failed. Expected list of lists, got type: {type(embeddings)}")
                    # Optionally raise an error or return empty list
                    raise TypeError("Embedding conversion did not result in a list of lists.")

                return embeddings
            except Exception as e:
                logger.error(f"Failed to generate batch embeddings: {e}", exc_info=True)
                return []
