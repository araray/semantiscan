from sentence_transformers import SentenceTransformer
from typing import List, Optional
import logging
import os

# Import config models and OpenAI client
from semantiscan.config.models import EmbeddingModelConfig
try:
    from openai import OpenAI, OpenAIError
except ImportError:
    OpenAI = None # Handle optional dependency
    OpenAIError = None
    logging.warning("OpenAI library not installed. OpenAI embeddings will not be available. Run 'pip install openai'")

# Try importing numpy for conversion
try:
    import numpy as np
except ImportError:
    np = None
    logging.warning("NumPy library not installed. Some embedding conversions might be less robust.")

# Try importing torch for type checking
try:
    import torch
except ImportError:
    torch = None
    logging.debug("PyTorch not installed, skipping explicit Tensor type check.")


logger = logging.getLogger(__name__)

class EmbeddingManager:
    """Manages loading and using embedding models (SentenceTransformers and OpenAI)."""

    def __init__(self, config: EmbeddingModelConfig):
        """
        Initializes the EmbeddingManager with a specific model configuration.

        Args:
            config: The configuration for the embedding model to load.
        """
        self.config = config
        self.model: Optional[SentenceTransformer] = None
        self.openai_client: Optional[OpenAI] = None
        self._load_model()

    def _load_model(self):
        """Loads the appropriate embedding model based on the configuration."""
        provider = self.config.provider
        model_name = self.config.model_name

        if provider == "sentence-transformers":
            device = self.config.device
            logger.info(f"Loading sentence-transformer model: '{model_name}' on device: '{device}'")
            try:
                self.model = SentenceTransformer(model_name_or_path=model_name, device=device)
                logger.info(f"Successfully loaded sentence-transformer model '{model_name}'.")
            except Exception as e:
                logger.error(f"Failed to load sentence-transformer model '{model_name}': {e}", exc_info=True)
                raise RuntimeError(f"Could not load embedding model: {model_name}") from e

        elif provider == "openai":
            if OpenAI is None:
                 raise RuntimeError("OpenAI provider selected, but 'openai' library is not installed.")
            api_key_env_var = self.config.api_key_env
            if not api_key_env_var:
                 raise ValueError("OpenAI provider requires 'api_key_env' to be set in config.")
            api_key = os.getenv(api_key_env_var)
            if not api_key:
                 raise ValueError(f"Environment variable '{api_key_env_var}' for OpenAI API key not found.")

            logger.info(f"Initializing OpenAI client for embedding model: '{model_name}'")
            try:
                self.openai_client = OpenAI(api_key=api_key)
                # Optionally, ping the API or list models to verify connection?
                logger.info(f"Successfully initialized OpenAI client.")
            except Exception as e:
                logger.error(f"Failed to initialize OpenAI client: {e}", exc_info=True)
                raise RuntimeError("Could not initialize OpenAI client") from e

        else:
            logger.error(f"Unsupported embedding provider: {provider}")
            raise NotImplementedError(f"Provider '{provider}' not implemented yet.")

    def get_embedding(self, text: str) -> List[float]:
        """
        Generates embedding for a single piece of text, ensuring output is List[float].
        """
        embedding: List[float] = [] # Initialize default return value

        if self.model: # SentenceTransformer case
            try:
                # Get the raw output from the model
                embedding_raw = self.model.encode(text, convert_to_numpy=False)

                # --- FIX 2: More robust conversion from Tensor/ndarray to list ---
                # Check if it's a PyTorch Tensor (and if torch is available)
                if torch and isinstance(embedding_raw, torch.Tensor):
                    logger.debug("Detected PyTorch Tensor, converting to list via CPU NumPy array.")
                    if embedding_raw.is_cuda:
                        embedding_raw = embedding_raw.cpu() # Move to CPU
                    if hasattr(embedding_raw, 'numpy'): # Check if numpy method exists
                         embedding_raw = embedding_raw.numpy() # Convert to NumPy array
                    else:
                         # Fallback if somehow it's a tensor without .numpy()
                         embedding_raw = embedding_raw.tolist()


                # Check if it's a NumPy array (or converted from Tensor)
                if np and isinstance(embedding_raw, np.ndarray):
                    logger.debug("Detected NumPy array, converting to list.")
                    embedding = embedding_raw.tolist()
                # Check if it's already a list (e.g., if model ran on CPU and convert_to_numpy=False worked)
                elif isinstance(embedding_raw, list):
                    logger.debug("Embedding is already a list.")
                    embedding = embedding_raw
                # Check if it's a list of lists (shouldn't happen for single text, but handle defensively)
                elif isinstance(embedding_raw, list) and embedding_raw and isinstance(embedding_raw[0], list):
                     logger.warning("Received list of lists for single text embedding, using first element.")
                     embedding = embedding_raw[0] # Take the first embedding
                else:
                    # If it's none of the above, log an error.
                    logger.error(f"Unexpected embedding type received from sentence-transformer: {type(embedding_raw)}")
                    return [] # Return empty list on unexpected type
                # --- END FIX 2 ---

                # Final check: Ensure we have a list of numbers (float or int)
                if not isinstance(embedding, list) or (embedding and not isinstance(embedding[0], (float, int))):
                    logger.error(f"Conversion resulted in unexpected type: Expected List[float], got {type(embedding)} or list of {type(embedding[0]) if embedding else 'N/A'}")
                    return []

                return embedding # Return the guaranteed list

            except Exception as e:
                logger.error(f"Failed to generate sentence-transformer embedding: {e}", exc_info=True)
                return [] # Return empty list on error

        elif self.openai_client: # OpenAI case
             try:
                 response = self.openai_client.embeddings.create(
                     input=[text],
                     model=self.config.model_name
                 )
                 if response.data and response.data[0].embedding:
                     # OpenAI client returns List[float] directly
                     embedding = response.data[0].embedding
                     return embedding
                 else:
                     logger.error("OpenAI embedding response did not contain expected data.")
                     return []
             except OpenAIError as e:
                 logger.error(f"OpenAI API error during embedding: {e}", exc_info=True)
                 return []
             except Exception as e:
                 logger.error(f"Unexpected error during OpenAI embedding: {e}", exc_info=True)
                 return []
        else:
            # This case should ideally not be reached if constructor succeeded
            logger.error("Embedding model/client is not loaded.")
            return []


    def get_embeddings(self, texts: List[str]) -> List[List[float]]:
            """
            Generates embeddings for a list of texts in batch, ensuring output is List[List[float]].
            """
            if not texts:
                return []

            embeddings_list: List[List[float]] = [] # Initialize

            if self.model: # SentenceTransformer case
                if not self.model: raise RuntimeError("SentenceTransformer model not loaded.")
                logger.info(f"Generating sentence-transformer embeddings for {len(texts)} texts...")
                try:
                    # Get raw batch output
                    embeddings_raw = self.model.encode(texts, show_progress_bar=False)

                    # --- FIX 2: More robust conversion for batch ---
                    # Check if it's a PyTorch Tensor
                    if torch and isinstance(embeddings_raw, torch.Tensor):
                        logger.debug("Detected PyTorch Tensor batch, converting to list of lists via CPU NumPy array.")
                        if embeddings_raw.is_cuda:
                             embeddings_raw = embeddings_raw.cpu()
                        if hasattr(embeddings_raw, 'numpy'):
                             embeddings_raw = embeddings_raw.numpy()
                        else:
                             embeddings_raw = embeddings_raw.tolist() # Fallback

                    # Check if it's a NumPy array
                    if np and isinstance(embeddings_raw, np.ndarray):
                         logger.debug("Detected NumPy array batch, converting to list of lists.")
                         embeddings_list = embeddings_raw.tolist()
                    # Check if it's already a list of lists
                    elif isinstance(embeddings_raw, list) and embeddings_raw and isinstance(embeddings_raw[0], list):
                         logger.debug("Embedding batch is already a list of lists.")
                         embeddings_list = embeddings_raw
                    # Check if it's a list of Tensors/ndarrays (less common but possible)
                    elif isinstance(embeddings_raw, list) and embeddings_raw and hasattr(embeddings_raw[0], 'tolist'):
                         logger.debug("Detected list of Tensors/ndarrays, converting each to list.")
                         embeddings_list = [item.tolist() for item in embeddings_raw]
                    else:
                         logger.error(f"Unexpected batch embedding type received from sentence-transformer: {type(embeddings_raw)}")
                         return []
                    # --- END FIX 2 ---

                    # Final check: Ensure we have a list of lists of numbers
                    if not isinstance(embeddings_list, list) or \
                       (embeddings_list and not isinstance(embeddings_list[0], list)) or \
                       (embeddings_list and embeddings_list[0] and not isinstance(embeddings_list[0][0], (float, int))):
                        logger.error(f"Batch conversion resulted in unexpected type: Expected List[List[float]], got structure like {type(embeddings_list)} containing {type(embeddings_list[0]) if embeddings_list else 'N/A'} containing {type(embeddings_list[0][0]) if embeddings_list and embeddings_list[0] else 'N/A'}")
                        return []

                    logger.info(f"Finished generating {len(embeddings_list)} sentence-transformer embeddings.")
                    return embeddings_list

                except Exception as e:
                    logger.error(f"Failed to generate batch sentence-transformer embeddings: {e}", exc_info=True)
                    return []

            elif self.openai_client: # OpenAI case
                 if not self.openai_client: raise RuntimeError("OpenAI client not loaded.")
                 logger.info(f"Generating OpenAI embeddings for {len(texts)} texts...")
                 try:
                     # OpenAI API typically handles batching internally, send the list
                     response = self.openai_client.embeddings.create(
                         input=texts,
                         model=self.config.model_name
                     )
                     if response.data and len(response.data) == len(texts):
                         # OpenAI returns list of embedding objects, extract the List[float]
                         embeddings_list = [item.embedding for item in response.data]
                         logger.info(f"Finished generating {len(embeddings_list)} OpenAI embeddings.")
                         return embeddings_list
                     else:
                         logger.error(f"OpenAI embedding response mismatch or missing data. Expected {len(texts)}, got {len(response.data) if response.data else 0}.")
                         return []
                 except OpenAIError as e:
                     logger.error(f"OpenAI API error during batch embedding: {e}", exc_info=True)
                     return []
                 except Exception as e:
                     logger.error(f"Unexpected error during batch OpenAI embedding: {e}", exc_info=True)
                     return []
            else:
                raise RuntimeError("Embedding model/client is not loaded.")
