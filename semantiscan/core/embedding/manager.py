from sentence_transformers import SentenceTransformer
from typing import List, Optional
import logging
import os
import time # Import time for potential delays

# Import config models
from semantiscan.config.models import EmbeddingModelConfig

# --- Provider Client Imports ---
# OpenAI
try:
    from openai import OpenAI, OpenAIError, RateLimitError
except ImportError:
    OpenAI = None
    OpenAIError = None
    RateLimitError = None # Add RateLimitError
    logging.warning("OpenAI library not installed. OpenAI embeddings will not be available. Run 'pip install openai'")

# Ollama (Added)
try:
    import ollama
except ImportError:
    ollama = None
    logging.warning("Ollama library not installed. Ollama embeddings will not be available. Run 'pip install ollama'")

# --- Helper Libraries ---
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

# --- Constants ---
# Define a reasonable batch size for OpenAI embedding requests
# This might need tuning based on typical chunk size and observed token counts
# ADA-002 has a limit of 8191 tokens per request. If chunks are ~500 tokens, ~16 chunks fit.
# Let's choose a conservative value.
OPENAI_EMBEDDING_BATCH_SIZE = 128 # Number of text strings per API call

class EmbeddingManager:
    """Manages loading and using embedding models (SentenceTransformers, OpenAI, Ollama)."""

    def __init__(self, config: EmbeddingModelConfig):
        """
        Initializes the EmbeddingManager with a specific model configuration.

        Args:
            config: The configuration for the embedding model to load.
        """
        self.config = config
        self.model: Optional[SentenceTransformer] = None
        self.openai_client: Optional[OpenAI] = None
        self.ollama_client: Optional[ollama.Client] = None # Added Ollama client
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
                # Consider adding timeout configuration
                self.openai_client = OpenAI(api_key=api_key, timeout=30.0)
                logger.info(f"Successfully initialized OpenAI client.")
            except Exception as e:
                logger.error(f"Failed to initialize OpenAI client: {e}", exc_info=True)
                raise RuntimeError("Could not initialize OpenAI client") from e

        elif provider == "ollama": # Added Ollama provider handling
            if ollama is None:
                raise RuntimeError("Ollama provider selected, but 'ollama' library is not installed.")
            base_url = self.config.base_url
            logger.info(f"Initializing Ollama client for embeddings: model='{model_name}', base_url='{base_url}'")
            try:
                self.ollama_client = ollama.Client(host=base_url)
                # Verify connection and model existence (optional but recommended)
                try:
                    self.ollama_client.show(model_name)
                    logger.info(f"Ollama embedding model '{model_name}' found locally via client at {base_url}.")
                except ollama.ResponseError as e:
                     logger.warning(f"Ollama embedding model '{model_name}' not found or client error (URL: {base_url}, Error: {e}). You may need to run 'ollama pull {model_name}'.")
                     # Decide if this is fatal or just a warning
                     # raise RuntimeError(f"Ollama embedding model '{model_name}' not found.") from e
                logger.info(f"Successfully initialized Ollama client for embeddings.")
            except Exception as e:
                logger.error(f"Failed to initialize Ollama client for embeddings: {e}", exc_info=True)
                raise RuntimeError(f"Could not initialize Ollama client for embeddings at {base_url}") from e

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
                embedding_raw = self.model.encode(text, convert_to_numpy=False)
                # Robust conversion logic
                if torch and isinstance(embedding_raw, torch.Tensor):
                    logger.debug("Detected PyTorch Tensor, converting to list via CPU NumPy array.")
                    if embedding_raw.is_cuda: embedding_raw = embedding_raw.cpu()
                    if hasattr(embedding_raw, 'numpy'): embedding_raw = embedding_raw.numpy()
                    else: embedding_raw = embedding_raw.tolist()

                if np and isinstance(embedding_raw, np.ndarray):
                    logger.debug("Detected NumPy array, converting to list.")
                    embedding = embedding_raw.tolist()
                elif isinstance(embedding_raw, list):
                    logger.debug("Embedding is already a list.")
                    embedding = embedding_raw
                elif isinstance(embedding_raw, list) and embedding_raw and isinstance(embedding_raw[0], list):
                     logger.warning("Received list of lists for single text embedding, using first element.")
                     embedding = embedding_raw[0]
                else:
                    logger.error(f"Unexpected embedding type received from sentence-transformer: {type(embedding_raw)}")
                    return []

                if not isinstance(embedding, list) or (embedding and not isinstance(embedding[0], (float, int))):
                    logger.error(f"Conversion resulted in unexpected type: Expected List[float], got {type(embedding)} or list of {type(embedding[0]) if embedding else 'N/A'}")
                    return []
                return embedding
            except Exception as e:
                logger.error(f"Failed to generate sentence-transformer embedding: {e}", exc_info=True)
                return []

        elif self.openai_client: # OpenAI case
             try:
                 # Use get_embeddings for consistency, even for a single item
                 results = self.get_embeddings([text])
                 return results[0] if results else []
             except Exception as e:
                 # Error logging is handled within get_embeddings
                 return []

        elif self.ollama_client: # Ollama case
            try:
                logger.debug(f"Generating Ollama embedding for text using model {self.config.model_name}")
                response = self.ollama_client.embeddings(model=self.config.model_name, prompt=text)
                if response and 'embedding' in response and isinstance(response['embedding'], list):
                    embedding = response['embedding']
                    if embedding and not isinstance(embedding[0], (float, int)):
                         logger.error(f"Ollama embedding unexpected type: Expected List[float], got list of {type(embedding[0])}")
                         return []
                    return embedding
                else:
                    logger.error(f"Ollama embedding response missing data or incorrect type. Response: {response}")
                    return []
            except ollama.ResponseError as e:
                logger.error(f"Ollama API error during embedding generation: {e.error}", exc_info=True)
                return []
            except Exception as e:
                logger.error(f"Unexpected error during Ollama embedding generation: {e}", exc_info=True)
                return []

        else:
            logger.error("Embedding model/client is not loaded.")
            return []


    def get_embeddings(self, texts: List[str]) -> List[List[float]]:
            """
            Generates embeddings for a list of texts in batch, ensuring output is List[List[float]].
            Handles batching for providers like OpenAI that have token limits per request.
            """
            if not texts:
                return []

            embeddings_list: List[List[float]] = []

            if self.model: # SentenceTransformer case (usually handles large batches internally)
                if not self.model: raise RuntimeError("SentenceTransformer model not loaded.")
                logger.info(f"Generating sentence-transformer embeddings for {len(texts)} texts...")
                try:
                    embeddings_raw = self.model.encode(texts, show_progress_bar=False)
                    # Robust batch conversion logic
                    if torch and isinstance(embeddings_raw, torch.Tensor):
                        logger.debug("Detected PyTorch Tensor batch, converting to list of lists via CPU NumPy array.")
                        if embeddings_raw.is_cuda: embeddings_raw = embeddings_raw.cpu()
                        if hasattr(embeddings_raw, 'numpy'): embeddings_raw = embeddings_raw.numpy()
                        else: embeddings_raw = embeddings_raw.tolist()

                    if np and isinstance(embeddings_raw, np.ndarray):
                         logger.debug("Detected NumPy array batch, converting to list of lists.")
                         embeddings_list = embeddings_raw.tolist()
                    elif isinstance(embeddings_raw, list) and embeddings_raw and isinstance(embeddings_raw[0], list):
                         logger.debug("Embedding batch is already a list of lists.")
                         embeddings_list = embeddings_raw
                    elif isinstance(embeddings_raw, list) and embeddings_raw and hasattr(embeddings_raw[0], 'tolist'):
                         logger.debug("Detected list of Tensors/ndarrays, converting each to list.")
                         embeddings_list = [item.tolist() for item in embeddings_raw]
                    else:
                         logger.error(f"Unexpected batch embedding type received from sentence-transformer: {type(embeddings_raw)}")
                         return []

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

            elif self.openai_client: # OpenAI case - Needs explicit batching
                 if not self.openai_client: raise RuntimeError("OpenAI client not loaded.")
                 logger.info(f"Generating OpenAI embeddings for {len(texts)} texts (batch size: {OPENAI_EMBEDDING_BATCH_SIZE})...")
                 all_embeddings: List[List[float]] = []
                 try:
                     # Iterate through the texts in batches
                     for i in range(0, len(texts), OPENAI_EMBEDDING_BATCH_SIZE):
                         batch_texts = texts[i : i + OPENAI_EMBEDDING_BATCH_SIZE]
                         if not batch_texts: continue # Skip empty batch

                         logger.debug(f"Processing OpenAI embedding batch {i // OPENAI_EMBEDDING_BATCH_SIZE + 1} ({len(batch_texts)} texts)")

                         # --- Add retry logic for potential rate limits ---
                         max_retries = 3
                         retry_delay = 5 # seconds
                         for attempt in range(max_retries):
                             try:
                                 response = self.openai_client.embeddings.create(
                                     input=batch_texts,
                                     model=self.config.model_name
                                 )
                                 if response.data and len(response.data) == len(batch_texts):
                                     batch_embeddings = [item.embedding for item in response.data]
                                     all_embeddings.extend(batch_embeddings)
                                     logger.debug(f"Successfully processed batch, got {len(batch_embeddings)} embeddings.")
                                     break # Success, exit retry loop
                                 else:
                                     # This case indicates an API issue or unexpected response format
                                     logger.error(f"OpenAI embedding response mismatch or missing data in batch starting at index {i}. Expected {len(batch_texts)}, got {len(response.data) if response.data else 0}.")
                                     # Decide whether to break or continue with next batch
                                     break # Break retry loop on unexpected response

                             except RateLimitError as rle:
                                 logger.warning(f"OpenAI rate limit encountered (attempt {attempt + 1}/{max_retries}). Retrying in {retry_delay}s... Error: {rle}")
                                 if attempt + 1 == max_retries:
                                     logger.error("Max retries reached for OpenAI rate limit.")
                                     raise # Re-raise the last RateLimitError
                                 time.sleep(retry_delay)
                                 retry_delay *= 2 # Exponential backoff
                             except OpenAIError as oai_err:
                                 # Handle other OpenAI specific errors (e.g., auth, server errors)
                                 logger.error(f"OpenAI API error during batch embedding (index {i}): {oai_err}", exc_info=True)
                                 # Decide whether to stop or continue - stopping is safer
                                 raise # Re-raise the error to stop the process
                             except Exception as batch_e:
                                 # Handle unexpected errors during the batch call
                                 logger.error(f"Unexpected error during OpenAI batch embedding (index {i}): {batch_e}", exc_info=True)
                                 raise # Re-raise the error

                         # Optional: Add a small delay between batches even if no rate limit error occurred
                         # time.sleep(0.1)

                     logger.info(f"Finished generating {len(all_embeddings)} OpenAI embeddings for {len(texts)} texts.")
                     return all_embeddings

                 except Exception as e:
                     # Catch errors raised from the retry loop or other parts
                     logger.error(f"Failed during OpenAI batch embedding process: {e}", exc_info=True)
                     # Return whatever was collected so far, or empty list
                     return all_embeddings # Might be partially filled

            elif self.ollama_client: # Ollama batch case (looping)
                 if not self.ollama_client: raise RuntimeError("Ollama client not loaded.")
                 logger.info(f"Generating Ollama embeddings for {len(texts)} texts (using loop)...")
                 embeddings_list = []
                 try:
                     for i, text in enumerate(texts):
                         # if i > 0 and i % 10 == 0: time.sleep(0.1) # Optional delay
                         response = self.ollama_client.embeddings(model=self.config.model_name, prompt=text)
                         if response and 'embedding' in response and isinstance(response['embedding'], list):
                             embedding = response['embedding']
                             if embedding and not isinstance(embedding[0], (float, int)):
                                 logger.error(f"Ollama embedding unexpected type for text {i}: Expected List[float], got list of {type(embedding[0])}")
                                 continue
                             embeddings_list.append(embedding)
                         else:
                             logger.error(f"Ollama embedding response missing data or incorrect type for text {i}. Response: {response}")
                             continue
                     logger.info(f"Finished generating {len(embeddings_list)} Ollama embeddings (requested {len(texts)}).")
                     return embeddings_list
                 except ollama.ResponseError as e:
                     logger.error(f"Ollama API error during batch embedding generation: {e.error}", exc_info=True)
                     return []
                 except Exception as e:
                     logger.error(f"Unexpected error during Ollama batch embedding generation: {e}", exc_info=True)
                     return []

            else:
                raise RuntimeError("Embedding model/client is not loaded.")
