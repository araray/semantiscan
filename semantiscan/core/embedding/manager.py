from sentence_transformers import SentenceTransformer
from typing import List, Optional, Callable
import logging
import os
import time

# Import config models
from semantiscan.config.models import EmbeddingModelConfig

# --- Provider Client Imports ---
# OpenAI
try:
    from openai import OpenAI, OpenAIError, RateLimitError, BadRequestError # Added BadRequestError
except ImportError:
    OpenAI = None
    OpenAIError = None
    RateLimitError = None
    BadRequestError = None # Define as None if import fails
    logging.warning("OpenAI library not installed. OpenAI embeddings will not be available. Run 'pip install openai'")

# Ollama
try:
    import ollama
except ImportError:
    ollama = None
    logging.warning("Ollama library not installed. Ollama embeddings will not be available. Run 'pip install ollama'")

# Tiktoken (for OpenAI token counting)
try:
    import tiktoken
except ImportError:
    tiktoken = None
    # Warning logged in IngestionPipeline if needed for sub-chunking
    # Warning logged here if needed for OpenAI batching

# --- Helper Libraries ---
try:
    import numpy as np
except ImportError:
    np = None
    logging.warning("NumPy library not installed. Some embedding conversions might be less robust.")
try:
    import torch
except ImportError:
    torch = None
    logging.debug("PyTorch not installed, skipping explicit Tensor type check.")


logger = logging.getLogger(__name__)

# --- Constants ---
# Default batch size used ONLY if token counting isn't available/configured for OpenAI
DEFAULT_OPENAI_BATCH_SIZE_COUNT = 128
# Default token limit if not specified in config (conservative)
DEFAULT_OPENAI_MAX_TOKENS = 8000

class EmbeddingManager:
    """Manages loading and using embedding models (SentenceTransformers, OpenAI, Ollama)."""

    def __init__(self, config: EmbeddingModelConfig):
        self.config = config
        self.model: Optional[SentenceTransformer] = None
        self.openai_client: Optional[OpenAI] = None
        self.ollama_client: Optional[ollama.Client] = None
        self.tokenizer = None # For token counting (loaded if needed)
        self._load_model()
        # Tokenizer is now loaded on demand if needed by get_embeddings or get_token_estimator

    def _load_model(self):
        # (Load model logic remains the same)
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
            if OpenAI is None: raise RuntimeError("OpenAI provider selected, but 'openai' library is not installed.")
            api_key_env_var = self.config.api_key_env
            if not api_key_env_var: raise ValueError("OpenAI provider requires 'api_key_env' to be set in config.")
            api_key = os.getenv(api_key_env_var)
            if not api_key: raise ValueError(f"Environment variable '{api_key_env_var}' for OpenAI API key not found.")
            logger.info(f"Initializing OpenAI client for embedding model: '{model_name}'")
            try:
                # Increased default timeout slightly
                self.openai_client = OpenAI(api_key=api_key, timeout=60.0)
                logger.info(f"Successfully initialized OpenAI client.")
            except Exception as e:
                logger.error(f"Failed to initialize OpenAI client: {e}", exc_info=True)
                raise RuntimeError("Could not initialize OpenAI client") from e
        elif provider == "ollama":
            if ollama is None: raise RuntimeError("Ollama provider selected, but 'ollama' library is not installed.")
            base_url = self.config.base_url
            logger.info(f"Initializing Ollama client for embeddings: model='{model_name}', base_url='{base_url}'")
            try:
                self.ollama_client = ollama.Client(host=base_url)
                try:
                    # Use show method to check model availability
                    self.ollama_client.show(model_name)
                    logger.info(f"Ollama embedding model '{model_name}' found locally via client at {base_url}.")
                except ollama.ResponseError as e:
                     # Log specific error code and message if available
                     status_code = getattr(e, 'status_code', 'N/A')
                     error_message = getattr(e, 'error', str(e))
                     logger.warning(f"Ollama embedding model '{model_name}' not found or client error (URL: {base_url}, Status: {status_code}, Error: {error_message}). You may need to run 'ollama pull {model_name}'.")
                logger.info(f"Successfully initialized Ollama client for embeddings.")
            except Exception as e:
                logger.error(f"Failed to initialize Ollama client for embeddings: {e}", exc_info=True)
                raise RuntimeError(f"Could not initialize Ollama client for embeddings at {base_url}") from e
        else:
            logger.error(f"Unsupported embedding provider: {provider}")
            raise NotImplementedError(f"Provider '{provider}' not implemented yet.")

    def _load_tokenizer_if_needed(self):
        """Loads tokenizer on demand if not already loaded."""
        if self.tokenizer: return # Already loaded

        tokenizer_name = self.config.tokenizer_name # Check config
        provider = self.config.provider
        model_name = self.config.model_name

        # Currently, only load for OpenAI or if explicitly specified
        if provider == "openai" or tokenizer_name:
            if tiktoken is None:
                logger.warning("tiktoken not installed, cannot perform token estimation.")
                return
            try:
                resolved_tokenizer_name = tokenizer_name # Prioritize config
                if not resolved_tokenizer_name and provider == "openai":
                     # Try inference for OpenAI if not specified
                     try:
                         # This might raise KeyError, handled below
                         encoding = tiktoken.encoding_for_model(model_name)
                         self.tokenizer = encoding
                         logger.info(f"Loaded tiktoken tokenizer inferred for model: {model_name}")
                         return
                     except KeyError:
                         logger.warning(f"No specific tiktoken tokenizer found for model '{model_name}'. Trying 'cl100k_base'.")
                         resolved_tokenizer_name = "cl100k_base" # Fallback for OpenAI
                     except Exception as e:
                          logger.error(f"Error loading tiktoken tokenizer for model '{model_name}': {e}", exc_info=True)
                          resolved_tokenizer_name = "cl100k_base" # Fallback

                # If name specified or fell back to cl100k_base
                if resolved_tokenizer_name:
                    try:
                        self.tokenizer = tiktoken.get_encoding(resolved_tokenizer_name)
                        logger.info(f"Loaded tiktoken tokenizer: {resolved_tokenizer_name}")
                    except Exception as e:
                         logger.error(f"Failed to load specified tiktoken tokenizer '{resolved_tokenizer_name}': {e}", exc_info=True)
                         self.tokenizer = None # Ensure None on failure
                else:
                     # Should only happen if provider isn't OpenAI and no name specified
                     logger.debug(f"No tokenizer specified or needed for provider '{provider}'.")


            except Exception as e:
                logger.error(f"Failed to load tiktoken tokenizer: {e}", exc_info=True)
                self.tokenizer = None

    def get_token_estimator(self) -> Callable[[str], int]:
        """Returns a function to estimate tokens, loading tokenizer if needed."""
        self._load_tokenizer_if_needed() # Ensure tokenizer is loaded
        if self.tokenizer:
            # Return the function using the loaded tokenizer
            return lambda text: len(self.tokenizer.encode(text, disallowed_special=()))
        else:
            # Return fallback estimator
            logger.debug("Using fallback token estimator (char count / 4).")
            return lambda text: max(1, len(text) // 4) # Ensure at least 1


    def get_embedding(self, text: str) -> List[float]:
        # (Single embedding logic remains largely the same, relies on get_embeddings)
        embedding: List[float] = []
        if self.model: # SentenceTransformer
            try:
                embedding_raw = self.model.encode(text, convert_to_numpy=False)
                # --- Robust Conversion Logic ---
                if torch and isinstance(embedding_raw, torch.Tensor):
                    if embedding_raw.is_cuda: embedding_raw = embedding_raw.cpu()
                    if hasattr(embedding_raw, 'numpy'): embedding_raw = embedding_raw.numpy()
                    else: embedding_raw = embedding_raw.tolist() # Fallback for tensor without numpy method
                if np and isinstance(embedding_raw, np.ndarray):
                    embedding = embedding_raw.tolist()
                elif isinstance(embedding_raw, list):
                    embedding = embedding_raw
                # Handle cases where encode might return a list containing a single list
                elif isinstance(embedding_raw, list) and len(embedding_raw) == 1 and isinstance(embedding_raw[0], list):
                     embedding = embedding_raw[0]
                else:
                    logger.error(f"Unexpected embedding type received from sentence-transformer: {type(embedding_raw)}")
                    return []

                # Final type check
                if not isinstance(embedding, list) or (embedding and not isinstance(embedding[0], (float, int))):
                    logger.error(f"Conversion resulted in unexpected type: Expected List[float], got {type(embedding)} or list of {type(embedding[0]) if embedding else 'N/A'}")
                    return []
                # --- End Conversion Logic ---
                return embedding
            except Exception as e:
                logger.error(f"Failed to generate sentence-transformer embedding: {e}", exc_info=True)
                return []
        elif self.openai_client: # OpenAI
             try:
                 # NOTE: OpenAI recommends sending batches even for single items if possible
                 results = self.get_embeddings([text]) # Use batch method
                 return results[0] if results else []
             except Exception: return [] # Error logged in get_embeddings
        elif self.ollama_client: # Ollama
            try:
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
                # Log specific error code and message if available
                status_code = getattr(e, 'status_code', 'N/A')
                error_message = getattr(e, 'error', str(e))
                logger.error(f"Ollama API error during embedding generation (Status: {status_code}, Error: {error_message})", exc_info=False) # Don't need full traceback usually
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
            Handles batching based on token limits for providers like OpenAI.
            NOTE: Assumes input texts have already been filtered/sub-chunked by the pipeline
                  to fit within single-item token limits. This method focuses on batching API calls.
            """
            if not texts: return []
            all_embeddings: List[List[float]] = []

            # Filter out any potential None or empty strings before processing
            valid_texts = [text for text in texts if text and isinstance(text, str)]
            if len(valid_texts) != len(texts):
                logger.warning(f"Removed {len(texts) - len(valid_texts)} invalid (None or empty) entries from text list before embedding.")
            if not valid_texts:
                 logger.warning("No valid texts remaining after filtering for embedding.")
                 return []
            texts = valid_texts # Use the filtered list from now on

            if self.model: # SentenceTransformer case
                # (Logic remains the same - assumes SBERT handles internal limits/batching)
                if not self.model: raise RuntimeError("SentenceTransformer model not loaded.")
                logger.info(f"Generating sentence-transformer embeddings for {len(texts)} texts...")
                try:
                    embeddings_raw = self.model.encode(texts, show_progress_bar=False)
                    # --- Robust Conversion Logic (Batch) ---
                    if torch and isinstance(embeddings_raw, torch.Tensor):
                        if embeddings_raw.is_cuda: embeddings_raw = embeddings_raw.cpu()
                        if hasattr(embeddings_raw, 'numpy'): embeddings_raw = embeddings_raw.numpy()
                        else: embeddings_raw = embeddings_raw.tolist() # Fallback for tensor without numpy method
                    if np and isinstance(embeddings_raw, np.ndarray):
                         embeddings_list = embeddings_raw.tolist()
                    elif isinstance(embeddings_raw, list) and embeddings_raw and isinstance(embeddings_raw[0], list):
                         embeddings_list = embeddings_raw # Already List[List[float]] likely
                    elif isinstance(embeddings_raw, list) and embeddings_raw and hasattr(embeddings_raw[0], 'tolist'): # Handle list of tensors/arrays
                         embeddings_list = [item.tolist() for item in embeddings_raw]
                    else:
                         logger.error(f"Unexpected batch embedding type received from sentence-transformer: {type(embeddings_raw)}")
                         return []

                    # Final type check for batch
                    if not isinstance(embeddings_list, list) or \
                       (embeddings_list and not isinstance(embeddings_list[0], list)) or \
                       (embeddings_list and embeddings_list[0] and not isinstance(embeddings_list[0][0], (float, int))):
                        logger.error(f"Batch conversion resulted in unexpected type: Expected List[List[float]], got structure like {type(embeddings_list)} containing {type(embeddings_list[0]) if embeddings_list else 'N/A'} containing {type(embeddings_list[0][0]) if embeddings_list and embeddings_list[0] else 'N/A'}")
                        return []
                    # --- End Conversion Logic (Batch) ---
                    logger.info(f"Finished generating {len(embeddings_list)} sentence-transformer embeddings.")
                    return embeddings_list
                except Exception as e:
                    logger.error(f"Failed to generate batch sentence-transformer embeddings: {e}", exc_info=True)
                    return []

            elif self.openai_client: # OpenAI case - Implement token-aware batching for API calls
                 if not self.openai_client: raise RuntimeError("OpenAI client not loaded.")

                 # Load tokenizer only if needed for batching logic
                 self._load_tokenizer_if_needed()
                 # Use the token estimator function
                 token_estimator = self.get_token_estimator()
                 max_req_tokens = self.config.max_request_tokens or DEFAULT_OPENAI_MAX_TOKENS
                 # Use token limit only if we have a non-fallback estimator and a limit is set
                 use_token_limit = (self.tokenizer is not None) and max_req_tokens > 0

                 logger.info(f"Generating OpenAI embeddings for {len(texts)} texts.")
                 if use_token_limit:
                     logger.info(f"Using token-aware batching for API calls with limit: {max_req_tokens} tokens per request.")
                 else:
                     logger.info(f"Using count-based batching for API calls (size: {DEFAULT_OPENAI_BATCH_SIZE_COUNT}) - tiktoken unavailable/disabled or limit not set.")

                 current_batch_texts: List[str] = []
                 current_batch_tokens: int = 0

                 for idx, text in enumerate(texts):
                     # The check for single oversized chunks is now done in IngestionPipeline
                     # This loop focuses on batching for the API call

                     if use_token_limit:
                         try:
                             # *** FIX: Use the token estimator function ***
                             token_count = token_estimator(text)
                             # This should not happen if pipeline pre-filters, but check defensively
                             if token_count > max_req_tokens:
                                 logger.error(f"INTERNAL ERROR: Text index {idx} ('{text[:50]}...') ({token_count} tokens) exceeds max request limit ({max_req_tokens}) but should have been pre-filtered/sub-chunked. Skipping.")
                                 continue

                         except Exception as e:
                             logger.warning(f"Token estimation failed for text index {idx}, using count=1 for batching. Error: {e}")
                             token_count = 1 # Treat as 1 item if estimation fails

                         # Check if adding this text exceeds the token limit for the BATCH
                         if current_batch_texts and (current_batch_tokens + token_count > max_req_tokens):
                             logger.debug(f"Token limit ({max_req_tokens}) reached. Sending batch of {len(current_batch_texts)} texts ({current_batch_tokens} tokens).")
                             batch_embeddings = self._send_openai_batch(current_batch_texts)
                             if batch_embeddings: all_embeddings.extend(batch_embeddings)
                             else: logger.warning(f"Failed to process OpenAI batch ending before text index {idx}")
                             # Start new batch
                             current_batch_texts = [text]
                             current_batch_tokens = token_count
                         else:
                             # Add to current batch
                             current_batch_texts.append(text)
                             current_batch_tokens += token_count
                     else:
                         # Fallback: Batch by count
                         if len(current_batch_texts) >= DEFAULT_OPENAI_BATCH_SIZE_COUNT:
                             logger.debug(f"Count limit ({DEFAULT_OPENAI_BATCH_SIZE_COUNT}) reached. Sending batch.")
                             batch_embeddings = self._send_openai_batch(current_batch_texts)
                             if batch_embeddings: all_embeddings.extend(batch_embeddings)
                             else: logger.warning(f"Failed to process OpenAI batch ending before text index {idx}")
                             current_batch_texts = [text] # Start new batch
                         else:
                             current_batch_texts.append(text)

                 # Send any remaining texts in the last batch
                 if current_batch_texts:
                     logger.debug(f"Sending final batch of {len(current_batch_texts)} texts ({current_batch_tokens if use_token_limit else 'N/A'} tokens).")
                     batch_embeddings = self._send_openai_batch(current_batch_texts)
                     if batch_embeddings: all_embeddings.extend(batch_embeddings)
                     else: logger.warning("Failed to process final OpenAI batch.")

                 logger.info(f"Finished generating {len(all_embeddings)} OpenAI embeddings for {len(texts)} texts.")
                 return all_embeddings


            elif self.ollama_client: # Ollama batch case (looping)
                 # (Logic remains the same - Ollama processes one by one)
                 if not self.ollama_client: raise RuntimeError("Ollama client not loaded.")
                 logger.info(f"Generating Ollama embeddings for {len(texts)} texts (using loop)...")
                 embeddings_list = []
                 try:
                     for i, text in enumerate(texts):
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
                     # Log specific error code and message if available
                     status_code = getattr(e, 'status_code', 'N/A')
                     error_message = getattr(e, 'error', str(e))
                     logger.error(f"Ollama API error during batch embedding generation (Status: {status_code}, Error: {error_message})", exc_info=False)
                     return []
                 except Exception as e:
                     logger.error(f"Unexpected error during Ollama batch embedding generation: {e}", exc_info=True)
                     return []

            else:
                raise RuntimeError("Embedding model/client is not loaded.")

    def _send_openai_batch(self, batch_texts: List[str]) -> Optional[List[List[float]]]:
        """Helper function to send a single batch to OpenAI with retries."""
        # *** FIX: Add validation for batch_texts ***
        if not self.openai_client:
            logger.error("OpenAI client not available for sending batch.")
            return None
        if not batch_texts:
            logger.warning("Attempted to send an empty batch to OpenAI. Skipping.")
            return None
        # Ensure all items are non-empty strings
        valid_batch = [text for text in batch_texts if isinstance(text, str) and text]
        if not valid_batch:
             logger.error("Batch contains no valid, non-empty strings after filtering. Cannot send to OpenAI.")
             return None
        if len(valid_batch) != len(batch_texts):
             logger.warning(f"Removed {len(batch_texts) - len(valid_batch)} invalid entries from OpenAI batch before sending.")
        # *** End FIX ***

        max_retries = 3
        retry_delay = 5 # seconds
        for attempt in range(max_retries):
            try:
                logger.debug(f"Sending batch of {len(valid_batch)} texts to OpenAI embeddings API (attempt {attempt+1}).")
                # Use the validated batch
                response = self.openai_client.embeddings.create(input=valid_batch, model=self.config.model_name)
                if response.data and len(response.data) == len(valid_batch):
                    batch_embeddings = [item.embedding for item in response.data]
                    logger.debug(f"Successfully processed batch, got {len(batch_embeddings)} embeddings.")
                    return batch_embeddings
                else:
                    logger.error(f"OpenAI embedding response mismatch/missing data. Expected {len(valid_batch)}, got {len(response.data) if response.data else 0}.")
                    return None # Critical mismatch
            except RateLimitError as rle:
                logger.warning(f"OpenAI rate limit encountered (attempt {attempt + 1}/{max_retries}). Retrying in {retry_delay}s... Error: {rle}")
                if attempt + 1 == max_retries:
                    logger.error("Max retries reached for OpenAI rate limit.")
                    return None
                time.sleep(retry_delay)
                retry_delay *= 2 # Exponential backoff
            except BadRequestError as bre: # Specific handling for 400 errors
                 # Log the detailed error message from OpenAI if available
                 error_details = bre.body.get('error', {}) if bre.body else {}
                 message = error_details.get('message', str(bre))
                 logger.error(f"OpenAI API Bad Request (400) during batch send: {message}", exc_info=False) # No need for full traceback here
                 logger.error(f"Failed batch content preview (first item): '{valid_batch[0][:100]}...'")
                 return None # Do not retry on 400 errors usually
            except OpenAIError as oai_err:
                 # Catch other OpenAI specific errors (network, auth, etc.)
                 if hasattr(oai_err, 'code') and oai_err.code == 'context_length_exceeded':
                      logger.error(f"OpenAI context length error hit *despite* batching attempt: {oai_err}. Batch size: {len(valid_batch)}", exc_info=True)
                 else:
                      logger.error(f"OpenAI API error during batch send: {oai_err}", exc_info=True)
                 # Decide whether to retry based on error type? For now, fail the batch.
                 return None
            except Exception as batch_e:
                # Catch unexpected errors (e.g., network issues not caught by OpenAIError)
                logger.error(f"Unexpected error during OpenAI batch send: {batch_e}", exc_info=True)
                # Maybe retry once for transient unexpected errors? For now, fail the batch.
                return None
        # If loop finishes without returning, it means all retries failed
        logger.error(f"Failed to send OpenAI batch after {max_retries} attempts.")
        return None
