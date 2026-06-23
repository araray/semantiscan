# semantiscan/core/embedding/manager.py
"""
Embedding Manager for local and remote embedding generation.

NOTE: This module is DEPRECATED for new code. Use semantiscan.adapters.embedding instead.
The adapters provide a cleaner interface with llmcore integration support.

This module requires optional dependencies:
- sentence-transformers (for local models)
- openai (for OpenAI embeddings)
- ollama (for Ollama embeddings)

Install with: pip install semantiscan[standalone]
"""

from __future__ import annotations

import logging
import os
import time
from collections.abc import Callable

from llmcore.tokens import EstimateCounter

# Import config models (at package level, not config/models)
from semantiscan.config_models import EmbeddingModelConfig

# --- Heavy Dependency: sentence-transformers ---
# Made conditional to support lightweight installation
try:
    from sentence_transformers import SentenceTransformer

    SENTENCE_TRANSFORMERS_AVAILABLE = True
except ImportError:
    SentenceTransformer = None  # type: ignore
    SENTENCE_TRANSFORMERS_AVAILABLE = False
    logging.debug(
        "sentence-transformers not installed. Local embedding models will not be available. "
        "Install with: pip install sentence-transformers"
    )

# --- Provider Client Imports ---
# OpenAI
try:
    from openai import BadRequestError, OpenAI, OpenAIError, RateLimitError
except ImportError:
    OpenAI = None
    OpenAIError = None
    RateLimitError = None
    BadRequestError = None
    logging.warning(
        "OpenAI library not installed. OpenAI embeddings will not be available. Run 'pip install openai'"
    )

# Ollama
try:
    import ollama
except ImportError:
    ollama = None
    logging.warning(
        "Ollama library not installed. Ollama embeddings will not be available. Run 'pip install ollama'"
    )

# Tiktoken (for OpenAI token counting)
try:
    import tiktoken
except ImportError:
    tiktoken = None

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

# --- Rich Progress Import ---
try:
    from rich.progress import Progress, TaskID
except ImportError:
    Progress = None
    TaskID = None

logger = logging.getLogger(__name__)
_estimate_counter = EstimateCounter()

# --- Constants ---
DEFAULT_OPENAI_BATCH_SIZE_COUNT = 128
DEFAULT_OPENAI_MAX_TOKENS = 8000

# Providers with working implementations in this module.
# Others (google, cohere, mistral, etc.) should be routed through
# the llmcore adapter embedding path instead.
SUPPORTED_PROVIDERS = frozenset({"sentence-transformers", "openai", "ollama"})


class EmbeddingManager:
    """Manages loading and using embedding models (SentenceTransformers, OpenAI, Ollama)."""

    def __init__(self, config: EmbeddingModelConfig):
        self.config = config
        self.model: SentenceTransformer | None = None
        self.openai_client: OpenAI | None = None
        self.ollama_client: ollama.Client | None = None
        self.tokenizer = None  # For token counting (loaded if needed)
        self._load_model()

    async def warm_up(self) -> None:
        """Compatibility warm-up hook.

        This manager currently loads its resources during construction, so the
        hook is intentionally a no-op. It gives config-driven adapters the same
        lifecycle surface as llmcore-backed embedders.
        """
        return None

    def _load_model(self):
        # (Load model logic remains the same)
        provider = self.config.provider
        model_name = self.config.model_name

        if provider == "sentence-transformers":
            if not SENTENCE_TRANSFORMERS_AVAILABLE:
                raise RuntimeError(
                    "sentence-transformers provider selected, but 'sentence-transformers' library is not installed. "
                    "Install with: pip install sentence-transformers"
                )
            device = self.config.device
            logger.info(f"Loading sentence-transformer model: '{model_name}' on device: '{device}'")
            try:
                self.model = SentenceTransformer(model_name_or_path=model_name, device=device)
                logger.info(f"Successfully loaded sentence-transformer model '{model_name}'.")
            except Exception as e:
                logger.error(
                    f"Failed to load sentence-transformer model '{model_name}': {e}", exc_info=True
                )
                raise RuntimeError(f"Could not load embedding model: {model_name}") from e
        elif provider == "openai":
            if OpenAI is None:
                raise RuntimeError(
                    "OpenAI provider selected, but 'openai' library is not installed."
                )
            api_key_env_var = self.config.api_key_env
            if not api_key_env_var:
                raise ValueError("OpenAI provider requires 'api_key_env' to be set in config.")
            api_key = os.getenv(api_key_env_var)
            if not api_key:
                raise ValueError(
                    f"Environment variable '{api_key_env_var}' for OpenAI API key not found."
                )
            logger.info(f"Initializing OpenAI client for embedding model: '{model_name}'")
            try:
                self.openai_client = OpenAI(api_key=api_key, timeout=60.0)
                logger.info("Successfully initialized OpenAI client.")
            except Exception as e:
                logger.error(f"Failed to initialize OpenAI client: {e}", exc_info=True)
                raise RuntimeError("Could not initialize OpenAI client") from e
        elif provider == "ollama":
            if ollama is None:
                raise RuntimeError(
                    "Ollama provider selected, but 'ollama' library is not installed."
                )
            base_url = self.config.base_url
            logger.info(
                f"Initializing Ollama client for embeddings: model='{model_name}', base_url='{base_url}'"
            )
            try:
                self.ollama_client = ollama.Client(host=base_url)
                try:
                    self.ollama_client.show(model_name)
                    logger.info(
                        f"Ollama embedding model '{model_name}' found locally via client at {base_url}."
                    )
                except ollama.ResponseError as e:
                    status_code = getattr(e, "status_code", "N/A")
                    error_message = getattr(e, "error", str(e))
                    logger.warning(
                        f"Ollama embedding model '{model_name}' not found or client error (URL: {base_url}, Status: {status_code}, Error: {error_message}). You may need to run 'ollama pull {model_name}'."
                    )
                logger.info("Successfully initialized Ollama client for embeddings.")
            except Exception as e:
                logger.error(
                    f"Failed to initialize Ollama client for embeddings: {e}", exc_info=True
                )
                raise RuntimeError(
                    f"Could not initialize Ollama client for embeddings at {base_url}"
                ) from e
        else:
            logger.error(f"Unsupported embedding provider: {provider}")
            raise ValueError(
                f"Embedding provider '{provider}' is not supported by "
                f"EmbeddingManager (standalone mode).  "
                f"Supported providers: {sorted(SUPPORTED_PROVIDERS)}.  "
                f"For providers like 'google', 'cohere', or 'mistral', "
                f"use the llmcore adapter embedding path instead "
                f"(semantiscan.adapters.embedding)."
            )

    def _load_tokenizer_if_needed(self):
        """Loads tokenizer on demand if not already loaded."""
        # (Logic unchanged)
        if self.tokenizer:
            return

        tokenizer_name = self.config.tokenizer_name
        provider = self.config.provider
        model_name = self.config.model_name

        if provider == "openai" or tokenizer_name:
            if tiktoken is None:
                logger.warning("tiktoken not installed, cannot perform token estimation.")
                return
            try:
                resolved_tokenizer_name = tokenizer_name
                if not resolved_tokenizer_name and provider == "openai":
                    try:
                        encoding = tiktoken.encoding_for_model(model_name)
                        self.tokenizer = encoding
                        logger.info(f"Loaded tiktoken tokenizer inferred for model: {model_name}")
                        return
                    except KeyError:
                        logger.warning(
                            f"No specific tiktoken tokenizer found for model '{model_name}'. Trying 'cl100k_base'."
                        )
                        resolved_tokenizer_name = "cl100k_base"
                    except Exception as e:
                        logger.error(
                            f"Error loading tiktoken tokenizer for model '{model_name}': {e}",
                            exc_info=True,
                        )
                        resolved_tokenizer_name = "cl100k_base"

                if resolved_tokenizer_name:
                    try:
                        self.tokenizer = tiktoken.get_encoding(resolved_tokenizer_name)
                        logger.info(f"Loaded tiktoken tokenizer: {resolved_tokenizer_name}")
                    except Exception as e:
                        logger.error(
                            f"Failed to load specified tiktoken tokenizer '{resolved_tokenizer_name}': {e}",
                            exc_info=True,
                        )
                        self.tokenizer = None
                else:
                    logger.debug(f"No tokenizer specified or needed for provider '{provider}'.")

            except Exception as e:
                logger.error(f"Failed to load tiktoken tokenizer: {e}", exc_info=True)
                self.tokenizer = None

    def get_token_estimator(self) -> Callable[[str], int]:
        """Returns a function to estimate tokens, loading tokenizer if needed."""
        # (Logic unchanged)
        self._load_tokenizer_if_needed()
        if self.tokenizer:
            return lambda text: len(self.tokenizer.encode(text, disallowed_special=()))
        else:
            logger.debug("Using LLMCore fallback token estimator.")
            return _estimate_counter.count

    def get_embedding(self, text: str) -> list[float]:
        """
        Generates an embedding for a single text string (typically a query).
        Applies query_prefix if configured.
        """
        # (Logic largely unchanged, but ensure robust conversion)
        embedding: list[float] = []
        processed_text = text

        if self.config.uses_doc_query_prefixes and self.config.query_prefix:
            processed_text = self.config.query_prefix + text
            logger.debug(f"Applied query prefix. Text: '{processed_text[:100]}...'")

        if self.model:  # SentenceTransformer
            try:
                embedding_raw = self.model.encode(processed_text, convert_to_numpy=False)
                # Robust Conversion Logic
                if torch and isinstance(embedding_raw, torch.Tensor):
                    if embedding_raw.is_cuda:
                        embedding_raw = embedding_raw.cpu()
                    embedding_raw = (
                        embedding_raw.numpy()
                        if hasattr(embedding_raw, "numpy")
                        else embedding_raw.tolist()
                    )
                if np and isinstance(embedding_raw, np.ndarray):
                    embedding = embedding_raw.tolist()
                elif isinstance(embedding_raw, list):
                    embedding = embedding_raw
                else:
                    logger.error(
                        f"Unexpected embedding type from sentence-transformer: {type(embedding_raw)}"
                    )
                    return []
                # Final type check
                if not isinstance(embedding, list) or (
                    embedding and not isinstance(embedding[0], (float, int))
                ):
                    logger.error(
                        f"Conversion error: Expected List[float], got {type(embedding)} or list of {type(embedding[0]) if embedding else 'N/A'}"
                    )
                    return []
                return embedding
            except Exception as e:
                logger.error(
                    f"Failed to generate sentence-transformer embedding: {e}", exc_info=True
                )
                return []
        elif self.openai_client:  # OpenAI
            try:
                results = self.get_embeddings([processed_text])  # Use batch method even for one
                return results[0] if results else []
            except Exception:
                return []  # Error logged in get_embeddings
        elif self.ollama_client:  # Ollama
            try:
                response = self.ollama_client.embeddings(
                    model=self.config.model_name, prompt=processed_text
                )
                if response and "embedding" in response and isinstance(response["embedding"], list):
                    embedding = response["embedding"]
                    if embedding and not isinstance(embedding[0], (float, int)):
                        logger.error(
                            f"Ollama embedding unexpected type: Expected List[float], got list of {type(embedding[0])}"
                        )
                        return []
                    return embedding
                else:
                    logger.error(
                        f"Ollama embedding response missing data or incorrect type. Response: {response}"
                    )
                    return []
            except ollama.ResponseError as e:
                status_code = getattr(e, "status_code", "N/A")
                error_message = getattr(e, "error", str(e))
                logger.error(
                    f"Ollama API error during embedding generation (Status: {status_code}, Error: {error_message})",
                    exc_info=False,
                )
                return []
            except Exception as e:
                logger.error(
                    f"Unexpected error during Ollama embedding generation: {e}", exc_info=True
                )
                return []
        else:
            logger.error("Embedding model/client is not loaded.")
            return []

    # --- Updated Method Signature ---
    def get_embeddings(
        self,
        texts: list[str],
        progress_context: Progress | None = None,
        task_id: TaskID | None = None,
    ) -> list[list[float]]:
        """
        Generates embeddings for a list of texts in batch (typically documents/chunks).
        Applies document_prefix if configured.
        Ensures output is List[List[float]].
        Handles batching based on token limits for providers like OpenAI.
        Updates progress bar if context and task_id are provided (mainly for Ollama loop).
        """
        if not texts:
            return []
        all_embeddings: list[list[float]] = []

        valid_texts = [text for text in texts if text and isinstance(text, str)]
        if len(valid_texts) != len(texts):
            logger.warning(
                f"Removed {len(texts) - len(valid_texts)} invalid (None or empty) entries from text list before embedding."
            )
        if not valid_texts:
            logger.warning("No valid texts remaining after filtering for embedding.")
            return []
        texts_to_process = valid_texts

        if self.config.uses_doc_query_prefixes and self.config.document_prefix:
            logger.debug(f"Applying document prefix to {len(texts_to_process)} texts.")
            texts_to_process = [self.config.document_prefix + text for text in texts_to_process]

        # --- SentenceTransformer (No progress update needed here, handled by library/pipeline) ---
        if self.model:
            if not self.model:
                raise RuntimeError("SentenceTransformer model not loaded.")
            logger.info(
                f"Generating sentence-transformer embeddings for {len(texts_to_process)} texts..."
            )
            try:
                embeddings_raw = self.model.encode(texts_to_process, show_progress_bar=False)
                # Robust Conversion Logic (Batch - remains the same)
                if torch and isinstance(embeddings_raw, torch.Tensor):
                    if embeddings_raw.is_cuda:
                        embeddings_raw = embeddings_raw.cpu()
                    embeddings_raw = (
                        embeddings_raw.numpy()
                        if hasattr(embeddings_raw, "numpy")
                        else embeddings_raw.tolist()
                    )
                if np and isinstance(embeddings_raw, np.ndarray):
                    embeddings_list = embeddings_raw.tolist()
                elif (
                    isinstance(embeddings_raw, list)
                    and embeddings_raw
                    and isinstance(embeddings_raw[0], list)
                ):
                    embeddings_list = embeddings_raw
                elif (
                    isinstance(embeddings_raw, list)
                    and embeddings_raw
                    and hasattr(embeddings_raw[0], "tolist")
                ):  # Handle list of tensors
                    embeddings_list = [item.tolist() for item in embeddings_raw]
                else:
                    logger.error(
                        f"Unexpected batch embedding type from sentence-transformer: {type(embeddings_raw)}"
                    )
                    return []
                # Final type check
                if (
                    not isinstance(embeddings_list, list)
                    or (embeddings_list and not isinstance(embeddings_list[0], list))
                    or (
                        embeddings_list
                        and embeddings_list[0]
                        and not isinstance(embeddings_list[0][0], (float, int))
                    )
                ):
                    logger.error(
                        f"Batch conversion error: Expected List[List[float]], got structure like {type(embeddings_list)} containing {type(embeddings_list[0]) if embeddings_list else 'N/A'} containing {type(embeddings_list[0][0]) if embeddings_list and embeddings_list[0] else 'N/A'}"
                    )
                    return []
                logger.info(
                    f"Finished generating {len(embeddings_list)} sentence-transformer embeddings."
                )
                return embeddings_list
            except Exception as e:
                logger.error(
                    f"Failed to generate batch sentence-transformer embeddings: {e}", exc_info=True
                )
                return []

        # --- OpenAI (No progress update needed here, handled by batching) ---
        elif self.openai_client:
            if not self.openai_client:
                raise RuntimeError("OpenAI client not loaded.")
            self._load_tokenizer_if_needed()
            token_estimator = self.get_token_estimator()
            max_req_tokens = self.config.max_request_tokens or DEFAULT_OPENAI_MAX_TOKENS
            use_token_limit = (self.tokenizer is not None) and max_req_tokens > 0

            logger.info(f"Generating OpenAI embeddings for {len(texts_to_process)} texts.")
            if use_token_limit:
                logger.info(
                    f"Using token-aware batching for API calls with limit: {max_req_tokens} tokens per request."
                )
            else:
                logger.info(
                    f"Using count-based batching for API calls (size: {DEFAULT_OPENAI_BATCH_SIZE_COUNT}) - tiktoken unavailable/disabled or limit not set."
                )

            current_batch_texts: list[str] = []
            current_batch_tokens: int = 0

            for idx, text in enumerate(texts_to_process):
                if use_token_limit:
                    try:
                        token_count = token_estimator(text)
                        if token_count > max_req_tokens:
                            logger.error(
                                f"INTERNAL ERROR: Text index {idx} ('{text[:50]}...') ({token_count} tokens) exceeds max request limit ({max_req_tokens}) but should have been pre-filtered/sub-chunked. Skipping."
                            )
                            continue
                    except Exception as e:
                        logger.warning(
                            f"Token estimation failed for text index {idx}, using count=1 for batching. Error: {e}"
                        )
                        token_count = 1

                    if current_batch_texts and (
                        current_batch_tokens + token_count > max_req_tokens
                    ):
                        logger.debug(
                            f"Token limit ({max_req_tokens}) reached. Sending batch of {len(current_batch_texts)} texts ({current_batch_tokens} tokens)."
                        )
                        batch_embeddings = self._send_openai_batch(current_batch_texts)
                        if batch_embeddings:
                            all_embeddings.extend(batch_embeddings)
                        else:
                            logger.warning(
                                f"Failed to process OpenAI batch ending before text index {idx}"
                            )
                        current_batch_texts = [text]
                        current_batch_tokens = token_count
                    else:
                        current_batch_texts.append(text)
                        current_batch_tokens += token_count
                else:  # Fallback: Batch by count
                    if len(current_batch_texts) >= DEFAULT_OPENAI_BATCH_SIZE_COUNT:
                        logger.debug(
                            f"Count limit ({DEFAULT_OPENAI_BATCH_SIZE_COUNT}) reached. Sending batch."
                        )
                        batch_embeddings = self._send_openai_batch(current_batch_texts)
                        if batch_embeddings:
                            all_embeddings.extend(batch_embeddings)
                        else:
                            logger.warning(
                                f"Failed to process OpenAI batch ending before text index {idx}"
                            )
                        current_batch_texts = [text]
                    else:
                        current_batch_texts.append(text)

            if current_batch_texts:
                logger.debug(
                    f"Sending final batch of {len(current_batch_texts)} texts ({current_batch_tokens if use_token_limit else 'N/A'} tokens)."
                )
                batch_embeddings = self._send_openai_batch(current_batch_texts)
                if batch_embeddings:
                    all_embeddings.extend(batch_embeddings)
                else:
                    logger.warning("Failed to process final OpenAI batch.")

            logger.info(
                f"Finished generating {len(all_embeddings)} OpenAI embeddings for {len(texts_to_process)} texts."
            )
            return all_embeddings

        # --- Ollama (ADD PROGRESS UPDATE HERE) ---
        elif self.ollama_client:
            if not self.ollama_client:
                raise RuntimeError("Ollama client not loaded.")
            logger.info(
                f"Generating Ollama embeddings for {len(texts_to_process)} texts (using loop)..."
            )
            embeddings_list = []
            total_texts = len(texts_to_process)

            # --- Add progress update logic ---
            if progress_context and task_id is not None:
                # Make the task visible and set total steps
                progress_context.update(
                    task_id,
                    total=total_texts,
                    visible=True,
                    description=f"[yellow]Ollama Embeddings ({self.config.model_name})...",
                )
                progress_context.start_task(task_id)
            # ---

            try:
                for i, text in enumerate(texts_to_process):
                    response = self.ollama_client.embeddings(
                        model=self.config.model_name, prompt=text
                    )
                    if (
                        response
                        and "embedding" in response
                        and isinstance(response["embedding"], list)
                    ):
                        embedding = response["embedding"]
                        if embedding and not isinstance(embedding[0], (float, int)):
                            logger.error(
                                f"Ollama embedding unexpected type for text {i}: Expected List[float], got list of {type(embedding[0])}"
                            )
                            # Don't append bad data
                        else:
                            embeddings_list.append(embedding)
                    else:
                        logger.error(
                            f"Ollama embedding response missing data or incorrect type for text {i}. Response: {response}"
                        )
                        # Don't append bad data

                    # --- Update progress bar ---
                    if progress_context and task_id is not None:
                        progress_context.update(
                            task_id,
                            advance=1,
                            description=f"[yellow]Ollama Embeddings ({i + 1}/{total_texts})",
                        )
                    # ---

                logger.info(
                    f"Finished generating {len(embeddings_list)} Ollama embeddings (requested {len(texts_to_process)})."
                )
                return embeddings_list
            except ollama.ResponseError as e:
                status_code = getattr(e, "status_code", "N/A")
                error_message = getattr(e, "error", str(e))
                logger.error(
                    f"Ollama API error during batch embedding generation (Status: {status_code}, Error: {error_message})",
                    exc_info=False,
                )
                return []  # Return empty on error
            except Exception as e:
                logger.error(
                    f"Unexpected error during Ollama batch embedding generation: {e}", exc_info=True
                )
                return []  # Return empty on error
            finally:
                # --- Stop progress task ---
                if progress_context and task_id is not None:
                    progress_context.stop_task(task_id)
                    # Optionally hide it again or update description
                    progress_context.update(
                        task_id, description="[green]Ollama Embeddings Complete", visible=False
                    )
                # ---

        else:
            raise RuntimeError("Embedding model/client is not loaded.")

    def _send_openai_batch(self, batch_texts: list[str]) -> list[list[float]] | None:
        """Helper function to send a single batch to OpenAI with retries."""
        # (Logic unchanged)
        if not self.openai_client:
            logger.error("OpenAI client not available for sending batch.")
            return None
        if not batch_texts:
            logger.warning("Attempted to send an empty batch to OpenAI. Skipping.")
            return None
        valid_batch = [text for text in batch_texts if isinstance(text, str) and text]
        if not valid_batch:
            logger.error(
                "Batch contains no valid, non-empty strings after filtering. Cannot send to OpenAI."
            )
            return None
        if len(valid_batch) != len(batch_texts):
            logger.warning(
                f"Removed {len(batch_texts) - len(valid_batch)} invalid entries from OpenAI batch before sending."
            )

        max_retries = 3
        retry_delay = 5
        for attempt in range(max_retries):
            try:
                logger.debug(
                    f"Sending batch of {len(valid_batch)} texts to OpenAI embeddings API (attempt {attempt + 1})."
                )
                response = self.openai_client.embeddings.create(
                    input=valid_batch, model=self.config.model_name
                )
                if response.data and len(response.data) == len(valid_batch):
                    batch_embeddings = [item.embedding for item in response.data]
                    logger.debug(
                        f"Successfully processed batch, got {len(batch_embeddings)} embeddings."
                    )
                    return batch_embeddings
                else:
                    logger.error(
                        f"OpenAI embedding response mismatch/missing data. Expected {len(valid_batch)}, got {len(response.data) if response.data else 0}."
                    )
                    return None
            except RateLimitError as rle:
                logger.warning(
                    f"OpenAI rate limit encountered (attempt {attempt + 1}/{max_retries}). Retrying in {retry_delay}s... Error: {rle}"
                )
                if attempt + 1 == max_retries:
                    logger.error("Max retries reached for OpenAI rate limit.")
                    return None
                time.sleep(retry_delay)
                retry_delay *= 2
            except BadRequestError as bre:
                error_details = bre.body.get("error", {}) if bre.body else {}
                message = error_details.get("message", str(bre))
                logger.error(
                    f"OpenAI API Bad Request (400) during batch send: {message}", exc_info=False
                )
                logger.error(
                    f"Failed batch content preview (first item): '{valid_batch[0][:100]}...'"
                )
                return None
            except OpenAIError as oai_err:
                if hasattr(oai_err, "code") and oai_err.code == "context_length_exceeded":
                    logger.error(
                        f"OpenAI context length error hit *despite* batching attempt: {oai_err}. Batch size: {len(valid_batch)}",
                        exc_info=True,
                    )
                else:
                    logger.error(f"OpenAI API error during batch send: {oai_err}", exc_info=True)
                return None
            except Exception as batch_e:
                logger.error(f"Unexpected error during OpenAI batch send: {batch_e}", exc_info=True)
                return None
        logger.error(f"Failed to send OpenAI batch after {max_retries} attempts.")
        return None
