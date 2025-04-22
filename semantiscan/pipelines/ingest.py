# semantiscan/pipelines/ingest.py

import logging
import time
import traceback # For detailed error logging in commit loop
from typing import List, Callable, Optional, Dict, Any, Tuple, Literal
from copy import deepcopy
from pathlib import Path
import queue # For thread-safe queues used between main thread and workers
import threading # For creating and managing worker threads
import functools # For partial function application (not used currently, but potentially useful)
from datetime import datetime, timezone # For file history timestamp

# --- Semantiscan Core Imports ---
from semantiscan.config.models import AppConfig, EmbeddingModelConfig, LLMProviderConfig # Added LLMProviderConfig
from semantiscan.core.chunking.engine import ChunkingEngine
from semantiscan.core.embedding.manager import EmbeddingManager
from semantiscan.core.llm.manager import LLMManager # Import LLMManager
from semantiscan.core.vector_db.chromadb_client import ChromaDBClient
from semantiscan.core.git.extractor import (
    GitExtractorError, get_commit_details, checkout_ref, get_current_commit_hash,
    get_commit_history, resolve_ref_to_commit, get_changed_files
)
from semantiscan.core.metadata.store_client import MetadataStoreClient
from semantiscan.utils.file_utils import discover_files
from semantiscan.data_models import Chunk
# Import placeholder helpers (needed for rendering commit analysis prompt)
# Note: Currently commit analysis prompt only uses {commit_message} and {context}
#       but importing these helpers might be useful for future enhancements.
from semantiscan.cli.prompt_cmd import BUILTIN_PLACEHOLDERS, get_builtin_placeholder_values


# --- Third-Party Imports ---
# Import secondary chunker for handling oversized chunks
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Import Rich Progress for type hinting and conditional use for visual feedback
try:
    from rich.progress import Progress, TaskID
except ImportError:
    Progress = None
    TaskID = None # Define TaskID as None if rich is not available

# Import tokenizer for checking chunk size against embedding model limits (optional)
try:
    import tiktoken
except ImportError:
    tiktoken = None

# Import tabulate for formatting the final summary table
try:
    from tabulate import tabulate
except ImportError:
    tabulate = None
    logging.warning("tabulate library not found. Summary formatting will be basic. Run 'pip install tabulate'")

# --- Logger Setup ---
logger = logging.getLogger(__name__)

# --- Constants for Queue Management ---
# Using None as a sentinel value to signal worker threads to stop processing and exit gracefully.
SENTINEL = None
# Define default maximum sizes for the inter-thread queues. These prevent unbounded memory usage
# if one stage (e.g., chunking) is much faster than a subsequent stage (e.g., embedding).
# These could potentially be made configurable in the future.
EMBEDDING_QUEUE_MAX_SIZE = 1000 # Max (chunk, rich_metadata) tuples waiting for embedding
STORAGE_QUEUE_MAX_SIZE = 500   # Max (chunk, embedding, rich_metadata) tuples waiting for storage

# --- Default Commit Analysis Prompt Template Path ---
# Defines the expected location of the commit analysis template relative to the project root or config file.
DEFAULT_COMMIT_ANALYSIS_TEMPLATE_PATH = Path("./prompts/commit_analysis.tmpl")


# --- Helper function to get token estimator ---
# (Function remains the same as previous version - documentation preserved)
def get_embedding_token_estimator(emb_config: EmbeddingModelConfig) -> Callable[[str], int]:
    """
    Gets a tokenizer function for estimating embedding tokens based on the model config.
    Tries to use tiktoken if available and configured, otherwise falls back to character count.

    Args:
        emb_config: The configuration for the selected embedding model.

    Returns:
        A function that takes a string and returns an estimated token count.
    """
    tokenizer = None
    # Prioritize tiktoken if available and explicitly configured
    if tiktoken and emb_config.tokenizer_name:
        try:
            tokenizer = tiktoken.get_encoding(emb_config.tokenizer_name)
            logger.info(f"Using tokenizer '{emb_config.tokenizer_name}' for embedding size estimation.")
        except Exception as e:
            logger.warning(f"Failed to load tokenizer '{emb_config.tokenizer_name}' for embedding check: {e}. Using fallback.")
    # If OpenAI provider, try inferring the tokenizer
    elif tiktoken and emb_config.provider == "openai":
         try:
             # Attempt to get the encoding based on the OpenAI model name
             tokenizer = tiktoken.encoding_for_model(emb_config.model_name)
             logger.info(f"Using tiktoken tokenizer inferred for model '{emb_config.model_name}' for embedding size estimation.")
         except KeyError:
             logger.warning(f"No specific tiktoken tokenizer found for model '{emb_config.model_name}'. Trying 'cl100k_base'.")
             try:
                 tokenizer = tiktoken.get_encoding("cl100k_base") # Common fallback for newer OpenAI models
                 logger.info("Using 'cl100k_base' tokenizer for embedding size estimation.")
             except Exception as e_fallback:
                 logger.warning(f"Failed to load 'cl100k_base' tokenizer: {e_fallback}. Using character count fallback.")
         except Exception as e:
             logger.warning(f"Failed to load tiktoken tokenizer for model '{emb_config.model_name}': {e}. Using character count fallback.")

    # If a tiktoken tokenizer was loaded successfully, return its encoding function
    if tokenizer:
        # disallowed_special=() prevents errors if the text contains special tokens
        return lambda text: len(tokenizer.encode(text, disallowed_special=()))
    # Otherwise, return the fallback estimator
    else:
        logger.debug("Using fallback token estimator (char count / 4) for embedding size check.")
        # Simple heuristic: average token length is ~4 characters. Ensure at least 1 token.
        return lambda text: max(1, len(text) // 4)

# --- Worker Functions ---
# (embedding_worker and storage_worker functions remain the same as previous version - documentation preserved)
def embedding_worker(
    worker_id: int,
    config: AppConfig, # Pass full config for embedding manager init
    embedding_queue: queue.Queue, # Input queue: receives (Chunk, rich_metadata) tuples
    storage_queue: queue.Queue,   # Output queue: sends (Chunk, embedding, rich_metadata) tuples
    progress_context: Optional[Progress] = None, # Optional Rich progress context
    worker_task_id: Optional[TaskID] = None,     # Optional Rich task ID for this worker
    processed_counter: Optional[threading.Event] = None # Optional event for signaling progress (not currently used)
):
    """
    Worker function executed by embedding threads.
    Pulls chunks from the embedding_queue, generates embeddings,
    and puts the results onto the storage_queue.
    """
    logger.info(f"Embedding Worker-{worker_id} started.")
    try:
        # Initialize a separate EmbeddingManager instance for this thread.
        # This is important if the underlying models or API clients are not thread-safe,
        # or to potentially manage separate API connections/rate limits per worker.
        default_emb_key = config.embeddings.default_model
        embedding_config = config.embeddings.models[default_emb_key]
        embedding_manager = EmbeddingManager(embedding_config)
        logger.info(f"Embedding Worker-{worker_id} initialized embedding manager for model '{embedding_config.model_name}'.")
    except Exception as e:
        # If manager initialization fails, the worker cannot proceed.
        logger.critical(f"Embedding Worker-{worker_id} failed to initialize embedding manager: {e}", exc_info=True)
        # TODO: Implement a mechanism to signal this failure back to the main thread.
        return

    # Process chunks in batches for potentially better performance with some embedding providers (e.g., APIs)
    batch_size = 50 # TODO: Make this configurable?
    batch: List[Tuple[Chunk, Dict[str, Any]]] = [] # Stores (chunk, rich_metadata) tuples

    while True: # Loop indefinitely until sentinel is received
        item = None # Ensure item is defined for task_done in exception block
        try:
            # Get an item from the input queue. Blocks if empty, with a timeout.
            # Timeout allows the loop to check the sentinel condition periodically even if the queue is empty.
            item = embedding_queue.get(timeout=1)

            # Check if the received item is the sentinel value (None)
            if item is SENTINEL:
                logger.info(f"Embedding Worker-{worker_id} received sentinel. Processing final batch...")
                # Process any remaining items collected in the batch before exiting
                if batch:
                    try:
                        chunks_in_batch = [item[0] for item in batch]
                        rich_metadata_in_batch = [item[1] for item in batch]
                        # Generate embeddings for the final batch
                        # --- Pass progress context and task ID to get_embeddings ---
                        embeddings = embedding_manager.get_embeddings(
                            [c.content for c in chunks_in_batch],
                            progress_context=progress_context,
                            task_id=worker_task_id
                        )
                        # --- End pass progress ---
                        # Verify the number of embeddings matches the number of chunks
                        if len(embeddings) == len(chunks_in_batch):
                            # Queue each result (chunk, embedding, metadata) for storage
                            for i, emb in enumerate(embeddings):
                                storage_queue.put((chunks_in_batch[i], emb, rich_metadata_in_batch[i]))
                            # Update progress bar if enabled (handled inside get_embeddings for Ollama)
                        else:
                             # Log error if counts don't match - indicates an issue in embedding generation
                             logger.error(f"Worker-{worker_id}: Mismatch between chunks ({len(chunks_in_batch)}) and embeddings ({len(embeddings)}) in final batch.")
                    except Exception as e:
                        # Log errors during final batch processing
                        logger.error(f"Embedding Worker-{worker_id} error processing final batch: {e}", exc_info=True)
                # Mark the sentinel task as done in the input queue
                embedding_queue.task_done()
                logger.info(f"Embedding Worker-{worker_id} finished.")
                break # Exit the worker loop

            # If not the sentinel, add the item (chunk, rich_metadata) to the current batch
            batch.append(item)

            # If the batch reaches the desired size, process it
            if len(batch) >= batch_size:
                logger.debug(f"Worker-{worker_id} processing batch of {len(batch)} chunks.")
                try:
                    # Extract chunks and metadata from the batch
                    chunks_in_batch = [item[0] for item in batch]
                    rich_metadata_in_batch = [item[1] for item in batch]
                    # Generate embeddings for the batch
                    # --- Pass progress context and task ID to get_embeddings ---
                    embeddings = embedding_manager.get_embeddings(
                        [c.content for c in chunks_in_batch],
                        progress_context=progress_context,
                        task_id=worker_task_id
                    )
                    # --- End pass progress ---
                    # Verify counts
                    if len(embeddings) == len(chunks_in_batch):
                        # Queue results for storage
                        for i, emb in enumerate(embeddings):
                            storage_queue.put((chunks_in_batch[i], emb, rich_metadata_in_batch[i]))
                        # Update progress (handled inside get_embeddings for Ollama)
                    else:
                         logger.error(f"Worker-{worker_id}: Mismatch between chunks ({len(chunks_in_batch)}) and embeddings ({len(embeddings)}) in batch.")
                except Exception as e:
                    # Log errors during batch processing
                    logger.error(f"Embedding Worker-{worker_id} error processing batch: {e}", exc_info=True)
                    # TODO: Decide on error handling - skip batch? Retry individual items?
                finally:
                    # Clear the batch after processing (or attempting to process)
                    batch = []

            # Mark the current item as processed in the input queue
            embedding_queue.task_done()

        except queue.Empty:
            # The queue was empty during the timeout period.
            # This is normal if the main thread is slower at producing chunks.
            # Optionally, process any items currently held in the batch if the queue remains empty.
            if batch:
                logger.debug(f"Worker-{worker_id} processing remaining batch of {len(batch)} chunks (queue timeout).")
                try:
                    # (Duplicate logic from sentinel handling for processing remaining batch)
                    chunks_in_batch = [item[0] for item in batch]
                    rich_metadata_in_batch = [item[1] for item in batch]
                    # --- Pass progress context and task ID to get_embeddings ---
                    embeddings = embedding_manager.get_embeddings(
                        [c.content for c in chunks_in_batch],
                        progress_context=progress_context,
                        task_id=worker_task_id
                    )
                    # --- End pass progress ---
                    if len(embeddings) == len(chunks_in_batch):
                        for i, emb in enumerate(embeddings):
                            storage_queue.put((chunks_in_batch[i], emb, rich_metadata_in_batch[i]))
                        # Update progress (handled inside get_embeddings for Ollama)
                    else:
                         logger.error(f"Worker-{worker_id}: Mismatch between chunks ({len(chunks_in_batch)}) and embeddings ({len(embeddings)}) in remaining batch.")
                except Exception as e:
                    logger.error(f"Embedding Worker-{worker_id} error processing remaining batch: {e}", exc_info=True)
                finally:
                    batch = [] # Clear the batch
            # Continue the loop to wait for more items or the sentinel
            continue
        except Exception as e:
            # Catch any unexpected errors within the worker loop
            logger.error(f"Embedding Worker-{worker_id} encountered unexpected error: {e}", exc_info=True)
            # Ensure task_done is called if an item was retrieved before the error
            if item is not SENTINEL and item is not None:
                embedding_queue.task_done()
            # Consider whether the worker should exit or try to continue


def storage_worker(
    db_client: ChromaDBClient, # Shared ChromaDB client instance
    metadata_store_client: Optional[MetadataStoreClient], # Shared metadata store client instance (if enabled)
    storage_queue: queue.Queue, # Input queue: receives (Chunk, embedding, rich_metadata)
    progress_context: Optional[Progress] = None, # Optional Rich progress context
    storage_task_id: Optional[TaskID] = None,     # Optional Rich task ID for this worker
    processed_counter: Optional[threading.Event] = None # Optional (not currently used)
):
    """
    Worker function executed by the storage thread.
    Pulls embedded chunks from the storage_queue and saves them to the
    vector database (ChromaDB) and the external metadata store (if enabled).
    """
    logger.info("Storage Worker started.")
    # Process items in batches for database efficiency
    batch_size = 100 # TODO: Make this configurable?
    chunk_batch: List[Chunk] = []
    embedding_batch: List[List[float]] = []
    rich_metadata_batch: List[Dict[str, Any]] = []
    total_processed = 0 # Counter for items successfully processed by this worker

    while True: # Loop indefinitely until sentinel is received
        item = None # Ensure item is defined for task_done in exception block
        try:
            # Get an item from the input queue (chunk, embedding, rich_metadata)
            item = storage_queue.get(timeout=1) # Use timeout

            # Check for sentinel value
            if item is SENTINEL:
                logger.info("Storage Worker received sentinel. Processing final batch...")
                # Process any remaining items collected in the batch before exiting
                if chunk_batch:
                    try:
                        # Add chunk and embedding batch to vector store
                        db_client.add_chunks(chunk_batch, embedding_batch)
                        # Add rich metadata batch to external store if enabled and data exists
                        if metadata_store_client and rich_metadata_batch:
                            metadata_store_client.add_metadata_batch(rich_metadata_batch)
                        # Update counters and progress
                        count = len(chunk_batch)
                        total_processed += count
                        if progress_context and storage_task_id:
                            progress_context.update(storage_task_id, advance=count)
                    except Exception as e:
                        # Log errors during final batch processing
                        logger.error(f"Storage Worker error processing final batch: {e}", exc_info=True)
                        # TODO: How to handle storage failures? Retry? Log failed IDs?
                # Mark the sentinel task as done in the input queue
                storage_queue.task_done()
                logger.info(f"Storage Worker finished. Total items processed: {total_processed}")
                break # Exit the worker loop

            # If not the sentinel, unpack the item and add to the current batch
            chunk, embedding, rich_metadata = item
            chunk_batch.append(chunk)
            embedding_batch.append(embedding)
            # Only add rich metadata if it's not None/empty (it might be if store is disabled)
            if rich_metadata:
                rich_metadata_batch.append(rich_metadata)

            # If the batch reaches the desired size, process it
            if len(chunk_batch) >= batch_size:
                logger.debug(f"Storage worker processing batch of {len(chunk_batch)} items.")
                try:
                    # Store in vector DB
                    db_client.add_chunks(chunk_batch, embedding_batch)
                    # Store rich metadata if applicable
                    if metadata_store_client and rich_metadata_batch:
                        metadata_store_client.add_metadata_batch(rich_metadata_batch)
                    # Update counters and progress
                    count = len(chunk_batch)
                    total_processed += count
                    if progress_context and storage_task_id:
                        progress_context.update(storage_task_id, advance=count)
                except Exception as e:
                    # Log errors during batch processing
                    logger.error(f"Storage Worker error processing batch: {e}", exc_info=True)
                    # TODO: Decide on error handling - skip batch? Retry? Log failed IDs?
                finally:
                    # Clear batches regardless of success/failure for this specific batch
                    chunk_batch, embedding_batch, rich_metadata_batch = [], [], []

            # Mark the current item as processed in the input queue
            storage_queue.task_done()

        except queue.Empty:
            # The queue was empty during the timeout period.
            # Process any remaining items if the queue remains empty.
            if chunk_batch:
                logger.debug(f"Storage worker processing remaining batch of {len(chunk_batch)} items (queue timeout).")
                try:
                    # (Duplicate logic from sentinel handling for processing remaining batch)
                    db_client.add_chunks(chunk_batch, embedding_batch)
                    if metadata_store_client and rich_metadata_batch:
                        metadata_store_client.add_metadata_batch(rich_metadata_batch)
                    count = len(chunk_batch)
                    total_processed += count
                    if progress_context and storage_task_id:
                        progress_context.update(storage_task_id, advance=count)
                except Exception as e:
                    logger.error(f"Storage Worker error processing remaining batch: {e}", exc_info=True)
                finally:
                    # Clear batches
                    chunk_batch, embedding_batch, rich_metadata_batch = [], [], []
            # Continue the loop to wait for more items or the sentinel
            continue
        except Exception as e:
            # Catch any unexpected errors within the worker loop
            logger.error(f"Storage Worker encountered unexpected error: {e}", exc_info=True)
            # Ensure task_done is called if an item was retrieved before the error
            if item is not SENTINEL and item is not None:
                storage_queue.task_done()
            # Consider whether the worker should exit or try to continue


# --- Updated IngestionPipeline Class ---

class IngestionPipeline:
    """
    Orchestrates the file ingestion process for Git repositories, supporting
    different modes (snapshot, historical, delta, incremental) and utilizing
    parallel workers for embedding and asynchronous storage. Optionally analyzes
    commit messages using an LLM.

    Attributes:
        config (AppConfig): The application configuration.
        progress_context (Optional[Progress]): Rich progress context manager.
        chunking_engine (ChunkingEngine): Engine for selecting chunking strategies.
        embedding_manager (EmbeddingManager): Manager for the primary embedding model.
        token_estimator (Callable[[str], int]): Function to estimate token counts.
        max_embedding_request_tokens (Optional[int]): Token limit for embedding requests.
        commit_analysis_llm_manager (Optional[LLMManager]): LLM manager for commit analysis.
        commit_analysis_prompt_template (Optional[str]): Template string for commit analysis.
        db_client (ChromaDBClient): Client for the vector database.
        metadata_store_client (Optional[MetadataStoreClient]): Client for the external metadata store.
        sub_chunker (RecursiveCharacterTextSplitter): Splitter for oversized chunks.
        embedding_queue (queue.Queue): Queue for chunks awaiting embedding.
        storage_queue (queue.Queue): Queue for chunks awaiting storage.
        embedding_workers (List[threading.Thread]): List of embedding worker threads.
        storage_worker_thread (Optional[threading.Thread]): Storage worker thread.
        # Statistics attributes...
    """

    def __init__(self, config: AppConfig, progress_context: Optional[Progress] = None):
        """
        Initializes the IngestionPipeline, setting up all necessary components
        based on the provided configuration.

        Args:
            config: The application configuration (`AppConfig` instance).
            progress_context: An optional `rich.progress.Progress` context manager
                              for displaying visual progress bars during ingestion.

        Raises:
            ValueError: If essential configuration is missing or invalid (e.g.,
                        default embedding model not defined, metadata store path
                        missing when enabled).
            RuntimeError: If required external libraries (like `openai`, `ollama`)
                          for configured providers are not installed.
            Exception: If initialization of critical components like the vector DB fails.
        """
        self.config = config
        self.progress_context = progress_context
        logger.info("Initializing Ingestion Pipeline...")

        # --- Component Initialization ---
        # Chunking Engine (used by the main thread)
        self.chunking_engine = ChunkingEngine(config.chunking)
        logger.info("Chunking Engine initialized.")

        # Embedding Manager (used by main thread for checks, and by workers)
        self.default_emb_key = config.embeddings.default_model
        if self.default_emb_key not in config.embeddings.models:
             # Critical configuration error if the selected default model isn't defined.
             raise ValueError(f"Default embedding model '{self.default_emb_key}' not defined in configuration.")
        self.embedding_config = config.embeddings.models[self.default_emb_key]
        # Initialize one instance here mainly for token estimation in the main thread.
        # Workers will initialize their own instances.
        self.embedding_manager = EmbeddingManager(self.embedding_config)
        self.token_estimator = get_embedding_token_estimator(self.embedding_config)
        self.max_embedding_request_tokens = self.embedding_config.max_request_tokens or None
        logger.info(f"Embedding Manager initialized for token estimation (Model: {self.embedding_config.model_name}).")

        # --- Initialize LLM Manager for Commit Analysis (if enabled) ---
        self.commit_analysis_llm_manager: Optional[LLMManager] = None
        self.commit_analysis_prompt_template: Optional[str] = None
        # Check if the feature is enabled in the configuration.
        if config.ingestion.git.enable_commit_llm_analysis:
            analysis_provider_key = config.ingestion.git.commit_llm_provider_key
            if not analysis_provider_key:
                # Log a warning and disable if enabled but no provider key is specified.
                logger.warning("Commit LLM analysis enabled but 'commit_llm_provider_key' is not set. Disabling analysis.")
            elif analysis_provider_key not in config.llm.providers:
                # Log a warning and disable if the specified provider key doesn't exist.
                logger.warning(f"Commit analysis LLM provider key '{analysis_provider_key}' not found in [llm.providers]. Disabling analysis.")
            else:
                # Attempt to initialize the LLM manager for analysis.
                try:
                    analysis_llm_config = config.llm.providers[analysis_provider_key]
                    self.commit_analysis_llm_manager = LLMManager(analysis_llm_config)
                    logger.info(f"Initialized LLM Manager for commit analysis (Provider: {analysis_provider_key}, Model: {analysis_llm_config.model_name}).")
                    # Load the commit analysis prompt template.
                    try:
                        # Attempt to resolve the path relative to CWD or config file location.
                        # TODO: Make this path resolution more robust or configurable.
                        template_path = DEFAULT_COMMIT_ANALYSIS_TEMPLATE_PATH.resolve()
                        if template_path.is_file():
                            self.commit_analysis_prompt_template = template_path.read_text(encoding='utf-8')
                            logger.info(f"Loaded commit analysis prompt template from: {template_path}")
                        else:
                            # Warn if the file isn't found and use a basic fallback prompt.
                            logger.warning(f"Commit analysis prompt template not found at {template_path}. Using basic fallback. Analysis may be suboptimal.")
                            self.commit_analysis_prompt_template = "Analyze this commit message:\n{commit_message}\n\nAnalysis:" # Basic fallback
                    except Exception as e:
                        # Handle errors loading the template file.
                        logger.error(f"Failed to load commit analysis prompt template: {e}", exc_info=True)
                        logger.warning("Using basic fallback commit analysis prompt due to loading error.")
                        self.commit_analysis_prompt_template = "Analyze this commit message:\n{commit_message}\n\nAnalysis:"
                except Exception as e:
                    # Handle errors initializing the LLM manager itself.
                    logger.error(f"Failed to initialize LLM Manager for commit analysis: {e}", exc_info=True)
                    logger.warning("Disabling commit analysis due to LLM manager initialization error.")
                    self.commit_analysis_llm_manager = None # Ensure it's None if init fails.
        else:
            # Log if the feature is explicitly disabled.
            logger.info("Commit LLM analysis is disabled by configuration.")
        # --- End Commit Analysis LLM Init ---

        # Vector DB Client (shared instance)
        try:
            self.db_client = ChromaDBClient(
                path=config.database.path,
                collection_name=config.database.collection_name
            )
            logger.info(f"Vector DB Client initialized (Collection: {config.database.collection_name}).")
        except Exception as e:
             # Failure to connect to the primary DB is considered critical.
             logger.critical(f"Failed to initialize Vector DB Client: {e}", exc_info=True)
             raise # Re-raise the exception to halt pipeline initialization.

        # Metadata Store Client (shared instance, if enabled)
        self.metadata_store_client: Optional[MetadataStoreClient] = None
        if config.metadata_store.enable:
            if config.metadata_store.type == "sqlite":
                if not config.metadata_store.path:
                    # If enabled but path is missing, raise a configuration error.
                    raise ValueError("SQLite metadata store enabled but path is not configured.")
                try:
                    # Initialize the client with configured table names.
                    self.metadata_store_client = MetadataStoreClient(
                        db_path=config.metadata_store.path,
                        chunk_table_name=config.metadata_store.table_name,
                        log_table_name=config.metadata_store.ingestion_log_table_name,
                        file_history_table_name=config.metadata_store.file_history_table_name
                    )
                    logger.info(f"Initialized SQLite metadata store at: {config.metadata_store.path}")
                except Exception as e:
                    # Log error but allow pipeline to continue without external metadata if init fails.
                    # This might be acceptable depending on the ingestion mode.
                    logger.error(f"Failed to initialize SQLite metadata store: {e}", exc_info=True)
                    self.metadata_store_client = None
                    logger.warning("Disabling external metadata storage due to initialization error.")
            # Add handling for other store types (e.g., postgresql) here if implemented.
            # elif config.metadata_store.type == "postgresql": ...
            else:
                # Warn and disable if an unsupported type is configured.
                logger.warning(f"Unsupported metadata store type '{config.metadata_store.type}'. Disabling external metadata storage.")
        else:
            # Log if the external store is explicitly disabled.
            logger.info("External metadata store is disabled by configuration.")

        # Sub-chunker (for handling oversized chunks before queuing)
        # Uses parameters defined in the config.
        sub_chunker_params = config.chunking.parameters.SubChunker
        self.sub_chunker = RecursiveCharacterTextSplitter(
            chunk_size=sub_chunker_params.chunk_size,
            chunk_overlap=sub_chunker_params.chunk_overlap
        )
        logger.info(f"Sub-chunker initialized: size={sub_chunker_params.chunk_size}, overlap={sub_chunker_params.chunk_overlap}")

        # --- Parallel Processing Setup ---
        # Thread-safe queues for communication between main thread and workers.
        self.embedding_queue = queue.Queue(maxsize=EMBEDDING_QUEUE_MAX_SIZE)
        self.storage_queue = queue.Queue(maxsize=STORAGE_QUEUE_MAX_SIZE)

        # Lists to hold worker thread objects for later management (joining).
        self.embedding_workers: List[threading.Thread] = []
        self.storage_worker_thread: Optional[threading.Thread] = None

        # Task IDs for Rich progress bar updates (if progress context is provided).
        self.emb_queue_task_id: Optional[TaskID] = None
        self.storage_queue_task_id: Optional[TaskID] = None
        self.emb_worker_task_ids: List[TaskID] = []
        self.storage_worker_task_id: Optional[TaskID] = None

        # Statistics Tracking - initialize counters.
        self._reset_stats()
        logger.info("Ingestion Pipeline initialization complete.")

    def _reset_stats(self):
        """Resets statistics counters before starting a new ingestion run."""
        self.processed_files_total = 0           # Total files processed across all commits in this run.
        self.processed_commits_count = 0         # Number of commits successfully processed in this run.
        self.total_initial_chunks = 0            # Total chunks generated by initial strategies (before sub-chunking).
        self.total_final_chunks = 0              # Approximation of final chunks stored (updated based on items queued for storage).
        self.sub_chunked_count = 0               # Number of initial chunks that were oversized and split further.
        self.files_with_errors_total = 0         # Total count of files skipped due to errors during processing.
        self.commits_failed_processing = 0       # Total count of commits skipped due to critical errors (checkout, details, diff).
        self.commits_analysis_failed = 0       # Count of commits where optional LLM analysis failed (processing may have continued).
        self.git_checkout_failed = False         # Flag indicating if the initial checkout for snapshot mode failed.
        self.commit_details_failed_initial = False # Flag indicating if fetching initial commit details failed.
        self.start_time = 0.0                    # Timestamp when the run() method starts.
        self.repo_name = ""                      # Name of the repository being processed.
        self.target_ref = ""                     # Target Git reference for the run.
        self.mode = "snapshot"                   # Ingestion mode used for the run.
        self.total_queued_for_embedding = 0      # Counter for items successfully put onto the embedding queue.
        self.total_queued_for_storage = 0      # Counter for items successfully put onto the storage queue.
        # self.total_stored_count = 0 # Note: Requires feedback mechanism from storage worker for perfect accuracy.

    def _start_workers(self):
        """Creates, starts, and manages the lifecycle of worker threads."""
        logger.info("Starting worker threads...")
        # Determine the number of embedding workers based on configuration.
        num_embedding_workers = self.config.ingestion.embedding_workers
        logger.info(f"Creating {num_embedding_workers} embedding worker(s).")

        # --- Start Embedding Workers ---
        self.embedding_workers = []
        self.emb_worker_task_ids = []
        for i in range(num_embedding_workers):
            worker_task_id = None
            # Create a task for each worker in the progress bar (initially hidden or inactive).
            if self.progress_context:
                worker_task_id = self.progress_context.add_task(f"[cyan]Embed Wrkr {i+1}", total=None, start=False, visible=False)
                self.emb_worker_task_ids.append(worker_task_id)
            # Create the thread object, passing necessary arguments.
            worker = threading.Thread(
                target=embedding_worker,
                args=(
                    i + 1,                      # Worker ID (1-based for logging)
                    self.config,                # Pass full app config (workers init their own managers)
                    self.embedding_queue,       # Input queue for this worker type
                    self.storage_queue,         # Output queue for the next stage
                    self.progress_context,      # Pass progress context (optional)
                    worker_task_id              # Pass task ID for this worker (optional)
                ),
                daemon=True # Set as daemon: allows main program to exit even if workers hang.
            )
            worker.start() # Start the thread execution.
            self.embedding_workers.append(worker) # Keep track of the thread object.
            logger.info(f"Embedding Worker-{i+1} thread started.")

        # --- Start Storage Worker ---
        # Create a task for the single storage worker in the progress bar.
        self.storage_worker_task_id = None
        if self.progress_context:
            self.storage_worker_task_id = self.progress_context.add_task("[blue]Storage Wrkr", total=None, start=False, visible=False)

        # Create the storage worker thread.
        self.storage_worker_thread = threading.Thread(
            target=storage_worker,
            args=(
                self.db_client,             # Pass shared Vector DB client instance
                self.metadata_store_client, # Pass shared Metadata store client instance (can be None)
                self.storage_queue,         # Input queue for this worker
                self.progress_context,      # Pass progress context (optional)
                self.storage_worker_task_id # Pass task ID for this worker (optional)
            ),
            daemon=True
        )
        self.storage_worker_thread.start()
        logger.info("Storage Worker thread started.")

        # --- Add Queue Monitoring Tasks to Progress Bar ---
        # These tasks visually represent the current backlog in each queue.
        if self.progress_context:
            # Add tasks, initially not started and hidden. They become visible when queues have items.
            self.emb_queue_task_id = self.progress_context.add_task("[yellow]Embedding Q", total=EMBEDDING_QUEUE_MAX_SIZE, start=False, visible=False)
            self.storage_queue_task_id = self.progress_context.add_task("[green]Storage Q", total=STORAGE_QUEUE_MAX_SIZE, start=False, visible=False)
        logger.info("Worker threads and queue monitoring initialized.")


    def _stop_workers(self):
        """
        Signals all worker threads to stop processing and waits for them to exit gracefully.
        This involves sending sentinel values (None) to the input queues and joining the threads.
        """
        logger.info("Stopping worker threads...")

        # --- Signal Embedding Workers to Stop ---
        # Put one sentinel value onto the embedding queue for each worker thread.
        # When a worker retrieves SENTINEL, it knows to finish its current work and exit.
        logger.debug(f"Sending {len(self.embedding_workers)} sentinel(s) to embedding queue...")
        for i in range(len(self.embedding_workers)):
            self.embedding_queue.put(SENTINEL)
            # logger.debug(f"Sent sentinel to embedding queue (for worker {i+1}).") # Can be verbose

        # --- Wait for Embedding Workers to Finish ---
        logger.info("Waiting for embedding workers to finish processing...")
        for i, worker in enumerate(self.embedding_workers):
            # Wait for the thread to terminate, with a reasonable timeout.
            worker.join(timeout=60) # 60 seconds timeout
            if worker.is_alive():
                 # Log a warning if a worker doesn't stop within the timeout period.
                 # This could indicate a deadlock or a long-running task within the worker.
                 logger.warning(f"Embedding worker {i+1} did not finish within timeout (60s).")
            else:
                 logger.info(f"Embedding worker {i+1} finished.")
                 # Optionally update the progress bar to show the worker as completed.
                 if self.progress_context and i < len(self.emb_worker_task_ids):
                     self.progress_context.update(self.emb_worker_task_ids[i], completed=1, total=1, description=f"[green]Embed Wrkr {i+1} Done[/]", visible=False)


        # --- Signal Storage Worker to Stop ---
        # Put a single sentinel value onto the storage queue for the storage worker.
        logger.debug("Sending sentinel to storage queue...")
        self.storage_queue.put(SENTINEL)

        # --- Wait for Storage Worker to Finish ---
        logger.info("Waiting for storage worker to finish processing...")
        if self.storage_worker_thread:
            # Wait for the storage thread, potentially longer timeout as it might be writing large batches.
            self.storage_worker_thread.join(timeout=120) # 120 seconds timeout
            if self.storage_worker_thread.is_alive():
                 logger.warning("Storage worker did not finish within timeout (120s).")
            else:
                 logger.info("Storage worker finished.")
                 # Update progress bar for the storage worker.
                 if self.progress_context and self.storage_worker_task_id:
                     self.progress_context.update(self.storage_worker_task_id, completed=1, total=1, description="[green]Storage Wrkr Done[/]", visible=False)

        # --- Final queue joins (Optional but recommended for clean shutdown) ---
        # This ensures that all tasks put onto the queues were actually processed
        # (i.e., task_done() was called for each item including the sentinels).
        # This can block if a worker died without calling task_done() for its items.
        # Consider adding timeouts here as well if necessary.
        # try:
        #     logger.info("Waiting for embedding queue join...")
        #     self.embedding_queue.join() # Wait until all tasks are marked done
        #     logger.info("Embedding queue joined.")
        #     logger.info("Waiting for storage queue join...")
        #     self.storage_queue.join() # Wait until all tasks are marked done
        #     logger.info("Storage queue joined.")
        # except Exception as e:
        #      logger.warning(f"Error joining queues (might indicate worker issues): {e}")

        logger.info("All worker threads stopped.")


    def _update_progress_queues(self):
        """Updates the Rich progress bar display for current queue sizes."""
        # Check if progress context and the queue task IDs exist.
        if self.progress_context and self.emb_queue_task_id and self.storage_queue_task_id:
            try:
                # Get current approximate queue sizes (non-blocking).
                # Note: qsize() is approximate, especially with multiple producers/consumers.
                emb_qsize = self.embedding_queue.qsize()
                sto_qsize = self.storage_queue.qsize()
                # Update the progress bars: 'completed' represents current size, 'total' is max size.
                # Make the bar visible only if the queue is not empty to avoid clutter.
                self.progress_context.update(self.emb_queue_task_id, completed=emb_qsize, visible=emb_qsize > 0)
                self.progress_context.update(self.storage_queue_task_id, completed=sto_qsize, visible=sto_qsize > 0)
            except Exception as e:
                # Handle potential errors if queues are accessed unexpectedly (e.g., during shutdown).
                logger.warning(f"Could not update queue progress display: {e}")

    # --- run method ---
    def run(self,
            repo_path: Path,
            repo_name: str,
            target_ref: str,
            mode: Literal['snapshot', 'historical', 'historical_delta', 'incremental'],
            start_ref_override: Optional[str] = None):
        """
        Executes the ingestion pipeline based on the specified mode using parallel workers.

        This is the main entry point for the ingestion process. It orchestrates the
        setup, execution based on mode, worker management, Git state handling, and
        final summary logging.

        Args:
            repo_path: Path object for the Git repository to be ingested.
            repo_name: A unique name assigned to this repository for identification
                       within the database and logs.
            target_ref: The target Git reference (e.g., branch name like 'main',
                        tag like 'v1.0', or a specific commit hash) that defines
                        the state or the endpoint for historical processing. For
                        incremental mode, this should be the branch name to track.
            mode: The ingestion strategy to use:
                  - 'snapshot': Ingests only the state at the `target_ref`.
                  - 'historical': Ingests commit-by-commit from a start point up to
                                  `target_ref`, processing a full snapshot of all files
                                  at each commit. Requires metadata store.
                  - 'historical_delta': Ingests commit-by-commit, but only processes
                                        files added or modified in each commit. Records
                                        file change history. Requires metadata store.
                  - 'incremental': Ingests only new commits on the `target_ref` branch
                                   since the last recorded ingestion for that branch.
                                   Processes only changed files in new commits. Requires
                                   metadata store.
            start_ref_override: An optional Git reference (commit hash, tag) to specify
                                the starting point for 'historical' or 'historical_delta'
                                modes. Processing begins *after* this reference. If None,
                                these modes attempt to resume from the last ingested
                                commit recorded in the metadata store, or start from the
                                beginning of history if no record exists. Ignored for
                                'snapshot' and 'incremental' modes.
        """
        self._reset_stats() # Ensure statistics are clear for this specific run.
        self.start_time = time.time()
        # Store run parameters for logging and potential use within methods.
        self.repo_name = repo_name
        self.target_ref = target_ref
        self.mode = mode

        # Log the start of the run with key parameters.
        logger.info(f"Starting ingestion run: Mode='{mode}', Repo='{repo_name}', TargetRef='{target_ref}'")
        if start_ref_override: logger.info(f"Historical Start Override: '{start_ref_override}'")
        logger.info(f"Embedding Workers: {self.config.ingestion.embedding_workers}")
        logger.info(f"Using embedding model: {self.default_emb_key} (Max Req Tokens: {self.max_embedding_request_tokens or 'N/A'})")
        logger.info(f"External Metadata Store Enabled: {self.metadata_store_client is not None}")
        logger.info(f"Commit LLM Analysis Enabled: {self.commit_analysis_llm_manager is not None}") # Log analysis status

        # --- Pre-run checks ---
        # Verify metadata store is enabled if required by the selected ingestion mode.
        if mode in ['historical', 'historical_delta', 'incremental'] and not self.metadata_store_client:
            logger.critical(f"Ingestion mode '{mode}' requires the external metadata store, but it's not available/enabled.")
            # Provide a user-friendly error message via print as logging might not be fully visible.
            print(f"\nERROR: Ingestion mode '{mode}' requires the external metadata store to be enabled in config (metadata_store.enable = true).")
            return # Abort the run if prerequisite is not met.

        # --- Git State Management ---
        # Store the original Git state (current commit hash) so we can attempt to restore it later.
        original_commit: Optional[str] = None
        try:
            original_commit = get_current_commit_hash(repo_path)
            if original_commit:
                 logger.info(f"Original Git state detected: {original_commit[:7]}")
            else:
                 # Log if we can't get the original state, restoration won't be possible.
                 logger.warning(f"Could not determine original Git state for repo '{repo_name}'. Automatic restoration after run will not be possible.")
        except Exception as git_state_e:
             logger.warning(f"Error determining original Git state: {git_state_e}. Automatic restoration may fail.")


        # --- Start Worker Threads ---
        # Initialize and start the background threads for embedding and storage.
        self._start_workers()

        # --- Main Logic Execution ---
        success = False # Flag to track overall success of the run.
        try:
            # Branch logic based on the selected ingestion mode.
            if mode == 'snapshot':
                success = self._run_snapshot(repo_path, target_ref)
            elif mode == 'historical':
                success = self._run_historical(repo_path, target_ref, start_ref_override)
            elif mode == 'historical_delta':
                success = self._run_historical_delta(repo_path, target_ref, start_ref_override)
            elif mode == 'incremental':
                success = self._run_incremental(repo_path, target_ref)
            else:
                # Defensive check for unknown modes (should be caught by CLI validation).
                logger.error(f"Unknown ingestion mode specified: '{mode}'")
                success = False

        except Exception as e:
            # Catch any unexpected exceptions during the main processing logic of the selected mode.
            logger.critical(f"Unhandled exception during ingestion run (Mode: {mode}): {e}", exc_info=True)
            print(f"\nFATAL ERROR during ingestion. Check logs for details. Error: {e}")
            success = False # Ensure run is marked as failed.
        finally:
            # --- Stop Worker Threads ---
            # This block executes regardless of whether the try block succeeded or encountered an error.
            # It's crucial to ensure worker threads are properly signaled to stop and joined.
            self._stop_workers()

            # --- Restore Original Git State ---
            # Attempt to restore the repository to its state before the ingestion started.
            if original_commit:
                logger.info(f"Attempting to restore original Git state ({original_commit[:7]}) for '{repo_path.name}'...")
                # Use the checkout_ref utility function.
                if not checkout_ref(repo_path, original_commit):
                    # Log a warning if restoration fails, as the repo might be left in an unexpected state.
                    current_state = get_current_commit_hash(repo_path) or "[unknown]"
                    logger.warning(f"Failed to restore original Git state '{original_commit}' for repo '{repo_name}'. Repository might be left in an altered state ({current_state}). Manual check recommended.")
                else:
                    logger.info("Successfully restored original Git state.")
            else:
                # If we couldn't get the original state, we can't restore it.
                logger.warning(f"Could not determine original Git state for repo '{repo_name}'. Cannot restore automatically.")

            # --- Log Final Summary ---
            # Estimate final chunk count based on items queued for storage.
            # Note: This is an approximation, as storage worker errors aren't directly tracked here.
            self.total_final_chunks = self.total_queued_for_storage
            # Log detailed statistics about the completed run.
            self._log_summary(success)

    # --- Snapshot Mode ---
    def _run_snapshot(self, repo_path: Path, target_ref: str) -> bool:
        """
        Runs the ingestion process for a single snapshot state of the repository
        at the specified Git reference.

        Args:
            repo_path: Path to the Git repository.
            target_ref: The Git reference (branch, tag, commit hash) to ingest.

        Returns:
            True if the snapshot ingestion was successful, False otherwise.
        """
        logger.info(f"Running in SNAPSHOT mode for ref '{target_ref}'.")
        # Attempt to checkout the specified Git reference. This modifies the working directory.
        if not checkout_ref(repo_path, target_ref):
            logger.critical(f"Failed to checkout Git reference '{target_ref}' for repo '{self.repo_name}'. Aborting snapshot ingestion.")
            self.git_checkout_failed = True # Record the failure for summary stats.
            return False

        # Get details of the commit we just checked out.
        commit_info: Optional[Dict[str, Any]] = None
        commit_hash: Optional[str] = None # Initialize commit_hash
        try:
            # Resolve the potentially symbolic ref (like 'main') to a specific commit hash.
            commit_hash = resolve_ref_to_commit(repo_path, target_ref)
            if commit_hash:
                # Fetch detailed information about this commit.
                commit_info = get_commit_details(repo_path, commit_hash)
                if commit_info:
                    logger.info(f"Processing snapshot state for Commit: {commit_info.get('commit_hash', 'N/A')[:7]}, Author: {commit_info.get('author_name', 'N/A')}")
                    # --- Perform LLM Commit Analysis (if enabled) ---
                    # Check if the analysis manager is initialized and the commit has a message.
                    if self.commit_analysis_llm_manager and commit_info.get('message'):
                        # Call the helper function to analyze the message.
                        analysis_result = self._analyze_commit_message(commit_info['message'])
                        if analysis_result:
                            # Add the LLM's output to the commit_info dictionary.
                            # This will be included in the rich metadata passed to storage.
                            commit_info['llm_commit_analysis'] = analysis_result
                    # --- End Commit Analysis ---
                else:
                    # If details can't be fetched for the resolved hash, log error and mark failure.
                    logger.error(f"Could not retrieve commit details for resolved hash '{commit_hash[:7]}' of ref '{target_ref}'. Metadata will be incomplete.")
                    self.commit_details_failed_initial = True
            else:
                # If the ref couldn't be resolved to a commit, log error and mark failure.
                logger.error(f"Could not resolve target ref '{target_ref}' to a commit hash.")
                self.commit_details_failed_initial = True
        except Exception as e:
            # Catch any other errors during commit detail retrieval.
            logger.error(f"Error getting commit details for snapshot ref '{target_ref}': {e}", exc_info=True)
            self.commit_details_failed_initial = True
            # Allow processing to continue, but metadata will be incomplete.

        # Process all files discovered at this checked-out commit state.
        # Pass `specific_files=None` to signal processing all discovered files.
        # Pass the `commit_info` dictionary (which may include LLM analysis results).
        processed_ok = self._process_files(repo_path, commit_info)
        # If file processing succeeded, increment the processed commit count for stats.
        if processed_ok:
            self.processed_commits_count = 1 # Only one "commit state" processed in snapshot mode.
        return processed_ok

    # --- Historical Mode (Full Snapshot per Commit) ---
    def _run_historical(self, repo_path: Path, target_ref: str, start_ref_override: Optional[str]) -> bool:
        """
        Runs commit-by-commit ingestion, processing a full snapshot of all files
        at each commit state within the specified history range. Requires the
        external metadata store for tracking progress.

        Args:
            repo_path: Path to the Git repository.
            target_ref: The Git reference defining the end of the history range.
            start_ref_override: Optional reference defining the start (exclusive) of the range.

        Returns:
            True if all commits in the range were processed successfully, False otherwise.
        """
        # This mode requires the metadata store for tracking progress between runs.
        if not self.metadata_store_client:
            logger.error("Historical mode requires the metadata store, but it's not enabled/initialized.")
            # This should ideally be caught earlier, but double-check.
            return False
        logger.info(f"Running in HISTORICAL mode up to ref '{target_ref}'.")

        # Determine the specific commit hash to end at.
        end_commit_hash = resolve_ref_to_commit(repo_path, target_ref)
        if not end_commit_hash:
            logger.critical(f"Cannot resolve target reference '{target_ref}' to a commit. Aborting historical ingestion.")
            return False
        logger.info(f"Target end commit: {end_commit_hash[:7]}")

        # Determine the commit hash to start processing *after* (exclusive).
        # Uses override if provided, otherwise attempts to resume from the log table.
        start_commit_hash = self._determine_start_commit(repo_path, target_ref, start_ref_override)
        # Note: start_commit_hash might be None if starting from the beginning of history.

        # Get the list of commit hashes in the specified range (chronological order).
        commits_to_process = get_commit_history(repo_path, end_commit_hash, start_commit_hash)
        if commits_to_process is None:
            # Handle error retrieving history (logged within get_commit_history).
            logger.critical("Failed to retrieve commit history. Aborting historical ingestion.")
            return False
        if not commits_to_process:
            # No new commits found in the range.
            logger.info("No new commits found to process in the specified range.")
            # Check if we are already at the target (implies successful completion previously).
            if start_commit_hash == end_commit_hash: logger.info(f"Already up-to-date at commit {end_commit_hash[:7]}.")
            return True # Nothing to do is considered success.

        logger.info(f"Found {len(commits_to_process)} commits for historical ingestion.")
        # Call the main commit processing loop, indicating all files should be processed at each step.
        return self._process_commit_loop(
            repo_path=repo_path,
            commits=commits_to_process,
            branch_ref=target_ref, # Use target_ref as the key for logging state
            process_all_files=True # Process full snapshot at each commit
        )


    # --- Historical Delta Mode ---
    def _run_historical_delta(self, repo_path: Path, target_ref: str, start_ref_override: Optional[str]) -> bool:
        """
        Runs commit-by-commit ingestion, processing only files that were added or
        modified in each commit within the specified history range. Records file
        change history (A, M, D, R, T) in the metadata store. Requires the
        external metadata store.

        Args:
            repo_path: Path to the Git repository.
            target_ref: The Git reference defining the end of the history range.
            start_ref_override: Optional reference defining the start (exclusive) of the range.

        Returns:
            True if all commits in the range were processed successfully, False otherwise.
        """
        # This mode also requires the metadata store for state tracking and file history.
        if not self.metadata_store_client:
            logger.error("Historical_delta mode requires the metadata store, but it's not enabled/initialized.")
            return False
        logger.info(f"Running in HISTORICAL_DELTA mode up to ref '{target_ref}'.")

        # Determine end and start commits (same logic as historical).
        end_commit_hash = resolve_ref_to_commit(repo_path, target_ref)
        if not end_commit_hash: logger.critical(f"Cannot resolve target ref '{target_ref}'."); return False
        start_commit_hash = self._determine_start_commit(repo_path, target_ref, start_ref_override)

        # Get commit history range.
        commits_to_process = get_commit_history(repo_path, end_commit_hash, start_commit_hash)
        if commits_to_process is None: logger.critical("Failed retrieve commit history."); return False
        if not commits_to_process: logger.info("No new commits found."); return True

        logger.info(f"Found {len(commits_to_process)} commits for historical_delta ingestion.")
        # Call the main commit processing loop, indicating only changed files should be processed.
        return self._process_commit_loop(
            repo_path=repo_path,
            commits=commits_to_process,
            branch_ref=target_ref, # Use target_ref as the key for logging state
            process_all_files=False # Process only changed files
        )

    # --- Incremental Mode ---
    def _run_incremental(self, repo_path: Path, target_ref: str) -> bool:
        """
        Runs ingestion for new commits that have appeared on a specific branch
        since the last recorded ingestion for that branch. Processes only the files
        changed within those new commits. Requires the external metadata store.

        Args:
            repo_path: Path to the Git repository.
            target_ref: The name of the branch to track for new commits.

        Returns:
            True if the incremental update was successful, False otherwise.
        """
        # Requires metadata store to know the last ingested state.
        if not self.metadata_store_client:
            logger.error("Incremental mode requires the metadata store, but it's not enabled/initialized.")
            return False
        logger.info(f"Running in INCREMENTAL mode for branch '{target_ref}'.")
        branch_name = target_ref # In this mode, target_ref refers to the branch name.

        # Optional: Fetch latest changes from remote to ensure we have the newest commits.
        # Note: Assumes 'origin' is the standard remote name. Could be made configurable.
        try:
             logger.info(f"Fetching updates for branch '{branch_name}' from 'origin'...")
             # Run git fetch command.
             _run_git_command(repo_path, ["fetch", "origin", branch_name])
             logger.info(f"Fetch complete for branch '{branch_name}'.")
        except Exception as e:
             # Log warning but continue, maybe the user fetched manually or is working offline.
             logger.warning(f"Failed to fetch updates for branch '{branch_name}': {e}. Proceeding with local state.")

        # Get the last commit that was successfully ingested for this repo/branch from the log table.
        last_ingested_commit = self.metadata_store_client.get_last_ingested_commit(self.repo_name, branch_name)
        if not last_ingested_commit:
            # Cannot run incrementally without a previous record. Guide user towards historical modes.
            logger.warning(f"No previous ingestion record found for '{self.repo_name}/{branch_name}'. Cannot run incremental mode. Consider running historical_delta or historical mode first to establish a baseline.")
            return False # Cannot proceed incrementally without a starting point.

        # Get the latest commit hash currently on the specified branch.
        latest_commit_hash = resolve_ref_to_commit(repo_path, branch_name)
        if not latest_commit_hash:
            logger.critical(f"Cannot resolve the latest commit for branch '{branch_name}'. Aborting incremental ingestion.")
            return False

        logger.info(f"Last ingested commit for '{branch_name}': {last_ingested_commit[:7]}")
        logger.info(f"Latest commit on branch '{branch_name}': {latest_commit_hash[:7]}")

        # Check if already up-to-date.
        if last_ingested_commit == latest_commit_hash:
            logger.info(f"Repository '{self.repo_name}/{branch_name}' is already up-to-date at commit {latest_commit_hash[:7]}. No new commits to ingest.")
            self.processed_commits_count = 0 # No commits processed in this run.
            return True # Success, nothing to do.

        # Get the list of new commit hashes since the last ingestion (exclusive of start, inclusive of end).
        commits_to_process = get_commit_history(repo_path, latest_commit_hash, last_ingested_commit)
        if commits_to_process is None:
            logger.critical("Failed to retrieve new commit history for incremental update.")
            return False
        if not commits_to_process:
            # This shouldn't happen if the up-to-date check passed, but handle defensively.
            logger.info("No new commits found between last ingested and latest commit (unexpected).")
            return True

        logger.info(f"Found {len(commits_to_process)} new commits for incremental ingestion.")
        # Call the main commit processing loop, processing only changed files.
        return self._process_commit_loop(
            repo_path=repo_path,
            commits=commits_to_process,
            branch_name=branch_name, # Use branch name as the key for logging state
            process_all_files=False # Process only changed files
        )


    # --- Helper: Determine Start Commit ---
    # (Function remains the same as previous version - documentation preserved)
    def _determine_start_commit(self, repo_path: Path, target_ref: str, start_ref_override: Optional[str]) -> Optional[str]:
        """
        Determines the starting commit hash (exclusive) for historical or delta modes.
        Uses override if provided, otherwise attempts to resume from the metadata store,
        or returns None to start from the beginning.

        Args:
            repo_path: Path to the repository.
            target_ref: The target ref (used as the key for resuming).
            start_ref_override: User-provided start ref via CLI/config.

        Returns:
            The commit hash to start *after*, or None to start from the beginning.
        """
        if not self.metadata_store_client:
            logger.warning("Metadata store not available, cannot determine resume point. Starting from beginning.")
            return None

        start_commit_hash: Optional[str] = None
        # 1. Check for user override
        if start_ref_override:
            start_commit_hash = resolve_ref_to_commit(repo_path, start_ref_override)
            if not start_commit_hash:
                # If override is invalid, log warning and fall back to resume/beginning
                logger.warning(f"Could not resolve provided start reference '{start_ref_override}' to a commit. Will attempt to resume or start from the beginning.")
            else:
                logger.info(f"Using specified start commit (processing will begin *after* this commit): {start_commit_hash[:7]}")
                return start_commit_hash # Use the valid override

        # 2. Attempt to resume from metadata store
        # Use target_ref as the identifier (branch/tag) for the log entry
        last_ingested = self.metadata_store_client.get_last_ingested_commit(self.repo_name, target_ref)
        if last_ingested:
            start_commit_hash = last_ingested
            logger.info(f"Resuming ingestion for '{target_ref}' from last ingested commit: {start_commit_hash[:7]}")
        else:
            # 3. No override and no resume point found
            logger.info(f"No previous ingestion record found for '{self.repo_name}/{target_ref}'. Starting ingestion from the beginning of history.")
            start_commit_hash = None # Explicitly None to signal starting from beginning

        return start_commit_hash

    # --- Helper: Analyze Commit Message ---
    def _analyze_commit_message(self, commit_message: str) -> Optional[str]:
        """
        Analyzes a commit message using the configured LLM and prompt template,
        if commit analysis is enabled and properly configured.

        Args:
            commit_message: The commit message text to analyze.

        Returns:
            The analysis result string from the LLM, or None if analysis is
            disabled, fails, or returns an empty response.
        """
        # Check if analysis is enabled and the necessary components (LLM manager, template) are initialized.
        if not self.commit_analysis_llm_manager or not self.commit_analysis_prompt_template:
            logger.debug("Commit analysis skipped (feature disabled or LLM/template not initialized).")
            return None

        # Log the start of the analysis (optional, consider verbosity).
        logger.debug(f"Analyzing commit message (first 100 chars): {commit_message[:100]}...")
        try:
            # Render the prompt template.
            # Currently, the template uses {commit_message} and {context}.
            # We pass the commit message for both placeholders for now.
            # Future enhancement: Pass diff context if available and desired.
            # Using simple replace for robustness against unexpected patterns in messages.
            rendered_prompt = self.commit_analysis_prompt_template.replace("{commit_message}", commit_message)
            rendered_prompt = rendered_prompt.replace("{context}", commit_message) # Use message as context for now

            # Generate the analysis using the dedicated LLM manager.
            analysis_result = self.commit_analysis_llm_manager.generate(rendered_prompt)

            if analysis_result:
                # If the LLM returns a non-empty string, log success and return the stripped result.
                logger.debug(f"Commit analysis successful. Result preview: {analysis_result[:100]}...")
                return analysis_result.strip()
            else:
                # Log if the LLM returns an empty or None response.
                logger.warning("Commit analysis LLM returned empty result.")
                return None
        except Exception as e:
            # Log errors during analysis but don't stop the main ingestion process.
            logger.error(f"Error during LLM commit analysis: {e}", exc_info=True)
            # Increment the counter for analysis failures.
            self.commits_analysis_failed += 1
            return None


    # --- Modified Commit Loop ---
    def _process_commit_loop(self, repo_path: Path, commits: List[str], branch_ref: str, process_all_files: bool) -> bool:
        """
        Main loop to process a list of commits for historical or delta/incremental modes.

        Iterates through the provided list of commit hashes (assumed chronological).
        For each commit:
        1. Checks out the commit.
        2. Retrieves commit details (author, date, message).
        3. Optionally analyzes the commit message using an LLM.
        4. Determines which files to process (all or only changed files).
        5. Records file change history in the metadata store (for delta/incremental).
        6. Processes the selected files (chunking, sub-chunking, queuing for embedding).
        7. Updates the ingestion log in the metadata store upon successful processing of the commit state.

        Args:
            repo_path: Path to the Git repository.
            commits: List of commit hashes to process, in chronological order.
            branch_ref: The branch name or target ref being processed (used as the key for
                        logging ingestion state in the metadata store).
            process_all_files: If True, process a full snapshot of all files at each commit
                               (for 'historical' mode). If False, process only files
                               added or modified in each commit (for 'historical_delta'
                               and 'incremental' modes).

        Returns:
            True if all commits in the list were processed successfully without critical
            errors that would halt the process (like log update failures). Returns False
            if any critical error occurred or if processing for any commit failed.
        """
        commit_task_id: Optional[TaskID] = None
        commits_iterable = commits # Use the raw list for iteration
        # Setup progress bar for commits if enabled.
        if self.progress_context:
            mode_str = "Historical" if process_all_files else "Delta/Incr"
            commit_task_id = self.progress_context.add_task(f"[magenta]Processing Commits ({mode_str}) for '{self.repo_name}'...", total=len(commits))
            # We will update progress manually inside the loop using advance=1.

        overall_success = True # Track if any commit processing failed critically.

        # Iterate through the list of commit hashes to process.
        for i, commit_hash in enumerate(commits_iterable):
            logger.info(f"--- Processing Commit {i+1}/{len(commits)}: {commit_hash[:7]} ---")
            commit_start_time = time.time()
            # Update queue size display in progress bar periodically.
            self._update_progress_queues()

            # --- 1. Checkout the specific commit ---
            # This modifies the working directory to the state of this commit.
            if not checkout_ref(repo_path, commit_hash):
                logger.error(f"Failed to checkout commit {commit_hash[:7]}. Skipping this commit and subsequent processing for it.")
                self.commits_failed_processing += 1 # Increment failure count.
                overall_success = False # Mark the run as having errors.
                # Update progress bar to show failure for this commit.
                if self.progress_context and commit_task_id: self.progress_context.update(commit_task_id, advance=1, description=f"[red]Commit {commit_hash[:7]} Checkout Failed[/]")
                continue # Move to the next commit in the list.

            # --- 2. Get Commit Metadata ---
            # Fetch details like author, date, message for this commit.
            commit_info = get_commit_details(repo_path, commit_hash)
            if not commit_info:
                logger.error(f"Failed to get details for commit {commit_hash[:7]}. Skipping processing for this commit's state.")
                self.commits_failed_processing += 1
                overall_success = False
                if self.progress_context and commit_task_id: self.progress_context.update(commit_task_id, advance=1, description=f"[red]Commit {commit_hash[:7]} Details Failed[/]")
                continue

            # --- 2a. Perform LLM Commit Analysis (if enabled) ---
            # Check if the feature is enabled and the commit has a message.
            if self.commit_analysis_llm_manager and commit_info.get('message'):
                # Call the helper function to analyze the message.
                analysis_result = self._analyze_commit_message(commit_info['message'])
                if analysis_result:
                    # Add the LLM's output to the commit_info dictionary.
                    # This analysis result will be included in the rich metadata
                    # prepared later in _process_files and stored if the external store is enabled.
                    commit_info['llm_commit_analysis'] = analysis_result
                    logger.debug(f"Added LLM analysis result to metadata for commit {commit_hash[:7]}.")
                # Note: _analyze_commit_message handles its own errors/logging and increments commits_analysis_failed.

            # --- 3. Determine Files to Process & Record History (for Delta/Incremental) ---
            files_to_process_paths: Optional[List[str]] = None # None signifies processing all files.
            processed_ok = False # Flag for success of file processing stages for *this* commit.

            if not process_all_files: # Delta or Incremental mode - need to find changed files.
                try:
                    # Get a map of changed files {relative_path: status_code}.
                    changed_files_map = get_changed_files(repo_path, commit_hash)
                    if changed_files_map is None:
                        # Handle case where git diff-tree fails.
                        raise GitExtractorError(f"get_changed_files returned None for commit {commit_hash[:7]}")

                    files_to_process_paths = [] # List of absolute paths for files to actually chunk/embed.
                    file_history_entries: List[Dict] = [] # List of records for the file_history table.
                    current_time = datetime.now(tz=timezone.utc) # Timestamp for history records.

                    # Iterate through all changes found by git diff-tree.
                    for file_path_rel, status in changed_files_map.items():
                        # Prepare record for the file_history table (includes A, M, D, R, T).
                        file_history_entries.append({
                            "repo_name": self.repo_name,
                            "file_path": file_path_rel, # Store relative path.
                            "commit_hash": commit_hash,
                            "status": status,
                            "timestamp": current_time
                        })
                        # Only add Added ('A') or Modified ('M') files to the list for chunking/embedding.
                        # Deleted ('D'), Renamed ('R'), TypeChanged ('T') files are recorded in history
                        # but their content at this commit isn't processed further here.
                        if status in ['A', 'M']:
                            files_to_process_paths.append(str(repo_path / file_path_rel)) # Need absolute path for processing.

                    logger.info(f"Commit {commit_hash[:7]}: Found {len(changed_files_map)} changed files. Processing {len(files_to_process_paths)} added/modified files.")

                    # Store the recorded file history changes in the metadata database.
                    if self.metadata_store_client and file_history_entries:
                        try:
                             self.metadata_store_client.add_file_history_batch(file_history_entries)
                             logger.debug(f"Recorded {len(file_history_entries)} file history entries for commit {commit_hash[:7]}.")
                        except Exception as hist_e:
                             # Log error but potentially continue processing A/M files?
                             # Failure to record history might impact future analysis but shouldn't stop ingestion.
                             logger.error(f"Failed to record file history for commit {commit_hash[:7]}: {hist_e}", exc_info=True)
                             # Consider if this should mark overall_success as False. For now, it doesn't halt.

                    # If only D/R/T changes occurred, skip the file processing stage for this commit.
                    if not files_to_process_paths:
                        logger.info(f"No files added or modified in commit {commit_hash[:7]}. Skipping file processing stage.")
                        processed_ok = True # Consider commit processed successfully if history was logged.
                    else:
                        # Process only the Added/Modified files by passing the specific list.
                        processed_ok = self._process_files(repo_path, commit_info, specific_files=files_to_process_paths)

                except Exception as diff_e:
                    # Catch errors during git diff-tree or history recording.
                    logger.error(f"Failed to get or record changed files for commit {commit_hash[:7]}: {diff_e}", exc_info=True)
                    self.commits_failed_processing += 1
                    overall_success = False
                    if self.progress_context and commit_task_id: self.progress_context.update(commit_task_id, advance=1, description=f"[red]Commit {commit_hash[:7]} Diff Failed[/]")
                    continue # Skip to next commit.
            else: # Historical mode (process all files).
                # Call file processing with specific_files=None to discover and process everything.
                processed_ok = self._process_files(repo_path, commit_info)

            # --- 4. Update Ingestion Log ---
            # This should happen *only* if the processing for the commit state was successful
            # (including history recording if applicable, and queuing chunks for A/M files).
            if processed_ok:
                self.processed_commits_count += 1 # Increment successful commit counter.
                # Update the log table in the metadata store to mark this commit as done for this branch/ref.
                if self.metadata_store_client:
                    try:
                        # Use branch_ref as the identifier for the log entry.
                        self.metadata_store_client.update_last_ingested_commit(self.repo_name, branch_ref, commit_hash)
                    except Exception as meta_e:
                         # Failure to update the log is critical as it breaks resumability/incrementality.
                         logger.error(f"CRITICAL: Failed to update ingestion log after processing commit {commit_hash[:7]}: {meta_e}. Ingestion state might be inconsistent.", exc_info=True)
                         overall_success = False # Mark the entire run as failed.
                         # Stop the entire ingestion process if state tracking fails.
                         if self.progress_context and commit_task_id: self.progress_context.update(commit_task_id, description=f"[bold red]CRITICAL: Log Update Failed![/]")
                         break # Exit the commit processing loop immediately.
            else:
                # If processing the commit state failed (e.g., file errors during _process_files).
                logger.error(f"Processing failed for commit {commit_hash[:7]}. Ingestion log NOT updated for this commit.")
                self.commits_failed_processing += 1
                overall_success = False
                # TODO: Add configuration option to stop on first commit failure?
                # For now, we continue processing subsequent commits but mark the run as failed overall.
                if self.progress_context and commit_task_id: self.progress_context.update(commit_task_id, description=f"[red]Commit {commit_hash[:7]} Processing Failed[/]")
                # continue # Continue is implicit at the end of the loop.

            # --- Loop Cleanup ---
            commit_duration = time.time() - commit_start_time
            logger.info(f"--- Finished Commit {commit_hash[:7]} (Duration: {commit_duration:.2f}s) ---")
            # Advance the main commit progress bar.
            if self.progress_context and commit_task_id:
                # Update description based on success for this *specific* commit.
                desc_status = "[green]OK" if processed_ok else "[red]FAIL"
                self.progress_context.update(commit_task_id, advance=1, description=f"[magenta]Processing Commits... Last: {commit_hash[:7]} {desc_status}[/]")
            # Update queue size display in progress bar.
            self._update_progress_queues()

        # --- Post-Loop: Wait for Queues ---
        # After iterating through all commits (or breaking early), wait for all queued items
        # (from the successfully processed commits) to be embedded and stored by the workers.
        logger.info("Commit processing loop finished. Waiting for worker queues to drain...")
        queue_wait_start_time = time.time()
        # Timeout to prevent hanging indefinitely if workers stall.
        queue_timeout_seconds = 300 # 5 minutes timeout for queue draining.

        # Loop while either queue still has items.
        while not self.embedding_queue.empty() or not self.storage_queue.empty():
            elapsed_wait = time.time() - queue_wait_start_time
            if elapsed_wait > queue_timeout_seconds:
                 # If timeout is reached, log an error and stop waiting.
                 logger.error(f"Timeout ({queue_timeout_seconds}s) waiting for worker queues to drain. Aborting wait. Some data might not be stored.")
                 overall_success = False # Mark run as failed if queues didn't drain properly.
                 break # Exit the waiting loop.

            # Log queue status periodically while waiting.
            logger.debug(f"Waiting for queues... Embedding Q: {self.embedding_queue.qsize()}, Storage Q: {self.storage_queue.qsize()} (Elapsed: {elapsed_wait:.0f}s)")
            self._update_progress_queues() # Update progress bar display.
            time.sleep(2) # Wait briefly before checking again.

        if overall_success: # Only log success if no timeout occurred.
             logger.info("Worker queues have drained successfully.")
        self._update_progress_queues() # Final update for queue display.

        # Update final description of the commit progress task.
        if commit_task_id and self.progress_context:
             final_desc = f"[green]Finished processing {len(commits)} commits[/]" if overall_success else f"[red]Finished processing commits ({self.commits_failed_processing} failed)[/]"
             # Mark the task as complete in the progress bar.
             self.progress_context.update(commit_task_id, description=final_desc, completed=len(commits))

        # Return the overall success status of the loop.
        return overall_success


    # --- Modified _process_files ---
    def _process_files(self, repo_path: Path, commit_info: Optional[Dict[str, Any]], specific_files: Optional[List[str]] = None) -> bool:
        """
        Processes a list of files (or all files if list is None) for the current commit state.

        This method handles the core logic for a single commit's file content:
        1. Determines the set of files to process (either all discovered files or a specific list).
        2. Iterates through each file.
        3. Calls the `ChunkingEngine` to get initial chunks based on file type.
        4. Checks each initial chunk's size against the embedding model's token limit.
        5. If a chunk is oversized, uses the `sub_chunker` to split it into smaller pieces.
        6. Prepares core metadata (path, repo, commit hash) and rich metadata (commit details,
           including potential LLM analysis results) for each final chunk (original or sub-chunk).
        7. Generates unique IDs for each final chunk, incorporating the commit hash.
        8. Puts tuples of (Chunk object, rich_metadata dictionary) onto the `embedding_queue`
           for background processing by the embedding workers.

        Args:
            repo_path: Absolute path to the root of the Git repository.
            commit_info: Dictionary containing details of the current commit being processed.
                         Expected to contain 'commit_hash'. May also contain 'llm_commit_analysis'
                         and other details fetched by `get_commit_details`. Can be None, but
                         this will cause errors in historical modes.
            specific_files: An optional list of *absolute* file paths to process. If provided
                            (typically in delta/incremental modes), only these files are processed.
                            If None (typically in snapshot/historical modes), all non-ignored files
                            within the `repo_path` at the current checkout state are discovered
                            and processed.

        Returns:
            True if all specified or discovered files were processed and queued without
            critical errors during the chunking/queuing phase for *this commit state*.
            Returns False if any file encountered an unrecoverable error during this process.
            Note: This does *not* guarantee successful embedding or storage by the workers.
        """
        # --- Ensure commit_hash is available ---
        # This is critical for generating unique chunk IDs across history.
        commit_hash = commit_info.get("commit_hash") if commit_info else None
        if not commit_hash:
            # In snapshot mode, we might proceed with a placeholder, but other modes require it.
            if self.mode != 'snapshot':
                logger.error(f"CRITICAL: Commit hash is missing in _process_files for {self.mode} mode. Cannot generate unique chunk IDs. Aborting processing for this state.")
                return False # Indicate failure for this commit state.
            else:
                commit_hash = "SNAPSHOT" # Use a placeholder for snapshot mode.
                logger.warning("Commit hash not available for snapshot mode. Using 'SNAPSHOT' placeholder in chunk IDs.")
        # --- End commit hash check ---

        # --- Prepare base rich metadata ONCE for all chunks related to this commit ---
        # This dictionary will be copied and augmented for each chunk queued.
        # It includes commit details and any LLM analysis results already performed.
        base_rich_metadata = {}
        # Only prepare if the external store is enabled (where rich metadata is stored).
        if self.metadata_store_client and commit_info:
            # Include all relevant commit details (excluding parent hashes for brevity).
            # This directly includes 'llm_commit_analysis' if it was added earlier.
            base_rich_metadata = {k: v for k, v in commit_info.items() if k != 'parent_hashes'}
            # Note: 'chunk_id' will be added individually later for each chunk.
        # --- End preparing base rich metadata ---


        files_to_process_iter: List[str] # Holds absolute paths
        processing_target_desc = "all discovered files" # Description for logging

        # Determine the list of files to process based on whether `specific_files` was provided.
        if specific_files is not None:
            # If a specific list is provided (for delta/incremental modes).
            files_to_process_iter = specific_files
            # Filter out any files that might not exist anymore (e.g., race condition with git checkout).
            # This ensures we only try to process files that are actually present.
            files_to_process_iter = [f for f in files_to_process_iter if Path(f).is_file()]
            processing_target_desc = f"{len(files_to_process_iter)} specific files"
        else:
            # If no specific list, discover all files respecting ignores (for snapshot/historical modes).
            logger.info(f"Discovering all files for commit {commit_hash[:7]}...")
            files_to_process_iter = list(discover_files(
                start_path=str(repo_path), # Start discovery from repo root
                excluded_dirs=self.config.discovery.excluded_dirs,
                excluded_files=self.config.discovery.excluded_files,
                use_gitignore=self.config.discovery.use_gitignore
            ))
            processing_target_desc = f"{len(files_to_process_iter)} discovered files"

        logger.info(f"Processing {processing_target_desc} for commit {commit_hash[:7]}...")
        # If no files need processing (e.g., empty commit, only deleted files in delta), return success.
        if not files_to_process_iter:
            logger.debug(f"No files to process for this state/commit {commit_hash[:7]}.")
            return True # Nothing to do is considered success for this stage.

        # --- Per-File Processing Loop ---
        # Reset counters for files processed *within this call* to _process_files.
        processed_files_in_call = 0
        files_with_errors_in_call = 0
        initial_chunks_in_call = 0
        final_chunks_queued_in_call = 0
        sub_chunked_in_call = 0

        # Setup progress bar for file processing if enabled.
        file_task_id: Optional[TaskID] = None
        files_iterable = files_to_process_iter # Use the determined list for iteration.
        if self.progress_context:
            # Create a sub-task for file processing progress within this commit/call.
            file_task_id = self.progress_context.add_task(f"[green]Files (Commit {commit_hash[:7]})", total=len(files_iterable))
            # We will update manually using advance=1 inside the loop.

        # Iterate through each absolute file path identified for processing.
        for file_abs_path_str in files_iterable:
            file_abs_path = Path(file_abs_path_str)
            # Calculate relative path for storage in metadata and logging (more user-friendly).
            try:
                file_rel_path = file_abs_path.relative_to(repo_path).as_posix()
            except ValueError:
                # Fallback if relative path calculation fails (should be rare).
                logger.warning(f"Could not determine relative path for {file_abs_path} within {repo_path}. Using absolute path for metadata.")
                file_rel_path = file_abs_path.as_posix()

            logger.debug(f"Processing file: {file_rel_path}")
            # Reset counters for the current file being processed.
            file_initial_chunks_count = 0
            file_sub_chunked_count_file = 0
            file_final_chunks_count = 0

            try:
                # --- 1. Initial Chunking ---
                # Use the chunking engine to get initial chunks based on file type/config.
                initial_chunks: List[Chunk] = self.chunking_engine.chunk_file(file_abs_path_str)
                file_initial_chunks_count = len(initial_chunks)
                # If chunking produced no chunks (e.g., empty file, unsupported type with no fallback), skip.
                if not initial_chunks:
                    logger.debug(f"No initial chunks generated for {file_rel_path}. Skipping.")
                    # Update progress even if skipped.
                    if self.progress_context and file_task_id: self.progress_context.update(file_task_id, advance=1)
                    continue # Skip to the next file.

                # Lists to hold the final chunks and their rich metadata for *this file*.
                processed_chunks_for_file: List[Chunk] = []
                # rich_metadata_for_file: List[Dict[str, Any]] = [] # Rich metadata is now prepared once per commit

                # --- 2. Sub-Chunking & Metadata Preparation ---
                # Iterate through the initially generated chunks for this file.
                for i, chunk in enumerate(initial_chunks):
                    # Check if the chunk exceeds the embedding model's token limit.
                    # Determine if size check is needed based on config.
                    should_check_size = self.max_embedding_request_tokens is not None and self.max_embedding_request_tokens > 0
                    token_count = -1 # Default value if size check is skipped.
                    is_oversized = False
                    if should_check_size:
                        try:
                            # Estimate token count using the appropriate tokenizer.
                            token_count = self.token_estimator(chunk.content)
                        except Exception as e:
                            # Log warning if estimation fails, proceed without size check for this chunk.
                            logger.warning(f"Token estimation failed for chunk {i} in {file_rel_path}, cannot check size: {e}")
                        # Check if estimated tokens exceed the configured limit.
                        if token_count > self.max_embedding_request_tokens:
                            is_oversized = True

                    # List to hold the final chunk(s) resulting from this initial chunk (original or sub-chunks).
                    sub_chunks_generated: List[Chunk] = []
                    if is_oversized:
                        # If oversized, split it using the secondary RecursiveCharacterTextSplitter.
                        logger.warning(f"Chunk {i} from {file_rel_path} ({token_count} tokens) exceeds limit ({self.max_embedding_request_tokens}). Applying sub-chunking.")
                        file_sub_chunked_count_file += 1 # Increment sub-chunk counter for this file.
                        try:
                            # Perform the split using the pre-initialized sub_chunker.
                            sub_chunk_texts = self.sub_chunker.split_text(chunk.content)
                            # Create new Chunk objects for each resulting sub-chunk.
                            for j, sub_text in enumerate(sub_chunk_texts):
                                if not sub_text.strip(): continue # Skip empty sub-chunks.
                                # Inherit metadata from the original chunk, add sub-chunk info.
                                sub_metadata = deepcopy(chunk.metadata)
                                # Ensure essential core metadata is present and add sub-chunk markers.
                                sub_metadata.update({
                                    "original_chunk_index": i,
                                    "sub_chunk_index": j,
                                    "chunk_method": "SubChunker", # Identify as sub-chunked.
                                    "file_path": file_rel_path, # Ensure relative path is stored.
                                    "repo_name": self.repo_name, # Ensure repo name is stored.
                                    "commit_hash": commit_hash # Ensure commit hash is stored.
                                })
                                # Create a unique ID for the sub-chunk, incorporating commit and indices.
                                # Original ID format might be like: filepath::type:index
                                # New format: filepath::commit_hash::type:index::sub:sub_index
                                original_id_parts = chunk.id.split('::')
                                base_id_part = original_id_parts[0] # Filepath part
                                type_index_part = "::".join(original_id_parts[1:]) # e.g., recursive:0 or antlr:MyClass:10-20
                                sub_chunk_id = f"{base_id_part}::{commit_hash}::{type_index_part}::sub:{j}"
                                # Create the new Chunk object for the sub-chunk.
                                sub_chunks_generated.append(Chunk(id=sub_chunk_id, content=sub_text, metadata=sub_metadata))
                            logger.debug(f"Created {len(sub_chunks_generated)} sub-chunks for oversized chunk {i}.")
                        except Exception as sub_e:
                            # Log error if sub-chunking fails and skip this oversized chunk.
                            logger.error(f"Failed to sub-chunk oversized chunk {i} from {file_rel_path}: {sub_e}", exc_info=True)
                            files_with_errors_in_call += 1 # Count file error.
                            continue # Skip to the next initial chunk.
                    else:
                        # If not oversized, ensure core metadata is present and update the ID to include commit hash.
                        chunk.metadata.update({
                            "file_path": file_rel_path,
                            "repo_name": self.repo_name,
                            "commit_hash": commit_hash # Add commit hash.
                        })
                        # Update the original chunk's ID to include the commit hash for uniqueness across history.
                        original_id_parts = chunk.id.split('::')
                        base_id_part = original_id_parts[0] # Filepath part
                        type_index_part = "::".join(original_id_parts[1:]) # e.g., recursive:0
                        chunk.id = f"{base_id_part}::{commit_hash}::{type_index_part}"
                        # Add the original (now updated) chunk to the list.
                        sub_chunks_generated.append(chunk)

                    # Add the resulting chunk(s) (original or sub-chunks) to the list for this file.
                    processed_chunks_for_file.extend(sub_chunks_generated)

                # --- 3. Queue Chunks for Embedding ---
                # After processing all initial chunks for the file, queue the final resulting chunks.
                for final_chunk in processed_chunks_for_file:
                    # Prepare the rich metadata dictionary for this specific chunk.
                    # Start by copying the base rich metadata prepared for the commit.
                    chunk_rich_meta = deepcopy(base_rich_metadata)
                    # Add the unique chunk_id to link this rich metadata record.
                    chunk_rich_meta["chunk_id"] = final_chunk.id
                    # Put the tuple (Chunk object, rich_metadata dict) onto the embedding queue.
                    # The embedding worker will handle embedding the Chunk.content.
                    # The storage worker will handle storing the Chunk's core metadata (from Chunk.metadata)
                    # and the separate rich_metadata dict.
                    self.embedding_queue.put((final_chunk, chunk_rich_meta))
                    # Increment counters for tracking progress.
                    self.total_queued_for_embedding += 1 # Global counter for items queued.
                    file_final_chunks_count += 1 # Counter for chunks queued from this file.

                # Update statistics for this successfully processed file.
                initial_chunks_in_call += file_initial_chunks_count
                final_chunks_queued_in_call += file_final_chunks_count
                sub_chunked_in_call += file_sub_chunked_count_file
                processed_files_in_call += 1

            except Exception as e:
                # Catch errors during chunking or processing for a specific file.
                logger.error(f"Error processing file {file_rel_path} at commit {commit_hash[:7]}: {e}", exc_info=True)
                files_with_errors_in_call += 1 # Increment error count for this call.

            # Advance the file progress bar after processing each file (whether success or failure).
            if self.progress_context and file_task_id:
                self.progress_context.update(file_task_id, advance=1)
            # Update queue size display periodically within the file loop for responsiveness.
            self._update_progress_queues()

        # --- Post-File Loop Updates ---
        # Update the pipeline's overall statistics with counts accumulated during this call.
        self.processed_files_total += processed_files_in_call
        self.files_with_errors_total += files_with_errors_in_call
        self.total_initial_chunks += initial_chunks_in_call
        # Use final_chunks_queued_in_call to update the total queued for storage count.
        self.total_queued_for_storage += final_chunks_queued_in_call
        self.sub_chunked_count += sub_chunked_in_call

        # Stop the file progress task for this commit/call once all files are processed.
        if file_task_id and self.progress_context:
             self.progress_context.stop_task(file_task_id)
             # Optionally hide the task or update description to indicate completion for this commit.
             self.progress_context.update(file_task_id, visible=False)


        logger.info(f"Finished queuing chunks for commit {commit_hash[:7]}. Files processed in call: {processed_files_in_call}, Errors in call: {files_with_errors_in_call}, Chunks Queued in call: {final_chunks_queued_in_call}")

        # Return True if no file processing errors occurred *within this call*.
        # This indicates that chunking and queuing were successful for the files attempted.
        # It does *not* guarantee successful embedding or storage by the workers yet.
        return files_with_errors_in_call == 0

    # --- Log Summary ---
    # (Function remains the same as previous version - documentation preserved)
    def _log_summary(self, overall_success: bool):
        """Logs the final summary of the ingestion process."""
        end_time = time.time()
        duration = end_time - self.start_time
        duration_str = time.strftime("%H:%M:%S", time.gmtime(duration))
        status = "[bold green]Completed Successfully[/]" if overall_success else "[bold red]Completed with Errors[/]"
        final_emb_qsize = self.embedding_queue.qsize()
        final_sto_qsize = self.storage_queue.qsize()

        logger.info(f"Ingestion run for '{self.repo_name}' ({self.target_ref}, Mode: {self.mode}) finished. Status: {'Success' if overall_success else 'Errors Encountered'}")

        summary_data = [
            ["Mode", self.mode],
            ["Target Reference", self.target_ref],
            ["Commits Processed", f"{self.processed_commits_count:,}"],
            ["Commits Failed/Skipped", f"{self.commits_failed_processing:,}"],
            ["Commit Analysis Failures", f"{self.commits_analysis_failed:,}"], # Added stat
            ["Files Processed", f"{self.processed_files_total:,}"],
            ["Files with Errors", f"{self.files_with_errors_total:,}"],
            ["Git Checkout Failed (Initial)", "Yes" if self.git_checkout_failed else "No"],
            ["Commit Details Failed (Initial)", "Yes" if self.commit_details_failed_initial else "No"],
            ["Initial Chunks Generated", f"{self.total_initial_chunks:,}"],
            ["Oversized Chunks Sub-Chunked", f"{self.sub_chunked_count:,}"],
            ["Chunks Queued for Embedding", f"{self.total_queued_for_embedding:,}"],
            ["Chunks Queued for Storage", f"{self.total_queued_for_storage:,}"],
            # ["Chunks Successfully Stored", f"{self.total_stored_count:,}"], # Requires feedback from storage worker
            ["Final Embedding Queue Size", final_emb_qsize],
            ["Final Storage Queue Size", final_sto_qsize],
            ["Database Path", self.config.database.path],
            ["Collection Name", self.config.database.collection_name],
            ["Metadata Store Enabled", self.metadata_store_client is not None],
            ["Metadata Store Path", self.config.metadata_store.path if self.metadata_store_client and self.config.metadata_store.type == 'sqlite' else "N/A"],
            ["Embedding Model", f"{self.embedding_config.model_name} ({self.embedding_config.provider})"],
            ["Embedding Workers", self.config.ingestion.embedding_workers],
            ["Total Time Taken", duration_str]
        ]

        summary_table_str = "\n".join([f"{item[0]}: {item[1]}" for item in summary_data])
        if tabulate:
            try:
                summary_table_str = tabulate(summary_data, headers=["Metric", "Value"], tablefmt="heavy_grid")
            except Exception as tab_e:
                 logger.warning(f"Failed to format summary with tabulate: {tab_e}")

        summary_title = f"\n--- Ingestion Summary: '{self.repo_name}' (Ref: {self.target_ref}, Mode: {self.mode}) ---"
        if self.progress_context:
            from rich import print as rprint
            rprint(summary_title)
            rprint(f"Status: {status}")
            rprint(summary_table_str)
        else:
            print(summary_title)
            print(f"Status: {'Success' if overall_success else 'Errors'}")
            print(summary_table_str)

        logger.info(f"\n--- Ingestion Summary: '{self.repo_name}' (Ref: {self.target_ref}, Mode: {self.mode}) ---\nStatus: {'Success' if overall_success else 'Errors'}\n" + summary_table_str)

        if final_emb_qsize > 0 or final_sto_qsize > 0:
             warning_msg = f"Queues were not empty at the end of ingestion (Embedding: {final_emb_qsize}, Storage: {final_sto_qsize}). Some items may not have been fully processed or stored."
             logger.warning(warning_msg)
             if self.progress_context: rprint(f"[bold yellow]Warning:[/bold yellow] {warning_msg}")
             else: print(f"Warning: {warning_msg}")
