# semantiscan/pipelines/ingest.py

import logging
import time
import traceback # For detailed error logging in commit loop
from typing import List, Callable, Optional, Dict, Any, Tuple, Literal
from copy import deepcopy
from pathlib import Path
import queue # For thread-safe queues
import threading # For worker threads
import functools # For partial function application

# Import necessary components
from semantiscan.config.models import AppConfig, EmbeddingModelConfig
from semantiscan.core.chunking.engine import ChunkingEngine
from semantiscan.core.embedding.manager import EmbeddingManager
from semantiscan.core.vector_db.chromadb_client import ChromaDBClient
from semantiscan.core.git.extractor import (
    GitExtractorError, get_commit_details, checkout_ref, get_current_commit_hash,
    get_commit_history, resolve_ref_to_commit, get_changed_files # Added get_changed_files
)
from semantiscan.core.metadata.store_client import MetadataStoreClient
from semantiscan.utils.file_utils import discover_files
from semantiscan.data_models import Chunk

# Import secondary chunker
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Import Rich Progress for type hinting and conditional use
try:
    from rich.progress import Progress, TaskID
except ImportError:
    Progress = None
    TaskID = None # Define TaskID as None if rich is not available

# Import tokenizer for checking chunk size (optional)
try:
    import tiktoken
except ImportError:
    tiktoken = None

# Import tabulate for formatting summary
try:
    from tabulate import tabulate
except ImportError:
    tabulate = None
    logging.warning("tabulate library not found. Summary formatting will be basic. Run 'pip install tabulate'")

logger = logging.getLogger(__name__)

# --- Constants for Queue Management ---
# Using None as a sentinel value to signal workers to stop
SENTINEL = None
# Define queue sizes (can be made configurable later)
EMBEDDING_QUEUE_MAX_SIZE = 1000 # Max chunks waiting for embedding
STORAGE_QUEUE_MAX_SIZE = 500   # Max embedded results waiting for storage

# Helper function to get token estimator (remains the same)
def get_embedding_token_estimator(emb_config: EmbeddingModelConfig) -> Callable[[str], int]:
    """Gets a tokenizer function for estimating embedding tokens."""
    tokenizer = None
    if tiktoken and emb_config.tokenizer_name:
        try:
            tokenizer = tiktoken.get_encoding(emb_config.tokenizer_name)
            logger.info(f"Using tokenizer '{emb_config.tokenizer_name}' for embedding size estimation.")
        except Exception as e:
            logger.warning(f"Failed to load tokenizer '{emb_config.tokenizer_name}' for embedding check: {e}. Using fallback.")
    elif tiktoken and emb_config.provider == "openai": # Default for OpenAI
         try:
             tokenizer = tiktoken.get_encoding("cl100k_base")
             logger.info("Using 'cl100k_base' tokenizer for embedding size estimation.")
         except Exception as e:
             logger.warning(f"Failed to load 'cl100k_base' tokenizer: {e}. Using fallback.")

    if tokenizer:
        return lambda text: len(tokenizer.encode(text, disallowed_special=()))
    else:
        logger.debug("Using fallback token estimator (char count / 4) for embedding size check.")
        return lambda text: max(1, len(text) // 4) # Ensure at least 1

# --- Worker Functions ---

def embedding_worker(
    worker_id: int,
    config: AppConfig, # Pass full config for embedding manager init
    embedding_queue: queue.Queue,
    storage_queue: queue.Queue,
    progress_context: Optional[Progress] = None,
    worker_task_id: Optional[TaskID] = None,
    processed_counter: Optional[threading.Event] = None # Event for tracking processed items
):
    """Worker function to generate embeddings for chunks."""
    logger.info(f"Embedding Worker-{worker_id} started.")
    try:
        # Each worker needs its own embedding manager instance if models are not thread-safe
        # or if API clients need separate instances. SentenceTransformers are generally thread-safe,
        # but API clients might benefit from separate instances depending on the library.
        # For simplicity here, we create separate managers.
        default_emb_key = config.embeddings.default_model
        embedding_config = config.embeddings.models[default_emb_key]
        embedding_manager = EmbeddingManager(embedding_config)
        logger.info(f"Embedding Worker-{worker_id} initialized embedding manager for model '{embedding_config.model_name}'.")
    except Exception as e:
        logger.critical(f"Embedding Worker-{worker_id} failed to initialize embedding manager: {e}", exc_info=True)
        # Signal failure? How to handle this? For now, just exit the worker.
        return

    batch_size = 50 # Process items in batches for efficiency (configurable?)
    batch: List[Tuple[Chunk, Dict[str, Any]]] = []

    while True:
        try:
            # Get item from queue (chunk, rich_metadata dict)
            item = embedding_queue.get(timeout=1) # Timeout to allow checking loop condition

            if item is SENTINEL:
                logger.info(f"Embedding Worker-{worker_id} received sentinel. Processing final batch...")
                # Process any remaining items in the batch before exiting
                if batch:
                    try:
                        chunks_in_batch = [item[0] for item in batch]
                        rich_metadata_in_batch = [item[1] for item in batch]
                        embeddings = embedding_manager.get_embeddings([c.content for c in chunks_in_batch])
                        if len(embeddings) == len(chunks_in_batch):
                            for i, emb in enumerate(embeddings):
                                storage_queue.put((chunks_in_batch[i], emb, rich_metadata_in_batch[i]))
                        else:
                             logger.error(f"Worker-{worker_id}: Mismatch between chunks ({len(chunks_in_batch)}) and embeddings ({len(embeddings)}) in final batch.")
                    except Exception as e:
                        logger.error(f"Embedding Worker-{worker_id} error processing final batch: {e}", exc_info=True)
                embedding_queue.task_done() # Mark sentinel as processed
                logger.info(f"Embedding Worker-{worker_id} finished.")
                break # Exit the loop

            # Add item to batch
            batch.append(item)

            # Process batch if full
            if len(batch) >= batch_size:
                logger.debug(f"Worker-{worker_id} processing batch of {len(batch)} chunks.")
                try:
                    chunks_in_batch = [item[0] for item in batch]
                    rich_metadata_in_batch = [item[1] for item in batch]
                    embeddings = embedding_manager.get_embeddings([c.content for c in chunks_in_batch])
                    if len(embeddings) == len(chunks_in_batch):
                        for i, emb in enumerate(embeddings):
                            # Put (chunk, embedding, rich_metadata) onto storage queue
                            storage_queue.put((chunks_in_batch[i], emb, rich_metadata_in_batch[i]))
                        if progress_context and worker_task_id:
                            progress_context.update(worker_task_id, advance=len(batch))
                    else:
                         logger.error(f"Worker-{worker_id}: Mismatch between chunks ({len(chunks_in_batch)}) and embeddings ({len(embeddings)}) in batch.")
                except Exception as e:
                    logger.error(f"Embedding Worker-{worker_id} error processing batch: {e}", exc_info=True)
                    # Handle error - skip batch? Retry?
                finally:
                    batch = [] # Clear batch after processing or error

            embedding_queue.task_done() # Mark item as processed

        except queue.Empty:
            # Queue was empty, continue loop to check for sentinel or new items
            # Process any remaining items in the batch if the queue is empty for a while?
            if batch:
                logger.debug(f"Worker-{worker_id} processing remaining batch of {len(batch)} chunks due to queue timeout.")
                try:
                    chunks_in_batch = [item[0] for item in batch]
                    rich_metadata_in_batch = [item[1] for item in batch]
                    embeddings = embedding_manager.get_embeddings([c.content for c in chunks_in_batch])
                    if len(embeddings) == len(chunks_in_batch):
                        for i, emb in enumerate(embeddings):
                            storage_queue.put((chunks_in_batch[i], emb, rich_metadata_in_batch[i]))
                        if progress_context and worker_task_id:
                            progress_context.update(worker_task_id, advance=len(batch))
                    else:
                         logger.error(f"Worker-{worker_id}: Mismatch between chunks ({len(chunks_in_batch)}) and embeddings ({len(embeddings)}) in remaining batch.")
                except Exception as e:
                    logger.error(f"Embedding Worker-{worker_id} error processing remaining batch: {e}", exc_info=True)
                finally:
                    batch = [] # Clear batch
            continue
        except Exception as e:
            logger.error(f"Embedding Worker-{worker_id} encountered unexpected error: {e}", exc_info=True)
            # Ensure task_done is called even on unexpected errors if item was retrieved
            if item is not SENTINEL:
                embedding_queue.task_done()


def storage_worker(
    db_client: ChromaDBClient,
    metadata_store_client: Optional[MetadataStoreClient],
    storage_queue: queue.Queue,
    progress_context: Optional[Progress] = None,
    storage_task_id: Optional[TaskID] = None,
    processed_counter: Optional[threading.Event] = None # Event for tracking processed items
):
    """Worker function to store chunks, embeddings, and metadata."""
    logger.info("Storage Worker started.")
    batch_size = 100 # Database batch size (configurable?)
    chunk_batch: List[Chunk] = []
    embedding_batch: List[List[float]] = []
    rich_metadata_batch: List[Dict[str, Any]] = []
    total_processed = 0

    while True:
        try:
            # Get item from queue (chunk, embedding, rich_metadata)
            item = storage_queue.get(timeout=1) # Use timeout

            if item is SENTINEL:
                logger.info("Storage Worker received sentinel. Processing final batch...")
                # Process any remaining items in the batch before exiting
                if chunk_batch:
                    try:
                        db_client.add_chunks(chunk_batch, embedding_batch)
                        if metadata_store_client and rich_metadata_batch:
                            metadata_store_client.add_metadata_batch(rich_metadata_batch)
                        total_processed += len(chunk_batch)
                        if progress_context and storage_task_id:
                            progress_context.update(storage_task_id, advance=len(chunk_batch))
                    except Exception as e:
                        logger.error(f"Storage Worker error processing final batch: {e}", exc_info=True)
                storage_queue.task_done() # Mark sentinel as processed
                logger.info(f"Storage Worker finished. Total items processed: {total_processed}")
                break # Exit the loop

            # Add item to batch
            chunk, embedding, rich_metadata = item
            chunk_batch.append(chunk)
            embedding_batch.append(embedding)
            if rich_metadata: # Only add if not None/empty
                rich_metadata_batch.append(rich_metadata)

            # Process batch if full
            if len(chunk_batch) >= batch_size:
                logger.debug(f"Storage worker processing batch of {len(chunk_batch)} items.")
                try:
                    db_client.add_chunks(chunk_batch, embedding_batch)
                    # Store rich metadata only if the client exists and there's data
                    if metadata_store_client and rich_metadata_batch:
                        metadata_store_client.add_metadata_batch(rich_metadata_batch)
                    total_processed += len(chunk_batch)
                    if progress_context and storage_task_id:
                        progress_context.update(storage_task_id, advance=len(chunk_batch))
                except Exception as e:
                    logger.error(f"Storage Worker error processing batch: {e}", exc_info=True)
                    # Handle error - skip batch? Retry? Log failed IDs?
                finally:
                    # Clear batches regardless of success/failure for this batch
                    chunk_batch = []
                    embedding_batch = []
                    rich_metadata_batch = []

            storage_queue.task_done() # Mark item as processed

        except queue.Empty:
            # Queue was empty, continue loop to check for sentinel or new items
            # Process remaining items if queue is empty?
            if chunk_batch:
                logger.debug(f"Storage worker processing remaining batch of {len(chunk_batch)} items due to queue timeout.")
                try:
                    db_client.add_chunks(chunk_batch, embedding_batch)
                    if metadata_store_client and rich_metadata_batch:
                        metadata_store_client.add_metadata_batch(rich_metadata_batch)
                    total_processed += len(chunk_batch)
                    if progress_context and storage_task_id:
                        progress_context.update(storage_task_id, advance=len(chunk_batch))
                except Exception as e:
                    logger.error(f"Storage Worker error processing remaining batch: {e}", exc_info=True)
                finally:
                    chunk_batch = []
                    embedding_batch = []
                    rich_metadata_batch = []
            continue
        except Exception as e:
            logger.error(f"Storage Worker encountered unexpected error: {e}", exc_info=True)
            # Ensure task_done is called even on unexpected errors if item was retrieved
            if item is not SENTINEL:
                storage_queue.task_done()

# --- Updated IngestionPipeline Class ---

class IngestionPipeline:
    """Orchestrates the file ingestion process for Git repositories."""

    def __init__(self, config: AppConfig, progress_context: Optional[Progress] = None):
        """
        Initializes the IngestionPipeline.

        Args:
            config: The application configuration.
            progress_context: An optional rich.progress.Progress context manager.
        """
        self.config = config
        self.progress_context = progress_context
        self.chunking_engine = ChunkingEngine(config.chunking)

        # Embedding Manager (Main thread uses this for setup/checks)
        self.default_emb_key = config.embeddings.default_model
        if self.default_emb_key not in config.embeddings.models:
             raise ValueError(f"Default embedding model '{self.default_emb_key}' not defined in configuration.")
        self.embedding_config = config.embeddings.models[self.default_emb_key]
        # We still initialize one here for token estimation, but workers will create their own
        self.embedding_manager = EmbeddingManager(self.embedding_config)
        self.token_estimator = get_embedding_token_estimator(self.embedding_config)
        self.max_embedding_request_tokens = self.embedding_config.max_request_tokens or None

        # Vector DB Client (Shared instance, ensure ChromaDBClient is thread-safe or use appropriate locking if needed)
        # ChromaDB client is generally thread-safe for reads/writes to different collections or independent operations.
        # Concurrent writes to the *same* collection might need care depending on backend/version. Check ChromaDB docs.
        self.db_client = ChromaDBClient(
            path=config.database.path,
            collection_name=config.database.collection_name
        )

        # Metadata Store Client (Shared instance, ensure thread-safety)
        # SQLite default connection with check_same_thread=False requires careful handling if multiple threads write.
        # Using autocommit and separate cursors per operation *should* be okay for this pipeline's structure.
        self.metadata_store_client: Optional[MetadataStoreClient] = None
        if config.metadata_store.enable:
            if config.metadata_store.type == "sqlite":
                if not config.metadata_store.path:
                    raise ValueError("SQLite metadata store enabled but path is not configured.")
                try:
                    self.metadata_store_client = MetadataStoreClient(
                        db_path=config.metadata_store.path,
                        chunk_table_name=config.metadata_store.table_name,
                        log_table_name=config.metadata_store.ingestion_log_table_name,
                        file_history_table_name=config.metadata_store.file_history_table_name # Pass new table name
                    )
                    logger.info(f"Initialized SQLite metadata store at: {config.metadata_store.path}")
                except Exception as e:
                    logger.error(f"Failed to initialize SQLite metadata store: {e}", exc_info=True)
                    self.metadata_store_client = None
                    logger.warning("Disabling external metadata storage due to initialization error.")
            else:
                logger.warning(f"Unsupported metadata store type '{config.metadata_store.type}'. Disabling.")

        # Sub-chunker
        sub_chunker_params = config.chunking.parameters.SubChunker
        self.sub_chunker = RecursiveCharacterTextSplitter(
            chunk_size=sub_chunker_params.chunk_size,
            chunk_overlap=sub_chunker_params.chunk_overlap
        )
        logger.info(f"Sub-chunker initialized: size={sub_chunker_params.chunk_size}, overlap={sub_chunker_params.chunk_overlap}")

        # --- Queues ---
        self.embedding_queue = queue.Queue(maxsize=EMBEDDING_QUEUE_MAX_SIZE)
        self.storage_queue = queue.Queue(maxsize=STORAGE_QUEUE_MAX_SIZE)

        # --- Worker Threads ---
        self.embedding_workers: List[threading.Thread] = []
        self.storage_worker_thread: Optional[threading.Thread] = None

        # --- Progress Task IDs ---
        self.emb_queue_task_id: Optional[TaskID] = None
        self.storage_queue_task_id: Optional[TaskID] = None
        self.emb_worker_task_ids: List[TaskID] = []
        self.storage_worker_task_id: Optional[TaskID] = None

        # --- Statistics Tracking ---
        self._reset_stats()

    def _reset_stats(self):
        """Resets statistics for a new ingestion run."""
        self.processed_files_total = 0
        self.processed_commits_count = 0
        self.total_initial_chunks = 0
        self.total_final_chunks = 0 # This will now be tracked by storage worker
        self.sub_chunked_count = 0
        self.files_with_errors_total = 0
        self.commits_failed_processing = 0
        self.git_checkout_failed = False
        self.commit_details_failed_initial = False
        self.start_time = 0.0
        self.repo_name = ""
        self.target_ref = ""
        self.mode = "snapshot"
        self.total_queued_for_embedding = 0 # Track items put onto embedding queue
        self.total_queued_for_storage = 0 # Track items put onto storage queue
        self.total_stored_count = 0 # Track items successfully stored

    def _start_workers(self):
        """Starts the embedding and storage worker threads."""
        logger.info("Starting worker threads...")
        num_embedding_workers = self.config.ingestion.embedding_workers

        # --- Start Embedding Workers ---
        self.embedding_workers = []
        self.emb_worker_task_ids = []
        for i in range(num_embedding_workers):
            worker_task_id = None
            if self.progress_context:
                worker_task_id = self.progress_context.add_task(f"[cyan]Embed Worker {i+1}", total=None, visible=False) # Start hidden
                self.emb_worker_task_ids.append(worker_task_id)

            worker = threading.Thread(
                target=embedding_worker,
                args=(
                    i + 1,
                    self.config, # Pass full config
                    self.embedding_queue,
                    self.storage_queue,
                    self.progress_context,
                    worker_task_id
                ),
                daemon=True # Daemon threads exit when the main program exits
            )
            worker.start()
            self.embedding_workers.append(worker)
            logger.info(f"Embedding Worker-{i+1} started.")

        # --- Start Storage Worker ---
        if self.progress_context:
            self.storage_worker_task_id = self.progress_context.add_task("[blue]Storage Worker", total=None, visible=False) # Start hidden

        self.storage_worker_thread = threading.Thread(
            target=storage_worker,
            args=(
                self.db_client,
                self.metadata_store_client,
                self.storage_queue,
                self.progress_context,
                self.storage_worker_task_id
            ),
            daemon=True
        )
        self.storage_worker_thread.start()
        logger.info("Storage Worker started.")

        # --- Add Queue Monitoring Tasks ---
        if self.progress_context:
            self.emb_queue_task_id = self.progress_context.add_task("[yellow]Embedding Queue", total=EMBEDDING_QUEUE_MAX_SIZE, start=False)
            self.storage_queue_task_id = self.progress_context.add_task("[green]Storage Queue", total=STORAGE_QUEUE_MAX_SIZE, start=False)


    def _stop_workers(self):
        """Signals workers to stop and waits for them to finish."""
        logger.info("Stopping worker threads...")

        # Signal embedding workers to stop by adding sentinels
        for _ in self.embedding_workers:
            self.embedding_queue.put(SENTINEL)
        logger.debug(f"Sent {len(self.embedding_workers)} sentinels to embedding queue.")

        # Wait for embedding workers to finish processing remaining items
        logger.info("Waiting for embedding workers to finish...")
        for i, worker in enumerate(self.embedding_workers):
            worker.join(timeout=60) # Add timeout
            if worker.is_alive():
                 logger.warning(f"Embedding worker {i+1} did not finish within timeout.")
            else:
                 logger.info(f"Embedding worker {i+1} finished.")

        # Signal storage worker to stop
        self.storage_queue.put(SENTINEL)
        logger.debug("Sent sentinel to storage queue.")

        # Wait for storage worker to finish
        logger.info("Waiting for storage worker to finish...")
        if self.storage_worker_thread:
            self.storage_worker_thread.join(timeout=120) # Longer timeout for storage
            if self.storage_worker_thread.is_alive():
                 logger.warning("Storage worker did not finish within timeout.")
            else:
                 logger.info("Storage worker finished.")

        # --- Final queue joins (optional but good practice) ---
        # Wait for all tasks in queues to be processed before declaring finished
        # Note: This might block indefinitely if a worker died unexpectedly without task_done()
        # logger.info("Waiting for embedding queue to be fully processed...")
        # self.embedding_queue.join()
        # logger.info("Embedding queue processed.")
        # logger.info("Waiting for storage queue to be fully processed...")
        # self.storage_queue.join()
        # logger.info("Storage queue processed.")

        logger.info("All worker threads stopped.")


    def _update_progress_queues(self):
        """Updates the progress bar for queue sizes."""
        if self.progress_context and self.emb_queue_task_id and self.storage_queue_task_id:
            try:
                emb_qsize = self.embedding_queue.qsize()
                sto_qsize = self.storage_queue.qsize()
                self.progress_context.update(self.emb_queue_task_id, completed=emb_qsize, visible=emb_qsize > 0)
                self.progress_context.update(self.storage_queue_task_id, completed=sto_qsize, visible=sto_qsize > 0)
            except Exception as e:
                # Handle potential errors if queues are accessed unexpectedly
                logger.warning(f"Could not update queue progress: {e}")

    # --- run method ---
    def run(self,
            repo_path: Path,
            repo_name: str,
            target_ref: str,
            mode: Literal['snapshot', 'historical', 'historical_delta', 'incremental'],
            start_ref_override: Optional[str] = None):
        """
        Executes the ingestion pipeline based on the specified mode using parallel workers.
        """
        self._reset_stats()
        self.start_time = time.time()
        self.repo_name = repo_name
        self.target_ref = target_ref
        self.mode = mode

        logger.info(f"Starting ingestion run: Mode='{mode}', Repo='{repo_name}', TargetRef='{target_ref}'")
        if start_ref_override: logger.info(f"Historical Start Override: '{start_ref_override}'")
        logger.info(f"Embedding Workers: {self.config.ingestion.embedding_workers}")
        logger.info(f"Using embedding model: {self.default_emb_key} (Max Req Tokens: {self.max_embedding_request_tokens or 'N/A'})")
        logger.info(f"External Metadata Store Enabled: {self.metadata_store_client is not None}")

        # --- Pre-run checks ---
        if mode in ['historical', 'historical_delta', 'incremental'] and not self.metadata_store_client:
            logger.critical(f"Ingestion mode '{mode}' requires the external metadata store, but it's not available/enabled.")
            print(f"\nERROR: Ingestion mode '{mode}' requires the external metadata store to be enabled in config.")
            return

        original_commit = get_current_commit_hash(repo_path)
        if not original_commit:
             logger.warning(f"Could not determine original Git state for repo '{repo_name}'. Will not be able to restore.")

        # --- Start Workers ---
        self._start_workers()

        # --- Main Logic Branching ---
        success = False
        try:
            if mode == 'snapshot':
                success = self._run_snapshot(repo_path, target_ref)
            elif mode == 'historical':
                success = self._run_historical(repo_path, target_ref, start_ref_override)
            elif mode == 'historical_delta':
                success = self._run_historical_delta(repo_path, target_ref, start_ref_override) # Call new method
            elif mode == 'incremental':
                success = self._run_incremental(repo_path, target_ref)
            else:
                logger.error(f"Unknown ingestion mode: '{mode}'")

        except Exception as e:
            logger.critical(f"Unhandled exception during ingestion run (Mode: {mode}): {e}", exc_info=True)
            print(f"\nFATAL ERROR during ingestion. Check logs. Error: {e}")
            success = False
        finally:
            # --- Stop Workers ---
            # Ensure workers are stopped regardless of success/failure
            self._stop_workers()

            # --- Restore Original Git State ---
            if original_commit:
                logger.info(f"Attempting to restore original Git state ({original_commit[:7]}) for {repo_path}...")
                if not checkout_ref(repo_path, original_commit):
                    logger.warning(f"Failed to restore original Git state '{original_commit}' for repo '{repo_name}'. Repository might be left in an altered state.")
                else:
                    logger.info("Restored original Git state.")
            else:
                logger.warning(f"Could not determine original Git state for repo '{repo_name}'. Cannot restore automatically.")

            # --- Summary Reporting ---
            # TODO: Get final stored count from storage worker if possible
            # For now, use total_queued_for_storage as an approximation
            self.total_final_chunks = self.total_queued_for_storage
            self._log_summary(success)

    # --- Snapshot Mode ---
    def _run_snapshot(self, repo_path: Path, target_ref: str) -> bool:
        """Runs the ingestion for a single snapshot state."""
        logger.info(f"Running in SNAPSHOT mode for ref '{target_ref}'.")
        checkout_success = checkout_ref(repo_path, target_ref)
        if not checkout_success:
            logger.critical(f"Failed to checkout Git reference '{target_ref}'. Aborting.")
            self.git_checkout_failed = True
            return False

        commit_info = None
        try:
            commit_hash = resolve_ref_to_commit(repo_path, target_ref)
            if commit_hash: commit_info = get_commit_details(repo_path, commit_hash)
            if not commit_info: self.commit_details_failed_initial = True; logger.error(f"Could not get commit details for ref '{target_ref}'.")
            else: logger.info(f"Processing snapshot for Commit: {commit_info.get('commit_hash')[:7]}")
        except Exception as e: self.commit_details_failed_initial = True; logger.error(f"Error getting commit details: {e}")

        # Process all files at this state
        processed_ok = self._process_files(repo_path, commit_info) # Use generic file processor
        if processed_ok: self.processed_commits_count = 1
        return processed_ok

    # --- Historical Mode (Full Snapshot per Commit) ---
    def _run_historical(self, repo_path: Path, target_ref: str, start_ref_override: Optional[str]) -> bool:
        """Runs commit-by-commit ingestion, processing full snapshots."""
        if not self.metadata_store_client: return False
        logger.info(f"Running in HISTORICAL mode up to ref '{target_ref}'.")

        end_commit_hash = resolve_ref_to_commit(repo_path, target_ref)
        if not end_commit_hash: logger.critical(f"Cannot resolve target ref '{target_ref}'. Aborting."); return False

        start_commit_hash = self._determine_start_commit(repo_path, target_ref, start_ref_override)
        # If start_ref_override was invalid, start_commit_hash might be None or the last ingested

        commits_to_process = get_commit_history(repo_path, end_commit_hash, start_commit_hash)
        if commits_to_process is None: logger.critical("Failed to retrieve commit history."); return False
        if not commits_to_process: logger.info("No new commits found to process."); return True

        logger.info(f"Found {len(commits_to_process)} commits for historical ingestion.")
        return self._process_commit_loop(repo_path, commits_to_process, target_ref, process_all_files=True)


    # --- NEW: Historical Delta Mode ---
    def _run_historical_delta(self, repo_path: Path, target_ref: str, start_ref_override: Optional[str]) -> bool:
        """Runs commit-by-commit ingestion, processing only changed files."""
        if not self.metadata_store_client: return False
        logger.info(f"Running in HISTORICAL_DELTA mode up to ref '{target_ref}'.")

        end_commit_hash = resolve_ref_to_commit(repo_path, target_ref)
        if not end_commit_hash: logger.critical(f"Cannot resolve target ref '{target_ref}'. Aborting."); return False

        start_commit_hash = self._determine_start_commit(repo_path, target_ref, start_ref_override)

        commits_to_process = get_commit_history(repo_path, end_commit_hash, start_commit_hash)
        if commits_to_process is None: logger.critical("Failed to retrieve commit history."); return False
        if not commits_to_process: logger.info("No new commits found to process."); return True

        logger.info(f"Found {len(commits_to_process)} commits for historical_delta ingestion.")
        return self._process_commit_loop(repo_path, commits_to_process, target_ref, process_all_files=False) # Pass False

    # --- Incremental Mode ---
    def _run_incremental(self, repo_path: Path, target_ref: str) -> bool:
        """Runs ingestion for new commits on a branch (processes changed files)."""
        if not self.metadata_store_client: return False
        logger.info(f"Running in INCREMENTAL mode for branch '{target_ref}'.")
        branch_name = target_ref

        # Fetch latest changes (optional but recommended)
        try: _run_git_command(repo_path, ["fetch", "origin", branch_name])
        except Exception as e: logger.warning(f"Failed to fetch updates for branch '{branch_name}': {e}.")

        last_ingested_commit = self.metadata_store_client.get_last_ingested_commit(self.repo_name, branch_name)
        if not last_ingested_commit: logger.warning(f"No previous ingestion record for '{self.repo_name}/{branch_name}'. Cannot run incremental."); return False

        latest_commit_hash = resolve_ref_to_commit(repo_path, branch_name)
        if not latest_commit_hash: logger.critical(f"Cannot resolve latest commit for branch '{branch_name}'. Aborting."); return False

        logger.info(f"Last ingested: {last_ingested_commit[:7]}, Latest on branch: {latest_commit_hash[:7]}")
        if last_ingested_commit == latest_commit_hash: logger.info("Already up-to-date."); return True

        commits_to_process = get_commit_history(repo_path, latest_commit_hash, last_ingested_commit)
        if commits_to_process is None: logger.critical("Failed to retrieve new commit history."); return False
        if not commits_to_process: logger.info("No new commits found (unexpected)."); return True

        logger.info(f"Found {len(commits_to_process)} new commits for incremental ingestion.")
        # Incremental also processes only changed files
        return self._process_commit_loop(repo_path, commits_to_process, branch_name, process_all_files=False)


    def _determine_start_commit(self, repo_path: Path, target_ref: str, start_ref_override: Optional[str]) -> Optional[str]:
        """Helper to determine the starting commit for historical/delta modes."""
        if not self.metadata_store_client: return None # Should not happen if called correctly

        start_commit_hash: Optional[str] = None
        if start_ref_override:
            start_commit_hash = resolve_ref_to_commit(repo_path, start_ref_override)
            if not start_commit_hash:
                logger.warning(f"Could not resolve provided start ref '{start_ref_override}'. Will attempt resume/start from beginning.")
            else:
                logger.info(f"Using specified start commit (exclusive): {start_commit_hash[:7]}")
        else:
            last_ingested = self.metadata_store_client.get_last_ingested_commit(self.repo_name, target_ref) # Use target_ref as identifier
            if last_ingested:
                start_commit_hash = last_ingested
                logger.info(f"Resuming ingestion from last ingested commit: {start_commit_hash[:7]}")
            else:
                logger.info("No previous ingestion record found. Starting from the beginning.")
        return start_commit_hash


    def _process_commit_loop(self, repo_path: Path, commits: List[str], branch_ref: str, process_all_files: bool) -> bool:
        """
        Main loop to process a list of commits, supporting full or delta processing.

        Args:
            repo_path: Path to the repository.
            commits: List of commit hashes to process (in chronological order).
            branch_ref: The branch name or target ref being processed (used for logging state).
            process_all_files: If True, process all files (historical mode).
                               If False, process only changed files (delta/incremental mode).

        Returns:
            True if all commits were processed successfully, False otherwise.
        """
        commit_task_id: Optional[TaskID] = None
        commits_iterable = commits
        if self.progress_context:
            mode_str = "Historical" if process_all_files else "Delta/Incr"
            commit_task_id = self.progress_context.add_task(f"[magenta]Processing Commits ({mode_str}) for '{self.repo_name}'...", total=len(commits))
            commits_iterable = self.progress_context.track(commits, task_id=commit_task_id)

        overall_success = True
        last_successfully_processed_commit = None # Track last success for logging

        for commit_hash in commits_iterable:
            logger.info(f"--- Processing Commit: {commit_hash[:7]} ---")
            commit_start_time = time.time()
            self._update_progress_queues() # Update queue display

            # --- Checkout Commit ---
            if not checkout_ref(repo_path, commit_hash):
                logger.error(f"Failed checkout for commit {commit_hash[:7]}. Skipping.")
                self.commits_failed_processing += 1; overall_success = False; continue

            # --- Get Commit Details ---
            commit_info = get_commit_details(repo_path, commit_hash)
            if not commit_info:
                logger.error(f"Failed get details for commit {commit_hash[:7]}. Skipping.")
                self.commits_failed_processing += 1; overall_success = False; continue

            # --- Determine Files to Process ---
            files_to_process_paths: Optional[List[str]] = None # None means process all
            file_history_entries: List[Dict] = []
            if not process_all_files: # Delta or Incremental mode
                try:
                    changed_files_map = get_changed_files(repo_path, commit_hash)
                    if changed_files_map is None: raise GitExtractorError("get_changed_files returned None")

                    files_to_process_paths = []
                    current_time = datetime.now(tz=timezone.utc)
                    for file_path, status in changed_files_map.items():
                        # Record ALL changes in history table
                        file_history_entries.append({
                            "repo_name": self.repo_name,
                            "file_path": file_path,
                            "commit_hash": commit_hash,
                            "status": status,
                            "timestamp": current_time
                        })
                        # Only process Added or Modified files
                        if status in ['A', 'M']:
                            files_to_process_paths.append(str(repo_path / file_path)) # Need absolute path

                    logger.info(f"Commit {commit_hash[:7]}: Found {len(changed_files_map)} changed files. Processing {len(files_to_process_paths)} added/modified.")

                    # Store file history if metadata store is enabled
                    if self.metadata_store_client and file_history_entries:
                        try:
                             self.metadata_store_client.add_file_history_batch(file_history_entries)
                        except Exception as hist_e:
                             logger.error(f"Failed to record file history for commit {commit_hash[:7]}: {hist_e}", exc_info=True)
                             # Decide if this is fatal? For now, log and continue processing A/M files
                             overall_success = False # Mark as error but continue

                except Exception as diff_e:
                    logger.error(f"Failed to get changed files for commit {commit_hash[:7]}: {diff_e}", exc_info=True)
                    self.commits_failed_processing += 1; overall_success = False; continue

                if not files_to_process_paths:
                    logger.info(f"No files added or modified in commit {commit_hash[:7]}. Skipping file processing.")
                    # Still need to update the ingestion log for this commit
                    processed_ok = True # Consider it processed successfully if history was logged
                else:
                    processed_ok = self._process_files(repo_path, commit_info, specific_files=files_to_process_paths)

            else: # Historical mode (process all files)
                processed_ok = self._process_files(repo_path, commit_info)

            # --- Update Ingestion Log ---
            if processed_ok:
                self.processed_commits_count += 1
                if self.metadata_store_client:
                    try:
                        self.metadata_store_client.update_last_ingested_commit(self.repo_name, branch_ref, commit_hash)
                        last_successfully_processed_commit = commit_hash
                    except Exception as meta_e:
                         logger.error(f"CRITICAL: Failed update ingestion log for commit {commit_hash[:7]}: {meta_e}. State inconsistent.", exc_info=True)
                         overall_success = False; break # Stop if state tracking fails
            else:
                logger.error(f"Failed processing state for commit {commit_hash[:7]}.")
                self.commits_failed_processing += 1
                overall_success = False
                # Decide whether to stop or continue based on config/severity?
                # break # Stop on first commit failure?

            commit_duration = time.time() - commit_start_time
            logger.info(f"--- Finished Commit {commit_hash[:7]} (Duration: {commit_duration:.2f}s) ---")
            self._update_progress_queues() # Update queue display

        # --- Wait for Queues to Drain After Loop ---
        # This ensures all items from the *last* successfully processed commit are handled
        # before the function returns.
        logger.info("Commit loop finished. Waiting for queues to drain...")
        while not self.embedding_queue.empty() or not self.storage_queue.empty():
            logger.debug(f"Waiting... Embedding Queue: {self.embedding_queue.qsize()}, Storage Queue: {self.storage_queue.qsize()}")
            self._update_progress_queues()
            time.sleep(2)
        logger.info("Queues have drained.")
        self._update_progress_queues() # Final update

        if commit_task_id and self.progress_context:
             self.progress_context.update(commit_task_id, description=f"Finished processing commits for '{self.repo_name}'.")

        return overall_success

    def _process_files(self, repo_path: Path, commit_info: Optional[Dict[str, Any]], specific_files: Optional[List[str]] = None) -> bool:
        """
        Processes files for the current commit state, queuing chunks for embedding.
        Can process all discovered files or a specific list.

        Args:
            repo_path: Path to the repository.
            commit_info: Details of the current commit.
            specific_files: Optional list of absolute file paths to process. If None, discover all files.

        Returns:
            True if file processing and queuing completed without errors, False otherwise.
        """
        commit_hash = commit_info.get("commit_hash", "UNKNOWN") if commit_info else "UNKNOWN"
        files_to_process_iter: List[str]

        if specific_files is not None:
            files_to_process_iter = specific_files
            logger.info(f"Processing {len(files_to_process_iter)} specific files for commit {commit_hash[:7]}...")
        else:
            logger.info(f"Discovering all files for commit {commit_hash[:7]}...")
            files_to_process_iter = list(discover_files(
                start_path=str(repo_path),
                excluded_dirs=self.config.discovery.excluded_dirs,
                excluded_files=self.config.discovery.excluded_files,
                use_gitignore=self.config.discovery.use_gitignore
            ))
            logger.info(f"Discovered {len(files_to_process_iter)} files.")

        if not files_to_process_iter:
            logger.debug(f"No files to process for commit {commit_hash[:7]}.")
            return True

        # --- Per-commit stats ---
        processed_files_commit = 0
        files_with_errors_commit = 0
        initial_chunks_commit = 0
        final_chunks_commit = 0 # Chunks queued
        sub_chunked_commit = 0
        # ---

        file_task_id: Optional[TaskID] = None
        files_iterable = files_to_process_iter
        if self.progress_context:
            # Use a sub-task for file processing within a commit?
            file_task_id = self.progress_context.add_task(f"[green]Processing Files (Commit {commit_hash[:7]})...", total=len(files_iterable))
            files_iterable = self.progress_context.track(files_iterable, task_id=file_task_id)

        for file_abs_path_str in files_iterable:
            file_abs_path = Path(file_abs_path_str)
            try:
                file_rel_path = file_abs_path.relative_to(repo_path).as_posix()
            except ValueError:
                file_rel_path = file_abs_path.as_posix()

            logger.debug(f"Processing file: {file_rel_path}")
            file_initial_chunks_count = 0
            file_sub_chunked_count_file = 0

            try:
                # 1. Initial Chunking
                initial_chunks = self.chunking_engine.chunk_file(file_abs_path_str)
                file_initial_chunks_count = len(initial_chunks)
                initial_chunks_commit += file_initial_chunks_count

                if not initial_chunks: continue # Skip empty/unprocessed files

                # 2. Sub-Chunking & Metadata Prep
                processed_chunks_for_file: List[Chunk] = []
                rich_metadata_for_file: List[Dict[str, Any]] = []

                for i, chunk in enumerate(initial_chunks):
                    should_check_size = self.max_embedding_request_tokens is not None and self.max_embedding_request_tokens > 0
                    token_count = -1; is_oversized = False
                    if should_check_size:
                        try: token_count = self.token_estimator(chunk.content)
                        except Exception as e: logger.warning(f"Token estimation failed for chunk {i} in {file_rel_path}: {e}")
                        if token_count > self.max_embedding_request_tokens: is_oversized = True

                    sub_chunks_generated = []
                    if is_oversized:
                        logger.warning(f"Chunk {i} from {file_rel_path} ({token_count} tokens) > limit ({self.max_embedding_request_tokens}). Sub-chunking.")
                        file_sub_chunked_count_file += 1
                        try:
                            sub_chunk_texts = self.sub_chunker.split_text(chunk.content)
                            for j, sub_text in enumerate(sub_chunk_texts):
                                if not sub_text.strip(): continue
                                sub_metadata = deepcopy(chunk.metadata)
                                sub_metadata["original_chunk_index"] = i
                                sub_metadata["sub_chunk_index"] = j
                                sub_metadata["chunk_method"] = "SubChunker"
                                sub_metadata["file_path"] = file_rel_path
                                sub_metadata["repo_name"] = self.repo_name
                                if commit_info: sub_metadata["commit_hash"] = commit_info.get("commit_hash")
                                sub_chunk_id = f"{chunk.id}::sub:{j}"
                                sub_chunks_generated.append(Chunk(id=sub_chunk_id, content=sub_text, metadata=sub_metadata))
                            logger.debug(f"Created {len(sub_chunks_generated)} sub-chunks for oversized chunk {i}.")
                        except Exception as sub_e:
                            logger.error(f"Failed to sub-chunk oversized chunk {i} from {file_rel_path}: {sub_e}", exc_info=True)
                            files_with_errors_commit += 1
                            # Skip this oversized chunk if sub-chunking failed
                            continue
                    else:
                        # Ensure core metadata is present
                        chunk.metadata["file_path"] = file_rel_path
                        chunk.metadata["repo_name"] = self.repo_name
                        if commit_info: chunk.metadata["commit_hash"] = commit_info.get("commit_hash")
                        sub_chunks_generated.append(chunk) # Add original chunk

                    # Prepare Rich Metadata for final chunks (original or sub-chunks)
                    if self.metadata_store_client and commit_info:
                        for final_chunk in sub_chunks_generated:
                            rich_meta = {
                                "chunk_id": final_chunk.id,
                                "commit_hash": commit_info.get("commit_hash"),
                                "author_name": commit_info.get("author_name"),
                                "author_email": commit_info.get("author_email"),
                                "commit_date": commit_info.get("commit_date"),
                                "committer_name": commit_info.get("committer_name"),
                                "committer_email": commit_info.get("committer_email"),
                                "committer_date": commit_info.get("committer_date"),
                                "commit_message": commit_info.get("message"),
                            }
                            # Add custom metadata here later
                            rich_metadata_for_file.append(rich_meta)

                    processed_chunks_for_file.extend(sub_chunks_generated)

                # 3. Queue Chunks for Embedding
                for final_chunk in processed_chunks_for_file:
                    # Find corresponding rich metadata (match by chunk_id)
                    # This assumes chunk IDs are unique even after sub-chunking
                    corresponding_rich_meta = next((rm for rm in rich_metadata_for_file if rm["chunk_id"] == final_chunk.id), {})
                    # Put (chunk, rich_metadata) tuple onto the queue
                    self.embedding_queue.put((final_chunk, corresponding_rich_meta))
                    self.total_queued_for_embedding += 1 # Increment counter

                final_chunks_commit += len(processed_chunks_for_file)
                sub_chunked_commit += file_sub_chunked_count_file
                processed_files_commit += 1

            except Exception as e:
                logger.error(f"Error processing file {file_rel_path} at commit {commit_hash[:7]}: {e}", exc_info=True)
                files_with_errors_commit += 1

            self._update_progress_queues() # Update queue display periodically

        # --- Update overall stats for this commit ---
        self.processed_files_total += processed_files_commit
        self.files_with_errors_total += files_with_errors_commit
        self.total_initial_chunks += initial_chunks_commit
        # total_final_chunks is now tracked by storage worker
        self.sub_chunked_count += sub_chunked_commit
        # ---

        if file_task_id and self.progress_context:
             self.progress_context.stop_task(file_task_id)

        logger.info(f"Finished queuing chunks for commit {commit_hash[:7]}. Files processed: {processed_files_commit}, Errors: {files_with_errors_commit}, Chunks Queued: {final_chunks_commit}")

        # Return True if no file processing errors occurred *within this commit*
        # Note: This doesn't guarantee successful embedding/storage yet
        return files_with_errors_commit == 0

    # --- Log Summary ---
    def _log_summary(self, overall_success: bool):
        """Logs the final summary of the ingestion process."""
        end_time = time.time()
        duration = end_time - self.start_time
        duration_str = time.strftime("%H:%M:%S", time.gmtime(duration))
        status = "Completed Successfully" if overall_success else "Completed with Errors"

        # Get final queue sizes (should be 0 if workers finished cleanly)
        final_emb_qsize = self.embedding_queue.qsize()
        final_sto_qsize = self.storage_queue.qsize()

        logger.info(f"Ingestion run for '{self.repo_name}' ({self.target_ref}, Mode: {self.mode}) finished. Status: {status}")
        print(f"\n--- Ingestion Summary: '{self.repo_name}' (Ref: {self.target_ref}, Mode: {self.mode}) ---")
        print(f"Status: {status}")

        summary_data = [
            ["Mode", self.mode],
            ["Target Reference", self.target_ref],
            ["Commits Processed", self.processed_commits_count],
            ["Commits Failed/Skipped", self.commits_failed_processing],
            ["Files Processed (across commits)", self.processed_files_total],
            ["Files with Errors", self.files_with_errors_total],
            ["Git Checkout Failed (Initial)", self.git_checkout_failed],
            ["Commit Details Failed (Initial)", self.commit_details_failed_initial],
            ["Initial Chunks Generated", self.total_initial_chunks],
            ["Oversized Chunks Sub-Chunked", self.sub_chunked_count],
            ["Chunks Queued for Embedding", self.total_queued_for_embedding],
            ["Chunks Queued for Storage", self.total_queued_for_storage],
            # ["Chunks Successfully Stored", self.total_stored_count], # Need to get this from storage worker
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

        summary_table_str = ""
        if tabulate:
            summary_table_str = tabulate(summary_data, headers=["Metric", "Value"], tablefmt="grid")
            print(summary_table_str)
        else:
            summary_table_str = "\n".join([f"{item[0]}: {item[1]}" for item in summary_data])
            print(summary_table_str)

        logger.info(f"\n--- Ingestion Summary: '{self.repo_name}' (Ref: {self.target_ref}, Mode: {self.mode}) ---\nStatus: {status}\n" + summary_table_str)

        if final_emb_qsize > 0 or final_sto_qsize > 0:
             logger.warning("Queues were not empty at the end of ingestion. Some items may not have been processed/stored.")
