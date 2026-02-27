# semantiscan/pipelines/ingest_workers.py
"""
Worker thread functions for the Ingestion Pipeline.

This module contains the worker functions that run in separate threads to:
1. Generate embeddings for chunks in parallel
2. Store chunks with embeddings in the vector database

The workers communicate via thread-safe queues and use a sentinel value
to signal completion.
"""

from __future__ import annotations

import logging
import queue
import threading
from typing import TYPE_CHECKING, Any

from semantiscan.core.embedding.manager import EmbeddingManager
from semantiscan.core.metadata.store_client import MetadataStoreClient
from semantiscan.models.chunks import Chunk

if TYPE_CHECKING:
    from semantiscan.core.vector_db.chromadb_client import ChromaDBClient

try:
    from rich.progress import Progress, TaskID
except ImportError:
    Progress = None
    TaskID = None

logger = logging.getLogger(__name__)

# Sentinel value to signal workers to stop processing
SENTINEL = None


def embedding_worker(
    worker_id: int,
    embedding_queue: queue.Queue,
    storage_queue: queue.Queue,
    config,
    progress_context: Progress | None = None,
    task_id: TaskID | None = None,
):
    """
    Worker function that generates embeddings for chunks from the embedding queue.

    This function runs in a separate thread and:
    1. Pulls chunks from the embedding_queue
    2. Generates embeddings using EmbeddingManager
    3. Puts chunks with embeddings onto the storage_queue
    4. Updates progress tracking if available

    Args:
        worker_id: Unique identifier for this worker thread.
        embedding_queue: Queue containing (Chunk, rich_metadata) tuples to embed.
        storage_queue: Queue to put embedded chunks onto for storage.
        config: Application configuration for initializing EmbeddingManager.
        progress_context: Optional Rich progress context for UI updates.
        task_id: Optional task ID for progress updates.

    Notes:
        - Each worker initializes its own EmbeddingManager instance for thread safety
        - Processes chunks in batches for better performance
        - Stops when it receives the SENTINEL value
        - Handles errors gracefully and continues processing
    """
    logger.info(f"Embedding Worker-{worker_id} started.")

    # Initialize this worker's own EmbeddingManager instance
    # This is important if the underlying models or API clients are not thread-safe
    try:
        default_emb_key = config.embeddings.default_model
        embedding_config = config.embeddings.models[default_emb_key]
        embedding_manager = EmbeddingManager(embedding_config)
        logger.info(
            f"Embedding Worker-{worker_id} initialized embedding manager for "
            f"model '{embedding_config.model_name}'."
        )
    except Exception as e:
        logger.critical(
            f"Embedding Worker-{worker_id} failed to initialize embedding manager: {e}",
            exc_info=True,
        )
        return

    # Process chunks in batches for better performance.
    # Honour config.indexing.batch_size when available; default to 50.
    batch_size = getattr(getattr(config, "indexing", None), "batch_size", 50)
    batch: list[tuple[Chunk, dict[str, Any]]] = []  # (chunk, rich_metadata) tuples

    while True:  # Loop indefinitely until sentinel is received
        item = None  # Ensure item is defined for task_done in exception block
        try:
            # Get an item from the input queue with timeout
            # Timeout allows checking for sentinel periodically
            item = embedding_queue.get(timeout=1)

            # Check if the received item is the sentinel value
            if item is SENTINEL:
                logger.info(
                    f"Embedding Worker-{worker_id} received sentinel. Processing final batch."
                )

                # Process any remaining items in the batch before exiting
                if batch:
                    _process_embedding_batch(
                        batch=batch,
                        embedding_manager=embedding_manager,
                        storage_queue=storage_queue,
                        progress_context=progress_context,
                        task_id=task_id,
                        worker_id=worker_id,
                    )
                    batch.clear()

                # Signal that sentinel was processed and exit
                embedding_queue.task_done()
                logger.info(f"Embedding Worker-{worker_id} finished.")
                return

            # Add the item to the current batch
            batch.append(item)

            # Mark this item as processed in the queue
            embedding_queue.task_done()

            # If batch is full, process it
            if len(batch) >= batch_size:
                _process_embedding_batch(
                    batch=batch,
                    embedding_manager=embedding_manager,
                    storage_queue=storage_queue,
                    progress_context=progress_context,
                    task_id=task_id,
                    worker_id=worker_id,
                )
                batch.clear()

        except queue.Empty:
            # Timeout reached, no items available
            # Process any accumulated batch items
            if batch:
                _process_embedding_batch(
                    batch=batch,
                    embedding_manager=embedding_manager,
                    storage_queue=storage_queue,
                    progress_context=progress_context,
                    task_id=task_id,
                    worker_id=worker_id,
                )
                batch.clear()
            # Continue the loop to wait for more items or the sentinel
            continue

        except Exception as e:
            # Catch any unexpected errors within the worker loop
            logger.error(
                f"Embedding Worker-{worker_id} encountered unexpected error: {e}", exc_info=True
            )
            # Ensure task_done is called if an item was retrieved before the error
            if item is not SENTINEL and item is not None:
                try:
                    embedding_queue.task_done()
                except Exception as e:
                    logger.debug("embedding queue task_done error: %s", e)


def _process_embedding_batch(
    batch: list[tuple[Chunk, dict[str, Any]]],
    embedding_manager: EmbeddingManager,
    storage_queue: queue.Queue,
    progress_context: Progress | None,
    task_id: TaskID | None,
    worker_id: int,
):
    """
    Helper function to process a batch of chunks for embedding.

    Args:
        batch: List of (Chunk, rich_metadata) tuples to process.
        embedding_manager: Manager for generating embeddings.
        storage_queue: Queue to put embedded chunks onto.
        progress_context: Optional progress context for updates.
        task_id: Optional task ID for progress updates.
        worker_id: Worker ID for logging.
    """
    if not batch:
        return

    try:
        # Extract chunks and metadata
        chunks = [item[0] for item in batch]
        rich_metadata_list = [item[1] for item in batch]

        # Get text content for embedding
        texts = [chunk.content for chunk in chunks]

        # Generate embeddings for the batch
        embeddings = embedding_manager.get_embeddings(texts)

        # Put each embedded chunk onto the storage queue
        for chunk, embedding, rich_metadata in zip(chunks, embeddings, rich_metadata_list):
            storage_item = (chunk, embedding, rich_metadata)
            storage_queue.put(storage_item)

        # Update progress if available
        if progress_context and task_id:
            progress_context.update(task_id, advance=len(batch))

        logger.debug(
            f"Embedding Worker-{worker_id} processed batch of {len(batch)} chunks. "
            f"Storage queue size: {storage_queue.qsize()}"
        )

    except Exception as e:
        logger.error(f"Embedding Worker-{worker_id} failed to process batch: {e}", exc_info=True)
        # Continue despite error - don't crash the worker


def storage_worker(
    storage_queue: queue.Queue,
    db_client: ChromaDBClient,
    metadata_store_client: MetadataStoreClient | None,
    progress_context: Progress | None = None,
    task_id: TaskID | None = None,
):
    """
    Worker function that stores chunks with embeddings in the database.

    This function runs in a separate thread and:
    1. Pulls embedded chunks from the storage_queue
    2. Batches them for efficient storage
    3. Writes to both vector DB and metadata store (if enabled)
    4. Updates progress tracking if available

    Args:
        storage_queue: Queue containing (Chunk, embedding, rich_metadata) tuples.
        db_client: ChromaDB client for vector storage.
        metadata_store_client: Optional metadata store client for rich metadata.
        progress_context: Optional Rich progress context for UI updates.
        task_id: Optional task ID for progress updates.

    Notes:
        - Batches writes for better performance
        - Handles both core metadata (vector DB) and rich metadata (external store)
        - Stops when it receives the SENTINEL value
        - Handles errors gracefully
    """
    logger.info("Storage Worker started.")

    batch_size = 100  # Batch size for database writes
    chunk_batch: list[Chunk] = []
    embedding_batch: list[list[float]] = []
    rich_metadata_batch: list[dict[str, Any]] = []
    total_processed = 0

    while True:
        item = None
        try:
            # Get an item from the storage queue with timeout
            item = storage_queue.get(timeout=1)

            # Check for sentinel value
            if item is SENTINEL:
                logger.info("Storage Worker received sentinel. Processing final batch.")

                # Process any remaining items in the batch
                if chunk_batch:
                    _write_storage_batch(
                        chunk_batch=chunk_batch,
                        embedding_batch=embedding_batch,
                        rich_metadata_batch=rich_metadata_batch,
                        db_client=db_client,
                        metadata_store_client=metadata_store_client,
                        progress_context=progress_context,
                        task_id=task_id,
                    )
                    total_processed += len(chunk_batch)

                # Signal completion and exit
                storage_queue.task_done()
                logger.info(f"Storage Worker finished. Total chunks stored: {total_processed:,}")
                return

            # Unpack the item
            chunk, embedding, rich_metadata = item

            # Add to current batch
            chunk_batch.append(chunk)
            embedding_batch.append(embedding)
            rich_metadata_batch.append(rich_metadata)

            # Mark as done
            storage_queue.task_done()

            # If batch is full, write it
            if len(chunk_batch) >= batch_size:
                _write_storage_batch(
                    chunk_batch=chunk_batch,
                    embedding_batch=embedding_batch,
                    rich_metadata_batch=rich_metadata_batch,
                    db_client=db_client,
                    metadata_store_client=metadata_store_client,
                    progress_context=progress_context,
                    task_id=task_id,
                )
                total_processed += len(chunk_batch)

                # Clear batches for next iteration
                chunk_batch.clear()
                embedding_batch.clear()
                rich_metadata_batch.clear()

        except queue.Empty:
            # Timeout - process any accumulated items
            if chunk_batch:
                logger.debug(
                    f"Storage worker processing batch of {len(chunk_batch)} items (queue timeout)."
                )
                _write_storage_batch(
                    chunk_batch=chunk_batch,
                    embedding_batch=embedding_batch,
                    rich_metadata_batch=rich_metadata_batch,
                    db_client=db_client,
                    metadata_store_client=metadata_store_client,
                    progress_context=progress_context,
                    task_id=task_id,
                )
                total_processed += len(chunk_batch)

                # Clear batches
                chunk_batch.clear()
                embedding_batch.clear()
                rich_metadata_batch.clear()

            # Continue the loop
            continue

        except Exception as e:
            logger.error(f"Storage Worker encountered unexpected error: {e}", exc_info=True)
            # Ensure task_done is called if an item was retrieved
            if item is not SENTINEL and item is not None:
                try:
                    storage_queue.task_done()
                except Exception as e:
                    logger.debug("storage queue task_done error: %s", e)


def _write_storage_batch(
    chunk_batch: list[Chunk],
    embedding_batch: list[list[float]],
    rich_metadata_batch: list[dict[str, Any]],
    db_client: ChromaDBClient,
    metadata_store_client: MetadataStoreClient | None,
    progress_context: Progress | None,
    task_id: TaskID | None,
):
    """
    Helper function to write a batch to storage.

    Args:
        chunk_batch: List of chunks to store.
        embedding_batch: List of embeddings.
        rich_metadata_batch: List of rich metadata dictionaries.
        db_client: ChromaDB client.
        metadata_store_client: Optional metadata store client.
        progress_context: Optional progress context.
        task_id: Optional task ID.
    """
    if not chunk_batch:
        return

    try:
        # Write to vector database
        db_client.add_chunks(chunk_batch, embedding_batch)

        # Write rich metadata to external store if enabled
        if metadata_store_client and rich_metadata_batch:
            metadata_store_client.add_metadata_batch(rich_metadata_batch)

        # Update progress
        count = len(chunk_batch)
        if progress_context and task_id:
            progress_context.update(task_id, advance=count)

        logger.debug(f"Storage Worker wrote batch of {count} chunks to database.")

    except Exception as e:
        logger.error(f"Storage Worker error processing batch: {e}", exc_info=True)


def start_workers(
    num_embedding_workers: int,
    embedding_queue: queue.Queue,
    storage_queue: queue.Queue,
    config,
    db_client: ChromaDBClient,
    metadata_store_client: MetadataStoreClient | None,
    progress_context: Progress | None = None,
    emb_worker_task_ids: list[TaskID] | None = None,
) -> tuple[list[threading.Thread], threading.Thread]:
    """
    Creates and starts all worker threads.

    Args:
        num_embedding_workers: Number of embedding worker threads to create.
        embedding_queue: Queue for chunks awaiting embedding.
        storage_queue: Queue for chunks awaiting storage.
        config: Application configuration.
        db_client: ChromaDB client.
        metadata_store_client: Optional metadata store client.
        progress_context: Optional progress context.
        emb_worker_task_ids: Optional list of task IDs for embedding workers.

    Returns:
        Tuple of (embedding_workers_list, storage_worker_thread).
    """
    embedding_workers = []

    # Start embedding workers
    for i in range(num_embedding_workers):
        task_id = emb_worker_task_ids[i] if emb_worker_task_ids else None
        worker = threading.Thread(
            target=embedding_worker,
            args=(i, embedding_queue, storage_queue, config, progress_context, task_id),
            name=f"EmbeddingWorker-{i}",
            daemon=False,
        )
        worker.start()
        embedding_workers.append(worker)
        logger.info(f"Started Embedding Worker-{i}")

    # Start storage worker
    storage_worker_thread = threading.Thread(
        target=storage_worker,
        args=(storage_queue, db_client, metadata_store_client, progress_context, None),
        name="StorageWorker",
        daemon=False,
    )
    storage_worker_thread.start()
    logger.info("Started Storage Worker")

    return embedding_workers, storage_worker_thread


def stop_workers(
    embedding_workers: list[threading.Thread],
    storage_worker_thread: threading.Thread,
    embedding_queue: queue.Queue,
    storage_queue: queue.Queue,
):
    """
    Signals workers to stop and waits for them to finish.

    Args:
        embedding_workers: List of embedding worker threads.
        storage_worker_thread: Storage worker thread.
        embedding_queue: Embedding queue (for sending sentinels).
        storage_queue: Storage queue (for sending sentinel).
    """
    logger.info("Stopping workers...")

    # Send sentinel to each embedding worker
    for _ in embedding_workers:
        embedding_queue.put(SENTINEL)

    # Wait for all embedding workers to finish
    for worker in embedding_workers:
        worker.join()
        logger.info(f"{worker.name} stopped.")

    # Send sentinel to storage worker
    storage_queue.put(SENTINEL)

    # Wait for storage worker to finish
    storage_worker_thread.join()
    logger.info("StorageWorker stopped.")

    logger.info("All workers stopped successfully.")
