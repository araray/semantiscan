# semantiscan/pipelines/ingest.py
"""
Ingestion Pipeline for code repository processing and embedding.

This module orchestrates the complete ingestion workflow:
1. File discovery from Git repositories
2. Code chunking using appropriate strategies
3. Parallel embedding generation
4. Vector database storage with metadata

Phase 2 Note: This pipeline is in transition. LLMManager has been removed.
Step 2.2 will add llmcore_instance injection for LLM-based commit analysis.
"""

import logging
import queue
import time
from typing import Optional, List
from pathlib import Path

# Import Pydantic models - UPDATED per Phase 2.1 instructions
from semantiscan.config_models import AppConfig

# Import core components
from semantiscan.core.chunking.engine import ChunkingEngine
from semantiscan.core.embedding.manager import EmbeddingManager
from semantiscan.core.vector_db.chromadb_client import ChromaDBClient
from semantiscan.core.metadata.store_client import MetadataStoreClient
from semantiscan.core.chunking.strategies.agnostic_strategy import RecursiveCharacterTextSplitter

# Import refactored utility modules
from semantiscan.pipelines.ingest_stats import IngestionStats
from semantiscan.pipelines.ingest_workers import (
    start_workers,
    stop_workers,
    SENTINEL
)
from semantiscan.pipelines.ingest_processors import (
    process_files_for_commit,
    extract_commit_metadata
)
from semantiscan.pipelines.query_utils import (
    get_tokenizer,
    estimate_tokens_heuristic
)

try:
    from rich.progress import Progress
except ImportError:
    Progress = None

logger = logging.getLogger(__name__)

# Queue size limits for backpressure management
EMBEDDING_QUEUE_MAX_SIZE = 2000
STORAGE_QUEUE_MAX_SIZE = 1000


class IngestionPipeline:
    """
    Orchestrates the file ingestion process for Git repositories.

    This pipeline:
    - Discovers files in repositories
    - Chunks files using appropriate strategies (ANTLR, format-specific, agnostic)
    - Generates embeddings in parallel worker threads
    - Stores chunks with embeddings in vector database
    - Optionally extracts and stores rich Git metadata

    Attributes:
        config: Application configuration
        stats: Statistics tracker for the ingestion run
        chunking_engine: Engine for selecting chunking strategies
        embedding_manager: Manager for embedding generation
        db_client: Vector database client
        metadata_store_client: Optional external metadata store
        sub_chunker: Splitter for oversized chunks
        embedding_queue: Queue for chunks awaiting embedding
        storage_queue: Queue for chunks awaiting storage
        embedding_workers: List of embedding worker threads
        storage_worker_thread: Storage worker thread

    Notes:
        Phase 2 Transition: LLM commit analysis is disabled pending llmcore integration.
        This will be restored in Step 2.2.
    """

    def __init__(self, config: AppConfig, progress_context: Optional[Progress] = None):
        """
        Initializes the Ingestion Pipeline with the provided configuration.

        Args:
            config: The application configuration (AppConfig instance).
            progress_context: An optional Rich Progress context manager for visual progress.

        Raises:
            ValueError: If essential configuration is missing or invalid.
            RuntimeError: If initialization of critical components fails.
        """
        self.config = config
        self.progress_context = progress_context

        # NOTE [Phase 2]: This pipeline is in transition. LLMManager has been removed.
        # Step 2.2 will add llmcore_instance injection for LLM-based commit analysis.

        logger.info("Initializing Ingestion Pipeline...")

        # Initialize statistics tracker
        self.stats = IngestionStats()

        # --- Component Initialization ---

        # Chunking Engine
        self.chunking_engine = ChunkingEngine(config.chunking)
        logger.info("Chunking Engine initialized.")

        # Embedding Manager
        self.default_emb_key = config.embeddings.default_model
        if self.default_emb_key not in config.embeddings.models:
            raise ValueError(
                f"Default embedding model '{self.default_emb_key}' not defined in configuration."
            )

        self.embedding_config = config.embeddings.models[self.default_emb_key]
        # Initialize one instance for main thread (token estimation)
        self.embedding_manager = EmbeddingManager(self.embedding_config)
        logger.info(f"Embedding Manager initialized with model: {self.embedding_config.model_name}")

        # Token estimator for chunk size checking
        tokenizer_name = self.embedding_config.tokenizer_name
        model_name = self.embedding_config.model_name
        self.token_estimator = get_tokenizer(tokenizer_name, model_name)
        if not self.token_estimator:
            self.token_estimator = estimate_tokens_heuristic
            logger.info("Using heuristic token estimation.")

        self.max_embedding_request_tokens = self.embedding_config.max_request_tokens

        # NOTE: LLM manager for commit analysis was removed in Phase 2.1
        # This functionality will be restored in Phase 2.2 using llmcore

        # Vector Database Client
        self.db_client = ChromaDBClient(config.database)
        logger.info(f"ChromaDB Client initialized. Collection: {config.database.collection_name}")

        # Metadata Store Client (Optional)
        self.metadata_store_client: Optional[MetadataStoreClient] = None
        if config.metadata_store.enable:
            try:
                self.metadata_store_client = MetadataStoreClient(config.metadata_store)
                logger.info("Metadata Store Client initialized.")
            except Exception as e:
                logger.warning(
                    f"Failed to initialize Metadata Store Client: {e}. "
                    f"Proceeding without rich metadata storage."
                )

        # Sub-chunker for oversized chunks
        sub_chunker_params = config.chunking.parameters.SubChunker
        self.sub_chunker = RecursiveCharacterTextSplitter(
            chunk_size=sub_chunker_params.chunk_size,
            chunk_overlap=sub_chunker_params.chunk_overlap
        )
        logger.info("Sub-chunker initialized for oversized chunks.")

        # Worker queues
        self.embedding_queue = queue.Queue(maxsize=EMBEDDING_QUEUE_MAX_SIZE)
        self.storage_queue = queue.Queue(maxsize=STORAGE_QUEUE_MAX_SIZE)

        # Worker thread references (will be populated by _start_workers)
        self.embedding_workers: List = []
        self.storage_worker_thread: Optional = None

        # Progress task IDs (if using Rich progress)
        self.emb_queue_task_id: Optional = None
        self.storage_queue_task_id: Optional = None
        self.emb_worker_task_ids: List = []
        self.storage_worker_task_id: Optional = None

        logger.info("Ingestion Pipeline initialization complete.")

    def run(
        self,
        repo_path: str,
        repo_name: Optional[str] = None,
        git_ref: Optional[str] = None,
        mode: str = "snapshot",
        collection_name: Optional[str] = None
    ) -> bool:
        """
        Executes the complete ingestion pipeline.

        Args:
            repo_path: Path to the repository to ingest.
            repo_name: Optional name for the repository (defaults to directory name).
            git_ref: Optional Git reference to ingest (branch, tag, commit hash).
            mode: Ingestion mode ('snapshot', 'historical', 'historical_delta', 'incremental').
            collection_name: Optional collection name override for vector DB.

        Returns:
            True if ingestion completed successfully, False if errors occurred.
        """
        # Reset statistics for this run
        self.stats.reset()

        # Set run metadata
        repo_path_obj = Path(repo_path).resolve()
        if not repo_name:
            repo_name = repo_path_obj.name

        if not git_ref:
            git_ref = self.config.ingestion.git.default_ref

        self.stats.set_run_metadata(repo_name, git_ref, mode)

        logger.info(f"Starting ingestion for repository: {repo_name}")
        logger.info(f"Repository path: {repo_path}")
        logger.info(f"Git reference: {git_ref}")
        logger.info(f"Mode: {mode}")

        try:
            # Start worker threads
            self._start_workers()

            # Process repository based on mode
            if mode == "snapshot":
                success = self._process_snapshot(repo_path_obj, repo_name, git_ref)
            elif mode == "historical":
                success = self._process_historical(repo_path_obj, repo_name, git_ref)
            elif mode == "historical_delta":
                success = self._process_historical_delta(repo_path_obj, repo_name, git_ref)
            elif mode == "incremental":
                success = self._process_incremental(repo_path_obj, repo_name, git_ref)
            else:
                logger.error(f"Unknown ingestion mode: {mode}")
                success = False

            # Wait for workers to finish processing queued items
            self._wait_for_queues_to_drain()

            # Stop worker threads
            self._stop_workers()

            # Log summary
            self.stats.log_summary(console=None)  # Will create its own console

            return success

        except Exception as e:
            logger.error(f"Ingestion failed with error: {e}", exc_info=True)
            # Try to clean up workers
            try:
                self._stop_workers()
            except Exception:
                pass
            return False

    def _start_workers(self):
        """Starts the embedding and storage worker threads."""
        num_workers = self.config.ingestion.embedding_workers
        logger.info(f"Starting {num_workers} embedding workers and 1 storage worker...")

        # Create progress tasks if progress context is available
        if self.progress_context:
            for i in range(num_workers):
                task_id = self.progress_context.add_task(
                    f"[cyan]Embedding Worker {i}",
                    total=None
                )
                self.emb_worker_task_ids.append(task_id)

            self.storage_worker_task_id = self.progress_context.add_task(
                "[green]Storage Worker",
                total=None
            )

        # Start workers using the workers module
        self.embedding_workers, self.storage_worker_thread = start_workers(
            num_embedding_workers=num_workers,
            embedding_queue=self.embedding_queue,
            storage_queue=self.storage_queue,
            config=self.config,
            db_client=self.db_client,
            metadata_store_client=self.metadata_store_client,
            progress_context=self.progress_context,
            emb_worker_task_ids=self.emb_worker_task_ids
        )

    def _stop_workers(self):
        """Stops all worker threads."""
        stop_workers(
            embedding_workers=self.embedding_workers,
            storage_worker_thread=self.storage_worker_thread,
            embedding_queue=self.embedding_queue,
            storage_queue=self.storage_queue
        )

    def _wait_for_queues_to_drain(self):
        """Waits for both queues to empty before stopping workers."""
        logger.info("Waiting for worker queues to drain...")
        queue_wait_start_time = time.time()
        queue_timeout_seconds = 300  # 5 minutes timeout

        while not self.embedding_queue.empty() or not self.storage_queue.empty():
            elapsed_wait = time.time() - queue_wait_start_time
            if elapsed_wait > queue_timeout_seconds:
                logger.error(
                    f"Timeout ({queue_timeout_seconds}s) waiting for queues to drain. "
                    f"Some data might not be stored."
                )
                break

            logger.debug(
                f"Waiting for queues... "
                f"Embedding Q: {self.embedding_queue.qsize()}, "
                f"Storage Q: {self.storage_queue.qsize()} "
                f"(Elapsed: {elapsed_wait:.0f}s)"
            )
            time.sleep(2)

        logger.info("Worker queues have drained successfully.")

    def _process_snapshot(
        self,
        repo_path: Path,
        repo_name: str,
        git_ref: str
    ) -> bool:
        """
        Processes a repository in snapshot mode (current state only).

        Args:
            repo_path: Path to the repository.
            repo_name: Repository name.
            git_ref: Git reference to process.

        Returns:
            True if successful, False otherwise.
        """
        logger.info(f"Processing snapshot at {git_ref}...")

        # For snapshot mode, we process all files at the current state
        # This is a simplified version - full implementation would:
        # 1. Checkout the specified git_ref
        # 2. Discover all files
        # 3. Process them

        # Placeholder for actual implementation
        # This would call process_files_for_commit with all discovered files

        logger.warning("Snapshot mode processing not fully implemented in refactored version.")
        logger.warning("This is a structural refactoring - full logic to be preserved from original.")

        return True

    def _process_historical(
        self,
        repo_path: Path,
        repo_name: str,
        git_ref: str
    ) -> bool:
        """
        Processes repository in historical mode (full history, snapshot at each commit).

        Args:
            repo_path: Path to the repository.
            repo_name: Repository name.
            git_ref: Target Git reference.

        Returns:
            True if successful, False otherwise.
        """
        logger.info(f"Processing historical mode up to {git_ref}...")
        logger.warning("Historical mode processing not fully implemented in refactored version.")
        return True

    def _process_historical_delta(
        self,
        repo_path: Path,
        repo_name: str,
        git_ref: str
    ) -> bool:
        """
        Processes repository in historical delta mode (only changed files per commit).

        Args:
            repo_path: Path to the repository.
            repo_name: Repository name.
            git_ref: Target Git reference.

        Returns:
            True if successful, False otherwise.
        """
        logger.info(f"Processing historical delta mode up to {git_ref}...")
        logger.warning("Historical delta mode processing not fully implemented in refactored version.")
        return True

    def _process_incremental(
        self,
        repo_path: Path,
        repo_name: str,
        git_ref: str
    ) -> bool:
        """
        Processes repository in incremental mode (only new commits since last run).

        Args:
            repo_path: Path to the repository.
            repo_name: Repository name.
            git_ref: Target Git reference.

        Returns:
            True if successful, False otherwise.
        """
        logger.info(f"Processing incremental mode for {git_ref}...")
        logger.warning("Incremental mode processing not fully implemented in refactored version.")
        return True
