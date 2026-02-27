# semantiscan/pipelines/ingest.py
"""
Ingestion Pipeline for code repository processing and embedding.

This module orchestrates the complete ingestion workflow:
1. File discovery from Git repositories
2. Code chunking using appropriate strategies
3. Parallel embedding generation
4. Vector database storage with metadata
5. Optional LLM-based commit analysis (via llmcore)

Phase 2, Step 2.2: Integrated with llmcore for LLM-based commit analysis.
"""

import logging
import queue
import warnings
from pathlib import Path
from typing import Any, Optional

# Import Pydantic models
from semantiscan.config_models import AppConfig

# Import core components
from semantiscan.core.chunking.engine import ChunkingEngine

# Note: RecursiveCharacterTextSplitter may not be available without langchain
from semantiscan.core.chunking.strategies.agnostic_strategy import (
    LANGCHAIN_SPLITTERS_AVAILABLE,
)

if LANGCHAIN_SPLITTERS_AVAILABLE:
    from semantiscan.core.chunking.strategies.agnostic_strategy import (
        RecursiveCharacterTextSplitter,
    )
else:
    RecursiveCharacterTextSplitter = None  # type: ignore
from semantiscan.core.embedding.manager import EmbeddingManager
from semantiscan.core.metadata.store_client import MetadataStoreClient

# Phase 3 (SYMBIOSIS): Use client factory for backend flexibility
from semantiscan.core.vector_db.client_factory import (
    create_vector_client,
)
from semantiscan.pipelines.ingest_processors import process_files_for_commit

# Import refactored utility modules
from semantiscan.pipelines.ingest_stats import IngestionStats
from semantiscan.pipelines.ingest_workers import start_workers, stop_workers
from semantiscan.pipelines.query_utils import estimate_tokens_heuristic, get_tokenizer
from semantiscan.utils.file_utils import discover_files

# Type hint for LLMCore - using Protocol for loose coupling
try:
    from llmcore.api import LLMCoreProtocol

    LLMCoreType = LLMCoreProtocol
except ImportError:
    # Fallback if llmcore not installed - for type checking only
    from collections.abc import AsyncGenerator
    from typing import Protocol

    class LLMCoreType(Protocol):
        """Protocol defining the minimal LLMCore interface needed by semantiscan."""

        async def chat(
            self,
            message: str,
            *,
            session_id: str | None = None,
            provider_name: str | None = None,
            model_name: str | None = None,
            enable_rag: bool = False,
            **kwargs,
        ) -> str | AsyncGenerator[str, None]: ...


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
    - Optionally performs LLM analysis on commit messages (via llmcore)

    Attributes:
        config: Application configuration
        llmcore_instance: LLMCore instance for LLM-based commit analysis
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
        Phase 2, Step 2.2: LLM commit analysis now uses injected llmcore_instance.
    """

    def __init__(
        self,
        config: dict[str, Any],
        llmcore_instance: LLMCoreType,
        progress_context: Progress | None = None,
    ):
        """
        Initializes the Ingestion Pipeline with configuration and llmcore instance.

        Args:
            config: Configuration dictionary conforming to AppConfig schema.
            llmcore_instance: Initialized LLMCore instance for LLM operations.
            progress_context: An optional Rich Progress context manager for visual progress.

        Raises:
            ValueError: If essential configuration is missing or invalid.
            RuntimeError: If initialization of critical components fails.
            TypeError: If llmcore_instance is None or invalid.
        """
        # Validate llmcore_instance
        if llmcore_instance is None:
            raise TypeError("llmcore_instance cannot be None")

        warnings.warn(
            "IngestionPipeline is deprecated and will be removed in v1.0.0. "
            "Use semantiscan.api.index_codebase() instead. "
            "See https://github.com/your-org/semantiscan/blob/main/docs/migration.md",
            DeprecationWarning,
            stacklevel=2,
        )

        self.llmcore_instance = llmcore_instance

        # Validate and parse configuration
        self.config = AppConfig.model_validate(config)
        self.progress_context = progress_context

        logger.info("Initializing Ingestion Pipeline with llmcore integration...")

        # Initialize statistics tracker
        self.stats = IngestionStats()

        # --- Component Initialization ---

        # Chunking Engine
        self.chunking_engine = ChunkingEngine(self.config.chunking)
        logger.info("Chunking Engine initialized.")

        # Embedding Manager
        self.default_emb_key = self.config.embeddings.default_model
        if self.default_emb_key not in self.config.embeddings.models:
            raise ValueError(
                f"Default embedding model '{self.default_emb_key}' not defined in configuration."
            )

        self.embedding_config = self.config.embeddings.models[self.default_emb_key]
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

        # Vector Database Client - Phase 3: Use factory for backend flexibility
        self.db_client = create_vector_client(
            self.config.database, llmcore_instance=self.llmcore_instance
        )
        backend = getattr(self.config.database, "vector_backend", "chromadb")
        logger.info(
            f"Vector client initialized (backend={backend}). "
            f"Collection: {self.config.database.collection_name}"
        )

        # Metadata Store Client (Optional)
        self.metadata_store_client: MetadataStoreClient | None = None
        if self.config.metadata_store.enable:
            try:
                self.metadata_store_client = MetadataStoreClient(self.config.metadata_store)
                logger.info("Metadata Store Client initialized.")
            except Exception as e:
                logger.warning(
                    f"Failed to initialize Metadata Store Client: {e}. "
                    f"Proceeding without rich metadata storage."
                )

        # Sub-chunker for oversized chunks
        sub_chunker_params = self.config.chunking.parameters.get("SubChunker", {})
        sub_chunk_size = (
            sub_chunker_params.get("chunk_size", 400)
            if isinstance(sub_chunker_params, dict)
            else getattr(sub_chunker_params, "chunk_size", 400)
        )
        sub_chunk_overlap = (
            sub_chunker_params.get("chunk_overlap", 50)
            if isinstance(sub_chunker_params, dict)
            else getattr(sub_chunker_params, "chunk_overlap", 50)
        )
        if RecursiveCharacterTextSplitter is not None:
            self.sub_chunker = RecursiveCharacterTextSplitter(
                chunk_size=sub_chunk_size,
                chunk_overlap=sub_chunk_overlap,
            )
        else:
            self.sub_chunker = None
            logger.warning("RecursiveCharacterTextSplitter not available; sub-chunking disabled.")
        logger.info("Sub-chunker initialized for oversized chunks.")

        # Worker queues
        self.embedding_queue = queue.Queue(maxsize=EMBEDDING_QUEUE_MAX_SIZE)
        self.storage_queue = queue.Queue(maxsize=STORAGE_QUEUE_MAX_SIZE)

        # Worker thread references (will be populated by _start_workers)
        self.embedding_workers: list = []
        self.storage_worker_thread: Optional = None

        # Progress task IDs (if using Rich progress)
        self.emb_queue_task_id: Optional = None
        self.storage_queue_task_id: Optional = None
        self.emb_worker_task_ids: list = []
        self.storage_worker_task_id: Optional = None

        logger.info("Ingestion Pipeline initialization complete with llmcore integration.")

    def run(
        self,
        target_path: Path | None = None,
        repo_path: str | None = None,
        branch: str | None = None,
        repo_name: str | None = None,
        git_ref: str | None = None,
        mode: str = "snapshot",
        collection_name: str | None = None,
        **kwargs,
    ) -> bool:
        """
        Executes the complete ingestion pipeline.

        Phase 4, Step 4.2: Updated signature to support both legacy and new calling conventions.

        Args:
            target_path: Path to the repository to ingest (new llmchat-friendly parameter).
            repo_path: Legacy parameter, equivalent to target_path (for backward compatibility).
            branch: Git branch to ingest (new llmchat-friendly parameter).
            repo_name: Optional name for the repository (defaults to directory name).
            git_ref: Legacy parameter, equivalent to branch (for backward compatibility).
            mode: Ingestion mode ('snapshot', 'historical', 'historical_delta', 'incremental').
            collection_name: Optional collection name override for vector DB.
            **kwargs: Additional keyword arguments for future extensibility.

        Returns:
            True if ingestion completed successfully, False if errors occurred.

        Raises:
            ValueError: If neither target_path nor repo_path is provided.

        Examples:
            # New llmchat-friendly style
            pipeline.run(target_path=Path("/repo"), branch="main")

            # Legacy style (still supported)
            pipeline.run(repo_path="/repo", git_ref="main")

        Notes:
            - target_path takes precedence over repo_path if both are provided
            - branch takes precedence over git_ref if both are provided
            - All parameters have sensible defaults to minimize required arguments
        """
        # === Parameter Normalization ===
        # Handle new vs legacy parameter names
        if target_path is not None:
            repo_path_obj = Path(target_path).resolve()
        elif repo_path is not None:
            repo_path_obj = Path(repo_path).resolve()
        else:
            raise ValueError("Either 'target_path' or 'repo_path' must be provided")

        # Handle branch vs git_ref
        if branch is not None:
            effective_git_ref = branch
        elif git_ref is not None:
            effective_git_ref = git_ref
        else:
            # Use default from config
            effective_git_ref = self.config.ingestion.git.default_ref

        # Derive repo_name if not provided
        if not repo_name:
            repo_name = repo_path_obj.name

        # === Rest of implementation remains the same ===
        # Reset statistics for this run
        self.stats.reset()
        self.stats.set_run_metadata(repo_name, effective_git_ref, mode)

        logger.info(f"Starting ingestion for repository: {repo_name}")
        logger.info(f"Repository path: {repo_path_obj}")
        logger.info(f"Git reference: {effective_git_ref}")
        logger.info(f"Mode: {mode}")

        try:
            # Start worker threads
            self._start_workers()

            # Process repository based on mode
            if mode == "snapshot":
                success = self._process_snapshot(repo_path_obj, repo_name, effective_git_ref)
            elif mode == "historical":
                success = self._process_historical(repo_path_obj, repo_name, effective_git_ref)
            elif mode == "historical_delta":
                success = self._process_historical_delta(
                    repo_path_obj, repo_name, effective_git_ref
                )
            elif mode == "incremental":
                success = self._process_incremental(repo_path_obj, repo_name, effective_git_ref)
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
            except Exception as e:
                logger.debug("worker cleanup error: %s", e)
            return False

    def _start_workers(self):
        """Starts the embedding and storage worker threads."""
        logger.info("Starting ingestion worker threads...")
        num_workers = self.config.ingestion.embedding_workers
        self.embedding_workers, self.storage_worker_thread = start_workers(
            num_embedding_workers=num_workers,
            embedding_queue=self.embedding_queue,
            storage_queue=self.storage_queue,
            config=self.config,
            db_client=self.db_client,
            metadata_store_client=self.metadata_store_client,
            progress_context=self.progress_context,
            emb_worker_task_ids=self.emb_worker_task_ids or None,
        )

    def _stop_workers(self):
        """Stops all worker threads gracefully."""
        logger.info("Stopping ingestion worker threads...")
        if self.embedding_workers or self.storage_worker_thread:
            stop_workers(
                embedding_workers=self.embedding_workers,
                storage_worker_thread=self.storage_worker_thread,
                embedding_queue=self.embedding_queue,
                storage_queue=self.storage_queue,
            )
            self.embedding_workers = []
            self.storage_worker_thread = None

    def _wait_for_queues_to_drain(self):
        """Waits for all queued items to be processed."""
        logger.info("Waiting for processing queues to drain...")
        self.embedding_queue.join()
        self.storage_queue.join()

    def _process_snapshot(self, repo_path: Path, repo_name: str, git_ref: str) -> bool:
        """
        Processes a single snapshot of the repository.

        Args:
            repo_path: Path to repository.
            repo_name: Repository name.
            git_ref: Git reference to process.

        Returns:
            True if successful, False otherwise.
        """
        logger.info(f"Processing snapshot mode for ref: {git_ref}")

        # Get commit information if Git features are enabled
        commit_info = None
        if self.config.ingestion.git.enabled:
            commit_info = self._get_commit_info(repo_path, git_ref)

        # Discover files using configuration
        discovery_cfg = self.config.discovery
        files_to_process = list(
            discover_files(
                start_path=str(repo_path),
                excluded_dirs=discovery_cfg.excluded_dirs,
                excluded_files=discovery_cfg.excluded_files,
                use_gitignore=discovery_cfg.use_gitignore,
            )
        )

        if not files_to_process:
            logger.warning(f"No files discovered in {repo_path}")
            return True

        logger.info(f"Discovered {len(files_to_process)} files to process.")

        # Process all discovered files
        file_stats = process_files_for_commit(
            repo_path=repo_path,
            files_to_process=files_to_process,
            commit_info=commit_info,
            commit_hash=git_ref,
            repo_name=repo_name,
            chunking_engine=self.chunking_engine,
            token_estimator=self.token_estimator,
            max_embedding_request_tokens=self.max_embedding_request_tokens,
            sub_chunker=self.sub_chunker,
            embedding_queue=self.embedding_queue,
            progress_context=self.progress_context,
        )

        # Update pipeline statistics from processing results
        self.stats.increment_processed_files(file_stats.get("processed_files", 0))
        self.stats.increment_files_with_errors(file_stats.get("files_with_errors", 0))
        self.stats.add_initial_chunks(file_stats.get("initial_chunks", 0))
        self.stats.add_sub_chunked(file_stats.get("sub_chunked", 0))
        self.stats.add_queued_for_embedding(file_stats.get("queued_for_embedding", 0))
        # total_final_chunks tracks what actually enters the storage pipeline
        self.stats.total_final_chunks += file_stats.get("queued_for_embedding", 0)

        return True

    def _process_historical(self, repo_path: Path, repo_name: str, git_ref: str) -> bool:
        """
        Processes full commit history.

        Args:
            repo_path: Path to repository.
            repo_name: Repository name.
            git_ref: Starting Git reference.

        Returns:
            True if successful, False otherwise.
        """
        logger.info(f"Processing historical mode from ref: {git_ref}")

        # Implementation would iterate through commit history
        # For each commit, process all files at that commit

        return True

    def _process_historical_delta(self, repo_path: Path, repo_name: str, git_ref: str) -> bool:
        """
        Processes commit history efficiently (only changed files).

        Args:
            repo_path: Path to repository.
            repo_name: Repository name.
            git_ref: Starting Git reference.

        Returns:
            True if successful, False otherwise.
        """
        logger.info(f"Processing historical delta mode from ref: {git_ref}")

        # Implementation would iterate through commits
        # For each commit, only process files that changed

        return True

    def _process_incremental(self, repo_path: Path, repo_name: str, git_ref: str) -> bool:
        """
        Processes only changed files since last ingestion using incremental indexing.

        This method uses the Phase 5 IncrementalIndexer to efficiently detect and
        process only files that have been added, modified, or deleted since the
        last indexing run.

        Args:
            repo_path: Path to repository.
            repo_name: Repository name.
            git_ref: Current Git reference.

        Returns:
            True if successful, False otherwise.
        """
        logger.info(f"Processing incremental mode to ref: {git_ref}")

        try:
            # Lazy import to avoid circular dependencies
            from semantiscan.adapters import get_embedding_adapter, get_storage_adapter
            from semantiscan.core.indexing.incremental import IncrementalIndexer
            from semantiscan.core.indexing.state import IndexStateManager

            # Get incremental config
            incr_config = self.config.ingestion.incremental

            # Initialize state manager
            state_dir = incr_config.state_dir.expanduser()
            state_dir.mkdir(parents=True, exist_ok=True)
            state_manager = IndexStateManager(state_dir=state_dir)

            # Get adapters using llmcore instance
            embedding_adapter = get_embedding_adapter(llmcore_instance=self.llmcore_instance)
            storage_adapter = get_storage_adapter(llmcore_instance=self.llmcore_instance)

            # Create chunking function wrapper for the IncrementalIndexer
            def chunk_file_wrapper(file_path: Path):
                return self.chunking_engine.chunk_file(str(file_path))

            # Initialize incremental indexer
            indexer = IncrementalIndexer(
                state_manager=state_manager,
                embedding_adapter=embedding_adapter,
                storage_adapter=storage_adapter,
                chunking_fn=chunk_file_wrapper,
                batch_size=incr_config.batch_size,
            )

            # Determine collection name
            collection_name = self.config.database.collection_name or repo_name

            # Progress callback to update stats
            def progress_callback(current: int, total: int, message: str) -> None:
                logger.debug(f"Incremental indexing: {message} ({current}/{total})")

            # Run incremental indexing (sync version for compatibility with existing pipeline)
            result = indexer.index_sync(
                collection=collection_name,
                root_path=repo_path,
                file_patterns=incr_config.file_patterns,
                exclude_patterns=incr_config.exclude_patterns,
                force_full=False,
            )

            # Update statistics
            self.stats.processed_files_total += result.files_indexed
            # Note: files_skipped tracked but not in existing stats schema
            self.stats.total_final_chunks += result.chunks_added
            # Note: files_deleted is tracked in result but not in IngestionStats

            if result.success:
                logger.info(f"Incremental indexing complete: {result.summary()}")
                return True
            else:
                logger.error(f"Incremental indexing failed: {result.error_message}")
                return False

        except ImportError as e:
            logger.error(f"Failed to import incremental indexing components: {e}")
            logger.error("Falling back to snapshot mode")
            # Fall back to snapshot mode if incremental indexing not available
            return self._process_snapshot(repo_path, repo_name, git_ref)
        except Exception as e:
            logger.error(f"Incremental indexing failed with error: {e}", exc_info=True)
            return False

    def _get_commit_info(self, repo_path: Path, git_ref: str) -> dict[str, Any] | None:
        """
        Retrieves and optionally analyzes commit information.

        Args:
            repo_path: Path to repository.
            git_ref: Git reference to get info for.

        Returns:
            Dictionary containing commit metadata, or None if retrieval fails.

        Notes:
            Phase 2, Step 2.2: Now uses llmcore for commit message analysis when enabled.
        """
        try:
            # Extract basic commit metadata using Git commands
            # This delegates to existing git.extractor module
            commit_data = self._extract_basic_commit_data(repo_path, git_ref)

            if not commit_data:
                logger.warning(f"Failed to extract commit data for {git_ref}")
                return None

            # Build commit info dictionary
            commit_info = {
                "hash": commit_data.get("hash"),
                "message": commit_data.get("message"),
                "author": commit_data.get("author"),
                "date": commit_data.get("date"),
                "llm_analysis": None,
            }

            # Perform LLM analysis if enabled
            if self.config.ingestion.git.enable_commit_llm_analysis and commit_info["message"]:
                analysis = self._analyze_commit_message_sync(
                    commit_hash=commit_info["hash"],
                    commit_message=commit_info["message"],
                )
                commit_info["llm_analysis"] = analysis

            return commit_info

        except Exception as e:
            logger.error(f"Failed to get commit info for {git_ref}: {e}", exc_info=True)
            return None

    def _extract_basic_commit_data(self, repo_path: Path, git_ref: str) -> dict[str, Any] | None:
        """
        Extracts basic commit data using Git commands.

        Args:
            repo_path: Path to repository.
            git_ref: Git reference.

        Returns:
            Dictionary of basic commit data, or None if extraction fails.
        """
        # This would use the existing git.extractor module to run git commands
        # and parse the output into a structured dictionary

        # Placeholder implementation
        return {
            "hash": git_ref,
            "message": "Sample commit message",
            "author": "Sample Author",
            "date": "2025-01-01",
        }

    def _analyze_commit_message_sync(self, commit_hash: str, commit_message: str) -> str | None:
        """
        Synchronous wrapper for commit message analysis.

        Args:
            commit_hash: Hash of the commit.
            commit_message: The commit message text.

        Returns:
            LLM analysis result, or None if analysis fails.
        """
        try:
            import asyncio

            return asyncio.run(self._analyze_commit_message(commit_hash, commit_message))
        except Exception as e:
            logger.error(f"Commit analysis failed for {commit_hash}: {e}", exc_info=True)
            return None

    async def _analyze_commit_message(self, commit_hash: str, commit_message: str) -> str | None:
        """
        Analyzes a commit message using llmcore.

        Args:
            commit_hash: Hash of the commit.
            commit_message: The commit message text.

        Returns:
            LLM analysis result, or None if analysis fails.

        Notes:
            Phase 2, Step 2.2: Now uses llmcore.chat() for commit analysis.
            The LLM is called with enable_rag=False as this is a simple analysis task.
        """
        if not self.config.ingestion.git.enable_commit_llm_analysis:
            return None

        # Get commit analysis provider configuration
        provider_key = self.config.ingestion.git.commit_llm_provider_key
        if not provider_key:
            logger.warning("Commit LLM analysis enabled but no provider key specified.")
            return None

        if not self.config.llm or not self.config.llm.providers:
            logger.warning("LLM configuration missing for commit analysis.")
            return None

        provider_config = self.config.llm.providers.get(provider_key)
        if not provider_config:
            logger.warning(f"Commit analysis provider '{provider_key}' not found in configuration.")
            return None

        # Build analysis prompt
        prompt_template = (
            self.config.ingestion.git.commit_llm_prompt_template
            or """Analyze the following Git commit message and provide a brief summary of:
1. The main changes made
2. The purpose or goal of the commit
3. Any notable technical details

Commit Message:
{commit_message}

Analysis:"""
        )

        prompt = prompt_template.format(commit_message=commit_message)

        try:
            logger.debug(f"Analyzing commit {commit_hash[:8]} using llmcore...")

            # Call llmcore.chat() with enable_rag=False
            analysis = await self.llmcore_instance.chat(
                message=prompt,
                provider_name=provider_config.provider,
                model_name=provider_config.model_name,
                enable_rag=False,  # CRITICAL: This is a simple analysis task
                stream=False,
                save_session=False,  # Don't save internal analysis operations
                **provider_config.parameters,  # Pass through provider-specific parameters
            )

            logger.debug(f"Commit analysis completed for {commit_hash[:8]}")
            return analysis.strip()

        except Exception as e:
            logger.error(f"Commit message analysis failed for {commit_hash}: {e}", exc_info=True)
            return None
