# semantiscan/pipelines/ingest.py

import logging
import time
import traceback # For detailed error logging in commit loop
from typing import List, Callable, Optional, Dict, Any, Tuple, Literal # Added Literal
from copy import deepcopy
from pathlib import Path

# Import necessary components
from semantiscan.config.models import AppConfig, EmbeddingModelConfig
from semantiscan.core.chunking.engine import ChunkingEngine
from semantiscan.core.embedding.manager import EmbeddingManager
from semantiscan.core.vector_db.chromadb_client import ChromaDBClient
from semantiscan.core.git.extractor import (
    GitExtractorError, get_commit_details, checkout_ref, get_current_commit_hash,
    get_commit_history, resolve_ref_to_commit # Added get_commit_history, resolve_ref_to_commit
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

        # Embedding Manager
        self.default_emb_key = config.embeddings.default_model
        if self.default_emb_key not in config.embeddings.models:
             raise ValueError(f"Default embedding model '{self.default_emb_key}' not defined in configuration.")
        self.embedding_config = config.embeddings.models[self.default_emb_key]
        self.embedding_manager = EmbeddingManager(self.embedding_config)
        self.token_estimator = get_embedding_token_estimator(self.embedding_config)
        self.max_embedding_request_tokens = self.embedding_config.max_request_tokens or None

        # Vector DB Client
        self.db_client = ChromaDBClient(
            path=config.database.path,
            collection_name=config.database.collection_name
        )

        # Initialize Metadata Store Client (if enabled)
        self.metadata_store_client: Optional[MetadataStoreClient] = None
        if config.metadata_store.enable:
            if config.metadata_store.type == "sqlite":
                if not config.metadata_store.path:
                    # This validation is now also in AppConfig, but keeping here as safeguard
                    raise ValueError("SQLite metadata store enabled but path is not configured.")
                try:
                    self.metadata_store_client = MetadataStoreClient(
                        db_path=config.metadata_store.path,
                        chunk_table_name=config.metadata_store.table_name,
                        log_table_name=config.metadata_store.ingestion_log_table_name # Use configured name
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

        # --- Initialize Statistics Tracking as instance variables ---
        self._reset_stats()

    def _reset_stats(self):
        """Resets statistics for a new ingestion run."""
        self.processed_files_total = 0
        self.processed_commits_count = 0
        self.total_initial_chunks = 0
        self.total_final_chunks = 0
        self.sub_chunked_count = 0
        self.files_with_errors_total = 0
        self.commits_failed_processing = 0
        self.git_checkout_failed = False
        self.commit_details_failed_initial = False # Tracks failure for the target ref
        self.start_time = 0.0
        self.repo_name = ""
        self.target_ref = ""
        self.mode = "snapshot"
        # self.file_chunk_counts: Dict[str, Tuple[int, int]] = {} # Maybe too verbose for history

    def run(self,
            repo_path: Path,
            repo_name: str,
            target_ref: str,
            mode: Literal['snapshot', 'historical', 'incremental'],
            start_ref_override: Optional[str] = None):
        """
        Executes the ingestion pipeline based on the specified mode.

        Args:
            repo_path: Path object for the Git repository.
            repo_name: Unique name for this repository.
            target_ref: The target Git reference (branch, tag, commit) to ingest up to.
                        For incremental mode, this is the branch to track.
            mode: The ingestion mode ('snapshot', 'historical', 'incremental').
            start_ref_override: Optional starting reference for historical mode.
        """
        self._reset_stats() # Reset stats for this run
        self.start_time = time.time()
        self.repo_name = repo_name
        self.target_ref = target_ref
        self.mode = mode

        logger.info(f"Starting ingestion run: Mode='{mode}', Repo='{repo_name}', TargetRef='{target_ref}'")
        if start_ref_override: logger.info(f"Historical Start Override: '{start_ref_override}'")
        logger.info(f"Using embedding model: {self.default_emb_key} (Max Req Tokens: {self.max_embedding_request_tokens or 'N/A'})")
        logger.info(f"External Metadata Store Enabled: {self.metadata_store_client is not None}")

        # --- Pre-run checks ---
        if mode in ['historical', 'incremental'] and not self.metadata_store_client:
            logger.critical(f"Ingestion mode '{mode}' requires the external metadata store, but it's not available/enabled.")
            print(f"\nERROR: Ingestion mode '{mode}' requires the external metadata store to be enabled in config.")
            return # Abort run

        original_commit = get_current_commit_hash(repo_path) # Get state before we modify anything
        if not original_commit:
             logger.warning(f"Could not determine original Git state for repo '{repo_name}'. Will not be able to restore.")

        # --- Main Logic Branching ---
        success = False
        try:
            if mode == 'snapshot':
                success = self._run_snapshot(repo_path, target_ref)
            elif mode == 'historical':
                success = self._run_historical(repo_path, target_ref, start_ref_override)
            elif mode == 'incremental':
                success = self._run_incremental(repo_path, target_ref)
            else:
                logger.error(f"Unknown ingestion mode: '{mode}'")

        except Exception as e:
            logger.critical(f"Unhandled exception during ingestion run (Mode: {mode}): {e}", exc_info=True)
            print(f"\nFATAL ERROR during ingestion. Check logs. Error: {e}")
            success = False # Ensure summary reflects failure
        finally:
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
            self._log_summary(success)

    def _run_snapshot(self, repo_path: Path, target_ref: str) -> bool:
        """Runs the ingestion for a single snapshot state."""
        logger.info(f"Running in SNAPSHOT mode for ref '{target_ref}'.")

        # 1. Checkout Target State
        checkout_success = checkout_ref(repo_path, target_ref)
        if not checkout_success:
            logger.critical(f"Failed to checkout Git reference '{target_ref}' for repo '{self.repo_name}'. Aborting snapshot ingestion.")
            self.git_checkout_failed = True
            return False

        # 2. Get Commit Details for this state
        commit_info: Optional[Dict[str, Any]] = None
        try:
            # Resolve target_ref to the actual commit hash being processed
            commit_hash = resolve_ref_to_commit(repo_path, target_ref)
            if commit_hash:
                commit_info = get_commit_details(repo_path, commit_hash)
                if commit_info:
                    logger.info(f"Processing snapshot state for Commit: {commit_info.get('commit_hash')[:7]}, Author: {commit_info.get('author_name')}")
                else:
                    logger.error(f"Could not retrieve commit details for resolved hash '{commit_hash[:7]}' of ref '{target_ref}'.")
                    self.commit_details_failed_initial = True
            else:
                logger.error(f"Could not resolve target ref '{target_ref}' to a commit hash.")
                self.commit_details_failed_initial = True
        except Exception as e:
            logger.error(f"Error getting commit details for snapshot ref '{target_ref}': {e}", exc_info=True)
            self.commit_details_failed_initial = True
            # Continue processing files, but metadata will be incomplete

        # 3. Process files at this commit state
        processed_ok = self._process_commit_state(repo_path, commit_info)
        if processed_ok:
             self.processed_commits_count = 1 # Count snapshot as one processed "commit" state

        return processed_ok

    def _run_historical(self, repo_path: Path, target_ref: str, start_ref_override: Optional[str]) -> bool:
        """Runs commit-by-commit ingestion."""
        if not self.metadata_store_client: return False # Should be checked by run()

        logger.info(f"Running in HISTORICAL mode up to ref '{target_ref}'.")

        # 1. Determine End Commit
        end_commit_hash = resolve_ref_to_commit(repo_path, target_ref)
        if not end_commit_hash:
            logger.critical(f"Cannot resolve target reference '{target_ref}' to a commit. Aborting historical ingestion.")
            return False
        logger.info(f"Target end commit: {end_commit_hash[:7]}")

        # 2. Determine Start Commit
        start_commit_hash: Optional[str] = None
        if start_ref_override:
            start_commit_hash = resolve_ref_to_commit(repo_path, start_ref_override)
            if not start_commit_hash:
                logger.warning(f"Could not resolve provided start reference '{start_ref_override}'. Will attempt to resume or start from beginning.")
            else:
                logger.info(f"Using specified start commit (exclusive): {start_commit_hash[:7]}")
        else:
            # Try to resume from metadata store
            last_ingested = self.metadata_store_client.get_last_ingested_commit(self.repo_name, target_ref) # Use target_ref as branch identifier for now
            if last_ingested:
                start_commit_hash = last_ingested
                logger.info(f"Resuming historical ingestion from last ingested commit: {start_commit_hash[:7]}")
            else:
                logger.info("No previous ingestion record found. Starting historical ingestion from the beginning.")
                # If start_commit_hash remains None, get_commit_history handles it

        # 3. Get Commit History List
        commits_to_process = get_commit_history(repo_path, end_commit_hash, start_commit_hash)

        if commits_to_process is None:
            logger.critical("Failed to retrieve commit history. Aborting historical ingestion.")
            return False
        if not commits_to_process:
            logger.info("No new commits found to process in the specified range.")
            # If start_commit_hash exists, it means we are already up-to-date
            if start_commit_hash == end_commit_hash:
                 logger.info(f"Already up-to-date at commit {end_commit_hash[:7]}.")
                 self.processed_commits_count = 0 # No new commits processed
                 return True # Considered successful as it's up-to-date
            else:
                 logger.info("No commits found between start and end reference.")
                 return True # Nothing to do, considered success


        logger.info(f"Found {len(commits_to_process)} commits to process for historical ingestion.")

        # 4. Process Commits in Loop
        commit_task_id: Optional[TaskID] = None
        commits_iterable = commits_to_process
        if self.progress_context:
            commit_task_id = self.progress_context.add_task(f"[magenta]Processing commits for '{self.repo_name}'...", total=len(commits_to_process))
            commits_iterable = self.progress_context.track(commits_to_process, task_id=commit_task_id)

        overall_success = True
        last_successfully_processed_commit: Optional[str] = start_commit_hash # Track last success for resuming

        for commit_hash in commits_iterable:
            logger.info(f"--- Processing Commit: {commit_hash[:7]} ---")
            commit_start_time = time.time()

            # a. Checkout Commit
            if not checkout_ref(repo_path, commit_hash):
                logger.error(f"Failed to checkout commit {commit_hash[:7]}. Skipping this commit.")
                self.commits_failed_processing += 1
                overall_success = False
                continue # Skip to the next commit

            # b. Get Commit Details
            commit_info = get_commit_details(repo_path, commit_hash)
            if not commit_info:
                logger.error(f"Failed to get details for commit {commit_hash[:7]}. Skipping processing for this commit's state.")
                self.commits_failed_processing += 1
                overall_success = False
                continue

            # c. Process Files at this Commit State
            try:
                processed_ok = self._process_commit_state(repo_path, commit_info)
                if not processed_ok:
                    logger.error(f"Failed to process file state for commit {commit_hash[:7]}. See previous errors.")
                    self.commits_failed_processing += 1
                    overall_success = False
                    # Decide whether to stop or continue
                    # For now, continue to next commit but mark failure
                    continue
                else:
                    self.processed_commits_count += 1
                    # d. Update Metadata Store - ONLY if processing was successful
                    try:
                        self.metadata_store_client.update_last_ingested_commit(self.repo_name, target_ref, commit_hash)
                        last_successfully_processed_commit = commit_hash # Update tracking variable
                    except Exception as meta_e:
                         logger.error(f"CRITICAL: Failed to update ingestion log after processing commit {commit_hash[:7]}: {meta_e}. Ingestion state might be inconsistent.", exc_info=True)
                         overall_success = False
                         # Potentially stop the whole process here?
                         # break

            except Exception as proc_e:
                 logger.error(f"Unhandled error processing commit {commit_hash[:7]}: {proc_e}", exc_info=True)
                 self.commits_failed_processing += 1
                 overall_success = False
                 continue # Skip to next commit

            commit_duration = time.time() - commit_start_time
            logger.info(f"--- Finished Commit {commit_hash[:7]} (Duration: {commit_duration:.2f}s) ---")

        if commit_task_id and self.progress_context:
             self.progress_context.update(commit_task_id, description=f"Finished processing commits for '{self.repo_name}'.")

        return overall_success


    def _run_incremental(self, repo_path: Path, target_ref: str) -> bool:
        """Runs ingestion for new commits on a branch."""
        if not self.metadata_store_client: return False # Should be checked by run()

        logger.info(f"Running in INCREMENTAL mode for branch '{target_ref}'.")
        branch_name = target_ref # In incremental mode, target_ref is the branch name

        # 0. (Optional but Recommended) Fetch latest changes
        # Note: This pipeline currently assumes the user runs `git fetch` beforehand.
        # Adding `git fetch` here could be an option but might have side effects.
        logger.info("Fetching latest changes for repository (assuming 'origin')...")
        try:
             _run_git_command(repo_path, ["fetch", "origin", branch_name])
             logger.info(f"Successfully fetched updates for branch '{branch_name}'.")
        except GitExtractorError as e:
             logger.warning(f"Failed to fetch updates for branch '{branch_name}': {e}. Proceeding with local state.")
        except Exception as e:
             logger.warning(f"Unexpected error during git fetch: {e}. Proceeding with local state.")


        # 1. Get Last Ingested Commit for this branch
        last_ingested_commit = self.metadata_store_client.get_last_ingested_commit(self.repo_name, branch_name)
        if not last_ingested_commit:
            logger.warning(f"No previous ingestion record found for '{self.repo_name}/{branch_name}'. Cannot run incremental. Suggest running historical mode first.")
            # Fallback to historical? Or just fail? For now, fail.
            return False

        # 2. Get Latest Commit on the branch
        latest_commit_hash = resolve_ref_to_commit(repo_path, branch_name)
        if not latest_commit_hash:
            logger.critical(f"Cannot resolve latest commit for branch '{branch_name}'. Aborting incremental ingestion.")
            return False

        logger.info(f"Last ingested commit: {last_ingested_commit[:7]}")
        logger.info(f"Latest commit on branch '{branch_name}': {latest_commit_hash[:7]}")

        # 3. Check if up-to-date
        if last_ingested_commit == latest_commit_hash:
            logger.info(f"'{self.repo_name}/{branch_name}' is already up-to-date at commit {latest_commit_hash[:7]}. No new commits to ingest.")
            self.processed_commits_count = 0
            return True

        # 4. Get New Commits
        commits_to_process = get_commit_history(repo_path, latest_commit_hash, last_ingested_commit)

        if commits_to_process is None:
            logger.critical("Failed to retrieve new commit history. Aborting incremental ingestion.")
            return False
        if not commits_to_process:
            # This case should ideally be caught by the up-to-date check above, but handle defensively
            logger.info("No new commits found between last ingested and latest commit (unexpected).")
            return True

        logger.info(f"Found {len(commits_to_process)} new commits to process for incremental ingestion.")

        # 5. Process New Commits (Loop similar to historical)
        commit_task_id: Optional[TaskID] = None
        commits_iterable = commits_to_process
        if self.progress_context:
            commit_task_id = self.progress_context.add_task(f"[cyan]Processing new commits for '{self.repo_name}/{branch_name}'...", total=len(commits_to_process))
            commits_iterable = self.progress_context.track(commits_to_process, task_id=commit_task_id)

        overall_success = True
        last_successfully_processed_commit: Optional[str] = last_ingested_commit

        for commit_hash in commits_iterable:
            logger.info(f"--- Processing New Commit: {commit_hash[:7]} ---")
            commit_start_time = time.time()

            # a. Checkout Commit
            if not checkout_ref(repo_path, commit_hash):
                logger.error(f"Failed to checkout commit {commit_hash[:7]}. Skipping this commit.")
                self.commits_failed_processing += 1
                overall_success = False
                continue

            # b. Get Commit Details
            commit_info = get_commit_details(repo_path, commit_hash)
            if not commit_info:
                logger.error(f"Failed to get details for commit {commit_hash[:7]}. Skipping processing for this commit's state.")
                self.commits_failed_processing += 1
                overall_success = False
                continue

            # c. Process Files at this Commit State
            try:
                processed_ok = self._process_commit_state(repo_path, commit_info)
                if not processed_ok:
                    logger.error(f"Failed to process file state for commit {commit_hash[:7]}. See previous errors.")
                    self.commits_failed_processing += 1
                    overall_success = False
                    continue
                else:
                    self.processed_commits_count += 1
                    # d. Update Metadata Store
                    try:
                        self.metadata_store_client.update_last_ingested_commit(self.repo_name, branch_name, commit_hash)
                        last_successfully_processed_commit = commit_hash
                    except Exception as meta_e:
                         logger.error(f"CRITICAL: Failed to update ingestion log after processing commit {commit_hash[:7]}: {meta_e}. Ingestion state might be inconsistent.", exc_info=True)
                         overall_success = False
                         # break # Consider stopping if state tracking fails

            except Exception as proc_e:
                 logger.error(f"Unhandled error processing commit {commit_hash[:7]}: {proc_e}", exc_info=True)
                 self.commits_failed_processing += 1
                 overall_success = False
                 continue

            commit_duration = time.time() - commit_start_time
            logger.info(f"--- Finished Commit {commit_hash[:7]} (Duration: {commit_duration:.2f}s) ---")

        if commit_task_id and self.progress_context:
             self.progress_context.update(commit_task_id, description=f"Finished processing new commits for '{self.repo_name}/{branch_name}'.")

        return overall_success


    def _process_commit_state(self, repo_path: Path, commit_info: Optional[Dict[str, Any]]) -> bool:
        """
        Processes all files for the currently checked-out commit state.
        Handles file discovery, chunking, embedding, and storage.

        Args:
            repo_path: Path to the repository (already checked out to the correct commit).
            commit_info: Dictionary containing details of the commit being processed.

        Returns:
            True if processing completed without critical storage errors, False otherwise.
        """
        commit_hash = commit_info.get("commit_hash", "UNKNOWN") if commit_info else "UNKNOWN"
        logger.info(f"Processing file state for commit {commit_hash[:7]}...")

        # --- Reset per-commit stats ---
        processed_files_commit = 0
        files_with_errors_commit = 0
        initial_chunks_commit = 0
        final_chunks_commit = 0
        sub_chunked_commit = 0
        # ---

        # File Discovery
        files_to_process = list(discover_files(
            start_path=str(repo_path),
            excluded_dirs=self.config.discovery.excluded_dirs,
            excluded_files=self.config.discovery.excluded_files,
            use_gitignore=self.config.discovery.use_gitignore
        ))
        if not files_to_process:
            logger.warning(f"No files found to process for commit {commit_hash[:7]}.")
            return True # Nothing to process is not an error

        logger.info(f"Found {len(files_to_process)} files for commit {commit_hash[:7]}.")

        # --- Chunking and Metadata Preparation ---
        all_final_chunks_commit: List[Chunk] = []
        all_rich_metadata_commit: List[Dict[str, Any]] = []

        file_task_id: Optional[TaskID] = None
        files_iterable = files_to_process
        if self.progress_context:
            # Update existing task or create new one if needed (e.g., for snapshot)
            # This part needs refinement based on how progress is managed across modes
            # For now, assume a task exists if historical/incremental
            pass # Progress handled in outer loops for history/incremental

        for file_abs_path_str in files_iterable: # Use standard iteration if no progress tracking here
            file_abs_path = Path(file_abs_path_str)
            try:
                file_rel_path = file_abs_path.relative_to(repo_path).as_posix()
            except ValueError:
                logger.warning(f"Could not determine relative path for {file_abs_path} within {repo_path}. Using absolute path.")
                file_rel_path = file_abs_path.as_posix()

            logger.debug(f"Processing file: {file_rel_path} at commit {commit_hash[:7]}")
            file_initial_chunks_count = 0
            file_sub_chunked_count_file = 0 # Track sub-chunking per file

            try:
                # 1. Initial Chunking
                initial_chunks = self.chunking_engine.chunk_file(file_abs_path_str)
                file_initial_chunks_count = len(initial_chunks)
                initial_chunks_commit += file_initial_chunks_count

                if not initial_chunks:
                    logger.debug(f"No initial chunks generated for {file_rel_path}.")
                    continue

                # 2. Check for oversized chunks and apply sub-chunking
                processed_chunks_for_file: List[Chunk] = []
                for i, chunk in enumerate(initial_chunks):
                    should_check_size = self.max_embedding_request_tokens is not None and self.max_embedding_request_tokens > 0
                    token_count = -1
                    is_oversized = False
                    if should_check_size:
                        try: token_count = self.token_estimator(chunk.content)
                        except Exception as e: logger.warning(f"Token estimation failed for chunk {i} in {file_rel_path}, cannot check size: {e}")
                        if token_count > self.max_embedding_request_tokens: is_oversized = True

                    if is_oversized:
                        logger.warning(f"Chunk {i} from {file_rel_path} ({token_count} tokens) exceeds limit ({self.max_embedding_request_tokens}). Applying sub-chunking.")
                        file_sub_chunked_count_file += 1
                        try:
                            sub_chunk_texts = self.sub_chunker.split_text(chunk.content)
                            for j, sub_text in enumerate(sub_chunk_texts):
                                if not sub_text.strip(): continue
                                sub_metadata = deepcopy(chunk.metadata) # Start with original metadata
                                sub_metadata["original_chunk_index"] = i
                                sub_metadata["sub_chunk_index"] = j
                                sub_metadata["chunk_method"] = "SubChunker" # Mark as sub-chunked
                                # --- Ensure Core Metadata is Correct for Sub-chunk ---
                                sub_metadata["file_path"] = file_rel_path
                                sub_metadata["repo_name"] = self.repo_name # Use pipeline's repo_name
                                if commit_info: sub_metadata["commit_hash"] = commit_info.get("commit_hash")
                                # ---
                                sub_chunk_id = f"{chunk.id}::sub:{j}" # Append sub-chunk index to ID
                                processed_chunks_for_file.append(Chunk(id=sub_chunk_id, content=sub_text, metadata=sub_metadata))
                            logger.debug(f"Created {len(sub_chunk_texts)} sub-chunks for oversized chunk {i}.")
                        except Exception as sub_e:
                            logger.error(f"Failed to sub-chunk oversized chunk {i} from {file_rel_path}: {sub_e}", exc_info=True)
                            files_with_errors_commit += 1
                    else:
                        # --- Ensure Core Metadata is Correct for Original Chunk ---
                        chunk.metadata["file_path"] = file_rel_path
                        chunk.metadata["repo_name"] = self.repo_name
                        if commit_info: chunk.metadata["commit_hash"] = commit_info.get("commit_hash")
                        # ---
                        processed_chunks_for_file.append(chunk)

                # Prepare Rich Metadata for Processed Chunks of this file
                if self.metadata_store_client and commit_info:
                    for final_chunk in processed_chunks_for_file:
                        rich_meta = {
                            "chunk_id": final_chunk.id, # Link using the final chunk ID
                            "commit_hash": commit_info.get("commit_hash"),
                            "author_name": commit_info.get("author_name"),
                            "author_email": commit_info.get("author_email"),
                            "commit_date": commit_info.get("commit_date"),
                            "committer_name": commit_info.get("committer_name"),
                            "committer_email": commit_info.get("committer_email"),
                            "committer_date": commit_info.get("committer_date"),
                            "commit_message": commit_info.get("message"),
                        }
                        # Add custom metadata from enhancers here if implemented
                        # custom_enhancer_data = run_enhancers(final_chunk.metadata)
                        # rich_meta["custom_metadata"] = custom_enhancer_data
                        all_rich_metadata_commit.append(rich_meta)

                all_final_chunks_commit.extend(processed_chunks_for_file)
                final_chunks_commit += len(processed_chunks_for_file)
                sub_chunked_commit += file_sub_chunked_count_file
                processed_files_commit += 1

            except Exception as e:
                logger.error(f"Error processing file {file_rel_path} at commit {commit_hash[:7]}: {e}", exc_info=True)
                files_with_errors_commit += 1

        # --- Update overall stats ---
        self.processed_files_total += processed_files_commit
        self.files_with_errors_total += files_with_errors_commit
        self.total_initial_chunks += initial_chunks_commit
        self.total_final_chunks += final_chunks_commit
        self.sub_chunked_count += sub_chunked_commit
        # ---

        # --- Embedding Phase for this commit's chunks ---
        embeddings: List[List[float]] = []
        if all_final_chunks_commit:
            embed_task_id: Optional[TaskID] = None
            if self.progress_context:
                 # Use a generic description or update the main commit task?
                 embed_task_id = self.progress_context.add_task(f"[yellow]Embeddings for commit {commit_hash[:7]}...", total=None, visible=False) # Start hidden initially
                 self.progress_context.start_task(embed_task_id)
                 self.progress_context.update(embed_task_id, visible=True)


            logger.info(f"Generating embeddings for {len(all_final_chunks_commit)} chunks from commit {commit_hash[:7]}...")
            try:
                embeddings = self.embedding_manager.get_embeddings(
                    [chunk.content for chunk in all_final_chunks_commit]
                )
            except Exception as e:
                 logger.critical(f"Failed during embedding generation for commit {commit_hash[:7]}: {e}", exc_info=True)
                 if self.progress_context and embed_task_id is not None: self.progress_context.stop_task(embed_task_id)
                 return False # Indicate failure for this commit state
            finally:
                 if self.progress_context and embed_task_id is not None:
                     self.progress_context.stop_task(embed_task_id)
                     self.progress_context.update(embed_task_id, visible=False) # Hide after completion


            # --- Storage Phase for this commit's chunks ---
            if len(embeddings) == len(all_final_chunks_commit):
                # Store Core Metadata + Embeddings in Vector DB
                logger.info(f"Adding {len(all_final_chunks_commit)} chunks/embeddings to vector store...")
                db_batch_size = 500 # Configurable?
                vector_store_success = True
                db_task_id: Optional[TaskID] = None
                if self.progress_context:
                     db_task_id = self.progress_context.add_task(f"[blue]Storing vector data (commit {commit_hash[:7]})...", total=None, visible=False)
                     self.progress_context.start_task(db_task_id)
                     self.progress_context.update(db_task_id, visible=True)

                try:
                    for i in range(0, len(all_final_chunks_commit), db_batch_size):
                        batch_chunks = all_final_chunks_commit[i:i + db_batch_size]
                        batch_embeddings = embeddings[i:i + db_batch_size]
                        self.db_client.add_chunks(batch_chunks, batch_embeddings)
                    logger.info(f"Vector data storage complete for commit {commit_hash[:7]}.")
                except Exception as e:
                     logger.critical(f"Failed during vector database storage for commit {commit_hash[:7]}: {e}", exc_info=True)
                     vector_store_success = False
                finally:
                     if self.progress_context and db_task_id is not None:
                         self.progress_context.stop_task(db_task_id)
                         self.progress_context.update(db_task_id, visible=False)

                if not vector_store_success:
                    return False # Indicate failure

                # Store Rich Metadata in External Store
                if self.metadata_store_client and all_rich_metadata_commit:
                    logger.info(f"Adding {len(all_rich_metadata_commit)} rich metadata records to external store...")
                    meta_batch_size = 500 # Configurable?
                    meta_task_id: Optional[TaskID] = None
                    if self.progress_context:
                         meta_task_id = self.progress_context.add_task(f"[purple]Storing rich metadata (commit {commit_hash[:7]})...", total=None, visible=False)
                         self.progress_context.start_task(meta_task_id)
                         self.progress_context.update(meta_task_id, visible=True)

                    try:
                        for i in range(0, len(all_rich_metadata_commit), meta_batch_size):
                             batch_meta = all_rich_metadata_commit[i:i + meta_batch_size]
                             self.metadata_store_client.add_metadata_batch(batch_meta)
                        logger.info(f"Rich metadata storage complete for commit {commit_hash[:7]}.")
                    except Exception as e:
                         logger.error(f"Failed during external metadata storage for commit {commit_hash[:7]}: {e}", exc_info=True)
                         # Don't necessarily fail the whole commit for this, but log error
                    finally:
                         if self.progress_context and meta_task_id is not None:
                             self.progress_context.stop_task(meta_task_id)
                             self.progress_context.update(meta_task_id, visible=False)

            else: # Mismatch between chunks and embeddings
                logger.error(f"Mismatch in final chunks ({len(all_final_chunks_commit)}) and generated embeddings ({len(embeddings)}) for commit {commit_hash[:7]}. Aborting storage for this commit.")
                return False # Indicate failure
        else:
             logger.info(f"No processable chunks found after initial chunking and sub-chunking for commit {commit_hash[:7]}.")

        return True # Indicate success for this commit state


    def _log_summary(self, overall_success: bool):
        """Logs the final summary of the ingestion process."""
        end_time = time.time()
        duration = end_time - self.start_time
        duration_str = time.strftime("%H:%M:%S", time.gmtime(duration))
        status = "Completed Successfully" if overall_success else "Completed with Errors"

        logger.info(f"Ingestion run for '{self.repo_name}' ({self.target_ref}, Mode: {self.mode}) finished. Status: {status}")
        print(f"\n--- Ingestion Summary: '{self.repo_name}' (Ref: {self.target_ref}, Mode: {self.mode}) ---")
        print(f"Status: {status}")

        summary_data = [
            ["Mode", self.mode],
            ["Target Reference", self.target_ref],
            ["Commits Processed", self.processed_commits_count],
            ["Commits Failed", self.commits_failed_processing],
            ["Files Processed (across all commits)", self.processed_files_total],
            ["Files with Errors", self.files_with_errors_total],
            ["Git Checkout Failed (Initial)", self.git_checkout_failed],
            ["Commit Details Failed (Initial)", self.commit_details_failed_initial],
            ["Initial Chunks Generated", self.total_initial_chunks],
            ["Oversized Chunks Sub-Chunked", self.sub_chunked_count],
            ["Final Chunks Stored (Vector DB)", self.total_final_chunks],
            ["Database Path", self.config.database.path],
            ["Collection Name", self.config.database.collection_name],
            ["Metadata Store Enabled", self.metadata_store_client is not None],
            ["Metadata Store Path", self.config.metadata_store.path if self.metadata_store_client and self.config.metadata_store.type == 'sqlite' else "N/A"],
            ["Embedding Model", f"{self.embedding_config.model_name} ({self.embedding_config.provider})"],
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

        # Detailed file stats removed for history modes to avoid excessive logging
        # if self.mode == 'snapshot':
        #     logger.debug("--- Chunks per File (Initial -> Final) ---")
        #     for fp, counts in self.file_chunk_counts.items():
        #         logger.debug(f"{fp}: {counts[0]} -> {counts[1]}")
