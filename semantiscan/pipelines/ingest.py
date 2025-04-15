import logging
import time
from typing import List, Callable, Optional, Dict, Any, Tuple # Added Tuple
from copy import deepcopy
from pathlib import Path

# Import necessary components
from semantiscan.config.models import AppConfig, EmbeddingModelConfig
from semantiscan.core.chunking.engine import ChunkingEngine
from semantiscan.core.embedding.manager import EmbeddingManager
from semantiscan.core.vector_db.chromadb_client import ChromaDBClient
from semantiscan.core.git.extractor import GitExtractorError, get_commit_details, checkout_ref, get_current_commit_hash
from semantiscan.core.metadata.store_client import MetadataStoreClient
from semantiscan.utils.file_utils import discover_files
from semantiscan.data_models import Chunk

# Import secondary chunker
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Import Rich Progress for type hinting and conditional use
try:
    from rich.progress import Progress
except ImportError:
    Progress = None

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
                    raise ValueError("SQLite metadata store enabled but path is not configured.")
                try:
                    self.metadata_store_client = MetadataStoreClient(
                        db_path=config.metadata_store.path,
                        table_name=config.metadata_store.table_name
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
        self.processed_files = 0
        self.total_initial_chunks = 0
        self.total_final_chunks = 0
        self.sub_chunked_count = 0
        self.files_with_errors = 0
        self.git_checkout_failed = False
        self.commit_details_failed = False
        self.file_chunk_counts: Dict[str, Tuple[int, int]] = {}
        # --- Initialize all_rich_metadata here ---
        self.all_rich_metadata: List[Dict[str, Any]] = []


    def run(self, repo_path: Path, repo_name: str, git_ref: str):
        """
        Executes the ingestion pipeline for a specific Git repository and reference.

        Args:
            repo_path: Path object for the Git repository.
            repo_name: Unique name for this repository.
            git_ref: The Git reference (branch, tag, commit) to ingest.
        """
        # --- Reset stats for this run ---
        self.processed_files = 0
        self.total_initial_chunks = 0
        self.total_final_chunks = 0
        self.sub_chunked_count = 0
        self.files_with_errors = 0
        self.git_checkout_failed = False
        self.commit_details_failed = False
        self.file_chunk_counts.clear()
        self.all_rich_metadata.clear() # Clear rich metadata from previous runs
        # --- End Reset ---

        start_time = time.time()
        logger.info(f"Starting ingestion for repo '{repo_name}' at ref '{git_ref}' (Path: {repo_path})")
        logger.info(f"Using embedding model: {self.default_emb_key} (Max Req Tokens: {self.max_embedding_request_tokens or 'N/A'})")
        logger.info(f"External Metadata Store Enabled: {self.metadata_store_client is not None}")

        original_commit = get_current_commit_hash(repo_path)

        # Git Checkout
        checkout_success = checkout_ref(repo_path, git_ref)
        if not checkout_success:
            logger.critical(f"Failed to checkout Git reference '{git_ref}' for repo '{repo_name}'. Aborting ingestion.")
            self.git_checkout_failed = True
            if original_commit: checkout_ref(repo_path, original_commit)
            return

        # Get Commit Metadata
        commit_info: Optional[Dict[str, Any]] = None
        try:
            commit_info = get_commit_details(repo_path, git_ref)
            if not commit_info:
                logger.error(f"Could not retrieve commit details for ref '{git_ref}' after checkout. Proceeding without commit metadata.")
                self.commit_details_failed = True
            else:
                logger.info(f"Processing commit: {commit_info.get('commit_hash')}, Author: {commit_info.get('author_name')}")
        except Exception as e:
            logger.error(f"Error getting commit details: {e}", exc_info=True)
            self.commit_details_failed = True

        # File Discovery
        files_to_process = list(discover_files(
            start_path=str(repo_path),
            excluded_dirs=self.config.discovery.excluded_dirs,
            excluded_files=self.config.discovery.excluded_files,
            use_gitignore=self.config.discovery.use_gitignore
        ))
        if not files_to_process:
            logger.warning(f"No files found to process in '{repo_name}' at ref '{git_ref}'.")
            if original_commit: checkout_ref(repo_path, original_commit)
            self._log_summary(start_time, repo_name, git_ref, len(files_to_process), 0)
            return

        logger.info(f"Found {len(files_to_process)} files to process in '{repo_name}' at ref '{git_ref}'.")

        # --- Chunking and Metadata Preparation ---
        all_final_chunks: List[Chunk] = []
        # Use self.all_rich_metadata initialized in __init__ and cleared here

        file_task_id = None
        files_iterable = files_to_process
        if self.progress_context:
            file_task_id = self.progress_context.add_task(f"[green]Chunking '{repo_name}' ({git_ref})...", total=len(files_to_process))
            files_iterable = self.progress_context.track(files_to_process, task_id=file_task_id)

        for file_abs_path_str in files_iterable:
            file_abs_path = Path(file_abs_path_str)
            try:
                file_rel_path = file_abs_path.relative_to(repo_path).as_posix()
            except ValueError:
                logger.warning(f"Could not determine relative path for {file_abs_path} within {repo_path}. Using absolute path.")
                file_rel_path = file_abs_path.as_posix()

            logger.debug(f"Processing file: {file_rel_path}")
            file_initial_chunks_count = 0
            file_final_chunks_count = 0
            file_sub_chunked_count = 0

            try:
                # 1. Initial Chunking
                initial_chunks = self.chunking_engine.chunk_file(file_abs_path_str)
                file_initial_chunks_count = len(initial_chunks)
                self.total_initial_chunks += file_initial_chunks_count

                if not initial_chunks:
                    logger.debug(f"No initial chunks generated for {file_rel_path}.")
                    self.file_chunk_counts[file_rel_path] = (0, 0)
                    continue

                # 2. Check for oversized chunks and apply sub-chunking
                processed_chunks_for_file: List[Chunk] = []
                for i, chunk in enumerate(initial_chunks):
                    # Sub-chunking logic (same as before)
                    should_check_size = self.max_embedding_request_tokens is not None and self.max_embedding_request_tokens > 0
                    token_count = -1
                    is_oversized = False
                    if should_check_size:
                        try: token_count = self.token_estimator(chunk.content)
                        except Exception as e: logger.warning(f"Token estimation failed for chunk {i} in {file_rel_path}, cannot check size: {e}")
                        if token_count > self.max_embedding_request_tokens: is_oversized = True

                    if is_oversized:
                        logger.warning(f"Chunk {i} from {file_rel_path} ({token_count} tokens) exceeds limit ({self.max_embedding_request_tokens}). Applying sub-chunking.")
                        file_sub_chunked_count += 1
                        try:
                            sub_chunk_texts = self.sub_chunker.split_text(chunk.content)
                            for j, sub_text in enumerate(sub_chunk_texts):
                                if not sub_text.strip(): continue
                                sub_metadata = deepcopy(chunk.metadata)
                                sub_metadata["original_chunk_index"] = i
                                sub_metadata["sub_chunk_index"] = j
                                sub_metadata["chunk_method"] = "SubChunker"
                                sub_chunk_id = f"{chunk.id}::sub:{j}"
                                # Add/Update Core Metadata
                                sub_metadata["file_path"] = file_rel_path
                                sub_metadata["repo_name"] = repo_name
                                if commit_info: sub_metadata["commit_hash"] = commit_info.get("commit_hash")
                                processed_chunks_for_file.append(Chunk(id=sub_chunk_id, content=sub_text, metadata=sub_metadata))
                            logger.debug(f"Created {len(sub_chunk_texts)} sub-chunks for oversized chunk {i}.")
                        except Exception as sub_e:
                            logger.error(f"Failed to sub-chunk oversized chunk {i} from {file_rel_path}: {sub_e}", exc_info=True)
                            self.files_with_errors += 1
                    else:
                        # Add/Update Core Metadata
                        chunk.metadata["file_path"] = file_rel_path
                        chunk.metadata["repo_name"] = repo_name
                        if commit_info: chunk.metadata["commit_hash"] = commit_info.get("commit_hash")
                        processed_chunks_for_file.append(chunk)

                # Prepare Rich Metadata for Processed Chunks
                if self.metadata_store_client and commit_info:
                    for final_chunk in processed_chunks_for_file:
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
                        # --- Use self.all_rich_metadata ---
                        self.all_rich_metadata.append(rich_meta)

                all_final_chunks.extend(processed_chunks_for_file)
                file_final_chunks_count = len(processed_chunks_for_file)
                self.total_final_chunks += file_final_chunks_count
                self.file_chunk_counts[file_rel_path] = (file_initial_chunks_count, file_final_chunks_count)
                self.sub_chunked_count += file_sub_chunked_count
                self.processed_files += 1

            except Exception as e:
                logger.error(f"Error processing file {file_rel_path}: {e}", exc_info=True)
                self.files_with_errors += 1
                self.file_chunk_counts[file_rel_path] = (file_initial_chunks_count, 0)

        # --- Embedding Phase ---
        embeddings: List[List[float]] = []
        if all_final_chunks:
            embed_task_id = None
            if self.progress_context:
                 embed_task_id = self.progress_context.add_task(f"[yellow]Generating embeddings for '{repo_name}'...", total=None)

            logger.info(f"Generating embeddings for {len(all_final_chunks)} final chunks...")
            try:
                embeddings = self.embedding_manager.get_embeddings(
                    [chunk.content for chunk in all_final_chunks]
                )
            except Exception as e:
                 logger.critical(f"Failed during embedding generation: {e}", exc_info=True)
                 print(f"\nERROR: Failed during embedding generation for '{repo_name}'. Check logs.")
                 if self.progress_context and embed_task_id is not None: self.progress_context.stop_task(embed_task_id)
                 if original_commit: checkout_ref(repo_path, original_commit)
                 return
            finally:
                 if self.progress_context and embed_task_id is not None:
                     self.progress_context.stop_task(embed_task_id)
                     self.progress_context.update(embed_task_id, visible=False)

            # --- Storage Phase ---
            if len(embeddings) == len(all_final_chunks):
                # Store Core Metadata + Embeddings in Vector DB
                logger.info(f"Adding {len(all_final_chunks)} chunks with embeddings to vector store...")
                db_batch_size = 500
                num_batches = (len(all_final_chunks) + db_batch_size - 1) // db_batch_size
                db_task_id = None
                db_iterable = range(0, len(all_final_chunks), db_batch_size)
                if self.progress_context:
                    db_task_id = self.progress_context.add_task(f"[blue]Storing vector data for '{repo_name}'...", total=num_batches)
                    db_iterable = self.progress_context.track(db_iterable, task_id=db_task_id)

                vector_store_success = True
                try:
                    for i in db_iterable:
                        batch_chunks = all_final_chunks[i:i + db_batch_size]
                        batch_embeddings = embeddings[i:i + db_batch_size]
                        self.db_client.add_chunks(batch_chunks, batch_embeddings)
                    logger.info("Vector data storage complete.")
                except Exception as e:
                     logger.critical(f"Failed during vector database storage: {e}", exc_info=True)
                     print(f"\nERROR: Failed during vector database storage for '{repo_name}'. Check logs.")
                     vector_store_success = False
                     if self.progress_context and db_task_id is not None: self.progress_context.stop_task(db_task_id)
                     if original_commit: checkout_ref(repo_path, original_commit)
                     return
                finally:
                     if self.progress_context and db_task_id is not None:
                         self.progress_context.stop_task(db_task_id)
                         self.progress_context.update(db_task_id, visible=False)

                # Store Rich Metadata in External Store
                # --- Use self.all_rich_metadata ---
                if vector_store_success and self.metadata_store_client and self.all_rich_metadata:
                    logger.info(f"Adding {len(self.all_rich_metadata)} rich metadata records to external store...")
                    meta_batch_size = 500
                    num_meta_batches = (len(self.all_rich_metadata) + meta_batch_size - 1) // meta_batch_size
                    meta_task_id = None
                    meta_iterable = range(0, len(self.all_rich_metadata), meta_batch_size)
                    if self.progress_context:
                         meta_task_id = self.progress_context.add_task(f"[purple]Storing rich metadata for '{repo_name}'...", total=num_meta_batches)
                         meta_iterable = self.progress_context.track(meta_iterable, task_id=meta_task_id)

                    try:
                        for i in meta_iterable:
                             batch_meta = self.all_rich_metadata[i:i + meta_batch_size]
                             self.metadata_store_client.add_metadata_batch(batch_meta)
                        logger.info("Rich metadata storage complete.")
                    except Exception as e:
                         logger.error(f"Failed during external metadata storage: {e}", exc_info=True)
                         print(f"\nWARNING: Failed to store rich metadata for '{repo_name}'. Vector data was stored. Check logs.")
                    finally:
                         if self.progress_context and meta_task_id is not None:
                             self.progress_context.stop_task(meta_task_id)
                             self.progress_context.update(meta_task_id, visible=False)

            else: # Mismatch between chunks and embeddings
                logger.error(f"Mismatch in final chunks ({len(all_final_chunks)}) and generated embeddings ({len(embeddings)}). Aborting storage.")
                print(f"\nERROR: Embedding generation failed or produced incorrect count for '{repo_name}'. Check logs. No data stored.")
                if original_commit: checkout_ref(repo_path, original_commit)
                return
        else:
             logger.info("No processable chunks found after initial chunking and sub-chunking.")

        # --- Restore Original Git State ---
        if original_commit:
            logger.info(f"Attempting to restore original Git state ({original_commit[:7]}) for {repo_path}...")
            if not checkout_ref(repo_path, original_commit):
                logger.warning(f"Failed to restore original Git state '{original_commit}' for repo '{repo_name}'. Repository might be left in state '{git_ref}'.")
            else:
                 logger.info("Restored original Git state.")
        else:
             logger.warning(f"Could not determine original Git state for repo '{repo_name}'. Repository remains at ref '{git_ref}'.")


        # --- Summary Reporting ---
        self._log_summary(start_time, repo_name, git_ref, len(files_to_process), len(embeddings))


    def _log_summary(self, start_time: float, repo_name: str, git_ref: str, files_scanned: int, embeddings_stored: int):
        """Logs the final summary of the ingestion process."""
        end_time = time.time()
        duration = end_time - start_time
        duration_str = time.strftime("%H:%M:%S", time.gmtime(duration))

        logger.info(f"Ingestion process for '{repo_name}' ({git_ref}) completed.")
        print(f"\n--- Ingestion Summary for '{repo_name}' ({git_ref}) ---")

        # --- Correctly calculate rich metadata count ---
        rich_metadata_count_str = "N/A (Disabled)"
        if self.metadata_store_client:
            # Use the length of the instance variable collected during the run
            rich_metadata_count_str = str(len(self.all_rich_metadata))
        # ---

        summary_data = [
            ["Files Scanned", files_scanned],
            ["Files Processed Successfully", self.processed_files],
            ["Files with Errors", self.files_with_errors],
            ["Git Checkout Failed", self.git_checkout_failed],
            ["Commit Details Failed", self.commit_details_failed],
            ["Initial Chunks Generated", self.total_initial_chunks],
            ["Oversized Chunks Sub-Chunked", self.sub_chunked_count],
            ["Final Chunks (after sub-chunking)", self.total_final_chunks],
            ["Chunks Added to Vector DB", embeddings_stored],
            # --- Use the calculated count string ---
            ["Rich Metadata Added to External DB", rich_metadata_count_str],
            # ---
            ["Database Path", self.config.database.path],
            ["Collection Name", self.config.database.collection_name],
            ["Metadata Store Path", self.config.metadata_store.path if self.config.metadata_store.enable and self.config.metadata_store.type == 'sqlite' else "N/A"],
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

        logger.info(f"\n--- Ingestion Summary for '{repo_name}' ({git_ref}) ---\n" + summary_table_str)

        logger.debug("--- Chunks per File (Initial -> Final) ---")
        for fp, counts in self.file_chunk_counts.items():
            logger.debug(f"{fp}: {counts[0]} -> {counts[1]}")
