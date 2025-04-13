import logging
from typing import List, Callable, Optional
from tqdm import tqdm
from tabulate import tabulate
from copy import deepcopy # For copying metadata

# Import necessary components
from semantiscan.config.models import AppConfig, EmbeddingModelConfig
from semantiscan.core.chunking.engine import ChunkingEngine
from semantiscan.core.embedding.manager import EmbeddingManager
from semantiscan.core.vector_db.chromadb_client import ChromaDBClient
from semantiscan.utils.file_utils import discover_files
from semantiscan.data_models import Chunk

# Import secondary chunker
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Import tokenizer for checking chunk size (optional)
try:
    import tiktoken
except ImportError:
    tiktoken = None
    # Warning will be logged by EmbeddingManager if needed

logger = logging.getLogger(__name__)

# Helper function to get token estimator (similar to the one in query pipeline)
# This avoids circular dependency if we moved the helper
def get_embedding_token_estimator(emb_config: EmbeddingModelConfig) -> Callable[[str], int]:
    """Gets a tokenizer function for estimating embedding tokens."""
    # Reuse EmbeddingManager's logic if possible, or duplicate simplified version
    # For simplicity here, we'll just load based on config name or fallback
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
        return lambda text: len(text) // 4 + 1


class IngestionPipeline:
    """Orchestrates the file ingestion process, including sub-chunking."""

    def __init__(self, config: AppConfig):
        self.config = config
        self.chunking_engine = ChunkingEngine(config.chunking)

        # Initialize embedding manager with the default model config
        self.default_emb_key = config.embeddings.default_model
        if self.default_emb_key not in config.embeddings.models:
             raise ValueError(f"Default embedding model '{self.default_emb_key}' not defined in configuration.")
        self.embedding_config = config.embeddings.models[self.default_emb_key]
        self.embedding_manager = EmbeddingManager(self.embedding_config)

        # Get token estimator for the selected embedding model
        self.token_estimator = get_embedding_token_estimator(self.embedding_config)
        # Get max tokens for embedding requests (if applicable, e.g., OpenAI)
        self.max_embedding_request_tokens = self.embedding_config.max_request_tokens or None # Use None if not set

        self.db_client = ChromaDBClient(
            path=config.database.path,
            collection_name=config.database.collection_name
        )
        self.processed_files = 0
        self.total_initial_chunks = 0
        self.total_final_chunks = 0
        self.sub_chunked_count = 0
        self.file_chunk_counts = {}

        # Initialize the secondary chunker based on config
        sub_chunker_params = config.chunking.parameters.SubChunker
        self.sub_chunker = RecursiveCharacterTextSplitter(
            chunk_size=sub_chunker_params.chunk_size,
            chunk_overlap=sub_chunker_params.chunk_overlap
        )
        logger.info(f"Sub-chunker initialized: size={sub_chunker_params.chunk_size}, overlap={sub_chunker_params.chunk_overlap}")


    def run(self, directory_path: str):
        logger.info(f"Starting ingestion process for directory: {directory_path}")
        logger.info(f"Using embedding model: {self.default_emb_key} (Max Req Tokens: {self.max_embedding_request_tokens or 'N/A'})")

        files_to_process = list(discover_files(directory_path))
        if not files_to_process:
            logger.warning(f"No files found to process in {directory_path}.")
            print("No files found to process.")
            return

        print(f"Found {len(files_to_process)} files to process.")

        all_final_chunks: List[Chunk] = []
        chunks_requiring_embeddings: List[Chunk] = []

        # Process files with progress bar
        for file_path in tqdm(files_to_process, desc="Chunking files", unit="file"):
            logger.debug(f"Processing file: {file_path}")
            file_initial_chunks_count = 0
            file_final_chunks_count = 0
            file_sub_chunked_count = 0

            try:
                # 1. Initial Chunking
                initial_chunks = self.chunking_engine.chunk_file(file_path)
                file_initial_chunks_count = len(initial_chunks)
                self.total_initial_chunks += file_initial_chunks_count

                if not initial_chunks:
                    logger.debug(f"No initial chunks generated for {file_path}.")
                    self.file_chunk_counts[file_path] = (0, 0) # Store (initial, final)
                    continue

                # 2. Check for oversized chunks and apply sub-chunking
                processed_chunks_for_file: List[Chunk] = []
                for i, chunk in enumerate(initial_chunks):
                    # Estimate token count only if a limit is set
                    # Note: This check is primarily for API-based models like OpenAI
                    # Local models often handle large inputs differently (memory limits)
                    # but applying sub-chunking universally might still be beneficial for consistency.
                    should_check_size = self.max_embedding_request_tokens is not None and self.max_embedding_request_tokens > 0

                    token_count = -1 # Default if not checked
                    is_oversized = False
                    if should_check_size:
                        try:
                            token_count = self.token_estimator(chunk.content)
                            if token_count > self.max_embedding_request_tokens:
                                is_oversized = True
                        except Exception as e:
                            logger.warning(f"Token estimation failed for chunk {i} in {file_path}, cannot check size: {e}")

                    if is_oversized:
                        logger.warning(f"Chunk {i} from {file_path} ({token_count} tokens) exceeds limit ({self.max_embedding_request_tokens}). Applying sub-chunking.")
                        file_sub_chunked_count += 1
                        try:
                            sub_chunk_texts = self.sub_chunker.split_text(chunk.content)
                            for j, sub_text in enumerate(sub_chunk_texts):
                                if not sub_text.strip(): continue # Skip empty sub-chunks

                                # Create new metadata, inheriting from original but adding sub-chunk info
                                sub_metadata = deepcopy(chunk.metadata) # Deep copy to avoid modifying original
                                sub_metadata["original_chunk_index"] = i
                                sub_metadata["sub_chunk_index"] = j
                                sub_metadata["chunk_method"] = "SubChunker" # Indicate it was sub-chunked

                                # Create a unique ID for the sub-chunk
                                sub_chunk_id = f"{chunk.id}::sub:{j}"

                                processed_chunks_for_file.append(Chunk(
                                    id=sub_chunk_id,
                                    content=sub_text,
                                    metadata=sub_metadata
                                ))
                            logger.debug(f"Created {len(sub_chunk_texts)} sub-chunks for oversized chunk {i}.")
                        except Exception as sub_e:
                            logger.error(f"Failed to sub-chunk oversized chunk {i} from {file_path}: {sub_e}", exc_info=True)
                            # Option: Add the original oversized chunk anyway? Or skip? Skipping for now.
                    else:
                        # Chunk is within limits (or limit not checked), add it directly
                        processed_chunks_for_file.append(chunk)

                # Add processed chunks for this file to the main list
                chunks_requiring_embeddings.extend(processed_chunks_for_file)
                file_final_chunks_count = len(processed_chunks_for_file)
                self.total_final_chunks += file_final_chunks_count
                self.file_chunk_counts[file_path] = (file_initial_chunks_count, file_final_chunks_count)
                self.sub_chunked_count += file_sub_chunked_count
                self.processed_files += 1 # Count file as processed

            except Exception as e:
                logger.error(f"Error processing file {file_path}: {e}", exc_info=True)
                self.file_chunk_counts[file_path] = (file_initial_chunks_count, 0) # Mark as processed but failed

        # 3. Generate Embeddings (only for chunks requiring them)
        if chunks_requiring_embeddings:
            print(f"\nGenerating embeddings for {len(chunks_requiring_embeddings)} final chunks...")
            try:
                # The get_embeddings method now handles API batching (e.g., for OpenAI)
                # It assumes the chunks passed here are individually small enough
                embeddings = self.embedding_manager.get_embeddings(
                    [chunk.content for chunk in chunks_requiring_embeddings]
                )

                if len(embeddings) == len(chunks_requiring_embeddings):
                    # 4. Store chunks and embeddings in DB
                    print(f"Adding {len(chunks_requiring_embeddings)} chunks with embeddings to the database...")
                    # Consider batching adds to DB if total number is very large
                    db_batch_size = 500 # Example batch size for ChromaDB add
                    for i in tqdm(range(0, len(chunks_requiring_embeddings), db_batch_size), desc="Storing chunks", unit="batch"):
                         batch_chunks = chunks_requiring_embeddings[i:i + db_batch_size]
                         batch_embeddings = embeddings[i:i + db_batch_size]
                         self.db_client.add_chunks(batch_chunks, batch_embeddings)
                    logger.info("Chunk storage complete.")
                else:
                    logger.error(f"Mismatch in final chunks ({len(chunks_requiring_embeddings)}) and generated embeddings ({len(embeddings)}). Aborting storage.")
                    print("\nERROR: Embedding generation failed. Check logs. No data stored.")
                    return # Stop pipeline if embeddings fail critically

            except Exception as e:
                logger.critical(f"Failed during embedding generation or storage: {e}", exc_info=True)
                print(f"\nERROR: Failed during embedding/storage. Check logs.")
                return # Stop pipeline on error
        else:
             logger.info("No processable chunks found after initial chunking and sub-chunking.")


        # 5. Report Summary
        logger.info("Ingestion process completed.")
        print("\nIngestion Summary:")
        summary_data = [
            ["Files Scanned", len(files_to_process)],
            ["Files Processed Successfully", self.processed_files],
            ["Initial Chunks Generated", self.total_initial_chunks],
            ["Oversized Chunks Sub-Chunked", self.sub_chunked_count],
            ["Final Chunks (after sub-chunking)", self.total_final_chunks],
            ["Chunks Added to DB", len(all_embeddings) if 'all_embeddings' in locals() else 0], # Count successful embeddings
            ["Database Path", self.config.database.path],
            ["Collection Name", self.config.database.collection_name],
            ["Embedding Model", f"{self.embedding_config.model_name} ({self.embedding_config.provider})"]
        ]
        print(tabulate(summary_data, headers=["Metric", "Value"], tablefmt="grid"))

        # Optional: Verbose per-file counts
        # verbose_counts = [ [fp, counts[0], counts[1]] for fp, counts in self.file_chunk_counts.items()]
        # print("\nChunks per File (Initial -> Final):")
        # print(tabulate(verbose_counts, headers=["File Path", "Initial", "Final"], tablefmt="grid", maxcolwidths=[None, 10, 10]))
