import logging
from typing import List
from tqdm import tqdm
from tabulate import tabulate

# Import necessary components
from semantiscan.config.models import AppConfig
from semantiscan.core.chunking.engine import ChunkingEngine
from semantiscan.core.embedding.manager import EmbeddingManager
from semantiscan.core.vector_db.chromadb_client import ChromaDBClient
from semantiscan.utils.file_utils import discover_files
from semantiscan.data_models import Chunk

logger = logging.getLogger(__name__)

class IngestionPipeline:
    """Orchestrates the file ingestion process."""

    def __init__(self, config: AppConfig):
        """
        Initializes the pipeline with application configuration.

        Args:
            config: The loaded application configuration.
        """
        self.config = config
        self.chunking_engine = ChunkingEngine(config.chunking)

        # Initialize embedding manager with the default model config
        default_model_key = config.embeddings.default_model
        if default_model_key not in config.embeddings.models:
             raise ValueError(f"Default embedding model '{default_model_key}' not defined in configuration.")
        embedding_model_config = config.embeddings.models[default_model_key]
        self.embedding_manager = EmbeddingManager(embedding_model_config)

        self.db_client = ChromaDBClient(
            path=config.database.path,
            collection_name=config.database.collection_name
        )
        self.processed_files = 0
        self.total_chunks_generated = 0
        self.file_chunk_counts = {}

    def run(self, directory_path: str):
        """
        Executes the ingestion pipeline for a given directory.

        Args:
            directory_path: The path to the directory to ingest.
        """
        logger.info(f"Starting ingestion process for directory: {directory_path}")

        # 1. Discover files
        # Convert generator to list to show progress with tqdm
        files_to_process = list(discover_files(directory_path))
        if not files_to_process:
            logger.warning(f"No files found to process in {directory_path}.")
            print("No files found to process.")
            return

        print(f"Found {len(files_to_process)} files to process.")

        all_chunks: List[Chunk] = []
        all_embeddings: List[List[float]] = []

        # Process files with progress bar
        for file_path in tqdm(files_to_process, desc="Chunking files", unit="file"):
            logger.debug(f"Processing file: {file_path}")
            try:
                # 2. Chunk file
                file_chunks = self.chunking_engine.chunk_file(file_path)
                if file_chunks:
                    # 3. Generate embeddings for chunks
                    chunk_contents = [chunk.content for chunk in file_chunks]
                    embeddings = self.embedding_manager.get_embeddings(chunk_contents)

                    if len(embeddings) == len(file_chunks):
                        all_chunks.extend(file_chunks)
                        all_embeddings.extend(embeddings)
                        self.processed_files += 1
                        self.total_chunks_generated += len(file_chunks)
                        self.file_chunk_counts[file_path] = len(file_chunks)
                    else:
                        logger.warning(f"Mismatch in chunks and embeddings for {file_path}. Skipping file.")
                else:
                     logger.debug(f"No chunks generated for {file_path}.")
                     # Optionally count as processed even if no chunks?
                     # self.processed_files += 1
                     self.file_chunk_counts[file_path] = 0


            except Exception as e:
                logger.error(f"Error processing file {file_path}: {e}", exc_info=True)

        # 4. Store chunks and embeddings in DB (Batch add)
        if all_chunks and all_embeddings:
            print(f"\nAdding {self.total_chunks_generated} chunks from {self.processed_files} files to the database...")
            try:
                # Consider batching adds if total number is very large
                batch_size = 500 # Example batch size
                for i in tqdm(range(0, len(all_chunks), batch_size), desc="Storing chunks", unit="batch"):
                     batch_chunks = all_chunks[i:i + batch_size]
                     batch_embeddings = all_embeddings[i:i + batch_size]
                     self.db_client.add_chunks(batch_chunks, batch_embeddings)

                logger.info("Ingestion process completed.")
                print("\nIngestion Summary:")
                summary_data = [
                    ["Files Processed", self.processed_files],
                    ["Total Chunks Generated", self.total_chunks_generated],
                    ["Database Path", self.config.database.path],
                    ["Collection Name", self.config.database.collection_name],
                    ["Embedding Model", self.embedding_manager.config.model_name]
                ]
                print(tabulate(summary_data, headers=["Metric", "Value"], tablefmt="grid"))

                # Optional: Show per-file chunk counts (might be too verbose for many files)
                # print("\nChunks per File:")
                # print(tabulate(self.file_chunk_counts.items(), headers=["File Path", "Chunks"], tablefmt="grid"))

            except Exception as e:
                logger.critical(f"Failed to store chunks in database: {e}", exc_info=True)
                print(f"\nERROR: Failed to store chunks in the database. Check logs.")
        else:
            print("\nNo chunks were generated or embeddings created. Ingestion finished.")
