import sqlite3
import logging
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
from datetime import datetime
import json # For serializing complex types if needed

logger = logging.getLogger(__name__)

class MetadataStoreClient:
    """
    Client for interacting with an external metadata store (SQLite).
    Stores richer metadata linked to chunks by their ID.
    """
    DEFAULT_TABLE_NAME = "chunk_metadata"

    def __init__(self, db_path: Path, table_name: str = DEFAULT_TABLE_NAME):
        """
        Initializes the SQLite client and creates the table if it doesn't exist.

        Args:
            db_path: Path to the SQLite database file.
            table_name: Name of the table to store metadata.
        """
        self.db_path = db_path
        self.table_name = table_name
        self.conn: Optional[sqlite3.Connection] = None
        self._connect()
        self._create_table()

    def _connect(self):
        """Establishes connection to the SQLite database."""
        try:
            # Ensure the directory exists
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
            # Enable Write-Ahead Logging for better concurrency (optional)
            self.conn = sqlite3.connect(self.db_path, detect_types=sqlite3.PARSE_DECLTYPES | sqlite3.PARSE_COLNAMES, check_same_thread=False, isolation_level=None) # Auto-commit mode
            self.conn.execute("PRAGMA journal_mode=WAL;")
            self.conn.row_factory = sqlite3.Row # Return rows as dict-like objects
            logger.info(f"Connected to SQLite metadata store: {self.db_path}")
        except sqlite3.Error as e:
            logger.error(f"Failed to connect to SQLite metadata store at {self.db_path}: {e}", exc_info=True)
            self.conn = None
            raise # Re-raise the error

    def _create_table(self):
        """Creates the metadata table if it doesn't exist."""
        if not self.conn:
            logger.error("Cannot create table, no database connection.")
            return

        # Define columns carefully. Use TEXT for flexibility, especially for JSON blobs.
        # chunk_id is the primary key linking to ChromaDB.
        # Add columns based on expected rich metadata from GitExtractor and enhancers.
        create_table_sql = f"""
        CREATE TABLE IF NOT EXISTS {self.table_name} (
            chunk_id TEXT PRIMARY KEY,
            commit_hash TEXT,
            author_name TEXT,
            author_email TEXT,
            commit_date TIMESTAMP,
            committer_name TEXT,
            committer_email TEXT,
            committer_date TIMESTAMP,
            commit_message TEXT,
            custom_metadata TEXT -- Store other custom metadata as a JSON string
        );
        """
        # Add index for faster lookups by chunk_id (already primary key)
        # create_index_sql = f"CREATE INDEX IF NOT EXISTS idx_chunk_id ON {self.table_name} (chunk_id);"

        try:
            with self.conn: # Use connection as context manager for transaction
                self.conn.execute(create_table_sql)
                # self.conn.execute(create_index_sql)
            logger.debug(f"Ensured table '{self.table_name}' exists in metadata store.")
        except sqlite3.Error as e:
            logger.error(f"Failed to create or index table '{self.table_name}': {e}", exc_info=True)
            # Decide if this is fatal

    def add_metadata_batch(self, metadata_list: List[Dict[str, Any]]):
        """
        Adds or updates metadata for a batch of chunks.

        Args:
            metadata_list: A list of dictionaries, where each dictionary
                           must contain 'chunk_id' and other rich metadata fields.
        """
        if not self.conn:
            logger.error("Cannot add metadata, no database connection.")
            return
        if not metadata_list:
            logger.debug("Empty metadata list provided, nothing to add.")
            return

        logger.info(f"Adding/updating rich metadata for {len(metadata_list)} chunks...")

        rows_to_insert = []
        expected_keys = {
            "chunk_id", "commit_hash", "author_name", "author_email", "commit_date",
            "committer_name", "committer_email", "committer_date", "commit_message"
        }

        for item in metadata_list:
            chunk_id = item.get("chunk_id")
            if not chunk_id:
                logger.warning("Skipping metadata item missing 'chunk_id'.")
                continue

            # Separate known columns from custom ones
            known_values = {key: item.get(key) for key in expected_keys if key != "chunk_id"}
            custom_values = {key: value for key, value in item.items() if key not in expected_keys and key != "chunk_id"}

            # Serialize custom metadata to JSON string
            custom_metadata_json = None
            if custom_values:
                try:
                    custom_metadata_json = json.dumps(custom_values)
                except TypeError as e:
                    logger.warning(f"Could not serialize custom metadata for chunk {chunk_id} to JSON: {e}. Storing as string representation.")
                    custom_metadata_json = str(custom_values) # Fallback

            # Prepare tuple for insertion/replacement
            row_tuple = (
                chunk_id,
                known_values.get("commit_hash"),
                known_values.get("author_name"),
                known_values.get("author_email"),
                known_values.get("commit_date"), # Pass datetime object directly
                known_values.get("committer_name"),
                known_values.get("committer_email"),
                known_values.get("committer_date"), # Pass datetime object directly
                known_values.get("commit_message"),
                custom_metadata_json
            )
            rows_to_insert.append(row_tuple)

        if not rows_to_insert:
            logger.warning("No valid metadata rows prepared for insertion.")
            return

        # Use INSERT OR REPLACE to handle updates based on primary key (chunk_id)
        insert_sql = f"""
        INSERT OR REPLACE INTO {self.table_name} (
            chunk_id, commit_hash, author_name, author_email, commit_date,
            committer_name, committer_email, committer_date, commit_message, custom_metadata
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
        """

        try:
            with self.conn: # Use connection as context manager for transaction
                self.conn.executemany(insert_sql, rows_to_insert)
            logger.info(f"Successfully added/updated metadata for {len(rows_to_insert)} chunks.")
        except sqlite3.Error as e:
            logger.error(f"Failed to add metadata batch to table '{self.table_name}': {e}", exc_info=True)
            # Optionally raise error or handle partial failures

    def get_metadata_batch(self, chunk_ids: List[str]) -> Dict[str, Dict[str, Any]]:
        """
        Retrieves rich metadata for a list of chunk IDs.

        Args:
            chunk_ids: A list of chunk IDs to retrieve metadata for.

        Returns:
            A dictionary mapping chunk IDs to their rich metadata dictionaries.
            Returns empty dict if connection fails or no IDs provided.
        """
        if not self.conn:
            logger.error("Cannot get metadata, no database connection.")
            return {}
        if not chunk_ids:
            return {}

        logger.debug(f"Retrieving rich metadata for {len(chunk_ids)} chunk IDs...")
        results = {}
        # Use placeholders for safe query construction
        placeholders = ','.join('?' * len(chunk_ids))
        select_sql = f"SELECT * FROM {self.table_name} WHERE chunk_id IN ({placeholders});"

        try:
            cursor = self.conn.cursor()
            cursor.execute(select_sql, chunk_ids)
            rows = cursor.fetchall()

            for row in rows:
                row_dict = dict(row) # Convert Row object to dict
                chunk_id = row_dict.get("chunk_id")
                if not chunk_id: continue

                # Deserialize custom_metadata if present
                custom_metadata_json = row_dict.pop("custom_metadata", None)
                if custom_metadata_json:
                    try:
                        custom_data = json.loads(custom_metadata_json)
                        row_dict.update(custom_data) # Merge custom data back
                    except json.JSONDecodeError:
                        logger.warning(f"Could not decode custom_metadata JSON for chunk {chunk_id}. Leaving as string.")
                        row_dict["custom_metadata_raw"] = custom_metadata_json # Store raw if needed

                results[chunk_id] = row_dict

            logger.debug(f"Retrieved rich metadata for {len(results)} chunks.")
            return results

        except sqlite3.Error as e:
            logger.error(f"Failed to retrieve metadata batch from table '{self.table_name}': {e}", exc_info=True)
            return {}

    def close(self):
        """Closes the database connection."""
        if self.conn:
            try:
                self.conn.close()
                logger.info("Closed SQLite metadata store connection.")
            except sqlite3.Error as e:
                logger.error(f"Error closing SQLite connection: {e}")
            finally:
                self.conn = None

    def __del__(self):
        """Ensure connection is closed when object is garbage collected."""
        self.close()
