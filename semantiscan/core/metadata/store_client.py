# semantiscan/core/metadata/store_client.py

import sqlite3
import logging
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
from datetime import datetime, timezone
import json # For serializing complex types if needed

logger = logging.getLogger(__name__)

class MetadataStoreClient:
    """
    Client for interacting with an external metadata store (SQLite).
    Stores richer metadata linked to chunks by their ID and tracks
    ingestion progress per repository/branch.
    """
    DEFAULT_CHUNK_TABLE_NAME = "chunk_metadata"
    DEFAULT_LOG_TABLE_NAME = "ingestion_log"

    def __init__(self, db_path: Path, chunk_table_name: str = DEFAULT_CHUNK_TABLE_NAME, log_table_name: str = DEFAULT_LOG_TABLE_NAME):
        """
        Initializes the SQLite client and creates tables if they don't exist.

        Args:
            db_path: Path to the SQLite database file.
            chunk_table_name: Name of the table to store rich chunk metadata.
            log_table_name: Name of the table to store ingestion progress.
        """
        self.db_path = db_path
        self.chunk_table_name = chunk_table_name
        self.log_table_name = log_table_name
        self.conn: Optional[sqlite3.Connection] = None
        self._connect()
        self._create_chunk_table()
        self._create_log_table() # Create the new log table

    def _connect(self):
        """Establishes connection to the SQLite database."""
        try:
            # Ensure the directory exists
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
            # Enable Write-Ahead Logging for better concurrency
            # Use PARSE_DECLTYPES for automatic datetime conversion
            # Use check_same_thread=False for potential multi-threaded access (though care is needed)
            # isolation_level=None enables autocommit mode
            self.conn = sqlite3.connect(
                self.db_path,
                detect_types=sqlite3.PARSE_DECLTYPES | sqlite3.PARSE_COLNAMES,
                check_same_thread=False,
                isolation_level=None # Autocommit mode
            )
            self.conn.execute("PRAGMA journal_mode=WAL;") # Enable WAL mode
            self.conn.row_factory = sqlite3.Row # Return rows as dict-like objects
            logger.info(f"Connected to SQLite metadata store: {self.db_path}")
        except sqlite3.Error as e:
            logger.error(f"Failed to connect to SQLite metadata store at {self.db_path}: {e}", exc_info=True)
            self.conn = None
            raise # Re-raise the error

    def _execute_sql(self, sql: str, params: tuple = ()):
        """Executes a single SQL statement with parameters."""
        if not self.conn:
            logger.error("Cannot execute SQL, no database connection.")
            raise ConnectionError("Database connection is not available.")
        try:
            # Use a dedicated cursor for thread safety if check_same_thread=False
            cursor = self.conn.cursor()
            cursor.execute(sql, params)
            # No commit needed due to isolation_level=None (autocommit)
            logger.debug(f"Executed SQL: {sql} with params: {params}")
        except sqlite3.Error as e:
            logger.error(f"Failed to execute SQL: {sql} with params {params}. Error: {e}", exc_info=True)
            raise

    def _create_chunk_table(self):
        """Creates the chunk metadata table if it doesn't exist."""
        if not self.conn: return # Connection checked in _execute_sql

        # Define columns carefully. Use TEXT for flexibility, especially for JSON blobs.
        # chunk_id is the primary key linking to ChromaDB.
        create_table_sql = f"""
        CREATE TABLE IF NOT EXISTS {self.chunk_table_name} (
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
        try:
            self._execute_sql(create_table_sql)
            logger.debug(f"Ensured chunk metadata table '{self.chunk_table_name}' exists.")
        except Exception as e:
            logger.error(f"Failed to ensure chunk metadata table '{self.chunk_table_name}' exists: {e}")
            # Decide if this is fatal

    # --- New Method: Create Log Table ---
    def _create_log_table(self):
        """Creates the ingestion log table if it doesn't exist."""
        if not self.conn: return # Connection checked in _execute_sql

        # repo_name and branch_name form a composite primary key
        create_table_sql = f"""
        CREATE TABLE IF NOT EXISTS {self.log_table_name} (
            repo_name TEXT NOT NULL,
            branch_name TEXT NOT NULL,
            last_ingested_commit_hash TEXT NOT NULL,
            last_ingested_timestamp TIMESTAMP NOT NULL,
            PRIMARY KEY (repo_name, branch_name)
        );
        """
        try:
            self._execute_sql(create_table_sql)
            logger.debug(f"Ensured ingestion log table '{self.log_table_name}' exists.")
        except Exception as e:
            logger.error(f"Failed to ensure ingestion log table '{self.log_table_name}' exists: {e}")
            # Decide if this is fatal

    def add_metadata_batch(self, metadata_list: List[Dict[str, Any]]):
        """
        Adds or updates rich chunk metadata for a batch of chunks.

        Args:
            metadata_list: A list of dictionaries, where each dictionary
                           must contain 'chunk_id' and other rich metadata fields.
        """
        if not self.conn:
            logger.error("Cannot add chunk metadata, no database connection.")
            return
        if not metadata_list:
            logger.debug("Empty chunk metadata list provided, nothing to add.")
            return

        logger.info(f"Adding/updating rich chunk metadata for {len(metadata_list)} chunks...")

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
                    # Ensure datetime objects are handled correctly if present in custom data
                    custom_metadata_json = json.dumps(custom_values, default=str)
                except TypeError as e:
                    logger.warning(f"Could not serialize custom metadata for chunk {chunk_id} to JSON: {e}. Storing as string representation.")
                    custom_metadata_json = str(custom_values) # Fallback

            # Prepare tuple for insertion/replacement
            # Ensure datetime objects are passed directly, SQLite handles them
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
            logger.warning("No valid chunk metadata rows prepared for insertion.")
            return

        # Use INSERT OR REPLACE to handle updates based on primary key (chunk_id)
        insert_sql = f"""
        INSERT OR REPLACE INTO {self.chunk_table_name} (
            chunk_id, commit_hash, author_name, author_email, commit_date,
            committer_name, committer_email, committer_date, commit_message, custom_metadata
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
        """

        try:
            cursor = self.conn.cursor()
            cursor.executemany(insert_sql, rows_to_insert)
            logger.info(f"Successfully added/updated chunk metadata for {len(rows_to_insert)} chunks.")
        except sqlite3.Error as e:
            logger.error(f"Failed to add chunk metadata batch to table '{self.chunk_table_name}': {e}", exc_info=True)
            # Optionally raise error or handle partial failures

    def get_metadata_batch(self, chunk_ids: List[str]) -> Dict[str, Dict[str, Any]]:
        """
        Retrieves rich chunk metadata for a list of chunk IDs.

        Args:
            chunk_ids: A list of chunk IDs to retrieve metadata for.

        Returns:
            A dictionary mapping chunk IDs to their rich metadata dictionaries.
            Returns empty dict if connection fails or no IDs provided.
        """
        if not self.conn:
            logger.error("Cannot get chunk metadata, no database connection.")
            return {}
        if not chunk_ids:
            return {}

        logger.debug(f"Retrieving rich chunk metadata for {len(chunk_ids)} chunk IDs...")
        results = {}
        # Use placeholders for safe query construction
        placeholders = ','.join('?' * len(chunk_ids))
        select_sql = f"SELECT * FROM {self.chunk_table_name} WHERE chunk_id IN ({placeholders});"

        try:
            cursor = self.conn.cursor()
            cursor.execute(select_sql, chunk_ids)
            rows = cursor.fetchall() # Fetch all matching rows

            for row in rows:
                row_dict = dict(row) # Convert Row object to dict
                chunk_id = row_dict.get("chunk_id")
                if not chunk_id: continue

                # Deserialize custom_metadata if present
                custom_metadata_json = row_dict.pop("custom_metadata", None)
                if custom_metadata_json:
                    try:
                        custom_data = json.loads(custom_metadata_json)
                        # Ensure custom_data is a dict before updating
                        if isinstance(custom_data, dict):
                            row_dict.update(custom_data) # Merge custom data back
                        else:
                            logger.warning(f"Decoded custom_metadata for chunk {chunk_id} is not a dictionary, storing under 'custom_metadata_decoded'. Type: {type(custom_data)}")
                            row_dict["custom_metadata_decoded"] = custom_data
                    except json.JSONDecodeError:
                        logger.warning(f"Could not decode custom_metadata JSON for chunk {chunk_id}. Leaving as string.")
                        row_dict["custom_metadata_raw"] = custom_metadata_json # Store raw if needed

                results[chunk_id] = row_dict

            logger.debug(f"Retrieved rich chunk metadata for {len(results)} chunks.")
            return results

        except sqlite3.Error as e:
            logger.error(f"Failed to retrieve chunk metadata batch from table '{self.chunk_table_name}': {e}", exc_info=True)
            return {}

    # --- New Method: Get Last Ingested Commit ---
    def get_last_ingested_commit(self, repo_name: str, branch_name: str) -> Optional[str]:
        """
        Retrieves the last successfully ingested commit hash for a given repo and branch.

        Args:
            repo_name: The unique name of the repository.
            branch_name: The name of the branch.

        Returns:
            The commit hash as a string, or None if no record is found or an error occurs.
        """
        if not self.conn:
            logger.error("Cannot get last ingested commit, no database connection.")
            return None

        select_sql = f"""
        SELECT last_ingested_commit_hash
        FROM {self.log_table_name}
        WHERE repo_name = ? AND branch_name = ?;
        """
        try:
            cursor = self.conn.cursor()
            cursor.execute(select_sql, (repo_name, branch_name))
            result = cursor.fetchone()
            if result:
                commit_hash = result["last_ingested_commit_hash"]
                logger.info(f"Found last ingested commit for '{repo_name}/{branch_name}': {commit_hash[:7]}")
                return commit_hash
            else:
                logger.info(f"No ingestion record found for '{repo_name}/{branch_name}'.")
                return None
        except sqlite3.Error as e:
            logger.error(f"Failed to retrieve last ingested commit for '{repo_name}/{branch_name}': {e}", exc_info=True)
            return None

    # --- New Method: Update Last Ingested Commit ---
    def update_last_ingested_commit(self, repo_name: str, branch_name: str, commit_hash: str):
        """
        Inserts or updates the record for the last ingested commit for a repo/branch.

        Args:
            repo_name: The unique name of the repository.
            branch_name: The name of the branch.
            commit_hash: The hash of the commit that was just successfully processed.
        """
        if not self.conn:
            logger.error("Cannot update last ingested commit, no database connection.")
            return

        timestamp = datetime.now(tz=timezone.utc) # Use timezone-aware UTC timestamp

        # Use INSERT OR REPLACE to handle both initial insertion and updates
        update_sql = f"""
        INSERT OR REPLACE INTO {self.log_table_name} (
            repo_name, branch_name, last_ingested_commit_hash, last_ingested_timestamp
        ) VALUES (?, ?, ?, ?);
        """
        try:
            self._execute_sql(update_sql, (repo_name, branch_name, commit_hash, timestamp))
            logger.info(f"Updated last ingested commit for '{repo_name}/{branch_name}' to {commit_hash[:7]} at {timestamp.isoformat()}")
        except Exception as e:
            # Error is logged within _execute_sql
            logger.error(f"Failed to update ingestion log for '{repo_name}/{branch_name}'.")
            # Decide if this should raise an exception to halt the pipeline

    def close(self):
        """Closes the database connection."""
        if self.conn:
            try:
                # Optional: Add checkpointing for WAL mode before closing
                # self.conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")
                self.conn.close()
                logger.info("Closed SQLite metadata store connection.")
            except sqlite3.Error as e:
                logger.error(f"Error closing SQLite connection: {e}")
            finally:
                self.conn = None

    def __del__(self):
        """Ensure connection is closed when object is garbage collected."""
        self.close()
