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
    Stores richer metadata linked to chunks by their ID, tracks
    ingestion progress per repository/branch, and records file
    change history per commit.
    """
    DEFAULT_CHUNK_TABLE_NAME = "chunk_metadata"
    DEFAULT_LOG_TABLE_NAME = "ingestion_log"
    # --- New Default ---
    DEFAULT_FILE_HISTORY_TABLE_NAME = "file_history"

    def __init__(self,
                 db_path: Path,
                 chunk_table_name: str = DEFAULT_CHUNK_TABLE_NAME,
                 log_table_name: str = DEFAULT_LOG_TABLE_NAME,
                 file_history_table_name: str = DEFAULT_FILE_HISTORY_TABLE_NAME # Added parameter
                 ):
        """
        Initializes the SQLite client and creates tables if they don't exist.

        Args:
            db_path: Path to the SQLite database file.
            chunk_table_name: Name of the table to store rich chunk metadata.
            log_table_name: Name of the table to store ingestion progress.
            file_history_table_name: Name of the table to store file change history.
        """
        self.db_path = db_path
        self.chunk_table_name = chunk_table_name
        self.log_table_name = log_table_name
        # --- Store new table name ---
        self.file_history_table_name = file_history_table_name
        self.conn: Optional[sqlite3.Connection] = None
        self._connect()
        self._create_chunk_table()
        self._create_log_table()
        self._create_file_history_table() # Create the new history table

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
            # Return cursor for potential fetching
            return cursor
        except sqlite3.Error as e:
            logger.error(f"Failed to execute SQL: {sql} with params {params}. Error: {e}", exc_info=True)
            raise

    def _create_chunk_table(self):
        """Creates the chunk metadata table if it doesn't exist."""
        if not self.conn: return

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

    def _create_log_table(self):
        """Creates the ingestion log table if it doesn't exist."""
        if not self.conn: return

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

    # --- New Method: Create File History Table ---
    def _create_file_history_table(self):
        """Creates the file history table if it doesn't exist."""
        if not self.conn: return

        # repo_name, file_path, commit_hash form the primary key
        # status: 'A', 'M', 'D', 'R', 'T'
        create_table_sql = f"""
        CREATE TABLE IF NOT EXISTS {self.file_history_table_name} (
            repo_name TEXT NOT NULL,
            file_path TEXT NOT NULL,
            commit_hash TEXT NOT NULL,
            status TEXT NOT NULL, -- 'A', 'M', 'D', 'R', 'T'
            timestamp TIMESTAMP NOT NULL,
            PRIMARY KEY (repo_name, file_path, commit_hash)
        );
        """
        # Optional: Add indices for faster lookups if needed for future retrieval logic
        create_index_sql_1 = f"CREATE INDEX IF NOT EXISTS idx_{self.file_history_table_name}_repo_file ON {self.file_history_table_name} (repo_name, file_path);"
        create_index_sql_2 = f"CREATE INDEX IF NOT EXISTS idx_{self.file_history_table_name}_commit ON {self.file_history_table_name} (commit_hash);"

        try:
            self._execute_sql(create_table_sql)
            self._execute_sql(create_index_sql_1)
            self._execute_sql(create_index_sql_2)
            logger.debug(f"Ensured file history table '{self.file_history_table_name}' and indices exist.")
        except Exception as e:
            logger.error(f"Failed to ensure file history table '{self.file_history_table_name}' exists: {e}")
            # Decide if this is fatal

    def add_metadata_batch(self, metadata_list: List[Dict[str, Any]]):
        """
        Adds or updates rich chunk metadata for a batch of chunks.
        (Implementation remains the same as before)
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

            known_values = {key: item.get(key) for key in expected_keys if key != "chunk_id"}
            custom_values = {key: value for key, value in item.items() if key not in expected_keys and key != "chunk_id"}

            custom_metadata_json = None
            if custom_values:
                try:
                    custom_metadata_json = json.dumps(custom_values, default=str)
                except TypeError as e:
                    logger.warning(f"Could not serialize custom metadata for chunk {chunk_id} to JSON: {e}. Storing as string representation.")
                    custom_metadata_json = str(custom_values)

            row_tuple = (
                chunk_id,
                known_values.get("commit_hash"),
                known_values.get("author_name"),
                known_values.get("author_email"),
                known_values.get("commit_date"),
                known_values.get("committer_name"),
                known_values.get("committer_email"),
                known_values.get("committer_date"),
                known_values.get("commit_message"),
                custom_metadata_json
            )
            rows_to_insert.append(row_tuple)

        if not rows_to_insert:
            logger.warning("No valid chunk metadata rows prepared for insertion.")
            return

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


    def get_metadata_batch(self, chunk_ids: List[str]) -> Dict[str, Dict[str, Any]]:
        """
        Retrieves rich chunk metadata for a list of chunk IDs.
        (Implementation remains the same as before)
        """
        if not self.conn:
            logger.error("Cannot get chunk metadata, no database connection.")
            return {}
        if not chunk_ids:
            return {}

        logger.debug(f"Retrieving rich chunk metadata for {len(chunk_ids)} chunk IDs...")
        results = {}
        placeholders = ','.join('?' * len(chunk_ids))
        select_sql = f"SELECT * FROM {self.chunk_table_name} WHERE chunk_id IN ({placeholders});"

        try:
            cursor = self._execute_sql(select_sql, chunk_ids) # Use helper
            rows = cursor.fetchall()

            for row in rows:
                row_dict = dict(row)
                chunk_id = row_dict.get("chunk_id")
                if not chunk_id: continue

                custom_metadata_json = row_dict.pop("custom_metadata", None)
                if custom_metadata_json:
                    try:
                        custom_data = json.loads(custom_metadata_json)
                        if isinstance(custom_data, dict):
                            row_dict.update(custom_data)
                        else:
                            logger.warning(f"Decoded custom_metadata for chunk {chunk_id} is not a dictionary, storing under 'custom_metadata_decoded'. Type: {type(custom_data)}")
                            row_dict["custom_metadata_decoded"] = custom_data
                    except json.JSONDecodeError:
                        logger.warning(f"Could not decode custom_metadata JSON for chunk {chunk_id}. Leaving as string.")
                        row_dict["custom_metadata_raw"] = custom_metadata_json

                results[chunk_id] = row_dict

            logger.debug(f"Retrieved rich chunk metadata for {len(results)} chunks.")
            return results

        except sqlite3.Error as e:
            logger.error(f"Failed to retrieve chunk metadata batch from table '{self.chunk_table_name}': {e}", exc_info=True)
            return {}

    def get_last_ingested_commit(self, repo_name: str, branch_name: str) -> Optional[str]:
        """
        Retrieves the last successfully ingested commit hash for a given repo and branch.
        (Implementation remains the same as before)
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
            cursor = self._execute_sql(select_sql, (repo_name, branch_name)) # Use helper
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

    def update_last_ingested_commit(self, repo_name: str, branch_name: str, commit_hash: str):
        """
        Inserts or updates the record for the last ingested commit for a repo/branch.
        (Implementation remains the same as before)
        """
        if not self.conn:
            logger.error("Cannot update last ingested commit, no database connection.")
            return

        timestamp = datetime.now(tz=timezone.utc)

        update_sql = f"""
        INSERT OR REPLACE INTO {self.log_table_name} (
            repo_name, branch_name, last_ingested_commit_hash, last_ingested_timestamp
        ) VALUES (?, ?, ?, ?);
        """
        try:
            self._execute_sql(update_sql, (repo_name, branch_name, commit_hash, timestamp)) # Use helper
            logger.info(f"Updated last ingested commit for '{repo_name}/{branch_name}' to {commit_hash[:7]} at {timestamp.isoformat()}")
        except Exception as e:
            logger.error(f"Failed to update ingestion log for '{repo_name}/{branch_name}'. Error: {e}")
            # Decide if this should raise an exception

    # --- New Method: Add File History Batch ---
    def add_file_history_batch(self, history_entries: List[Dict[str, Any]]):
        """
        Adds file change history records for a batch of changes within a commit.

        Args:
            history_entries: A list of dictionaries, where each dictionary
                             must contain 'repo_name', 'file_path', 'commit_hash',
                             'status', and 'timestamp'.
        """
        if not self.conn:
            logger.error("Cannot add file history, no database connection.")
            return
        if not history_entries:
            logger.debug("Empty file history list provided, nothing to add.")
            return

        logger.info(f"Adding {len(history_entries)} file history records...")

        rows_to_insert = []
        required_keys = {"repo_name", "file_path", "commit_hash", "status", "timestamp"}

        for entry in history_entries:
            if not all(key in entry for key in required_keys):
                logger.warning(f"Skipping file history entry missing required keys: {entry}")
                continue

            # Ensure timestamp is datetime object
            ts = entry["timestamp"]
            if not isinstance(ts, datetime):
                 logger.warning(f"Invalid timestamp type ({type(ts)}) for file history entry: {entry}. Skipping.")
                 continue

            # Ensure status is valid? (Optional check)
            valid_statuses = {'A', 'M', 'D', 'R', 'T'}
            if entry["status"] not in valid_statuses:
                 logger.warning(f"Invalid status '{entry['status']}' for file history entry: {entry}. Skipping.")
                 continue

            row_tuple = (
                entry["repo_name"],
                entry["file_path"],
                entry["commit_hash"],
                entry["status"],
                ts # Pass datetime object directly
            )
            rows_to_insert.append(row_tuple)

        if not rows_to_insert:
            logger.warning("No valid file history rows prepared for insertion.")
            return

        # Use INSERT OR IGNORE because the primary key (repo, file, commit) should prevent duplicates
        # If the same commit/file change is somehow processed twice, we just ignore the second attempt.
        insert_sql = f"""
        INSERT OR IGNORE INTO {self.file_history_table_name} (
            repo_name, file_path, commit_hash, status, timestamp
        ) VALUES (?, ?, ?, ?, ?);
        """

        try:
            cursor = self.conn.cursor()
            cursor.executemany(insert_sql, rows_to_insert)
            # Check how many rows were actually changed (inserted)
            changes = self.conn.total_changes
            logger.info(f"Attempted to add {len(rows_to_insert)} file history records. Rows affected: {cursor.rowcount if cursor.rowcount != -1 else 'N/A'}. Total DB changes: {changes}")
            if cursor.rowcount != -1 and cursor.rowcount < len(rows_to_insert):
                 logger.warning(f"Some file history records might have been ignored due to existing primary keys (repo_name, file_path, commit_hash).")

        except sqlite3.Error as e:
            logger.error(f"Failed to add file history batch to table '{self.file_history_table_name}': {e}", exc_info=True)
            # Optionally raise error or handle partial failures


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
