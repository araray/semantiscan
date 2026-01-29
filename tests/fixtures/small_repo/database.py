# tests/fixtures/small_repo/database.py
"""
Database module for testing semantiscan ingestion and query.

This module provides database connection and query utilities.
"""

from typing import List, Dict, Any, Optional


class DatabaseConnection:
    """Simple database connection manager."""

    def __init__(self, host: str, port: int, database: str):
        """
        Initialize database connection.

        Args:
            host: Database host address
            port: Database port number
            database: Database name
        """
        self.host = host
        self.port = port
        self.database = database
        self.connected = False

    def connect(self) -> bool:
        """
        Establish database connection.

        Returns:
            True if connection successful, False otherwise
        """
        # Mock connection
        self.connected = True
        return True

    def disconnect(self) -> None:
        """Close the database connection."""
        self.connected = False

    def execute_query(self, query: str) -> List[Dict[str, Any]]:
        """
        Execute a SQL query.

        Args:
            query: SQL query string to execute

        Returns:
            List of result rows as dictionaries
        """
        if not self.connected:
            raise ConnectionError("Database not connected")

        # Mock query execution
        return [{"id": 1, "name": "test"}]


def get_user_by_id(user_id: int) -> Optional[Dict[str, Any]]:
    """
    Retrieve user information by ID.

    Args:
        user_id: The ID of the user to retrieve

    Returns:
        User dictionary if found, None otherwise
    """
    # Mock user retrieval
    if user_id == 1:
        return {
            "id": 1,
            "username": "admin",
            "email": "admin@example.com"
        }
    return None


def create_user(username: str, email: str) -> int:
    """
    Create a new user in the database.

    Args:
        username: Username for the new user
        email: Email address for the new user

    Returns:
        ID of the newly created user
    """
    # Mock user creation
    return 42
