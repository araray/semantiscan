# tests/fixtures/small_repo/auth.py
"""
Authentication module for testing semantiscan ingestion and query.

This module provides simple authentication functions that can be
discovered and retrieved by the RAG pipeline.
"""


def authenticate_user(username: str, password: str) -> bool:
    """
    Authenticate a user with username and password.

    Args:
        username: The username to authenticate
        password: The password to verify

    Returns:
        True if authentication successful, False otherwise
    """
    # Simple mock authentication
    return username == "admin" and password == "secret"


def validate_token(token: str) -> bool:
    """
    Validate an authentication token.

    Args:
        token: The token to validate

    Returns:
        True if token is valid, False otherwise
    """
    # Simple token validation
    return token.startswith("valid_")


class AuthManager:
    """Manager class for handling authentication operations."""

    def __init__(self):
        self.active_sessions = {}

    def login(self, username: str, password: str) -> str:
        """
        Log in a user and create a session.

        Args:
            username: User's username
            password: User's password

        Returns:
            Session token if successful, empty string otherwise
        """
        if authenticate_user(username, password):
            token = f"valid_{username}_session"
            self.active_sessions[token] = username
            return token
        return ""

    def logout(self, token: str) -> bool:
        """
        Log out a user session.

        Args:
            token: Session token to invalidate

        Returns:
            True if logout successful, False otherwise
        """
        if token in self.active_sessions:
            del self.active_sessions[token]
            return True
        return False
