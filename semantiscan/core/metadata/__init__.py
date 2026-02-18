# semantiscan/core/metadata/__init__.py
"""
Core metadata storage.

Re-exports:
    MetadataStoreClient — SQLite-backed metadata for indexed files.
"""

from .store_client import MetadataStoreClient

__all__ = ["MetadataStoreClient"]
