# semantiscan/ingestion/blob_store/__init__.py
"""
Blob store — content-addressed binary asset storage.

Provides the :class:`BlobStoreProtocol` (defined in
``semantiscan.ingestion.protocols``) and the filesystem-based
:class:`LocalBlobStore` implementation.

References:
    - SEMANTISCAN_RICH_DOCUMENT_INGESTOR_SPEC.md §15.1

.. versionadded:: 0.40.0
"""

from semantiscan.ingestion.protocols import BlobStoreProtocol

from .local_store import LocalBlobStore
from .s3_store import S3BlobStore, create_blob_store, has_boto3

__all__ = [
    "BlobStoreProtocol",
    "LocalBlobStore",
    "S3BlobStore",
    "create_blob_store",
    "has_boto3",
]
