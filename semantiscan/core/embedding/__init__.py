# semantiscan/core/embedding/__init__.py
"""
Core embedding generation.

Re-exports:
    EmbeddingManager — Multi-provider embedding generator.
    SUPPORTED_PROVIDERS — Set of providers this module handles natively.

.. note:: This module is DEPRECATED for new code.  Prefer the adapter
   layer (``semantiscan.adapters.embedding``) for llmcore integration.
"""

from .manager import SUPPORTED_PROVIDERS, EmbeddingManager

__all__ = ["EmbeddingManager", "SUPPORTED_PROVIDERS"]
