# semantiscan/data_models.py
"""
**Deprecated** — use canonical model locations instead.

This module is a backward-compatibility shim.  All models have been moved
to their canonical locations:

- :class:`Chunk` → :mod:`semantiscan.models.chunks`
- :class:`RetrievedChunk` → :mod:`semantiscan.models.queries`

Importing from this module still works but emits a
:class:`DeprecationWarning`.

.. deprecated:: 0.34.0
   Will be removed in v0.36.0.  Update imports:

   .. code-block:: python

      # Old (deprecated)
      from semantiscan.data_models import Chunk, RetrievedChunk

      # New (canonical)
      from semantiscan.models.chunks import Chunk
      from semantiscan.models.queries import RetrievedChunk

References:
    - SEMANTISCAN_AUDIT_REPORT.md, IP-AUDIT-0024
"""

from __future__ import annotations

import warnings

warnings.warn(
    "semantiscan.data_models is deprecated since v0.34.0. "
    "Import Chunk from semantiscan.models.chunks and "
    "RetrievedChunk from semantiscan.models.queries instead. "
    "This shim will be removed in v0.36.0.",
    DeprecationWarning,
    stacklevel=2,
)

from semantiscan.models.chunks import Chunk  # noqa: E402
from semantiscan.models.queries import RetrievedChunk  # noqa: E402

__all__ = ["Chunk", "RetrievedChunk"]
