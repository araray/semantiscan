# semantiscan/metastore/enrichment/config.py
"""
Enrichment framework configuration (§70.5).

Loaded from ``[semantiscan.metastore.enrichment]`` or ``[semantiscan.enrichment]``
in the project's config file.

References:
    - Spec §70.5: EnrichmentConfig
    - Spec §72.6: Concurrency Model (concurrent_enrichers)
    - Spec §72.5: Error Handling (max_retries, skip_on_persistent_failure)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass
class EnrichmentConfig:
    """Configuration for the enrichment framework.

    All fields have safe defaults suitable for local / small-project usage.

    Attributes:
        enabled: Master switch for the enrichment framework.
        poll_interval_seconds: How often background enrichers check
            for new events.
        batch_size: Max events fetched per ``run_once`` invocation.
        max_retries: Retry count for transient failures per event.
        retry_delay_seconds: Base delay for exponential backoff
            (actual delay = ``base * 2^attempt``).
        skip_on_persistent_failure: If True, skip events after all
            retries are exhausted (dead-letter them).  If False,
            raise and halt the enrichment loop.
        concurrent_enrichers: Max enrichers dispatching concurrently
            (controls the ``asyncio.Semaphore`` width).
        checkpoint_interval: Persist checkpoint every N events
            (lower = safer on crash, higher = fewer MetaStore writes).
    """

    enabled: bool = True
    poll_interval_seconds: float = 5.0
    batch_size: int = 50
    max_retries: int = 3
    retry_delay_seconds: float = 1.0
    skip_on_persistent_failure: bool = True
    concurrent_enrichers: int = 4
    checkpoint_interval: int = 10

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "EnrichmentConfig":
        """Create config from a dict, ignoring unknown keys.

        Args:
            data: Config dict (e.g., from TOML section).

        Returns:
            Populated ``EnrichmentConfig``.
        """
        known_fields = {f.name for f in cls.__dataclass_fields__.values()}  # type: ignore[attr-defined]
        filtered = {k: v for k, v in data.items() if k in known_fields}
        return cls(**filtered)
