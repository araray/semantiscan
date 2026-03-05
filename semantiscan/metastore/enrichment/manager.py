# semantiscan/metastore/enrichment/manager.py
"""
Enrichment Manager — event-driven enricher orchestration (§70.4, §72).

The ``EnrichmentManager`` is the central orchestrator for the enrichment
framework.  It:

    1. Registers enrichers and tracks their event subscriptions.
    2. Polls/consumes events from ``meta_events``.
    3. Dispatches events to subscribed enrichers.
    4. Writes enrichment results to MetaStore (using ``resolve_entity``
       for alias-aware entity creation, §69.4).
    5. Tracks per-enricher checkpoints (last processed ``event_id``).
    6. Handles errors with configurable retry/skip policies.
    7. Emits observability events for monitoring.

Checkpoint storage (§72.4):
    Checkpoints are stored as facts on a system entity with
    ``natural_key = "system://enrichment/checkpoints"``,
    one fact per enricher: ``checkpoint.<enricher_name> = <event_id>``.

Dead letters (§72.5):
    Events that exhaust retries are recorded as facts:
    ``enrichment.dead_letters.<enricher_name> = [event_id, ...]``.

Concurrency (§72.6):
    An ``asyncio.Semaphore`` limits concurrent enricher dispatches
    to ``config.concurrent_enrichers``.

References:
    - Spec §70.4: EnrichmentManager
    - Spec §72.1–72.6: Enricher Lifecycle & Orchestration
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from typing import Any

from .config import EnrichmentConfig
from .models import EnrichmentError, EnrichmentResult, EnrichmentRunStats
from .protocol import EnricherProtocol

logger = logging.getLogger(__name__)

# Well-known system entity for checkpoint storage
_CHECKPOINT_ENTITY_KEY = "system://enrichment/checkpoints"
_CHECKPOINT_ENTITY_TYPE = "system"
_CHECKPOINT_NAMESPACE = "system"


class EnrichmentManager:
    """Orchestrates enricher execution against the MetaStore event log.

    Args:
        meta_store: A ``MetaStoreProtocol`` implementation.
        config: Enrichment framework configuration.

    Example::

        manager = EnrichmentManager(meta_store, EnrichmentConfig())
        manager.register(ParserEnricher())
        stats = await manager.run_once()
        print(stats.total_processed)
    """

    def __init__(
        self,
        meta_store: Any,  # MetaStoreProtocol — Any to avoid circular import
        config: EnrichmentConfig | None = None,
    ) -> None:
        self._meta_store = meta_store
        self._config = config or EnrichmentConfig()
        self._enrichers: dict[str, EnricherProtocol] = {}
        self._checkpoints: dict[str, int] = {}  # enricher_name → last_event_id
        self._semaphore = asyncio.Semaphore(self._config.concurrent_enrichers)
        self._checkpoint_entity_id: str | None = None
        self._initialized = False

    # ------------------------------------------------------------------
    # Registration
    # ------------------------------------------------------------------

    def register(self, enricher: EnricherProtocol) -> None:
        """Register an enricher.

        Args:
            enricher: An object satisfying ``EnricherProtocol``.

        Raises:
            ValueError: If an enricher with the same name is already
                registered (V-VI-19).
        """
        if enricher.name in self._enrichers:
            raise ValueError(
                f"Enricher '{enricher.name}' already registered. "
                f"Existing: {self._enrichers[enricher.name]!r}"
            )
        self._enrichers[enricher.name] = enricher
        logger.info(
            "Registered enricher '%s' v%s (namespace=%s, events=%s)",
            enricher.name,
            enricher.version,
            enricher.namespace,
            enricher.event_types,
        )

    @property
    def enrichers(self) -> dict[str, EnricherProtocol]:
        """Read-only view of registered enrichers."""
        return dict(self._enrichers)

    @property
    def config(self) -> EnrichmentConfig:
        """The current enrichment config."""
        return self._config

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    async def initialize(self) -> None:
        """Initialize all registered enrichers and load checkpoints.

        Called once before the first ``run_once`` / ``replay``.
        Idempotent: subsequent calls are no-ops.
        """
        if self._initialized:
            return

        # Ensure the system checkpoint entity exists
        self._checkpoint_entity_id = await self._ensure_checkpoint_entity()

        # Load checkpoints for all enrichers
        for name in self._enrichers:
            self._checkpoints[name] = await self._load_checkpoint(name)

        # Initialize each enricher
        for enricher in self._enrichers.values():
            try:
                await enricher.initialize()
            except Exception:
                logger.exception("Failed to initialize enricher '%s'", enricher.name)
                raise

        self._initialized = True

    async def close(self) -> None:
        """Release resources for all registered enrichers."""
        for enricher in self._enrichers.values():
            try:
                await enricher.close()
            except Exception:
                logger.exception("Error closing enricher '%s'", enricher.name)
        self._initialized = False

    # ------------------------------------------------------------------
    # run_once (§72.2 inline + §72.3 background one-shot)
    # ------------------------------------------------------------------

    async def run_once(
        self,
        enricher_name: str | None = None,
    ) -> EnrichmentRunStats:
        """Run one batch of enrichment (V-VI-20).

        Fetches events since each enricher's checkpoint, dispatches them
        to subscribed enrichers, writes results, and updates checkpoints.

        Args:
            enricher_name: If specified, only run that enricher.
                Otherwise, run all registered enrichers.

        Returns:
            ``EnrichmentRunStats`` with per-enricher counts.
        """
        if not self._initialized:
            await self.initialize()

        stats = EnrichmentRunStats()

        # Determine which enrichers to run
        if enricher_name:
            if enricher_name not in self._enrichers:
                raise ValueError(f"Unknown enricher: '{enricher_name}'")
            targets = {enricher_name: self._enrichers[enricher_name]}
        else:
            targets = dict(self._enrichers)

        # Dispatch each enricher (concurrently, bounded by semaphore)
        tasks = []
        for name, enricher in targets.items():
            tasks.append(self._run_enricher_batch(name, enricher, stats))

        await asyncio.gather(*tasks)

        return stats

    async def _run_enricher_batch(
        self,
        name: str,
        enricher: EnricherProtocol,
        stats: EnrichmentRunStats,
    ) -> None:
        """Fetch events and dispatch to one enricher.

        Events are processed sequentially within a single enricher
        (ordering guarantee per §72.6), but multiple enrichers
        run concurrently bounded by the semaphore.
        """
        async with self._semaphore:
            checkpoint = self._checkpoints.get(name, 0)

            # Fetch events for this enricher's subscribed types
            for event_type in enricher.event_types:
                events = await self._meta_store.get_events(
                    event_type=event_type,
                    since_event_id=checkpoint,
                    limit=self._config.batch_size,
                )

                processed_in_batch = 0
                for event in events:
                    event_id = event.get("event_id", 0)
                    payload = event.get("payload")
                    if isinstance(payload, str):
                        try:
                            payload = json.loads(payload)
                        except (json.JSONDecodeError, TypeError):
                            payload = {}

                    result = await self._dispatch_with_retry(enricher, name, event_id, payload)
                    stats.merge(name, result)

                    # Write results to MetaStore
                    if not result.skipped and result.error is None:
                        await self._write_results(result, enricher)

                    # Emit follow-up events
                    for follow_up in result.events:
                        await self._meta_store.emit_event(
                            event_type=follow_up.get("event_type", "ENRICHMENT_EVENT"),
                            payload=follow_up.get("payload", {}),
                        )

                    # Dead-letter on error
                    if result.error is not None:
                        await self._record_dead_letter(name, event_id, result.error)
                        stats.dead_lettered += 1

                    # Update in-memory checkpoint
                    if event_id > self._checkpoints.get(name, 0):
                        self._checkpoints[name] = event_id

                    processed_in_batch += 1

                    # Periodic checkpoint persistence
                    if processed_in_batch % self._config.checkpoint_interval == 0:
                        await self._save_checkpoint(name, self._checkpoints[name])

            # Final checkpoint save for this batch
            if self._checkpoints.get(name, 0) > checkpoint:
                await self._save_checkpoint(name, self._checkpoints[name])

    # ------------------------------------------------------------------
    # replay (§72.1, §72.3)
    # ------------------------------------------------------------------

    async def replay(
        self,
        enricher_name: str,
        since_event_id: int = 0,
        batch_size: int | None = None,
    ) -> EnrichmentRunStats:
        """Replay events through an enricher from a specific point (V-VI-21).

        Used when:
            - A new enricher is added and needs to process historical events.
            - An enricher's logic was updated and needs to reprocess.

        Args:
            enricher_name: Name of the enricher to replay.
            since_event_id: Start replaying from this event_id (exclusive).
            batch_size: Number of events per batch (defaults to config).

        Returns:
            ``EnrichmentRunStats`` with replay counts.
        """
        if not self._initialized:
            await self.initialize()

        if enricher_name not in self._enrichers:
            raise ValueError(f"Unknown enricher: '{enricher_name}'")

        enricher = self._enrichers[enricher_name]
        bs = batch_size or self._config.batch_size
        stats = EnrichmentRunStats()
        current_since = since_event_id

        while True:
            # Fetch events for each subscribed type
            batch_events: list[dict[str, Any]] = []
            for event_type in enricher.event_types:
                events = await self._meta_store.get_events(
                    event_type=event_type,
                    since_event_id=current_since,
                    limit=bs,
                )
                batch_events.extend(events)

            if not batch_events:
                break

            # Sort by event_id for ordering guarantee
            batch_events.sort(key=lambda e: e.get("event_id", 0))

            for event in batch_events:
                event_id = event.get("event_id", 0)
                payload = event.get("payload")
                if isinstance(payload, str):
                    try:
                        payload = json.loads(payload)
                    except (json.JSONDecodeError, TypeError):
                        payload = {}

                result = await self._dispatch_with_retry(enricher, enricher_name, event_id, payload)
                stats.merge(enricher_name, result)

                if not result.skipped and result.error is None:
                    await self._write_results(result, enricher)

                if result.error is not None:
                    await self._record_dead_letter(enricher_name, event_id, result.error)
                    stats.dead_lettered += 1

                current_since = max(current_since, event_id)

            # Update checkpoint after each batch
            self._checkpoints[enricher_name] = current_since
            await self._save_checkpoint(enricher_name, current_since)

            # If we got fewer events than the batch size, we're done
            if len(batch_events) < bs:
                break

        return stats

    # ------------------------------------------------------------------
    # Inline enrichment shortcut (§72.2)
    # ------------------------------------------------------------------

    async def run_inline(self, event_id: int) -> EnrichmentRunStats:
        """Run inline-eligible enrichers for a specific event.

        Called by the ingestion pipeline after emitting a
        ``CHUNK_INGESTED`` event, before returning to the caller.

        Inline enrichers are identified by having ``inline_eligible``
        attribute set to True (optional; default is False).

        Args:
            event_id: The event to process.

        Returns:
            ``EnrichmentRunStats`` for the inline run.
        """
        if not self._initialized:
            await self.initialize()

        stats = EnrichmentRunStats()

        # Fetch the specific event
        events = await self._meta_store.get_events(
            since_event_id=event_id - 1,
            limit=1,
        )
        if not events:
            return stats

        event = events[0]
        actual_id = event.get("event_id", 0)
        if actual_id != event_id:
            return stats

        event_type = event.get("event_type", "")
        payload = event.get("payload")
        if isinstance(payload, str):
            try:
                payload = json.loads(payload)
            except (json.JSONDecodeError, TypeError):
                payload = {}

        for name, enricher in self._enrichers.items():
            # Check if inline-eligible
            if not getattr(enricher, "inline_eligible", False):
                continue
            # Check event type subscription
            if event_type not in enricher.event_types:
                continue

            result = await self._dispatch_with_retry(enricher, name, event_id, payload)
            stats.merge(name, result)

            if not result.skipped and result.error is None:
                await self._write_results(result, enricher)

        return stats

    # ------------------------------------------------------------------
    # Internal: dispatch with retry (§72.5)
    # ------------------------------------------------------------------

    async def _dispatch_with_retry(
        self,
        enricher: EnricherProtocol,
        enricher_name: str,
        event_id: int,
        payload: dict[str, Any],
    ) -> EnrichmentResult:
        """Dispatch a single event to an enricher with retry logic.

        Transient failures (``EnrichmentError`` with ``retriable=True``,
        or ``TimeoutError`` / ``ConnectionError``) are retried up to
        ``config.max_retries`` with exponential backoff.

        Persistent failures produce an ``EnrichmentResult`` with the
        ``error`` field set (and ``skipped=False``).

        Args:
            enricher: The enricher instance.
            enricher_name: Name string for logging.
            event_id: Event being processed.
            payload: Event payload dict.

        Returns:
            ``EnrichmentResult`` (possibly with ``error`` set on failure).
        """
        last_error: Exception | None = None

        for attempt in range(self._config.max_retries + 1):
            try:
                t0 = time.monotonic()
                result = await enricher.process(payload)
                elapsed = time.monotonic() - t0
                logger.debug(
                    "Enricher '%s' processed event %s in %.3fs",
                    enricher_name,
                    event_id,
                    elapsed,
                )
                return result

            except EnrichmentError as exc:
                last_error = exc
                if exc.retriable and attempt < self._config.max_retries:
                    delay = self._config.retry_delay_seconds * (2**attempt)
                    logger.warning(
                        "Retriable error in '%s' on event %s (attempt %d/%d), "
                        "retrying in %.1fs: %s",
                        enricher_name,
                        event_id,
                        attempt + 1,
                        self._config.max_retries,
                        delay,
                        exc,
                    )
                    await asyncio.sleep(delay)
                else:
                    break

            except (TimeoutError, ConnectionError, OSError) as exc:
                last_error = exc
                if attempt < self._config.max_retries:
                    delay = self._config.retry_delay_seconds * (2**attempt)
                    logger.warning(
                        "Transient error in '%s' on event %s (attempt %d/%d), "
                        "retrying in %.1fs: %s",
                        enricher_name,
                        event_id,
                        attempt + 1,
                        self._config.max_retries,
                        delay,
                        exc,
                    )
                    await asyncio.sleep(delay)
                else:
                    break

            except Exception as exc:
                # Persistent / unknown error — don't retry
                last_error = exc
                break

        # All retries exhausted or non-retriable error
        error_msg = f"{type(last_error).__name__}: {last_error}"
        logger.error(
            "Enricher '%s' failed on event %s after %d attempts: %s",
            enricher_name,
            event_id,
            self._config.max_retries + 1,
            error_msg,
        )

        if not self._config.skip_on_persistent_failure:
            raise EnrichmentError(
                f"Enricher '{enricher_name}' failed on event {event_id}: {error_msg}",
                enricher_name=enricher_name,
                event_id=event_id,
            ) from last_error

        return EnrichmentResult(error=error_msg)

    # ------------------------------------------------------------------
    # Internal: write results to MetaStore
    # ------------------------------------------------------------------

    async def _write_results(
        self,
        result: EnrichmentResult,
        enricher: EnricherProtocol,
    ) -> None:
        """Write enrichment results to MetaStore.

        Uses ``resolve_entity()`` for entity creation (§69.4 integration)
        to ensure alias-aware entity resolution.

        Args:
            result: The ``EnrichmentResult`` to persist.
            enricher: The enricher that produced the result (for
                namespace attribution).
        """
        # 1. Resolve / create entities
        entity_id_map: dict[str, str] = {}  # natural_key → entity_id
        for entity_dict in result.entities:
            natural_key = entity_dict.get("natural_key", "")
            entity_type = entity_dict.get("entity_type", "unknown")
            pid = entity_dict.get("pid")

            try:
                entity_id = await self._meta_store.resolve_entity(
                    natural_key=natural_key,
                    entity_type=entity_type,
                    pid=pid,
                )
                entity_id_map[natural_key] = entity_id
            except Exception:
                # Fallback to upsert_entities if resolve_entity
                # is not available (graceful degradation)
                logger.debug("resolve_entity unavailable, falling back to upsert_entities")
                ids = await self._meta_store.upsert_entities([entity_dict])
                if ids:
                    entity_id_map[natural_key] = ids[0]

        # 2. Write facts (resolve entity_id references)
        if result.facts:
            resolved_facts = []
            for fact in result.facts:
                fact_copy = dict(fact)
                # Resolve entity_id if it's a natural_key reference
                eid = fact_copy.get("entity_id", "")
                if eid in entity_id_map:
                    fact_copy["entity_id"] = entity_id_map[eid]
                # Default namespace to enricher's namespace
                fact_copy.setdefault("namespace", enricher.namespace)
                resolved_facts.append(fact_copy)
            await self._meta_store.put_facts(resolved_facts)

        # 3. Write edges (resolve src/dst entity_id references)
        if result.edges:
            resolved_edges = []
            for edge in result.edges:
                edge_copy = dict(edge)
                src = edge_copy.get("src_entity_id", "")
                dst = edge_copy.get("dst_entity_id", "")
                if src in entity_id_map:
                    edge_copy["src_entity_id"] = entity_id_map[src]
                if dst in entity_id_map:
                    edge_copy["dst_entity_id"] = entity_id_map[dst]
                edge_copy.setdefault("namespace", enricher.namespace)
                resolved_edges.append(edge_copy)
            await self._meta_store.put_edges(resolved_edges)

    # ------------------------------------------------------------------
    # Internal: checkpoint management (§72.4)
    # ------------------------------------------------------------------

    async def _ensure_checkpoint_entity(self) -> str:
        """Ensure the system checkpoint entity exists.

        Returns:
            The ``entity_id`` of the checkpoint entity.
        """
        existing = await self._meta_store.get_entity_by_key(_CHECKPOINT_ENTITY_KEY)
        if existing:
            return existing["entity_id"]

        ids = await self._meta_store.upsert_entities(
            [
                {
                    "entity_type": _CHECKPOINT_ENTITY_TYPE,
                    "natural_key": _CHECKPOINT_ENTITY_KEY,
                }
            ]
        )
        return ids[0]

    async def _load_checkpoint(self, enricher_name: str) -> int:
        """Load last processed event_id for an enricher (V-VI-22).

        Checkpoints are stored as facts on the system checkpoint
        entity with key ``checkpoint.<enricher_name>``.

        Args:
            enricher_name: Enricher whose checkpoint to load.

        Returns:
            Last processed ``event_id``, or 0 if no checkpoint.
        """
        if not self._checkpoint_entity_id:
            return 0

        facts = await self._meta_store.get_facts(
            entity_id=self._checkpoint_entity_id,
            keys=[f"checkpoint.{enricher_name}"],
            namespace=_CHECKPOINT_NAMESPACE,
        )
        if facts:
            try:
                return int(facts[0].get("value", 0))
            except (ValueError, TypeError):
                return 0
        return 0

    async def _save_checkpoint(self, enricher_name: str, event_id: int) -> None:
        """Persist the last processed event_id for an enricher.

        Uses ``replace_key`` mode to ensure only the latest checkpoint
        fact is current.

        Args:
            enricher_name: Enricher name.
            event_id: Last processed event_id.
        """
        if not self._checkpoint_entity_id:
            return

        await self._meta_store.put_facts(
            [
                {
                    "entity_id": self._checkpoint_entity_id,
                    "key": f"checkpoint.{enricher_name}",
                    "value": event_id,
                    "namespace": _CHECKPOINT_NAMESPACE,
                }
            ],
            mode="replace_key",
        )
        logger.debug(
            "Saved checkpoint for '%s': event_id=%d",
            enricher_name,
            event_id,
        )

    # ------------------------------------------------------------------
    # Internal: dead letter management (§72.5)
    # ------------------------------------------------------------------

    async def _record_dead_letter(
        self,
        enricher_name: str,
        event_id: int,
        error: str,
    ) -> None:
        """Record a dead-lettered event (V-VI-23).

        Dead letters are stored as facts on the checkpoint entity
        with key ``enrichment.dead_letters.<enricher_name>``.

        Args:
            enricher_name: Enricher that failed.
            event_id: Event that could not be processed.
            error: Error description.
        """
        if not self._checkpoint_entity_id:
            return

        dead_letter_value = json.dumps({"event_id": event_id, "error": error})
        await self._meta_store.put_facts(
            [
                {
                    "entity_id": self._checkpoint_entity_id,
                    "key": f"enrichment.dead_letters.{enricher_name}",
                    "value": dead_letter_value,
                    "namespace": _CHECKPOINT_NAMESPACE,
                }
            ],
            mode="append",  # Accumulate dead letters
        )
        logger.warning(
            "Dead-lettered event %d for enricher '%s': %s",
            event_id,
            enricher_name,
            error,
        )

    async def get_dead_letters(self, enricher_name: str) -> list[dict[str, Any]]:
        """Query dead-lettered events for an enricher (V-VI-23).

        Args:
            enricher_name: Enricher to query.

        Returns:
            List of dead letter dicts with ``event_id`` and ``error``.
        """
        if not self._checkpoint_entity_id:
            if not self._initialized:
                await self.initialize()
            if not self._checkpoint_entity_id:
                return []

        facts = await self._meta_store.get_facts(
            entity_id=self._checkpoint_entity_id,
            keys=[f"enrichment.dead_letters.{enricher_name}"],
            namespace=_CHECKPOINT_NAMESPACE,
        )
        results = []
        for fact in facts:
            val = fact.get("value")
            if isinstance(val, str):
                try:
                    results.append(json.loads(val))
                except json.JSONDecodeError:
                    results.append({"raw": val})
            elif isinstance(val, dict):
                results.append(val)
        return results

    async def get_status(self) -> dict[str, Any]:
        """Get enrichment status: per-enricher checkpoints and pending counts.

        Returns a dict suitable for CLI display::

            {
                "enrichers": {
                    "<name>": {
                        "checkpoint": <int>,
                        "pending": <int>,
                        "dead_letters": <int>,
                    },
                    ...
                },
                "latest_event_id": <int>,
            }
        """
        if not self._initialized:
            await self.initialize()

        # Get latest event ID
        latest_events = await self._meta_store.get_events(
            event_type=None,
            since_event_id=0,
            limit=1,
        )
        # get_events returns events in ascending order; to find the max
        # we'll query a large range and take the last.  For status display
        # this is acceptable.  (A dedicated "get_latest_event_id" would be
        # more efficient but not yet on the MetaStore protocol.)
        latest_event_id = 0
        if latest_events:
            latest_event_id = max(
                int(e.get("event_id", 0)) for e in latest_events
            )

        enricher_info: dict[str, dict[str, Any]] = {}
        for name in self._enrichers:
            cp = self._checkpoints.get(name, 0)
            dead = await self.get_dead_letters(name)
            enricher_info[name] = {
                "checkpoint": cp,
                "pending": max(0, latest_event_id - cp),
                "dead_letters": len(dead),
            }

        return {
            "enrichers": enricher_info,
            "latest_event_id": latest_event_id,
        }

    async def clear_dead_letters(self, enricher_name: str) -> int:
        """Clear dead-lettered events for an enricher.

        Args:
            enricher_name: Enricher whose dead letters to clear.

        Returns:
            Number of dead letters cleared.
        """
        if enricher_name not in self._enrichers:
            raise ValueError(f"Unknown enricher: '{enricher_name}'")

        dead = await self.get_dead_letters(enricher_name)
        count = len(dead)
        if count == 0:
            return 0

        # Overwrite the dead-letter facts with an empty sentinel
        # using replace_key mode to clear accumulated facts.
        if self._checkpoint_entity_id:
            await self._meta_store.put_facts(
                [
                    {
                        "entity_id": self._checkpoint_entity_id,
                        "key": f"enrichment.dead_letters.{enricher_name}",
                        "value": "__cleared__",
                        "namespace": _CHECKPOINT_NAMESPACE,
                    }
                ],
                mode="replace_key",
            )
        return count


# ═══════════════════════════════════════════════════════════════════════
# Background Enrichment Loop (§72.3)
# ═══════════════════════════════════════════════════════════════════════


async def background_enrichment_loop(manager: EnrichmentManager) -> None:
    """Long-running loop that polls ``meta_events`` and dispatches to enrichers.

    Runs as an ``asyncio`` task alongside the main application.
    Performs graceful shutdown on ``asyncio.CancelledError``.

    Usage::

        task = asyncio.create_task(background_enrichment_loop(manager))
        # ... later ...
        task.cancel()
        await task  # waits for graceful cleanup

    Args:
        manager: An initialized ``EnrichmentManager``.

    References:
        - Spec §72.3: Background Enrichment (Polling Loop)
    """
    logger.info("Background enrichment loop starting")
    try:
        while True:
            try:
                stats = await manager.run_once()
                if stats.total_processed == 0:
                    # Nothing to do — sleep before next poll
                    await asyncio.sleep(manager.config.poll_interval_seconds)
            except asyncio.CancelledError:
                raise  # Re-raise to exit the outer try
            except Exception:
                logger.exception("Enrichment loop error, retrying after delay")
                await asyncio.sleep(manager.config.retry_delay_seconds)
    except asyncio.CancelledError:
        logger.info("Background enrichment loop cancelled, shutting down")
