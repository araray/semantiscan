# semantiscan/metastore/enrichment/enrichers/git_annotator.py
"""
Git Annotator enricher — annotate chunks with git metadata (§71.3).

On ``CHUNK_INGESTED`` events, if git metadata (``commit`` field) is
present in the event payload:

    1. Record ``git.*`` facts on the chunk entity.
    2. Create a ``commit`` entity for the commit SHA.
    3. Create an ``author`` entity for the commit author (if available).
    4. Create ``COMMITTED_IN`` edge (chunk → commit).
    5. Create ``AUTHORED_BY`` edge (commit → author) when author info present.

Enricher protocol compliance:
    - ``name``:             ``"git_annotator"``
    - ``namespace``:        ``"git"``
    - ``event_types``:      ``["CHUNK_INGESTED"]``
    - ``version``:          ``"1.0.0"``
    - ``inline_eligible``:  ``True`` (no I/O, pure metadata extraction)

References:
    - Spec §71.3: Git Annotator
    - Spec §71.1: Enricher Registry
    - Spec §24.3: Git Metadata Extraction (payload fields)
    - Spec §70.2: EnricherProtocol
"""

from __future__ import annotations

import logging
from typing import Any

from ..models import EnrichmentResult

logger = logging.getLogger(__name__)

# Git metadata keys that may appear in a CHUNK_INGESTED payload.
# These are propagated from ``ChunkMetadata.apply_git_context()`` (§24.3).
_GIT_FACT_KEYS: tuple[str, ...] = (
    "commit",
    "author",
    "author_email",
    "commit_date",
    "commit_message",
)


class GitAnnotatorEnricher:
    """Annotate chunks with git metadata (blame, authorship, commit info).

    This enricher extracts git-related metadata that was propagated into
    the ``CHUNK_INGESTED`` event payload by the git-aware ingestion
    pipeline (§24) and converts it into MetaStore entities, facts, and
    edges.

    Attributes:
        name: ``"git_annotator"`` (spec-mandated name §71.1).
        namespace: ``"git"`` (maps to MetaStore namespace priority).
        event_types: ``["CHUNK_INGESTED"]``.
        version: ``"1.0.0"``.
        inline_eligible: ``True`` — safe for inline enrichment during
            ingestion (no external I/O, pure metadata extraction).
    """

    name: str = "git_annotator"
    namespace: str = "git"
    event_types: list[str] = ["CHUNK_INGESTED"]
    version: str = "1.0.0"
    inline_eligible: bool = True

    async def initialize(self) -> None:
        """No resources to acquire."""

    async def close(self) -> None:
        """No resources to release."""

    async def process(self, event_payload: dict[str, Any]) -> EnrichmentResult:
        """Process a ``CHUNK_INGESTED`` event (V-VI-16).

        Args:
            event_payload: Event payload with keys:
                - ``chunk_id``: Vector store chunk ID.
                - ``chunk_entity_id``: MetaStore entity ID for the chunk.
                - ``commit``: Git commit SHA (triggers processing).
                - ``author``: Commit author name (optional).
                - ``author_email``: Commit author email (optional).
                - ``commit_date``: Commit date ISO 8601 (optional).
                - ``commit_message``: Commit subject line (optional).

        Returns:
            ``EnrichmentResult`` with commit entity, git.* facts, and
            COMMITTED_IN / AUTHORED_BY edges.
            Returns ``skipped=True`` if no commit SHA in payload.
        """
        commit_sha = event_payload.get("commit")
        if not commit_sha:
            return EnrichmentResult(skipped=True)

        chunk_entity_id = event_payload.get("chunk_entity_id", "")
        chunk_id = event_payload.get("chunk_id", "")
        result = EnrichmentResult()

        # --- Commit entity ---
        commit_nk = f"commit://{commit_sha}"
        result.entities.append(
            {
                "entity_type": "commit",
                "natural_key": commit_nk,
            }
        )

        # --- Author entity (if available) ---
        author_name = event_payload.get("author")
        author_email = event_payload.get("author_email")
        author_nk: str | None = None
        if author_email:
            author_nk = f"author://{author_email}"
            result.entities.append(
                {
                    "entity_type": "author",
                    "natural_key": author_nk,
                }
            )
            # Author name fact
            if author_name:
                result.facts.append(
                    {
                        "entity_id": author_nk,
                        "key": "git.author.name",
                        "value": author_name,
                        "namespace": self.namespace,
                        "confidence": 1.0,
                    }
                )
        elif author_name:
            # Fallback: use name when email is not available
            author_nk = f"author://{author_name}"
            result.entities.append(
                {
                    "entity_type": "author",
                    "natural_key": author_nk,
                }
            )

        # --- Git facts on the chunk entity ---
        if chunk_entity_id:
            for key in _GIT_FACT_KEYS:
                value = event_payload.get(key)
                if value is not None:
                    result.facts.append(
                        {
                            "entity_id": chunk_entity_id,
                            "key": f"git.{key}",
                            "value": value,
                            "namespace": self.namespace,
                            "confidence": 1.0,
                            "valid_from": commit_sha,
                        }
                    )

        # --- COMMITTED_IN edge: chunk → commit ---
        if chunk_entity_id:
            result.edges.append(
                {
                    "src_entity_id": chunk_entity_id,
                    "rel_type": "COMMITTED_IN",
                    "dst_entity_id": commit_nk,
                    "namespace": self.namespace,
                    "confidence": 1.0,
                }
            )

        # --- AUTHORED_BY edge: commit → author ---
        if author_nk:
            result.edges.append(
                {
                    "src_entity_id": commit_nk,
                    "rel_type": "AUTHORED_BY",
                    "dst_entity_id": author_nk,
                    "namespace": self.namespace,
                    "confidence": 1.0,
                }
            )

        return result
