# semantiscan/metastore/enrichment/enrichers/llm_summarizer.py
"""
LLM Summarizer enricher — LLM-powered summary and topic extraction (§71.4).

On ``CHUNK_INGESTED`` events:
    1. Generate a natural-language summary of the chunk content via LLM.
    2. Extract topic labels and key concepts from the summary.
    3. Record ``llm.summary``, ``llm.topics`` facts on the chunk entity.
    4. Create ``concept`` entities for each extracted topic.
    5. Create ``REPRESENTS_CONCEPT`` edges (chunk → concept).

**[ARCH-RULE]** This enricher uses the External RAG pattern: all LLM
calls set ``enable_rag=False`` to prevent double-retrieval.  See §158.

Enricher protocol compliance:
    - ``name``:             ``"llm_summarizer"``
    - ``namespace``:        ``"llm"``
    - ``event_types``:      ``["CHUNK_INGESTED"]``
    - ``version``:          ``"1.0.0"``
    - ``inline_eligible``:  ``False`` (LLM calls are too slow for inline)

References:
    - Spec §71.4: LLM Summarizer
    - Spec §71.1: Enricher Registry
    - Spec §158: External RAG Integration Pattern
    - Spec §70.2: EnricherProtocol
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from typing import Any

from ..models import EnrichmentResult

logger = logging.getLogger(__name__)

# Default prompt templates
_SUMMARY_PROMPT_TEMPLATE = (
    "You are a code analysis assistant. Summarize the following {language}code in "
    "1-2 concise sentences. Focus on what the code does, its purpose, and key "
    "abstractions. Do not include code snippets in the summary.\n\n"
    "```\n{content}\n```\n\n"
    "Summary:"
)

_TOPICS_PROMPT_TEMPLATE = (
    "You are a code analysis assistant. Given the following {language}code, "
    "extract 3-7 topic labels that describe the code's domain and purpose. "
    "Return ONLY a JSON array of lowercase strings, e.g. "
    '[\"authentication\", \"database\", \"caching\"]. '
    "Do not include any other text.\n\n"
    "```\n{content}\n```\n\n"
    "Topics:"
)


@dataclass
class LLMEnricherConfig:
    """Configuration for the LLM summarizer enricher.

    Attributes:
        min_content_length: Skip chunks shorter than this (characters).
            Prevents wasting LLM calls on trivial snippets.
        model_name: LLM model to use for summarization.
            If None, uses the client's default model.
        summary_prompt_template: Custom prompt template for summaries.
            Must contain ``{content}`` and optionally ``{language}`` placeholders.
        topics_prompt_template: Custom prompt template for topic extraction.
            Must contain ``{content}`` and optionally ``{language}`` placeholders.
        extract_topics: Whether to run the topic extraction pass.
        max_content_chars: Truncate content beyond this length before sending
            to the LLM.  Prevents context-length explosions.
    """

    min_content_length: int = 50
    model_name: str | None = None
    summary_prompt_template: str = _SUMMARY_PROMPT_TEMPLATE
    topics_prompt_template: str = _TOPICS_PROMPT_TEMPLATE
    extract_topics: bool = True
    max_content_chars: int = 12_000

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> LLMEnricherConfig:
        """Create config from a dict, ignoring unknown keys.

        Args:
            data: Configuration dict (e.g. from TOML section).

        Returns:
            ``LLMEnricherConfig`` instance.
        """
        known = {f.name for f in cls.__dataclass_fields__.values()}
        filtered = {k: v for k, v in data.items() if k in known}
        return cls(**filtered)


class LLMSummarizerEnricher:
    """Generate LLM-powered summaries and topic extraction for chunks.

    Uses an LLM client (anything with an async ``chat(message, ..., enable_rag=False)``
    method conforming to ``LLMCoreProtocol``) for inference.

    Produces:
        - Facts: ``llm.summary``, ``llm.topics``
        - Entities: ``concept`` (one per extracted topic)
        - Edges: ``REPRESENTS_CONCEPT`` (chunk → concept)

    **[ARCH-RULE]** All LLM calls use ``enable_rag=False`` (§158, V-VI-18).

    Attributes:
        name: ``"llm_summarizer"`` (spec-mandated name §71.1).
        namespace: ``"llm"`` (maps to MetaStore namespace priority).
        event_types: ``["CHUNK_INGESTED"]``.
        version: ``"1.0.0"``.
        inline_eligible: ``False`` — too slow for inline enrichment.
    """

    name: str = "llm_summarizer"
    namespace: str = "llm"
    event_types: list[str] = ["CHUNK_INGESTED"]
    version: str = "1.0.0"
    inline_eligible: bool = False

    def __init__(
        self,
        llm_client: Any,
        config: LLMEnricherConfig | None = None,
    ) -> None:
        """Initialize the LLM summarizer enricher.

        Args:
            llm_client: An LLM client satisfying ``LLMCoreProtocol``
                (must have ``async chat(message, ..., enable_rag=False)``).
            config: Enricher configuration.  Uses defaults if not provided.
        """
        self._llm = llm_client
        self._config = config or LLMEnricherConfig()

    async def initialize(self) -> None:
        """No additional resources to acquire."""

    async def close(self) -> None:
        """No resources to release."""

    async def process(self, event_payload: dict[str, Any]) -> EnrichmentResult:
        """Process a ``CHUNK_INGESTED`` event (V-VI-17, V-VI-18).

        Args:
            event_payload: Event payload with keys:
                - ``chunk_id``: Vector store chunk ID.
                - ``chunk_entity_id``: MetaStore entity ID for the chunk.
                - ``content``: Chunk text content.
                - ``language``: Programming language (optional).

        Returns:
            ``EnrichmentResult`` with summary/topic facts and concept
            entities/edges.  Returns ``skipped=True`` if content is
            too short or absent.  Returns an ``error`` result if the
            LLM call fails.
        """
        content = event_payload.get("content", "")
        if not content or len(content) < self._config.min_content_length:
            return EnrichmentResult(skipped=True)

        chunk_id = event_payload.get("chunk_id", "")
        chunk_entity_id = event_payload.get("chunk_entity_id", "")
        language = event_payload.get("language", "")
        result = EnrichmentResult()

        # Truncate to prevent context-length explosions
        truncated_content = content[: self._config.max_content_chars]

        # --- Generate summary (V-VI-17) ---
        summary_prompt = self._build_summary_prompt(truncated_content, language)
        try:
            summary_response = await self._llm.chat(
                message=summary_prompt,
                enable_rag=False,  # [CRITICAL] External RAG pattern (V-VI-18)
                **({"model_name": self._config.model_name} if self._config.model_name else {}),
            )
            # Handle both str and object responses
            summary = (
                summary_response.strip()
                if isinstance(summary_response, str)
                else str(summary_response).strip()
            )
        except Exception as e:
            logger.warning("LLM summary failed for chunk %s: %s", chunk_id, e)
            return EnrichmentResult(error=f"LLM summary failed: {e}")

        if chunk_entity_id and summary:
            result.facts.append(
                {
                    "entity_id": chunk_entity_id,
                    "key": "llm.summary",
                    "value": summary,
                    "namespace": self.namespace,
                    "confidence": 0.8,
                    "evidence": {
                        "model": self._config.model_name or "default",
                    },
                }
            )

        # --- Extract topics (V-VI-17) ---
        if self._config.extract_topics and chunk_entity_id:
            topics = await self._extract_topics(truncated_content, language)
            if topics:
                result.facts.append(
                    {
                        "entity_id": chunk_entity_id,
                        "key": "llm.topics",
                        "value": topics,
                        "namespace": self.namespace,
                        "confidence": 0.7,
                    }
                )

                # Create concept entities and REPRESENTS_CONCEPT edges
                for topic in topics:
                    concept_nk = f"concept://{topic.lower().replace(' ', '_')}"
                    result.entities.append(
                        {
                            "entity_type": "concept",
                            "natural_key": concept_nk,
                        }
                    )
                    result.edges.append(
                        {
                            "src_entity_id": chunk_entity_id,
                            "rel_type": "REPRESENTS_CONCEPT",
                            "dst_entity_id": concept_nk,
                            "namespace": self.namespace,
                            "confidence": 0.7,
                        }
                    )

        return result

    # ------------------------------------------------------------------
    # Prompt builders
    # ------------------------------------------------------------------

    def _build_summary_prompt(self, content: str, language: str) -> str:
        """Build the summary prompt from the template.

        Args:
            content: Chunk content to summarize.
            language: Programming language identifier (may be empty).

        Returns:
            Rendered prompt string.
        """
        lang_prefix = f"{language} " if language else ""
        return self._config.summary_prompt_template.format(
            content=content,
            language=lang_prefix,
        )

    async def _extract_topics(
        self,
        content: str,
        language: str,
    ) -> list[str]:
        """Extract topic labels from chunk content via LLM.

        Asks the LLM to return a JSON array of topic strings.
        Gracefully handles parse failures by returning an empty list.

        Args:
            content: Chunk content to analyze.
            language: Programming language identifier (may be empty).

        Returns:
            List of lowercase topic strings, or empty list on failure.
        """
        lang_prefix = f"{language} " if language else ""
        topics_prompt = self._config.topics_prompt_template.format(
            content=content,
            language=lang_prefix,
        )

        try:
            topics_response = await self._llm.chat(
                message=topics_prompt,
                enable_rag=False,  # [CRITICAL] External RAG pattern (V-VI-18)
                **({"model_name": self._config.model_name} if self._config.model_name else {}),
            )

            raw = (
                topics_response.strip()
                if isinstance(topics_response, str)
                else str(topics_response).strip()
            )

            # Strip markdown fencing if present
            if raw.startswith("```"):
                lines = raw.split("\n")
                # Remove first and last lines (fences)
                raw = "\n".join(lines[1:-1] if len(lines) > 2 else lines).strip()

            parsed = json.loads(raw)
            if isinstance(parsed, list):
                return [str(t).lower().strip() for t in parsed if t]
            return []
        except (json.JSONDecodeError, Exception) as e:
            logger.debug("Topic extraction parse failed for content: %s", e)
            return []
