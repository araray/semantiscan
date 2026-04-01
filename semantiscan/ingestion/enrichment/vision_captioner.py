# semantiscan/ingestion/enrichment/vision_captioner.py
"""
Vision-Language Model adapters for image captioning and description.

Implements :class:`~semantiscan.ingestion.protocols.VisionCaptionerProtocol`
with two concrete backends:

- **LlmcoreVisionCaptioner** (primary): Delegates to llmcore's VLM
  provider infrastructure, which supports OpenAI GPT-4o, Claude,
  Gemini, and local Ollama-hosted models.

- **PlaceholderVisionCaptioner** (fallback): Returns alt-text or a
  generic placeholder when no VLM is available.  Ensures the pipeline
  never crashes due to missing VLM — images are stored with basic
  metadata and the ``derived.description`` field contains whatever
  alt text was available from the source document.

For images that don't fall into specialized categories (formulas, tables,
charts, chemical structures), the captioner generates descriptive captions
that are injected into nearby text chunks for retrieval (§10.2.5 — Joint
Context).

References:
    - SEMANTISCAN_RICH_DOCUMENT_INGESTOR_SPEC.md §6.2 (VLMs)
    - SEMANTISCAN_RICH_DOCUMENT_INGESTOR_SPEC.md §7.5 (General Captioning)
    - SEMANTISCAN_RICH_DOCUMENT_INGESTOR_SPEC.md §19 (Graceful Degradation)

.. versionadded:: 0.40.0
"""

from __future__ import annotations

import asyncio
import base64
import io
import logging
from functools import partial
from typing import Any

from semantiscan.ingestion.protocols import CaptionResult

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Optional dependency detection
# ---------------------------------------------------------------------------

_HAS_LLMCORE = False
try:
    from llmcore import LLMCore

    _HAS_LLMCORE = True
except ImportError:
    pass


def has_llmcore() -> bool:
    """Return True if llmcore is importable."""
    return _HAS_LLMCORE


# ---------------------------------------------------------------------------
# MIME type detection for image bytes
# ---------------------------------------------------------------------------

_MAGIC_BYTES: list[tuple[bytes, str]] = [
    (b"\x89PNG", "image/png"),
    (b"\xff\xd8\xff", "image/jpeg"),
    (b"GIF87a", "image/gif"),
    (b"GIF89a", "image/gif"),
    (b"RIFF", "image/webp"),  # WebP starts with RIFF....WEBP
]


def _guess_mime_type(data: bytes) -> str:
    """Guess MIME type from image bytes magic number.

    Args:
        data: Raw image bytes.

    Returns:
        MIME type string, defaulting to ``"image/png"``.
    """
    for magic, mime in _MAGIC_BYTES:
        if data[:len(magic)] == magic:
            return mime
    return "image/png"


# ---------------------------------------------------------------------------
# llmcore VLM adapter
# ---------------------------------------------------------------------------


class LlmcoreVisionCaptioner:
    """Vision captioner using llmcore's multimodal message support.

    Sends an image + text prompt to a VLM-capable model via llmcore's
    ``chat()`` method, which supports vision inputs through the standard
    multimodal message format.

    Args:
        model: Model identifier (e.g., ``"gpt-4o"``, ``"qwen2.5-vl-7b"``).
        provider: llmcore provider name (e.g., ``"openai"``, ``"ollama"``).
        llmcore_config: Configuration dict for LLMCore initialization.
        default_prompt: Default prompt for general image captioning.
    """

    DEFAULT_PROMPT = (
        "Describe this image concisely. Focus on the key visual content, "
        "any text visible, and the image's purpose in a document context. "
        "Be specific and factual."
    )

    def __init__(
        self,
        *,
        model: str = "",
        provider: str = "llmcore",
        llmcore_config: dict[str, Any] | None = None,
        default_prompt: str | None = None,
    ) -> None:
        if not _HAS_LLMCORE:
            raise RuntimeError(
                "llmcore is not installed. "
                "Install with: pip install llmcore"
            )
        self._model = model
        self._provider = provider
        self._llmcore_config = llmcore_config or {}
        self._default_prompt = default_prompt or self.DEFAULT_PROMPT
        self._client: Any = None  # lazy init

    def _ensure_client(self) -> Any:
        """Lazily initialize the LLMCore client."""
        if self._client is None:
            self._client = LLMCore(**self._llmcore_config)
            logger.info(
                "LLMCore VLM client initialized (model=%s, provider=%s)",
                self._model, self._provider,
            )
        return self._client

    async def caption(
        self,
        image: bytes,
        *,
        prompt: str | None = None,
        config: dict[str, Any] | None = None,
    ) -> CaptionResult:
        """Generate a caption for an image via llmcore VLM.

        Args:
            image: Raw image bytes (PNG, JPEG).
            prompt: Optional prompt override.
            config: Optional configuration overrides.

        Returns:
            :class:`CaptionResult` with caption text and confidence.
        """
        client = self._ensure_client()
        actual_prompt = prompt or self._default_prompt

        # Build multimodal message with base64 image
        mime_type = _guess_mime_type(image)
        b64_data = base64.b64encode(image).decode("ascii")

        messages = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:{mime_type};base64,{b64_data}",
                        },
                    },
                    {
                        "type": "text",
                        "text": actual_prompt,
                    },
                ],
            }
        ]

        try:
            response = await client.chat(
                messages=messages,
                model=self._model or None,
                enable_rag=False,
            )

            caption_text = ""
            if hasattr(response, "content"):
                caption_text = response.content or ""
            elif isinstance(response, dict):
                caption_text = response.get("content", "")

            return CaptionResult(
                caption=caption_text.strip(),
                confidence=0.75,
                model=self._model,
            )
        except Exception as e:
            logger.warning("VLM captioning failed: %s", e)
            return CaptionResult(
                caption="",
                confidence=0.0,
                model=self._model,
            )


# ---------------------------------------------------------------------------
# Placeholder captioner (graceful degradation)
# ---------------------------------------------------------------------------


class PlaceholderVisionCaptioner:
    """Placeholder captioner for when no VLM is available.

    Returns generic placeholder descriptions.  Ensures downstream stages
    (joint context chunking, MetaStore) always have *something* in the
    ``derived.description`` field.

    This matches the graceful degradation requirement: missing VLM →
    images stored with alt_text from HTML or generic placeholder caption.
    """

    async def caption(
        self,
        image: bytes,
        *,
        prompt: str | None = None,
        config: dict[str, Any] | None = None,
    ) -> CaptionResult:
        """Return a placeholder caption.

        Args:
            image: Raw image bytes (unused).
            prompt: Ignored.
            config: Ignored.

        Returns:
            :class:`CaptionResult` with placeholder text and zero confidence.
        """
        size_kb = len(image) / 1024
        return CaptionResult(
            caption=f"[Image: {size_kb:.1f} KB, no VLM available for description]",
            confidence=0.0,
            model="placeholder",
        )


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------


def create_vision_captioner(
    *,
    model: str = "",
    provider: str = "llmcore",
    device: str = "cpu",
    llmcore_config: dict[str, Any] | None = None,
    config: dict[str, Any] | None = None,
) -> LlmcoreVisionCaptioner | PlaceholderVisionCaptioner:
    """Create a vision captioner based on configuration and availability.

    Selection cascade:
        1. If llmcore is installed and a model is specified → llmcore VLM.
        2. Otherwise → placeholder (always succeeds, zero confidence).

    Args:
        model: VLM model identifier.
        provider: llmcore provider name.
        device: Torch device (for local models).
        llmcore_config: Configuration for LLMCore initialization.
        config: Additional configuration.

    Returns:
        A vision captioner instance (never ``None`` — placeholder fallback).
    """
    if _HAS_LLMCORE and model:
        try:
            logger.info("Using llmcore VLM captioner (model=%s)", model)
            return LlmcoreVisionCaptioner(
                model=model,
                provider=provider,
                llmcore_config=llmcore_config,
            )
        except Exception as e:
            logger.warning(
                "Failed to create llmcore VLM captioner: %s; "
                "falling back to placeholder",
                e,
            )

    logger.info("Using placeholder vision captioner (no VLM configured)")
    return PlaceholderVisionCaptioner()
