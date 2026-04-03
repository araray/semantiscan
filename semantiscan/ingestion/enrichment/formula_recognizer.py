# semantiscan/ingestion/enrichment/formula_recognizer.py
"""
Mathematical formula recognition adapters.

Implements :class:`~semantiscan.ingestion.protocols.FormulaRecognizerProtocol`
with two concrete engines:

- **Pix2TexFormulaRecognizer** (P0): Wraps ``pix2tex`` (LaTeX-OCR) — a
  lightweight (~100M param) model that converts equation images to LaTeX.
  MIT licensed, CPU-friendly.

- **VlmFormulaRecognizer** (fallback): Delegates formula recognition to
  any :class:`~semantiscan.ingestion.protocols.VisionCaptionerProtocol`
  with a LaTeX-extraction prompt.  Useful when pix2tex is not installed
  but a VLM is available.

Both engines are **optional dependencies** — import failure is handled
gracefully.  The factory function :func:`create_formula_recognizer`
selects the appropriate engine based on configuration and availability.

Algorithm (§7.1):
    1. Native LaTeX/MathML in digital documents → extracted directly by
       the format extractor (no formula recognizer needed).
    2. Image-based formulas from scanned documents → routed here.
    3. Dual output: LaTeX string + optional MathML.

References:
    - SEMANTISCAN_RICH_DOCUMENT_INGESTOR_SPEC.md §7.1 (Formula Recognition)
    - SEMANTISCAN_RICH_DOCUMENT_INGESTOR_SPEC.md §19 (Graceful Degradation)
    - SEMANTISCAN_RICH_DOCUMENT_INGESTOR_SPEC.md Appendix A (Model Matrix)

.. versionadded:: 0.40.0
"""

from __future__ import annotations

import asyncio
import importlib.util
import io
import logging
from functools import partial
from typing import Any

from semantiscan.ingestion.protocols import CaptionResult, FormulaResult

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Optional dependency detection
# ---------------------------------------------------------------------------

# pix2tex: detect availability WITHOUT importing the module.
# `from pix2tex.cli import LatexOCR` triggers `import timm` → `import
# torchvision` which is heavy and crashes on torch/torchvision version
# mismatches.  We use find_spec() for instant detection and defer the
# real import to Pix2TexFormulaRecognizer._ensure_model().
_HAS_PIX2TEX = importlib.util.find_spec("pix2tex") is not None


def has_pix2tex() -> bool:
    """Return True if pix2tex is importable."""
    return _HAS_PIX2TEX


# ---------------------------------------------------------------------------
# pix2tex adapter
# ---------------------------------------------------------------------------


class Pix2TexFormulaRecognizer:
    """pix2tex (LaTeX-OCR) formula recognizer.

    Wraps the ``pix2tex`` library to convert equation images to LaTeX.
    The model is loaded lazily on first call.  Inference runs in a
    thread executor to avoid blocking the async event loop.

    Args:
        device: Torch device (``"cpu"`` or ``"cuda"``).  Defaults to
            ``"cpu"``.

    Raises:
        RuntimeError: If pix2tex is not installed.
    """

    def __init__(self, *, device: str = "cpu") -> None:
        if not _HAS_PIX2TEX:
            raise RuntimeError(
                "pix2tex is not installed. "
                "Install with: pip install pix2tex"
            )
        self._device = device
        self._model: Any = None  # lazy init

    def _ensure_model(self) -> Any:
        """Lazily load the pix2tex model.

        The actual ``from pix2tex.cli import LatexOCR`` is deferred to
        this method because the top-level import pulls timm/torchvision
        which is heavy and can crash on version mismatches.
        """
        if self._model is None:
            from pix2tex.cli import LatexOCR  # lazy — pulls timm/torchvision

            self._model = LatexOCR()
            logger.info("pix2tex model loaded (device=%s)", self._device)
        return self._model

    def _recognize_sync(self, image_bytes: bytes) -> FormulaResult:
        """Synchronous formula recognition (runs in thread)."""
        from PIL import Image as PILImage

        model = self._ensure_model()
        img = PILImage.open(io.BytesIO(image_bytes))
        latex_str = model(img)

        # pix2tex returns a raw LaTeX string; strip surrounding
        # whitespace and any leading/trailing $ delimiters.
        latex_str = latex_str.strip()
        if latex_str.startswith("$") and latex_str.endswith("$"):
            latex_str = latex_str[1:-1].strip()

        # pix2tex does not provide a confidence score; assign a
        # reasonable default for non-empty results.
        confidence = 0.8 if latex_str else 0.0

        return FormulaResult(
            latex=latex_str,
            mathml=None,
            confidence=confidence,
        )

    async def recognize(
        self,
        image: bytes,
        *,
        config: dict[str, Any] | None = None,
    ) -> FormulaResult:
        """Recognize a formula from an image.

        Args:
            image: Raw image bytes (PNG, JPEG).
            config: Optional engine-specific configuration overrides.

        Returns:
            :class:`FormulaResult` with LaTeX and confidence.
        """
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(
            None, partial(self._recognize_sync, image)
        )

    @property
    def engine_name(self) -> str:
        """Name of the underlying engine."""
        return "pix2tex"


# ---------------------------------------------------------------------------
# VLM fallback adapter
# ---------------------------------------------------------------------------


class VlmFormulaRecognizer:
    """VLM-based formula recognizer (fallback when pix2tex is unavailable).

    Delegates to a :class:`VisionCaptionerProtocol` implementation with a
    LaTeX-extraction prompt.  Quality depends on the VLM's math capability.

    Args:
        captioner: A VisionCaptionerProtocol-compatible instance.
        prompt: The prompt to guide LaTeX extraction.
    """

    #: Default prompt for LaTeX extraction from equation images.
    DEFAULT_PROMPT = (
        "Convert this mathematical equation image to LaTeX notation. "
        "Return ONLY the LaTeX code, no explanation or surrounding text. "
        "Do not include dollar signs or \\begin{equation} wrappers."
    )

    def __init__(
        self,
        captioner: Any,
        *,
        prompt: str | None = None,
    ) -> None:
        self._captioner = captioner
        self._prompt = prompt or self.DEFAULT_PROMPT

    async def recognize(
        self,
        image: bytes,
        *,
        config: dict[str, Any] | None = None,
    ) -> FormulaResult:
        """Recognize a formula via VLM captioning.

        Args:
            image: Raw image bytes.
            config: Optional configuration overrides.

        Returns:
            :class:`FormulaResult` with LaTeX from VLM output.
        """
        result: CaptionResult = await self._captioner.caption(
            image, prompt=self._prompt,
        )

        latex_str = result.caption.strip()

        # Clean up common VLM artifacts
        if latex_str.startswith("```") and latex_str.endswith("```"):
            latex_str = latex_str[3:-3].strip()
        if latex_str.startswith("latex\n"):
            latex_str = latex_str[6:].strip()
        if latex_str.startswith("$$") and latex_str.endswith("$$"):
            latex_str = latex_str[2:-2].strip()

        # Discount confidence slightly vs specialized engines
        confidence = max(0.0, result.confidence - 0.15)

        return FormulaResult(
            latex=latex_str,
            mathml=None,
            confidence=confidence,
        )

    @property
    def engine_name(self) -> str:
        """Name of the underlying engine."""
        return "vlm_formula"


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------


def create_formula_recognizer(
    *,
    engine: str = "pix2tex",
    captioner: Any | None = None,
    device: str = "cpu",
    config: dict[str, Any] | None = None,
) -> Pix2TexFormulaRecognizer | VlmFormulaRecognizer | None:
    """Create a formula recognizer based on configuration and availability.

    Selection cascade:
        1. If *engine* is ``"pix2tex"`` and pix2tex is installed → Pix2Tex.
        2. If *engine* is ``"vlm"`` and a *captioner* is provided → VLM.
        3. If pix2tex is requested but missing, try VLM fallback.
        4. Otherwise → ``None`` (formula recognition disabled).

    Args:
        engine: Desired engine name (``"pix2tex"`` | ``"vlm"``).
        captioner: VisionCaptionerProtocol instance for VLM fallback.
        device: Torch device for local models.
        config: Additional configuration.

    Returns:
        A formula recognizer instance, or ``None`` if unavailable.
    """
    if engine == "pix2tex" and _HAS_PIX2TEX:
        logger.info("Using pix2tex formula recognizer")
        return Pix2TexFormulaRecognizer(device=device)

    if engine == "vlm" and captioner is not None:
        logger.info("Using VLM formula recognizer")
        return VlmFormulaRecognizer(captioner)

    # Fallback: try VLM if pix2tex requested but unavailable
    if engine == "pix2tex" and not _HAS_PIX2TEX and captioner is not None:
        logger.warning(
            "pix2tex not installed; falling back to VLM formula recognition"
        )
        return VlmFormulaRecognizer(captioner)

    if not _HAS_PIX2TEX:
        logger.info(
            "Formula recognition unavailable — pix2tex not installed "
            "and no VLM captioner configured"
        )
    return None
