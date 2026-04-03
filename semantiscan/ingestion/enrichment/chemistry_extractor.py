# semantiscan/ingestion/enrichment/chemistry_extractor.py
"""
Chemical structure recognition adapters.

Implements :class:`~semantiscan.ingestion.protocols.ChemistryExtractorProtocol`
with three concrete engines:

- **DecimerChemistryExtractor** (P0): Wraps ``DECIMER`` — an open platform
  for Optical Chemical Structure Recognition (OCSR) that converts
  molecular structure images to SMILES notation.  Apache 2.0 licensed.

- **OsraChemistryExtractor** (P1): Wraps ``osra`` CLI — a classic tool
  for chemical structure recognition.  Runs as an external process.

- **VlmChemistryExtractor** (fallback): Delegates structure recognition
  to any :class:`~semantiscan.ingestion.protocols.VisionCaptionerProtocol`
  with a chemistry-extraction prompt.  Useful when specialized tools are
  unavailable but a capable VLM (e.g., ChemVLM, Qwen2.5-VL) is present.

All engines are **optional dependencies** — import failure is handled
gracefully.  The factory function :func:`create_chemistry_extractor`
selects the appropriate engine based on configuration and availability.

Algorithm (§7.4):
    1. Detect chemical structure regions during layout analysis (via VLM
       or asset kind classification in extractor).
    2. Route ``CHEMICAL_STRUCTURE`` assets here.
    3. Produce SMILES (canonical notation) + optional IUPAC name + InChI.

References:
    - SEMANTISCAN_RICH_DOCUMENT_INGESTOR_SPEC.md §7.4 (Chemical Structure)
    - SEMANTISCAN_RICH_DOCUMENT_INGESTOR_SPEC.md §7.6 (Asset Processing)
    - SEMANTISCAN_RICH_DOCUMENT_INGESTOR_SPEC.md §19 (Graceful Degradation)
    - SEMANTISCAN_RICH_DOCUMENT_INGESTOR_SPEC.md Appendix A (Model Matrix)

.. versionadded:: 0.40.0
"""

from __future__ import annotations

import asyncio
import importlib.util
import io
import logging
import re
import shutil
import subprocess
import tempfile
from functools import partial
from pathlib import Path
from typing import Any

from semantiscan.ingestion.protocols import CaptionResult, ChemResult

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Optional dependency detection
# ---------------------------------------------------------------------------

# DECIMER: detect availability WITHOUT importing the module.
# `from DECIMER import predict_SMILES` pulls tensorflow which is
# extremely heavy (~30s init) and can crash on version mismatches.
# We use find_spec() for instant detection and defer the real import
# to DecimerChemistryExtractor._recognize_sync().
#
# _predict_smiles is populated lazily on first use.  Tests can patch
# it directly via @patch("..._predict_smiles", mock).
_HAS_DECIMER = importlib.util.find_spec("DECIMER") is not None
_predict_smiles: Any = None  # populated lazily; patchable by tests


def has_decimer() -> bool:
    """Return True if DECIMER is importable."""
    return _HAS_DECIMER


def has_osra() -> bool:
    """Return True if the ``osra`` CLI is available on PATH."""
    return shutil.which("osra") is not None


# ---------------------------------------------------------------------------
# SMILES validation / normalization helpers
# ---------------------------------------------------------------------------

# Simple SMILES plausibility check: must contain at least one atom symbol
# (C, N, O, S, P, etc.) and consist of valid SMILES characters.
_SMILES_ATOM_PATTERN = re.compile(r"[CNOSPF]", re.IGNORECASE)
_SMILES_VALID_CHARS = re.compile(r"^[\w@+\-\[\]()=#$/\\.%:*]+$")


def _is_plausible_smiles(text: str) -> bool:
    """Check if a string looks like a plausible SMILES notation.

    This is a lightweight heuristic, not a full parser.  It rejects
    obviously wrong outputs (English prose, error messages) while
    accepting most valid SMILES.

    Args:
        text: Candidate SMILES string.

    Returns:
        True if the string is plausibly SMILES notation.
    """
    if not text or len(text) < 1:
        return False
    # Must contain at least one atom symbol
    if not _SMILES_ATOM_PATTERN.search(text):
        return False
    # Must not contain spaces (SMILES doesn't use spaces)
    if " " in text:
        return False
    # Must consist of valid SMILES characters
    if not _SMILES_VALID_CHARS.match(text):
        return False
    return True


def _clean_smiles(raw: str) -> str:
    """Clean raw SMILES output from various engines.

    Strips whitespace, removes trailing dots/commas, and extracts
    SMILES from common wrapper formats.

    Args:
        raw: Raw output string.

    Returns:
        Cleaned SMILES string, or empty string if invalid.
    """
    text = raw.strip()

    # Remove fenced code blocks
    if text.startswith("```") and text.endswith("```"):
        text = text[3:-3].strip()
    if text.startswith("smiles"):
        text = text[6:].strip()

    # Take only the first line (engines may output extra info)
    if "\n" in text:
        text = text.split("\n")[0].strip()

    # Strip trailing punctuation that isn't part of SMILES
    text = text.rstrip(".,;:! ")

    if _is_plausible_smiles(text):
        return text
    return ""


# ---------------------------------------------------------------------------
# DECIMER adapter
# ---------------------------------------------------------------------------


class DecimerChemistryExtractor:
    """DECIMER chemical structure recognizer.

    Wraps the ``DECIMER`` library to convert molecular structure images
    to SMILES notation.  The model is loaded lazily on first call.
    Inference runs in a thread executor to avoid blocking the async
    event loop.

    DECIMER produces canonical SMILES.  IUPAC names and InChI strings
    are not generated by DECIMER alone — they would require additional
    tools (e.g., RDKit) and are left as empty/optional.

    Args:
        device: Torch device hint (DECIMER manages its own device
            selection internally, but this is passed for consistency).

    Raises:
        RuntimeError: If DECIMER is not installed.
    """

    def __init__(self, *, device: str = "cpu") -> None:
        if not _HAS_DECIMER:
            raise RuntimeError(
                "DECIMER is not installed. "
                "Install with: pip install decimer"
            )
        self._device = device

    def _recognize_sync(self, image_bytes: bytes) -> ChemResult:
        """Synchronous chemical recognition (runs in thread)."""
        global _predict_smiles
        if _predict_smiles is None:
            from DECIMER import predict_SMILES  # lazy — pulls tensorflow
            _predict_smiles = predict_SMILES
        # DECIMER.predict_SMILES expects a file path, so we write
        # the image to a temporary file.
        with tempfile.NamedTemporaryFile(suffix=".png", delete=True) as tmp:
            tmp.write(image_bytes)
            tmp.flush()
            raw_smiles = _predict_smiles(tmp.name)

        smiles = _clean_smiles(raw_smiles)
        confidence = 0.85 if smiles else 0.0

        return ChemResult(
            smiles=smiles,
            iupac_name="",
            confidence=confidence,
            inchi="",
        )

    async def recognize(
        self,
        image: bytes,
        *,
        config: dict[str, Any] | None = None,
    ) -> ChemResult:
        """Recognize a chemical structure from an image.

        Args:
            image: Raw image bytes (PNG, JPEG).
            config: Optional engine-specific configuration overrides.

        Returns:
            :class:`ChemResult` with SMILES and confidence.
        """
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(
            None, partial(self._recognize_sync, image),
        )

    @property
    def engine_name(self) -> str:
        """Name of the underlying engine."""
        return "decimer"


# ---------------------------------------------------------------------------
# OSRA CLI adapter
# ---------------------------------------------------------------------------


class OsraChemistryExtractor:
    """OSRA CLI chemical structure recognizer.

    Wraps the ``osra`` command-line tool.  OSRA must be installed
    separately (it's a compiled C++ program, not a Python package).

    The tool writes the image to a temporary file, invokes ``osra``
    as a subprocess, and parses the SMILES output.

    Args:
        osra_path: Path to the ``osra`` executable.  Defaults to
            ``"osra"`` (found via PATH).
        timeout: Maximum seconds to wait for OSRA.  Defaults to 30.
    """

    def __init__(
        self,
        *,
        osra_path: str = "osra",
        timeout: int = 30,
    ) -> None:
        self._osra_path = osra_path
        self._timeout = timeout

        if not shutil.which(osra_path):
            raise RuntimeError(
                f"OSRA CLI not found at '{osra_path}'. "
                "Install from: https://sourceforge.net/projects/osra/"
            )

    def _recognize_sync(self, image_bytes: bytes) -> ChemResult:
        """Synchronous chemical recognition via OSRA subprocess."""
        with tempfile.NamedTemporaryFile(suffix=".png", delete=True) as tmp:
            tmp.write(image_bytes)
            tmp.flush()

            try:
                proc = subprocess.run(
                    [self._osra_path, tmp.name],
                    capture_output=True,
                    text=True,
                    timeout=self._timeout,
                )
            except subprocess.TimeoutExpired:
                logger.warning("OSRA timed out after %ds", self._timeout)
                return ChemResult(
                    smiles="", confidence=0.0, iupac_name="", inchi="",
                )

        if proc.returncode != 0:
            logger.warning("OSRA failed (rc=%d): %s", proc.returncode, proc.stderr)
            return ChemResult(
                smiles="", confidence=0.0, iupac_name="", inchi="",
            )

        # OSRA outputs one SMILES per line (may include tab-separated
        # additional fields like coordinates)
        raw = proc.stdout.strip()
        if not raw:
            return ChemResult(
                smiles="", confidence=0.0, iupac_name="", inchi="",
            )

        # Take the first SMILES from output
        first_line = raw.split("\n")[0].strip()
        # OSRA may output "SMILES\tcoords" — take only SMILES
        smiles_part = first_line.split("\t")[0].strip()
        smiles = _clean_smiles(smiles_part)
        confidence = 0.75 if smiles else 0.0

        return ChemResult(
            smiles=smiles,
            iupac_name="",
            confidence=confidence,
            inchi="",
        )

    async def recognize(
        self,
        image: bytes,
        *,
        config: dict[str, Any] | None = None,
    ) -> ChemResult:
        """Recognize a chemical structure via OSRA CLI.

        Args:
            image: Raw image bytes.
            config: Optional configuration overrides.

        Returns:
            :class:`ChemResult` with SMILES from OSRA.
        """
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(
            None, partial(self._recognize_sync, image),
        )

    @property
    def engine_name(self) -> str:
        """Name of the underlying engine."""
        return "osra"


# ---------------------------------------------------------------------------
# VLM fallback adapter
# ---------------------------------------------------------------------------


class VlmChemistryExtractor:
    """VLM-based chemistry extractor (fallback for when DECIMER/OSRA unavailable).

    Delegates chemical structure recognition to any
    :class:`VisionCaptionerProtocol` implementation with a
    SMILES-extraction prompt.  Works best with chemistry-aware VLMs
    like ChemVLM, but even general VLMs can produce reasonable SMILES
    for simple structures.

    Args:
        captioner: A VisionCaptionerProtocol-compatible instance.
        prompt: Custom prompt for SMILES extraction.
    """

    DEFAULT_PROMPT = (
        "This image shows a chemical molecular structure diagram. "
        "Convert the molecular structure to SMILES notation. "
        "Return ONLY the SMILES string, nothing else — no explanation, "
        "no name, no extra text."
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
    ) -> ChemResult:
        """Recognize a chemical structure via VLM captioning.

        Args:
            image: Raw image bytes.
            config: Optional configuration overrides.

        Returns:
            :class:`ChemResult` with SMILES from VLM output.
        """
        result: CaptionResult = await self._captioner.caption(
            image, prompt=self._prompt,
        )

        smiles = _clean_smiles(result.caption)

        # VLM-derived SMILES is lower confidence than specialized tools
        if smiles:
            confidence = max(0.0, result.confidence - 0.20)
        else:
            confidence = 0.0

        return ChemResult(
            smiles=smiles,
            iupac_name="",
            confidence=confidence,
            inchi="",
        )

    @property
    def engine_name(self) -> str:
        """Name of the underlying engine."""
        return "vlm_chemistry"


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------


def create_chemistry_extractor(
    *,
    engine: str = "decimer",
    captioner: Any | None = None,
    device: str = "cpu",
    config: dict[str, Any] | None = None,
) -> DecimerChemistryExtractor | OsraChemistryExtractor | VlmChemistryExtractor | None:
    """Create a chemistry extractor based on configuration and availability.

    Selection cascade:
        1. If *engine* is ``"decimer"`` and DECIMER is installed → DECIMER.
        2. If *engine* is ``"osra"`` and ``osra`` CLI is available → OSRA.
        3. If *engine* is ``"vlm"`` and a *captioner* is provided → VLM.
        4. If preferred engine unavailable, try VLM fallback.
        5. Otherwise → ``None`` (chemistry extraction disabled).

    Args:
        engine: Desired engine (``"decimer"`` | ``"osra"`` | ``"vlm"``
            | ``"chemvlm"``).
        captioner: VisionCaptionerProtocol instance for VLM fallback.
        device: Torch device for local models.
        config: Additional configuration (e.g., OSRA path, timeout).

    Returns:
        A chemistry extractor instance, or ``None`` if unavailable.
    """
    cfg = config or {}

    # DECIMER (preferred)
    if engine == "decimer" and _HAS_DECIMER:
        logger.info("Using DECIMER chemistry extractor")
        return DecimerChemistryExtractor(device=device)

    # OSRA CLI
    if engine == "osra" and has_osra():
        osra_path = cfg.get("osra_path", "osra")
        timeout = cfg.get("timeout", 30)
        logger.info("Using OSRA chemistry extractor (path=%s)", osra_path)
        return OsraChemistryExtractor(osra_path=osra_path, timeout=timeout)

    # VLM (explicit or chemvlm)
    if engine in ("vlm", "chemvlm") and captioner is not None:
        logger.info("Using VLM chemistry extractor (engine=%s)", engine)
        return VlmChemistryExtractor(captioner)

    # Fallback cascade: try VLM if preferred engine unavailable
    if engine in ("decimer", "osra") and captioner is not None:
        logger.warning(
            "%s not available; falling back to VLM chemistry extraction",
            engine,
        )
        return VlmChemistryExtractor(captioner)

    # Nothing available
    engines_tried = [engine]
    if engine != "vlm":
        engines_tried.append("vlm (no captioner)")
    logger.info(
        "Chemistry extraction unavailable — tried: %s",
        ", ".join(engines_tried),
    )
    return None
