# semantiscan/ingestion/enrichment/language_detector.py
"""
Language identification adapters — pluggable LID backends.

Implements :class:`~semantiscan.ingestion.protocols.LanguageIdentifierProtocol`
with a primary fastText-based detector and a lightweight fallback using
Python's built-in ``langdetect`` (when available) or character-range heuristics.

**LID integration points (§8.1):**

- **Document-level:** From metadata (EPUB ``dc:language``, HTML ``lang``,
  PDF metadata).  If absent, infer from a sample of extracted text.
- **Block-level:** For mixed-language documents, run LID on individual
  blocks to detect language switches.

**Recommended engines (§8.1):**

+----------------+-----------+-------------------------------------------+
| Model          | Languages | Strength                                  |
+================+===========+===========================================+
| GlotLID-M      | 1600+     | Widest coverage, low-resource languages   |
| **fastText LID**| **176**  | **Fast, well-tested**                     |
| CLD3           | ~100      | Good for short snippets                   |
+----------------+-----------+-------------------------------------------+

This module provides:

- :class:`FastTextLanguageDetector` — wraps the fastText ``lid.176.bin``
  model (~131MB).  P0 recommended engine.
- :class:`LangdetectLanguageDetector` — wraps ``langdetect`` (Google's
  language-detection port).  Lighter fallback, fewer languages.
- :class:`CharRangeLanguageDetector` — zero-dependency Unicode script
  heuristic.  Last-resort fallback for environments without ML deps.

All detectors are **optional dependencies** — if the backing library is
missing, construction raises ``RuntimeError`` with install instructions.

References:
    - SEMANTISCAN_RICH_DOCUMENT_INGESTOR_SPEC.md §8.1 (Language ID)
    - SEMANTISCAN_RICH_DOCUMENT_INGESTOR_SPEC.md §19 (Graceful Degradation)

.. versionadded:: 0.40.0
"""

from __future__ import annotations

import asyncio
import logging
import re
import unicodedata
from functools import partial
from pathlib import Path
from typing import Any

from semantiscan.ingestion.protocols import LanguageResult

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Optional dependency detection
# ---------------------------------------------------------------------------

try:
    import fasttext as _fasttext_mod

    _HAS_FASTTEXT = True
except ImportError:
    _HAS_FASTTEXT = False

try:
    import langdetect as _langdetect_mod

    _HAS_LANGDETECT = True
except ImportError:
    _HAS_LANGDETECT = False


def has_fasttext() -> bool:
    """Return True if the fasttext library is importable."""
    return _HAS_FASTTEXT


def has_langdetect() -> bool:
    """Return True if the langdetect library is importable."""
    return _HAS_LANGDETECT


# ---------------------------------------------------------------------------
# Minimum text length for reliable LID
# ---------------------------------------------------------------------------

_MIN_TEXT_LENGTH = 20  # Characters — below this, LID is unreliable.


# ---------------------------------------------------------------------------
# FastText Language Detector
# ---------------------------------------------------------------------------


class FastTextLanguageDetector:
    """Language identifier using fastText's ``lid.176.bin`` model.

    Implements :class:`LanguageIdentifierProtocol`.

    The fastText LID model identifies 176 languages from text samples.
    It is fast (sub-millisecond per query), accurate on passages ≥20
    characters, and requires no GPU.

    The model file (``lid.176.bin``, ~131MB) must be downloaded
    separately.  If ``model_path`` is not specified, the detector
    looks for:
    1. ``~/.cache/semantiscan/lid.176.bin``
    2. ``/usr/share/fasttext/lid.176.bin``
    3. Environment variable ``FASTTEXT_LID_MODEL``

    Args:
        model_path: Explicit path to the fastText LID model file.
            If None, auto-detection is used.
        top_k: Number of top predictions to return in ``alternatives``.

    Raises:
        RuntimeError: If fasttext is not installed.
        FileNotFoundError: If the model file cannot be found.
    """

    def __init__(
        self,
        *,
        model_path: str | Path | None = None,
        top_k: int = 3,
    ) -> None:
        if not _HAS_FASTTEXT:
            raise RuntimeError(
                "fasttext is required for FastTextLanguageDetector. "
                "Install with: pip install fasttext"
            )
        self._top_k = max(1, top_k)
        self._model_path = self._resolve_model_path(model_path)
        self._model: Any = None  # Lazy-loaded

    @staticmethod
    def _resolve_model_path(path: str | Path | None) -> Path:
        """Resolve the fastText model file path.

        Args:
            path: Explicit path, or None for auto-detection.

        Returns:
            Resolved Path to the model file.

        Raises:
            FileNotFoundError: If no model file can be found.
        """
        if path is not None:
            p = Path(path)
            if p.is_file():
                return p
            raise FileNotFoundError(f"fastText model not found: {p}")

        import os

        # Check environment variable
        env_path = os.environ.get("FASTTEXT_LID_MODEL")
        if env_path and Path(env_path).is_file():
            return Path(env_path)

        # Check standard locations
        candidates = [
            Path.home() / ".cache" / "semantiscan" / "lid.176.bin",
            Path("/usr/share/fasttext/lid.176.bin"),
            Path.home() / ".cache" / "fasttext" / "lid.176.bin",
        ]
        for candidate in candidates:
            if candidate.is_file():
                return candidate

        raise FileNotFoundError(
            "fastText LID model (lid.176.bin) not found. "
            "Download from https://dl.fbaipublicfiles.com/fasttext/supervised-models/lid.176.bin "
            "and place it in ~/.cache/semantiscan/ or set FASTTEXT_LID_MODEL env var."
        )

    def _load_model(self) -> Any:
        """Lazy-load the fastText model.

        Returns:
            The loaded fastText model.
        """
        if self._model is None:
            # Suppress fastText's "Warning: loading model" stderr
            self._model = _fasttext_mod.load_model(str(self._model_path))
            logger.info("Loaded fastText LID model from %s", self._model_path)
        return self._model

    async def identify(
        self,
        text: str,
        *,
        config: dict[str, Any] | None = None,
    ) -> LanguageResult:
        """Identify the language of a text passage.

        Args:
            text: Text to identify (should be ≥20 chars for reliability).
            config: Optional overrides (``top_k``, ``threshold``).

        Returns:
            :class:`LanguageResult` with BCP47 tag and confidence.
        """
        cfg = config or {}
        top_k = cfg.get("top_k", self._top_k)

        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(
            None,
            partial(self._identify_sync, text, top_k),
        )

    def _identify_sync(self, text: str, top_k: int) -> LanguageResult:
        """Synchronous LID — runs in thread executor.

        Args:
            text: Input text.
            top_k: Number of predictions.

        Returns:
            Populated :class:`LanguageResult`.
        """
        if len(text.strip()) < _MIN_TEXT_LENGTH:
            return LanguageResult(
                language="und",  # BCP47 for "undetermined"
                confidence=0.0,
                alternatives=[],
            )

        try:
            model = self._load_model()
        except Exception as exc:
            logger.warning("Failed to load fastText model: %s", exc)
            return LanguageResult(language="und", confidence=0.0)

        # fastText expects single-line input (newlines break prediction)
        clean = text.replace("\n", " ").replace("\r", " ").strip()

        try:
            labels, scores = model.predict(clean, k=top_k)
        except Exception as exc:
            logger.warning("fastText prediction failed: %s", exc)
            return LanguageResult(language="und", confidence=0.0)

        if not labels:
            return LanguageResult(language="und", confidence=0.0)

        # fastText labels are "__label__xx" — strip prefix
        def _strip_label(label: str) -> str:
            return label.replace("__label__", "").strip()

        primary_lang = _strip_label(labels[0])
        primary_conf = float(scores[0])

        alternatives: list[tuple[str, float]] = []
        for i in range(1, len(labels)):
            alternatives.append((_strip_label(labels[i]), round(float(scores[i]), 4)))

        return LanguageResult(
            language=primary_lang,
            confidence=round(primary_conf, 4),
            alternatives=alternatives,
        )


# ---------------------------------------------------------------------------
# Langdetect-based Language Detector (fallback)
# ---------------------------------------------------------------------------


class LangdetectLanguageDetector:
    """Language identifier using Google's langdetect port.

    Implements :class:`LanguageIdentifierProtocol`.

    A lighter alternative to fastText — fewer languages (~55) but no
    model file download required.  Good for basic LID needs.

    Raises:
        RuntimeError: If langdetect is not installed.
    """

    def __init__(self) -> None:
        if not _HAS_LANGDETECT:
            raise RuntimeError(
                "langdetect is required for LangdetectLanguageDetector. "
                "Install with: pip install langdetect"
            )

    async def identify(
        self,
        text: str,
        *,
        config: dict[str, Any] | None = None,
    ) -> LanguageResult:
        """Identify the language of a text passage.

        Args:
            text: Text to identify.
            config: Unused (present for protocol conformance).

        Returns:
            :class:`LanguageResult` with BCP47 tag and confidence.
        """
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(None, partial(self._identify_sync, text))

    @staticmethod
    def _identify_sync(text: str) -> LanguageResult:
        """Synchronous LID via langdetect."""
        if len(text.strip()) < _MIN_TEXT_LENGTH:
            return LanguageResult(language="und", confidence=0.0)

        try:
            results = _langdetect_mod.detect_langs(text)
        except Exception:
            return LanguageResult(language="und", confidence=0.0)

        if not results:
            return LanguageResult(language="und", confidence=0.0)

        primary = results[0]
        alternatives = [
            (str(r.lang), round(float(r.prob), 4)) for r in results[1:4]
        ]

        return LanguageResult(
            language=str(primary.lang),
            confidence=round(float(primary.prob), 4),
            alternatives=alternatives,
        )


# ---------------------------------------------------------------------------
# Character-range heuristic detector (zero-dependency fallback)
# ---------------------------------------------------------------------------


# Unicode script → BCP47 primary language (best-guess heuristic)
_SCRIPT_TO_LANG: dict[str, str] = {
    "LATIN": "en",       # Could be many Latin-script languages
    "CYRILLIC": "ru",    # Could be Ukrainian, Bulgarian, etc.
    "GREEK": "el",
    "ARABIC": "ar",
    "HEBREW": "he",
    "DEVANAGARI": "hi",
    "CJK": "zh",
    "HANGUL": "ko",
    "HIRAGANA": "ja",
    "KATAKANA": "ja",
    "THAI": "th",
    "GEORGIAN": "ka",
    "ARMENIAN": "hy",
    "ETHIOPIC": "am",
    "BENGALI": "bn",
    "TAMIL": "ta",
    "TELUGU": "te",
    "GUJARATI": "gu",
    "KANNADA": "kn",
    "MALAYALAM": "ml",
}


class CharRangeLanguageDetector:
    """Zero-dependency language detector using Unicode script analysis.

    Implements :class:`LanguageIdentifierProtocol`.

    **Last-resort fallback** — uses Unicode character categories to guess
    the primary script, then maps to a default language.  Accuracy is
    very low for Latin-script languages (cannot distinguish English from
    French) but can reliably detect script family (CJK vs Cyrillic vs
    Arabic vs Latin).

    Confidence is always capped at 0.5 to reflect the heuristic nature.
    """

    async def identify(
        self,
        text: str,
        *,
        config: dict[str, Any] | None = None,
    ) -> LanguageResult:
        """Identify the script family of a text passage.

        Args:
            text: Text to analyze.
            config: Unused (present for protocol conformance).

        Returns:
            :class:`LanguageResult` with best-guess BCP47 tag.
        """
        return self._identify_sync(text)

    @staticmethod
    def _identify_sync(text: str) -> LanguageResult:
        """Synchronous script-based LID."""
        if len(text.strip()) < _MIN_TEXT_LENGTH:
            return LanguageResult(language="und", confidence=0.0)

        # Count characters by Unicode script
        script_counts: dict[str, int] = {}
        total = 0
        for ch in text:
            if ch.isspace() or ch in ".,;:!?()[]{}\"'-/\\@#$%^&*+=~`|<>":
                continue
            cat = unicodedata.category(ch)
            if not cat.startswith("L"):  # Only letters
                continue
            name = unicodedata.name(ch, "UNKNOWN")
            total += 1

            # Extract script from Unicode character name
            script = "LATIN"  # Default
            if "CJK" in name:
                script = "CJK"
            elif "HIRAGANA" in name:
                script = "HIRAGANA"
            elif "KATAKANA" in name:
                script = "KATAKANA"
            elif "HANGUL" in name:
                script = "HANGUL"
            elif "CYRILLIC" in name:
                script = "CYRILLIC"
            elif "GREEK" in name:
                script = "GREEK"
            elif "ARABIC" in name:
                script = "ARABIC"
            elif "HEBREW" in name:
                script = "HEBREW"
            elif "DEVANAGARI" in name:
                script = "DEVANAGARI"
            elif "THAI" in name:
                script = "THAI"
            elif "GEORGIAN" in name:
                script = "GEORGIAN"
            elif "ARMENIAN" in name:
                script = "ARMENIAN"
            elif "ETHIOPIC" in name:
                script = "ETHIOPIC"
            elif "BENGALI" in name:
                script = "BENGALI"
            elif "TAMIL" in name:
                script = "TAMIL"
            elif "TELUGU" in name:
                script = "TELUGU"
            elif "GUJARATI" in name:
                script = "GUJARATI"
            elif "KANNADA" in name:
                script = "KANNADA"
            elif "MALAYALAM" in name:
                script = "MALAYALAM"

            script_counts[script] = script_counts.get(script, 0) + 1

        if total == 0:
            return LanguageResult(language="und", confidence=0.0)

        # Sort by count descending
        sorted_scripts = sorted(script_counts.items(), key=lambda x: -x[1])
        primary_script = sorted_scripts[0][0]
        primary_frac = sorted_scripts[0][1] / total

        lang = _SCRIPT_TO_LANG.get(primary_script, "und")
        # Cap confidence at 0.5 — this is a heuristic, not a model
        confidence = min(0.5, round(primary_frac * 0.5, 4))

        alternatives: list[tuple[str, float]] = []
        for script, count in sorted_scripts[1:4]:
            alt_lang = _SCRIPT_TO_LANG.get(script, "und")
            alt_conf = min(0.5, round((count / total) * 0.5, 4))
            alternatives.append((alt_lang, alt_conf))

        return LanguageResult(
            language=lang,
            confidence=confidence,
            alternatives=alternatives,
        )


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------


def create_language_detector(
    engine_name: str = "fasttext",
    **kwargs: Any,
) -> FastTextLanguageDetector | LangdetectLanguageDetector | CharRangeLanguageDetector:
    """Create a language detector by name.

    Factory function for LID instantiation from configuration.

    Args:
        engine_name: One of ``"fasttext"``, ``"langdetect"``, ``"charrange"``.
        **kwargs: Passed to the detector constructor.

    Returns:
        A language detector implementing :class:`LanguageIdentifierProtocol`.

    Raises:
        ValueError: If ``engine_name`` is not recognized.
        RuntimeError: If the required library is not installed.
    """
    name = engine_name.lower().strip()
    if name == "fasttext":
        return FastTextLanguageDetector(**kwargs)
    elif name == "langdetect":
        return LangdetectLanguageDetector(**kwargs)
    elif name in ("charrange", "char_range", "heuristic"):
        return CharRangeLanguageDetector(**kwargs)
    else:
        raise ValueError(
            f"Unknown language detector: {engine_name!r}. "
            f"Supported: 'fasttext', 'langdetect', 'charrange'"
        )
