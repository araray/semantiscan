# semantiscan/ingestion/enrichment/chart_linearizer.py
"""
Chart/graph linearization adapters.

Converts chart and plot images into textual tabular representations
suitable for text-based retrieval.  Charts contain critical quantitative
data that is invisible to text search unless linearized.

Implements :class:`~semantiscan.ingestion.protocols.ChartExtractorProtocol`
with:

- **VlmChartLinearizer** (primary): Uses a VisionCaptionerProtocol with
  a chart-understanding prompt to produce a DePlot-style tabular
  representation (series name, x-values, y-values) + descriptive summary.

Chart linearization inherently requires visual understanding, making VLM
the primary (and currently only) approach.  A specialized DePlot adapter
can be added later for environments with Hugging Face model access.

Algorithm (§7.3):
    1. Detect chart-like figures during layout analysis (via VLM or
       asset kind classification in extractor).
    2. Linearize using VLM with chart-understanding prompt.
    3. Store linearized data as derived text, embedded alongside
       surrounding paragraphs.

References:
    - SEMANTISCAN_RICH_DOCUMENT_INGESTOR_SPEC.md §7.3 (Chart Linearization)
    - SEMANTISCAN_RICH_DOCUMENT_INGESTOR_SPEC.md §19 (Graceful Degradation)
    - SEMANTISCAN_RICH_DOCUMENT_INGESTOR_SPEC.md Appendix A (Model Matrix)

.. versionadded:: 0.40.0
"""

from __future__ import annotations

import logging
import re
from typing import Any

from semantiscan.ingestion.protocols import CaptionResult, ChartResult

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Chart type detection heuristic
# ---------------------------------------------------------------------------

#: Common chart type keywords found in VLM descriptions.
_CHART_TYPE_PATTERNS: dict[str, re.Pattern[str]] = {
    "bar": re.compile(r"\bbar\s*(chart|graph|plot)\b", re.IGNORECASE),
    "line": re.compile(r"\bline\s*(chart|graph|plot)\b", re.IGNORECASE),
    "scatter": re.compile(r"\bscatter\s*(chart|graph|plot)\b", re.IGNORECASE),
    "pie": re.compile(r"\bpie\s*(chart|graph)\b", re.IGNORECASE),
    "histogram": re.compile(r"\bhistogram\b", re.IGNORECASE),
    "heatmap": re.compile(r"\bheat\s*map\b", re.IGNORECASE),
    "box": re.compile(r"\bbox\s*(plot|whisker)\b", re.IGNORECASE),
    "area": re.compile(r"\barea\s*(chart|graph|plot)\b", re.IGNORECASE),
}


def _detect_chart_type(text: str) -> str:
    """Detect chart type from VLM description text.

    Args:
        text: VLM output text describing or containing chart data.

    Returns:
        Detected chart type string, or ``"unknown"`` if undetectable.
    """
    for chart_type, pattern in _CHART_TYPE_PATTERNS.items():
        if pattern.search(text):
            return chart_type
    return "unknown"


def _split_description_and_table(text: str) -> tuple[str, str]:
    """Split VLM output into descriptive summary and tabular data.

    Heuristic: if the output contains a Markdown table (lines with
    ``|``), split at the first table line.  Otherwise, the entire
    output is treated as descriptive text.

    Args:
        text: Raw VLM output.

    Returns:
        Tuple of ``(description, table_text)``.
    """
    lines = text.strip().splitlines()
    table_start = -1

    for i, line in enumerate(lines):
        stripped = line.strip()
        if stripped.startswith("|") and stripped.endswith("|"):
            table_start = i
            break

    if table_start < 0:
        return text.strip(), ""

    description = "\n".join(lines[:table_start]).strip()
    table_text = "\n".join(lines[table_start:]).strip()
    return description, table_text


# ---------------------------------------------------------------------------
# VLM chart linearizer
# ---------------------------------------------------------------------------


class VlmChartLinearizer:
    """VLM-based chart linearizer.

    Uses a VisionCaptionerProtocol with a chart-understanding prompt
    to convert chart images into tabular text + descriptive summary.

    Args:
        captioner: A VisionCaptionerProtocol-compatible instance.
        prompt: Custom prompt for chart linearization.
    """

    DEFAULT_PROMPT = (
        "Analyze this chart or graph image. Provide:\n"
        "1. A brief description of the chart type and what it shows.\n"
        "2. The underlying data as a Markdown table.\n\n"
        "Format your response as:\n"
        "DESCRIPTION: <brief description>\n\n"
        "<markdown table with headers>\n\n"
        "If you cannot extract exact values, provide your best estimates."
    )

    def __init__(
        self,
        captioner: Any,
        *,
        prompt: str | None = None,
    ) -> None:
        self._captioner = captioner
        self._prompt = prompt or self.DEFAULT_PROMPT

    async def linearize(
        self,
        image: bytes,
        *,
        config: dict[str, Any] | None = None,
    ) -> ChartResult:
        """Linearize a chart image into tabular text.

        Args:
            image: Raw image bytes of the chart.
            config: Optional configuration overrides.

        Returns:
            :class:`ChartResult` with linearized table and chart type.
        """
        result: CaptionResult = await self._captioner.caption(
            image, prompt=self._prompt,
        )

        raw_text = result.caption.strip()

        # Strip fenced code blocks
        if raw_text.startswith("```") and raw_text.endswith("```"):
            raw_text = raw_text[3:-3].strip()

        # Split into description + table
        description, table_text = _split_description_and_table(raw_text)

        # Try to extract description from "DESCRIPTION: ..." prefix
        if description.upper().startswith("DESCRIPTION:"):
            description = description[12:].strip()

        chart_type = _detect_chart_type(raw_text)

        # Confidence based on whether we got usable table data
        if table_text:
            confidence = max(0.0, result.confidence - 0.05)
        else:
            # No table extracted — low confidence
            confidence = max(0.0, result.confidence - 0.3)

        return ChartResult(
            table_text=table_text,
            chart_type=chart_type,
            confidence=confidence,
            description=description,
        )

    @property
    def engine_name(self) -> str:
        """Name of the underlying engine."""
        return "vlm_chart"


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------


def create_chart_linearizer(
    *,
    engine: str = "vlm",
    captioner: Any | None = None,
    config: dict[str, Any] | None = None,
) -> VlmChartLinearizer | None:
    """Create a chart linearizer based on configuration and availability.

    Currently only VLM-based linearization is supported.  A DePlot
    adapter may be added in Phase 7.

    Args:
        engine: Desired engine name (``"vlm"`` | ``"deplot"``).
        captioner: VisionCaptionerProtocol instance.
        config: Additional configuration.

    Returns:
        A chart linearizer instance, or ``None`` if unavailable.
    """
    if captioner is not None:
        logger.info("Using VLM chart linearizer (engine=%s)", engine)
        return VlmChartLinearizer(captioner)

    logger.info(
        "Chart linearization unavailable — no VLM captioner configured"
    )
    return None
