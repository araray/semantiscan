# tests/ingestion/test_chart_linearizer.py
"""
Tests for the chart linearizer module (Phase 5).

Covers:
    - VlmChartLinearizer with mock captioner
    - Chart type detection heuristic
    - Description/table splitting
    - Output cleaning
    - create_chart_linearizer() factory
    - ChartResult structure

References:
    - SEMANTISCAN_RICH_DOCUMENT_INGESTOR_SPEC.md §7.3
    - V-XVII-13
"""

from __future__ import annotations

from typing import Any

import pytest

from semantiscan.ingestion.enrichment.chart_linearizer import (
    VlmChartLinearizer,
    _detect_chart_type,
    _split_description_and_table,
    create_chart_linearizer,
)
from semantiscan.ingestion.protocols import CaptionResult, ChartResult


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


class MockCaptioner:
    """Mock VisionCaptionerProtocol for testing."""

    def __init__(self, caption: str = "", confidence: float = 0.8):
        self._caption = caption
        self._confidence = confidence

    async def caption(
        self, image: bytes, *, prompt: str | None = None, config: Any = None,
    ) -> CaptionResult:
        return CaptionResult(
            caption=self._caption,
            confidence=self._confidence,
            model="mock_vlm",
        )


# ---------------------------------------------------------------------------
# _detect_chart_type
# ---------------------------------------------------------------------------


class TestDetectChartType:
    """Tests for chart type detection heuristic."""

    def test_bar_chart(self):
        assert _detect_chart_type("This is a bar chart showing revenue") == "bar"

    def test_line_graph(self):
        assert _detect_chart_type("A line graph of temperature over time") == "line"

    def test_scatter_plot(self):
        assert _detect_chart_type("scatter plot of x vs y") == "scatter"

    def test_pie_chart(self):
        assert _detect_chart_type("pie chart of market share") == "pie"

    def test_histogram(self):
        assert _detect_chart_type("histogram of distribution") == "histogram"

    def test_heatmap(self):
        assert _detect_chart_type("a heatmap of correlations") == "heatmap"

    def test_box_plot(self):
        assert _detect_chart_type("box plot of salaries by region") == "box"

    def test_area_chart(self):
        assert _detect_chart_type("stacked area chart of growth") == "area"

    def test_unknown(self):
        assert _detect_chart_type("some random text") == "unknown"

    def test_case_insensitive(self):
        assert _detect_chart_type("BAR CHART of data") == "bar"

    def test_empty(self):
        assert _detect_chart_type("") == "unknown"


# ---------------------------------------------------------------------------
# _split_description_and_table
# ---------------------------------------------------------------------------


class TestSplitDescriptionAndTable:
    """Tests for description/table splitting."""

    def test_with_table(self):
        text = "This shows revenue.\n\n| Year | Revenue |\n| --- | --- |\n| 2023 | 100 |"
        desc, table = _split_description_and_table(text)
        assert "revenue" in desc.lower()
        assert "| Year | Revenue |" in table

    def test_no_table(self):
        text = "This chart shows revenue growth over time."
        desc, table = _split_description_and_table(text)
        assert desc == text.strip()
        assert table == ""

    def test_only_table(self):
        text = "| A | B |\n| --- | --- |\n| 1 | 2 |"
        desc, table = _split_description_and_table(text)
        assert desc == ""
        assert "| A | B |" in table

    def test_empty(self):
        desc, table = _split_description_and_table("")
        assert desc == ""
        assert table == ""


# ---------------------------------------------------------------------------
# VlmChartLinearizer
# ---------------------------------------------------------------------------


class TestVlmChartLinearizer:
    """Tests for VLM-based chart linearization."""

    @pytest.mark.asyncio
    async def test_basic_linearization(self):
        vlm_output = (
            "DESCRIPTION: A bar chart showing quarterly revenue.\n\n"
            "| Quarter | Revenue |\n| --- | --- |\n| Q1 | 100 |\n| Q2 | 150 |"
        )
        captioner = MockCaptioner(caption=vlm_output, confidence=0.9)
        lin = VlmChartLinearizer(captioner)

        result = await lin.linearize(b"chart_image")
        assert "bar chart" in result.description.lower() or "revenue" in result.description.lower()
        assert "| Quarter | Revenue |" in result.table_text
        assert result.chart_type == "bar"
        assert result.confidence > 0.0

    @pytest.mark.asyncio
    async def test_description_prefix_stripped(self):
        vlm_output = "DESCRIPTION: A line graph.\n\n| X | Y |\n| --- | --- |\n| 1 | 2 |"
        captioner = MockCaptioner(caption=vlm_output)
        lin = VlmChartLinearizer(captioner)

        result = await lin.linearize(b"img")
        assert not result.description.upper().startswith("DESCRIPTION:")

    @pytest.mark.asyncio
    async def test_fenced_code_stripped(self):
        vlm_output = "```\nDESCRIPTION: Chart\n| A | B |\n| --- | --- |\n| 1 | 2 |\n```"
        captioner = MockCaptioner(caption=vlm_output)
        lin = VlmChartLinearizer(captioner)

        result = await lin.linearize(b"img")
        assert result.table_text  # Should have parsed the table

    @pytest.mark.asyncio
    async def test_no_table_low_confidence(self):
        captioner = MockCaptioner(
            caption="This appears to be a chart but I can't read the values.",
            confidence=0.6,
        )
        lin = VlmChartLinearizer(captioner)

        result = await lin.linearize(b"img")
        assert result.table_text == ""
        assert result.confidence < 0.6  # Discounted

    @pytest.mark.asyncio
    async def test_empty_output(self):
        captioner = MockCaptioner(caption="", confidence=0.5)
        lin = VlmChartLinearizer(captioner)

        result = await lin.linearize(b"img")
        assert result.table_text == ""

    @pytest.mark.asyncio
    async def test_custom_prompt(self):
        calls = []

        class TrackingCaptioner:
            async def caption(self, image, *, prompt=None, config=None):
                calls.append(prompt)
                return CaptionResult(caption="result", confidence=0.8)

        lin = VlmChartLinearizer(TrackingCaptioner(), prompt="Custom prompt")
        await lin.linearize(b"img")
        assert calls[0] == "Custom prompt"

    def test_engine_name(self):
        lin = VlmChartLinearizer(MockCaptioner())
        assert lin.engine_name == "vlm_chart"

    def test_default_prompt_exists(self):
        assert "chart" in VlmChartLinearizer.DEFAULT_PROMPT.lower()


# ---------------------------------------------------------------------------
# create_chart_linearizer factory
# ---------------------------------------------------------------------------


class TestCreateChartLinearizer:
    """Tests for the factory function."""

    def test_with_captioner(self):
        lin = create_chart_linearizer(captioner=MockCaptioner())
        assert isinstance(lin, VlmChartLinearizer)

    def test_without_captioner(self):
        lin = create_chart_linearizer()
        assert lin is None

    def test_deplot_engine_with_captioner(self):
        """Even 'deplot' engine falls back to VLM if captioner provided."""
        lin = create_chart_linearizer(engine="deplot", captioner=MockCaptioner())
        assert isinstance(lin, VlmChartLinearizer)


# ---------------------------------------------------------------------------
# ChartResult structure
# ---------------------------------------------------------------------------


class TestChartResult:
    """Tests for ChartResult dataclass."""

    def test_defaults(self):
        r = ChartResult()
        assert r.table_text == ""
        assert r.chart_type == ""
        assert r.confidence == 0.0
        assert r.description == ""

    def test_full_construction(self):
        r = ChartResult(
            table_text="| A | B |",
            chart_type="bar",
            confidence=0.85,
            description="A bar chart",
        )
        assert r.chart_type == "bar"
