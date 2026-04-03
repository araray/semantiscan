# semantiscan/ingestion/evaluation/evaluation_runner.py
"""
Unified ingestion evaluation runner with pass/fail gate.

Composes extraction fidelity and chunk structural quality assessments
into a single evaluation pipeline.  Supports running against golden
fixture files (JSON format) for automated regression testing.

The runner produces an :class:`IngestionEvaluationReport` with a boolean
``passed`` property suitable for CI/CD integration.

Golden fixture JSON format::

    {
        "name": "scientific_pdf_basic",
        "format": "pdf",
        "expected_text": "The full expected text...",
        "expected_block_types": ["heading", "paragraph", "table", ...],
        "expected_metadata": {
            "title": "On the Origin of Species",
            "authors": ["Charles Darwin"],
            "language_primary": "en"
        },
        "chunks": [
            {
                "text": "chunk text...",
                "heading_path": "Chapter 1 > Introduction"
            }
        ],
        "thresholds": {
            "min_text_char_accuracy": 0.8,
            "min_word_f1": 0.7,
            "min_block_type_accuracy": 0.7,
            "min_metadata_completeness": 0.5,
            "min_chunk_quality": 0.5
        }
    }

References:
    - SEMANTISCAN_RICH_DOCUMENT_INGESTOR_SPEC.md §20 (Evaluation & QA)

.. versionadded:: 0.40.0
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .chunk_quality_ingest import (
    ChunkStructuralResult,
    assess_chunk_structural_quality,
)
from .extraction_fidelity import (
    ExtractionFidelityResult,
    assess_extraction_fidelity,
)

logger = logging.getLogger(__name__)

__all__ = [
    "IngestionEvaluationConfig",
    "IngestionEvaluationReport",
    "IngestionEvaluationRunner",
]


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


@dataclass
class IngestionEvaluationConfig:
    """Configuration for the ingestion evaluation runner.

    Attributes:
        run_extraction_fidelity: Whether to run extraction fidelity tests.
        run_chunk_quality: Whether to run chunk quality tests.
        min_text_char_accuracy: Minimum char accuracy to pass.
        min_word_f1: Minimum word F1 to pass.
        min_block_type_accuracy: Minimum block type accuracy to pass.
        min_metadata_completeness: Minimum metadata completeness to pass.
        min_chunk_quality: Minimum average chunk structural quality to pass.
        chunk_min_tokens: Minimum tokens per chunk for size compliance.
        chunk_max_tokens: Maximum tokens per chunk for size compliance.
        chunk_target_tokens: Target tokens per chunk.
    """

    run_extraction_fidelity: bool = True
    run_chunk_quality: bool = True
    min_text_char_accuracy: float = 0.8
    min_word_f1: float = 0.7
    min_block_type_accuracy: float = 0.7
    min_metadata_completeness: float = 0.5
    min_chunk_quality: float = 0.5
    chunk_min_tokens: int = 50
    chunk_max_tokens: int = 1000
    chunk_target_tokens: int = 500

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> IngestionEvaluationConfig:
        """Create config from a dictionary (e.g. from JSON thresholds).

        Unknown keys are silently ignored.

        Args:
            data: Configuration dictionary.

        Returns:
            Configuration instance.
        """
        known_fields = {f.name for f in cls.__dataclass_fields__.values()}
        filtered = {k: v for k, v in data.items() if k in known_fields}
        return cls(**filtered)


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------


@dataclass
class IngestionEvaluationReport:
    """Evaluation report with pass/fail gate.

    Attributes:
        fixture_name: Name of the golden fixture tested.
        extraction_fidelity: Extraction fidelity sub-result (if run).
        chunk_results: Per-chunk structural quality results.
        avg_chunk_quality: Average chunk structural quality score.
        stages_run: Number of evaluation stages executed.
        duration_ms: Total evaluation duration in milliseconds.
        issues: Aggregated issue messages from all stages.
    """

    fixture_name: str = ""
    extraction_fidelity: ExtractionFidelityResult | None = None
    chunk_results: list[ChunkStructuralResult] = field(default_factory=list)
    avg_chunk_quality: float = 0.0
    stages_run: int = 0
    duration_ms: float = 0.0
    issues: list[str] = field(default_factory=list)
    _config: IngestionEvaluationConfig = field(
        default_factory=IngestionEvaluationConfig,
        repr=False,
    )

    @property
    def passed(self) -> bool:
        """Boolean quality gate.

        Returns True if and only if all executed evaluation stages
        meet their configured thresholds.

        **Callers should check ``stages_run > 0``** to guard against
        vacuous passes (no stages executed).
        """
        if self.stages_run == 0:
            return True  # Vacuously true — caller should check stages_run

        cfg = self._config

        # Check extraction fidelity thresholds
        if self.extraction_fidelity is not None:
            ef = self.extraction_fidelity
            if ef.text_accuracy.char_accuracy < cfg.min_text_char_accuracy:
                return False
            if ef.text_accuracy.word_f1 < cfg.min_word_f1:
                return False
            if ef.block_type_accuracy.accuracy < cfg.min_block_type_accuracy:
                return False
            if ef.metadata_completeness.completeness < cfg.min_metadata_completeness:
                return False

        # Check chunk quality threshold
        if self.chunk_results:
            if self.avg_chunk_quality < cfg.min_chunk_quality:
                return False

        return True

    def summary(self) -> str:
        """Human-readable summary of the evaluation report.

        Returns:
            Multi-line summary string.
        """
        lines = [
            f"Ingestion Evaluation: {self.fixture_name}",
            f"  Stages run: {self.stages_run}",
            f"  Duration: {self.duration_ms:.1f} ms",
            f"  Result: {'PASSED' if self.passed else 'FAILED'}",
        ]

        if self.extraction_fidelity:
            ef = self.extraction_fidelity
            lines.append(f"  Text char accuracy: {ef.text_accuracy.char_accuracy:.3f}")
            lines.append(f"  Word F1: {ef.text_accuracy.word_f1:.3f}")
            lines.append(f"  Block type accuracy: {ef.block_type_accuracy.accuracy:.3f}")
            lines.append(
                f"  Metadata completeness: {ef.metadata_completeness.completeness:.3f}"
            )

        if self.chunk_results:
            lines.append(f"  Chunks assessed: {len(self.chunk_results)}")
            lines.append(f"  Avg chunk quality: {self.avg_chunk_quality:.3f}")

        if self.issues:
            lines.append(f"  Issues ({len(self.issues)}):")
            for issue in self.issues[:10]:
                lines.append(f"    - {issue}")
            if len(self.issues) > 10:
                lines.append(f"    ... and {len(self.issues) - 10} more")

        return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        """Serialize to dictionary."""
        result: dict[str, Any] = {
            "fixture_name": self.fixture_name,
            "passed": self.passed,
            "stages_run": self.stages_run,
            "duration_ms": round(self.duration_ms, 1),
            "avg_chunk_quality": round(self.avg_chunk_quality, 4),
            "issues": list(self.issues),
        }
        if self.extraction_fidelity:
            result["extraction_fidelity"] = self.extraction_fidelity.to_dict()
        if self.chunk_results:
            result["chunk_results"] = [cr.to_dict() for cr in self.chunk_results]
        return result


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------


class IngestionEvaluationRunner:
    """Unified ingestion evaluation runner.

    Runs extraction fidelity and chunk quality assessments against
    golden fixture data and produces a pass/fail report.

    Args:
        config: Evaluation configuration (thresholds, toggles).

    Example::

        runner = IngestionEvaluationRunner()
        report = runner.evaluate_fixture(fixture_data)
        if not report.passed:
            print(report.summary())
            sys.exit(1)
    """

    def __init__(
        self,
        config: IngestionEvaluationConfig | None = None,
    ) -> None:
        self.config = config or IngestionEvaluationConfig()

    def evaluate_fixture(
        self,
        fixture: dict[str, Any],
    ) -> IngestionEvaluationReport:
        """Evaluate extraction results against a golden fixture.

        The fixture dict must contain at minimum one of:
        - ``expected_text`` + (optionally) ``extracted_text``
        - ``chunks`` (list of chunk dicts with ``text`` keys)

        If ``extracted_text`` is not in the fixture, the runner skips
        extraction fidelity and only runs chunk quality.

        Args:
            fixture: Golden fixture dictionary.

        Returns:
            :class:`IngestionEvaluationReport` with pass/fail gate.
        """
        t0 = time.monotonic()

        # Override config thresholds from fixture if present
        cfg = self.config
        if "thresholds" in fixture:
            cfg = IngestionEvaluationConfig.from_dict(
                {**self.config.__dict__, **fixture["thresholds"]}
            )

        report = IngestionEvaluationReport(
            fixture_name=fixture.get("name", "unnamed"),
            _config=cfg,
        )

        # --- Extraction fidelity ---
        if cfg.run_extraction_fidelity and "expected_text" in fixture:
            extracted_text = fixture.get("extracted_text", "")
            expected_text = fixture.get("expected_text", "")

            ef_result = assess_extraction_fidelity(
                extracted_text=extracted_text,
                expected_text=expected_text,
                extracted_block_types=fixture.get("extracted_block_types"),
                expected_block_types=fixture.get("expected_block_types"),
                extracted_metadata=fixture.get("extracted_metadata"),
                expected_metadata=fixture.get("expected_metadata"),
            )
            report.extraction_fidelity = ef_result
            report.issues.extend(ef_result.issues)
            report.stages_run += 1

        # --- Chunk structural quality ---
        if cfg.run_chunk_quality and "chunks" in fixture:
            chunks = fixture["chunks"]
            chunk_results: list[ChunkStructuralResult] = []

            for chunk in chunks:
                text = chunk.get("text", "")
                heading_path = chunk.get("heading_path")
                cr = assess_chunk_structural_quality(
                    text,
                    heading_path=heading_path,
                    min_tokens=cfg.chunk_min_tokens,
                    max_tokens=cfg.chunk_max_tokens,
                    target_tokens=cfg.chunk_target_tokens,
                )
                chunk_results.append(cr)
                report.issues.extend(cr.issues)

            report.chunk_results = chunk_results
            if chunk_results:
                report.avg_chunk_quality = round(
                    sum(cr.overall for cr in chunk_results) / len(chunk_results),
                    4,
                )
            report.stages_run += 1

        report.duration_ms = round((time.monotonic() - t0) * 1000, 1)

        logger.info(
            "Ingestion evaluation '%s': %s (%.1f ms, %d stages)",
            report.fixture_name,
            "PASSED" if report.passed else "FAILED",
            report.duration_ms,
            report.stages_run,
        )

        return report

    def evaluate_fixture_file(
        self,
        path: str | Path,
    ) -> IngestionEvaluationReport:
        """Load and evaluate a golden fixture JSON file.

        Args:
            path: Path to the fixture JSON file.

        Returns:
            :class:`IngestionEvaluationReport`.

        Raises:
            FileNotFoundError: If the fixture file doesn't exist.
            json.JSONDecodeError: If the file isn't valid JSON.
        """
        fixture_path = Path(path)
        with open(fixture_path, "r", encoding="utf-8") as f:
            fixture = json.load(f)

        if "name" not in fixture:
            fixture["name"] = fixture_path.stem

        return self.evaluate_fixture(fixture)

    def evaluate_multiple(
        self,
        fixtures: list[dict[str, Any]],
    ) -> list[IngestionEvaluationReport]:
        """Evaluate multiple fixtures and return all reports.

        Args:
            fixtures: List of golden fixture dictionaries.

        Returns:
            List of reports, one per fixture.
        """
        return [self.evaluate_fixture(f) for f in fixtures]

    def all_passed(
        self,
        reports: list[IngestionEvaluationReport],
    ) -> bool:
        """Check if all reports passed.

        Args:
            reports: List of evaluation reports.

        Returns:
            True if all reports passed and at least one had stages.
        """
        if not reports:
            return False
        total_stages = sum(r.stages_run for r in reports)
        if total_stages == 0:
            return False
        return all(r.passed for r in reports)
