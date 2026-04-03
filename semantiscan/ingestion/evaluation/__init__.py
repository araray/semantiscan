# semantiscan/ingestion/evaluation/__init__.py
"""
Rich Document Ingestion — Evaluation & Quality Assurance.

Provides three evaluation dimensions for the ingestion pipeline:

1. **Extraction Fidelity** (:mod:`extraction_fidelity`):
   Measures accuracy of text extraction, block-type classification,
   and metadata completeness against golden fixtures.

2. **Chunk Quality** (:mod:`chunk_quality_ingest`):
   Ingestion-specific chunk quality: structural coherence (no mid-table
   or mid-equation splits), size compliance, heading-path correctness,
   and multimodal asset preservation.

3. **Evaluation Runner** (:mod:`evaluation_runner`):
   Unified runner that composes extraction fidelity and chunk quality
   assessments into a single pass/fail gate.

References:
    - SEMANTISCAN_RICH_DOCUMENT_INGESTOR_SPEC.md §20 (Evaluation & QA)

.. versionadded:: 0.40.0
"""

from .chunk_quality_ingest import (
    ChunkStructuralResult,
    assess_chunk_structural_quality,
    assess_equation_preservation,
    assess_size_compliance,
    assess_table_preservation,
)
from .evaluation_runner import (
    IngestionEvaluationConfig,
    IngestionEvaluationReport,
    IngestionEvaluationRunner,
)
from .extraction_fidelity import (
    BlockTypeAccuracyResult,
    ExtractionFidelityResult,
    MetadataCompletenessResult,
    TextAccuracyResult,
    assess_block_type_accuracy,
    assess_extraction_fidelity,
    assess_metadata_completeness,
    assess_text_accuracy,
)

__all__ = [
    # Extraction fidelity
    "TextAccuracyResult",
    "BlockTypeAccuracyResult",
    "MetadataCompletenessResult",
    "ExtractionFidelityResult",
    "assess_text_accuracy",
    "assess_block_type_accuracy",
    "assess_metadata_completeness",
    "assess_extraction_fidelity",
    # Chunk quality (ingestion-specific)
    "ChunkStructuralResult",
    "assess_chunk_structural_quality",
    "assess_equation_preservation",
    "assess_table_preservation",
    "assess_size_compliance",
    # Runner
    "IngestionEvaluationConfig",
    "IngestionEvaluationReport",
    "IngestionEvaluationRunner",
]
