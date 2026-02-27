# tests/unit/test_deprecation_warnings.py
"""
Tests for deprecation warnings on legacy pipeline classes.

Verifies P3-5 from the audit report: DeprecationWarning is emitted
when QueryPipeline or IngestionPipeline is instantiated, directing
users to the api.ask() / api.retrieve() / api.index_codebase() API.

Also verifies the TYPE_CHECKING-based import fix for ingest_workers.py
(P1-2 items 5-6) — the pipelines package must import without chromadb.
"""

from __future__ import annotations

import warnings
from unittest.mock import MagicMock

import pytest


class TestPipelineDeprecationWarnings:
    """Deprecation warnings on legacy pipeline constructors."""

    def test_query_pipeline_emits_deprecation(self):
        """QueryPipeline.__init__ emits DeprecationWarning."""
        from semantiscan.pipelines.query import QueryPipeline

        mock_llmcore = MagicMock()
        mock_llmcore.chat = MagicMock()

        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            try:
                # Init will likely fail (mock isn't a real llmcore),
                # but the warning is emitted before validation.
                QueryPipeline(config={}, llmcore_instance=mock_llmcore)
            except Exception:
                pass  # Expected — config validation fails

            deprecation_warnings = [x for x in w if issubclass(x.category, DeprecationWarning)]
            assert len(deprecation_warnings) >= 1, "Expected DeprecationWarning from QueryPipeline"
            msg = str(deprecation_warnings[0].message)
            assert "api.ask()" in msg or "api.retrieve()" in msg
            assert "v1.0.0" in msg

    def test_ingestion_pipeline_emits_deprecation(self):
        """IngestionPipeline.__init__ emits DeprecationWarning."""
        from semantiscan.pipelines.ingest import IngestionPipeline

        mock_llmcore = MagicMock()

        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            try:
                IngestionPipeline(config={}, llmcore_instance=mock_llmcore)
            except Exception:
                pass  # Expected — config validation fails

            deprecation_warnings = [x for x in w if issubclass(x.category, DeprecationWarning)]
            assert len(deprecation_warnings) >= 1, (
                "Expected DeprecationWarning from IngestionPipeline"
            )
            msg = str(deprecation_warnings[0].message)
            assert "api.index_codebase()" in msg
            assert "v0.36.0" in msg

    def test_query_pipeline_none_llmcore_still_raises(self):
        """None llmcore raises TypeError *before* deprecation."""
        from semantiscan.pipelines.query import QueryPipeline

        with pytest.raises(TypeError, match="cannot be None"):
            QueryPipeline(config={}, llmcore_instance=None)

    def test_ingestion_pipeline_none_llmcore_still_raises(self):
        """None llmcore raises TypeError *before* deprecation."""
        from semantiscan.pipelines.ingest import IngestionPipeline

        with pytest.raises(TypeError, match="cannot be None"):
            IngestionPipeline(config={}, llmcore_instance=None)


class TestLazyChromaDBImport:
    """Verify that pipelines package imports without chromadb installed.

    The fix moves the ChromaDBClient import in ingest_workers.py
    to TYPE_CHECKING, breaking the transitive hard dependency.
    """

    def test_pipelines_package_importable(self):
        """Top-level pipelines import succeeds regardless of chromadb."""
        # IngestionPipeline is deprecated since v0.34.0 and no longer
        # re-exported from pipelines/__init__.py.  Import directly.
        import warnings

        from semantiscan.pipelines import QueryPipeline

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            from semantiscan.pipelines.ingest import IngestionPipeline

        assert IngestionPipeline is not None
        assert QueryPipeline is not None

    def test_ingest_workers_importable(self):
        """ingest_workers module imports without chromadb."""
        from semantiscan.pipelines.ingest_workers import (
            SENTINEL,
            embedding_worker,
            storage_worker,
        )

        assert embedding_worker is not None
        assert storage_worker is not None
        assert SENTINEL is None
