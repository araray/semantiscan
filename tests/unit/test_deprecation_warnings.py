# tests/unit/test_deprecation_warnings.py
"""
Tests for deprecation warnings on legacy pipeline classes.

Verifies that DeprecationWarning is emitted when QueryPipeline is
instantiated, directing users to the api.ask() / api.retrieve() API.

.. note::
   IngestionPipeline and ingest_workers tests were removed in v0.35.0
   when the dead pipeline code was deleted (Item C dead-code cleanup).
   See ``tests/unit/test_dead_code_removal.py`` for verification that
   deleted modules are no longer importable.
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

    def test_query_pipeline_none_llmcore_still_raises(self):
        """None llmcore raises TypeError *before* deprecation."""
        from semantiscan.pipelines.query import QueryPipeline

        with pytest.raises(TypeError, match="cannot be None"):
            QueryPipeline(config={}, llmcore_instance=None)


class TestLazyChromaDBImport:
    """Verify that pipelines package imports without chromadb installed."""

    def test_pipelines_package_importable(self):
        """Top-level pipelines import succeeds regardless of chromadb."""
        from semantiscan.pipelines import QueryPipeline

        assert QueryPipeline is not None
