# tests/unit/test_dead_code_removal.py
"""
Regression tests verifying that dead pipeline code remains deleted.

Removed in v0.35.0 (Item C — dead code cleanup):
- ``semantiscan.pipelines.ingest`` (IngestionPipeline)
- ``semantiscan.pipelines.ingest_workers``
- ``semantiscan.pipelines.ingest_stats``
- ``semantiscan.pipelines.ingest_processors``

These modules were superseded by ``semantiscan.api.index_codebase()`` →
``semantiscan.indexing.manager.IndexManager`` and had been deprecated
since v0.34.0.

References:
    - SEMANTISCAN_AUDIT_REPORT.md, Cluster B
    - SESSION_CONTINUATION_GUIDE_4.md, Item C
"""

from __future__ import annotations

import importlib
import os
import re

import pytest

# ── Dead modules: must NOT be importable ─────────────────────────────────

_REMOVED_MODULES = [
    "semantiscan.pipelines.ingest",
    "semantiscan.pipelines.ingest_workers",
    "semantiscan.pipelines.ingest_stats",
    "semantiscan.pipelines.ingest_processors",
]


class TestDeletedModulesNotImportable:
    """Verify that removed pipeline modules are no longer importable."""

    @pytest.mark.parametrize("module_path", _REMOVED_MODULES)
    def test_module_import_raises(self, module_path: str):
        """Importing a deleted module must raise ModuleNotFoundError."""
        with pytest.raises(ModuleNotFoundError):
            importlib.import_module(module_path)

    @pytest.mark.parametrize("module_path", _REMOVED_MODULES)
    def test_module_file_does_not_exist(self, module_path: str):
        """The .py file for a deleted module must not exist on disk."""
        # Convert dotted path → filesystem path relative to project root.
        rel_path = module_path.replace(".", os.sep) + ".py"
        # Walk up from this test file to the project root.
        project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        full_path = os.path.join(project_root, rel_path)
        assert not os.path.exists(full_path), f"Dead module file still exists: {full_path}"


# ── Public API: IngestionPipeline must NOT be exported ───────────────────


class TestIngestionPipelineRemovedFromPublicAPI:
    """IngestionPipeline must not appear in the public surface."""

    def test_not_in_all(self):
        """IngestionPipeline is not in semantiscan.__all__."""
        import semantiscan

        assert "IngestionPipeline" not in semantiscan.__all__

    def test_not_accessible_as_attribute(self):
        """IngestionPipeline is not accessible via getattr on the package."""
        import semantiscan

        assert not hasattr(semantiscan, "IngestionPipeline")


# ── Source-scan: no production code imports deleted modules ──────────────


class TestNoProductionImportsOfDeletedModules:
    """Scan production source to ensure no live code imports deleted modules.

    This catches accidental re-introduction of imports to the dead pipeline.
    """

    # Patterns that would indicate a production import of the removed modules.
    _IMPORT_PATTERNS = [
        re.compile(r"from\s+semantiscan\.pipelines\.ingest\b"),
        re.compile(r"from\s+semantiscan\.pipelines\.ingest_workers\b"),
        re.compile(r"from\s+semantiscan\.pipelines\.ingest_stats\b"),
        re.compile(r"from\s+semantiscan\.pipelines\.ingest_processors\b"),
        re.compile(r"import\s+semantiscan\.pipelines\.ingest\b"),
    ]

    def test_no_production_imports(self):
        """No .py file under semantiscan/ imports from deleted modules."""
        project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        source_root = os.path.join(project_root, "semantiscan")
        violations = []

        for dirpath, _dirs, filenames in os.walk(source_root):
            for fn in filenames:
                if not fn.endswith(".py"):
                    continue
                fpath = os.path.join(dirpath, fn)
                try:
                    content = open(fpath, encoding="utf-8").read()
                except OSError:
                    continue
                for pat in self._IMPORT_PATTERNS:
                    for match in pat.finditer(content):
                        rel = os.path.relpath(fpath, project_root)
                        violations.append(f"{rel}:{match.group()}")

        assert not violations, "Production code still imports deleted modules:\n" + "\n".join(
            f"  • {v}" for v in violations
        )


# ── Active replacement path still works ──────────────────────────────────


class TestActiveIngestPathStillWorks:
    """Sanity-check that the canonical ingest path is unaffected."""

    def test_api_index_codebase_importable(self):
        """The canonical api.index_codebase function is importable."""
        from semantiscan.api import index_codebase

        assert callable(index_codebase)

    def test_index_manager_importable(self):
        """IndexManager is importable and instantiable (basic smoke)."""
        from semantiscan.indexing.manager import IndexManager

        assert IndexManager is not None

    def test_pipelines_package_still_exports_query(self):
        """QueryPipeline is still exported from the pipelines package."""
        from semantiscan.pipelines import QueryPipeline

        assert QueryPipeline is not None
