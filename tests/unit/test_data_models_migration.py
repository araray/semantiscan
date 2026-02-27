# tests/unit/test_data_models_migration.py
"""
Verify the ``data_models.py`` migration (IP-AUDIT-0024).

Ensures:
- Canonical imports work (``models.chunks.Chunk``, ``models.queries.RetrievedChunk``)
- Backward-compat shim emits ``DeprecationWarning``
- Class identity is preserved across import paths
- No source files (excluding tests) still import from the deprecated path
- ``__init__.py`` re-exports use canonical locations

References:
    - SEMANTISCAN_AUDIT_REPORT.md, IP-AUDIT-0024
"""

from __future__ import annotations

import importlib
import pathlib
import warnings

import pytest


class TestCanonicalImports:
    """Verify canonical import paths work."""

    def test_chunk_from_models_chunks(self):
        """Chunk is importable from models.chunks."""
        from semantiscan.models.chunks import Chunk

        c = Chunk(id="test:1:5", content="x = 1", metadata={"lang": "python"})
        assert c.id == "test:1:5"
        assert c.content == "x = 1"
        assert c.metadata["lang"] == "python"

    def test_retrieved_chunk_from_models_queries(self):
        """RetrievedChunk is importable from models.queries."""
        from semantiscan.models.queries import RetrievedChunk

        rc = RetrievedChunk(
            content="def foo(): pass",
            file_path="foo.py",
            start_line=10,
            end_line=10,
            score=0.95,
        )
        assert rc.file_path == "foo.py"
        assert rc.score == 0.95

    def test_retrieved_chunk_to_context_string(self):
        """RetrievedChunk.to_context_string() works from canonical location."""
        from semantiscan.models.queries import RetrievedChunk

        rc = RetrievedChunk(
            content="return True",
            file_path="auth.py",
            start_line=10,
            end_line=15,
            score=0.9,
        )
        ctx = rc.to_context_string()
        assert "[Source: auth.py:10-15, relevance: 0.90]" in ctx
        assert "return True" in ctx


class TestDeprecationShim:
    """Verify backward-compat shim works and warns."""

    def test_shim_emits_deprecation_warning(self):
        """Importing from data_models emits DeprecationWarning."""
        import sys

        # Use sys.modules for reload to avoid dependence on parent
        # module attribute — which can be lost when earlier tests
        # mock/patch the semantiscan package (test-order sensitivity).
        import semantiscan.data_models  # noqa: F401 — ensure loaded

        dm_module = sys.modules["semantiscan.data_models"]
        importlib.reload(dm_module)

        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            importlib.reload(dm_module)
            dep_warnings = [x for x in w if issubclass(x.category, DeprecationWarning)]
            assert len(dep_warnings) >= 1
            assert "deprecated since v0.34.0" in str(dep_warnings[0].message)

    def test_shim_exports_chunk(self):
        """Chunk is accessible via the shim."""
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            from semantiscan.data_models import Chunk

        assert Chunk is not None
        c = Chunk(id="x", content="y")
        assert c.id == "x"

    def test_shim_exports_retrieved_chunk(self):
        """RetrievedChunk is accessible via the shim."""
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            from semantiscan.data_models import RetrievedChunk

        rc = RetrievedChunk(content="z", file_path="z.py")
        assert rc.file_path == "z.py"


class TestClassIdentity:
    """Verify same class across all import paths."""

    def test_chunk_identity(self):
        """Chunk from models.chunks == data_models == models == __init__."""
        from semantiscan.models.chunks import Chunk as Canonical

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            from semantiscan.data_models import Chunk as Shim

        from semantiscan.models import Chunk as PkgExport

        assert Canonical is Shim
        assert Canonical is PkgExport

    def test_retrieved_chunk_identity(self):
        """RetrievedChunk identity consistent across paths."""
        from semantiscan.models.queries import RetrievedChunk as Canonical

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            from semantiscan.data_models import RetrievedChunk as Shim

        from semantiscan.models import RetrievedChunk as PkgExport

        assert Canonical is Shim
        assert Canonical is PkgExport


class TestSourceImportsMigrated:
    """Verify no source files still import from deprecated path."""

    def test_no_source_imports_from_data_models(self):
        """No file under semantiscan/ (excluding data_models.py itself)
        imports from semantiscan.data_models."""
        root = pathlib.Path(__file__).resolve().parents[2] / "semantiscan"
        violations = []

        for py_file in root.rglob("*.py"):
            if py_file.name == "data_models.py":
                continue
            if "__pycache__" in str(py_file):
                continue
            text = py_file.read_text()
            if "from semantiscan.data_models import" in text:
                violations.append(str(py_file.relative_to(root)))

        assert violations == [], (
            f"Source files still importing from deprecated data_models: {violations}"
        )


class TestModelsPackageExports:
    """Verify models package __all__ is correct."""

    def test_chunk_in_models_all(self):
        import semantiscan.models as m

        assert "Chunk" in m.__all__

    def test_retrieved_chunk_in_models_all(self):
        import semantiscan.models as m

        assert "RetrievedChunk" in m.__all__
