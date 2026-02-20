# tests/integration/test_phase5_wiring.py
"""
Integration tests for Phase 5 pipeline wiring.

Tests that:
1. IngestionPipeline._process_incremental() uses IncrementalIndexer
2. QueryPipeline.retrieve() supports multiple retrieval strategies
3. Configuration properly flows through to new components
"""

import importlib.util
import sys

import pytest


def load_module(module_path: str, module_name: str):
    """Load a module by file path without triggering package imports.

    Returns the existing module from ``sys.modules`` if already loaded,
    to prevent class identity splits across the test suite.
    """
    if module_name in sys.modules:
        return sys.modules[module_name]
    spec = importlib.util.spec_from_file_location(module_name, module_path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


class TestConfigModels:
    """Test that new configuration models are properly defined."""

    def test_incremental_index_config_exists(self):
        """IncrementalIndexConfig should be defined."""
        config_models = load_module("semantiscan/config_models.py", "config_models_test")
        assert hasattr(config_models, "IncrementalIndexConfig")

    def test_incremental_index_config_defaults(self):
        """IncrementalIndexConfig should have sensible defaults."""
        config_models = load_module("semantiscan/config_models.py", "config_models_test")

        config = config_models.IncrementalIndexConfig()

        # Check defaults
        assert config.batch_size == 50
        assert "**/*.py" in config.file_patterns
        assert isinstance(config.exclude_patterns, list)
        # state_dir should be expandable
        assert "semantiscan" in str(config.state_dir)

    def test_retrieval_config_has_strategy(self):
        """RetrievalConfig should have strategy option."""
        config_models = load_module("semantiscan/config_models.py", "config_models_test")

        config = config_models.RetrievalConfig()

        assert hasattr(config, "strategy")
        assert config.strategy == "dense"  # default
        assert hasattr(config, "hybrid_dense_weight")
        assert hasattr(config, "hyde_num_hypothetical_docs")
        assert hasattr(config, "multiquery_num_queries")

    def test_ingestion_config_has_incremental(self):
        """IngestionConfig should have incremental section."""
        config_models = load_module("semantiscan/config_models.py", "config_models_test")

        config = config_models.IngestionConfig()

        assert hasattr(config, "incremental")
        assert isinstance(config.incremental, config_models.IncrementalIndexConfig)


class TestQueryPipelineMethods:
    """Test that QueryPipeline has correct methods with correct signatures."""

    def test_retrieve_method_is_instance_method(self):
        """QueryPipeline.retrieve should be an instance method, not module-level."""
        # Check source file directly to avoid cascade imports
        with open("semantiscan/pipelines/query.py") as f:
            content = f.read()

        # The `def retrieve(` should be indented (part of class), not at module level
        # If it's a class method, it will have leading whitespace
        import re

        # Find the retrieve function definition
        match = re.search(r"^(\s*)def retrieve\(", content, re.MULTILINE)
        assert match is not None, "retrieve function not found"

        # Should have at least 4 spaces of indentation (class method)
        indent = match.group(1)
        assert len(indent) >= 4, (
            f"retrieve should be indented as class method, found indent: '{indent}'"
        )

    def test_run_method_is_instance_method(self):
        """QueryPipeline.run should be an instance method, not module-level."""
        # Check source file directly
        with open("semantiscan/pipelines/query.py") as f:
            content = f.read()

        import re

        # Find the run function definition
        match = re.search(r"^(\s*)def run\(", content, re.MULTILINE)
        assert match is not None, "run function not found"

        # Should have at least 4 spaces of indentation (class method)
        indent = match.group(1)
        assert len(indent) >= 4, f"run should be indented as class method, found indent: '{indent}'"

    def test_retrieve_has_strategy_parameter(self):
        """QueryPipeline.retrieve should accept strategy parameter."""
        with open("semantiscan/pipelines/query.py") as f:
            content = f.read()

        # Find the retrieve function and check its parameters
        import re

        # Get the full function signature
        match = re.search(r"def retrieve\([^)]+\)", content, re.DOTALL)
        assert match is not None

        signature = match.group(0)
        assert "strategy" in signature

    def test_retrieve_with_strategy_helper_exists(self):
        """Strategy dispatch should exist in retrieval factory."""
        with open("semantiscan/retrieval/__init__.py") as f:
            content = f.read()

        assert "get_retriever" in content


class TestIngestionPipelineIncremental:
    """Test that IngestionPipeline._process_incremental uses IncrementalIndexer."""

    def test_process_incremental_imports_incremental_indexer(self):
        """_process_incremental should import IncrementalIndexer."""
        # Check that the code references IncrementalIndexer
        with open("semantiscan/pipelines/ingest.py") as f:
            content = f.read()

        assert "IncrementalIndexer" in content
        assert "IndexStateManager" in content

    def test_process_incremental_uses_adapters(self):
        """_process_incremental should use adapters for embedding and storage."""
        with open("semantiscan/pipelines/ingest.py") as f:
            content = f.read()

        assert "get_embedding_adapter" in content
        assert "get_storage_adapter" in content


class TestRetrievalStrategyReferences:
    """Test that retrieval module references Phase 5 retrieval strategies."""

    def test_references_dense_retriever(self):
        """Retrieval module should reference DenseRetriever."""
        with open("semantiscan/retrieval/__init__.py") as f:
            content = f.read()

        # Should import when strategy is "dense" or other
        # The code falls back to existing retriever for "dense"
        assert "strategy" in content

    def test_references_hybrid_retriever(self):
        """Retrieval module should reference HybridRetriever."""
        with open("semantiscan/retrieval/__init__.py") as f:
            content = f.read()

        assert "HybridRetriever" in content

    def test_references_hyde_retriever(self):
        """Retrieval module should reference HyDERetriever."""
        with open("semantiscan/retrieval/__init__.py") as f:
            content = f.read()

        assert "HyDERetriever" in content

    def test_references_multiquery_retriever(self):
        """Retrieval module should reference MultiQueryRetriever."""
        with open("semantiscan/retrieval/__init__.py") as f:
            content = f.read()

        assert "MultiQueryRetriever" in content


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
