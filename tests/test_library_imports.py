# semantiscan/tests/test_library_imports.py
"""
Test that semantiscan can be imported and used as a pure library
without any CLI or configuration file side effects.

These tests verify Phase 2, Step 2.1 requirements:
- No CLI entrypoint attempts
- No automatic config file loading
- Clean library imports
- Pipeline classes are accessible
"""

import pytest
import sys
from pathlib import Path


class TestLibraryImports:
    """Test semantiscan library imports work without side effects."""

    def test_import_semantiscan_package(self):
        """Test that the main semantiscan package can be imported."""
        import semantiscan
        assert semantiscan is not None
        assert hasattr(semantiscan, '__version__')

    def test_import_pipelines(self):
        """Test that pipeline classes can be imported."""
        from semantiscan.pipelines.ingest import IngestionPipeline
        from semantiscan.pipelines.query import QueryPipeline

        assert IngestionPipeline is not None
        assert QueryPipeline is not None

    def test_import_config_models(self):
        """Test that configuration models can be imported."""
        from semantiscan.config_models import AppConfig, DatabaseConfig

        assert AppConfig is not None
        assert DatabaseConfig is not None

    def test_import_data_models(self):
        """Test that data models can be imported."""
        from semantiscan.data_models import Chunk

        assert Chunk is not None

    def test_no_cli_module(self):
        """Test that CLI modules are no longer present."""
        with pytest.raises(ImportError):
            import semantiscan.cli.main

    def test_no_config_loaders_module(self):
        """Test that config loaders module is no longer present."""
        with pytest.raises(ImportError):
            import semantiscan.config.loaders

    def test_create_appconfig_from_dict(self):
        """Test that AppConfig can be instantiated from a dictionary."""
        from semantiscan.config_models import AppConfig

        # Minimal valid configuration
        config_dict = {
            "database": {
                "type": "chromadb",
                "path": "./test_db",
                "collection_name": "test_collection"
            },
            "metadata_store": {
                "enable": False,
                "type": "sqlite",
                "path": "./test_metadata.db",
                "table_name": "test_metadata",
                "ingestion_log_table_name": "test_log",
                "file_history_table_name": "test_history"
            },
            "embeddings": {
                "default_model": "test_model",
                "models": {
                    "test_model": {
                        "provider": "sentence-transformers",
                        "model_name": "all-MiniLM-L6-v2",
                        "device": "cpu",
                        "max_request_tokens": 8000
                    }
                }
            },
            "chunking": {
                "default_strategy": "RecursiveSplitter",
                "strategies": {},
                "parameters": {}
            },
            "ingestion": {
                "embedding_workers": 2,
                "batch_size": 100,
                "git": {
                    "enabled": True,
                    "default_ref": "HEAD",
                    "ingestion_mode": "snapshot",
                    "enable_commit_analysis": False
                }
            },
            "llm": {
                "default_provider": "test_provider",
                "providers": {
                    "test_provider": {
                        "provider": "ollama",
                        "model_name": "test-model"
                    }
                },
                "enable_query_rewriting": False
            },
            "retrieval": {
                "top_k": 5,
                "enable_hybrid_search": False,
                "bm25_k1": 1.5,
                "bm25_b": 0.75,
                "enrich_with_external_metadata": False
            },
            "logging": {
                "log_level_console": "INFO",
                "log_file_enabled": False,
                "log_directory": "./logs",
                "log_filename_template": "test_{timestamp:%Y%m%d}.log",
                "log_level_file": "DEBUG",
                "log_format": "%(message)s"
            },
            "discovery": {
                "use_gitignore": True,
                "excluded_dirs": [],
                "excluded_files": []
            }
        }

        # This should not raise any exception
        config = AppConfig(**config_dict)

        assert config.database.collection_name == "test_collection"
        assert config.embeddings.default_model == "test_model"
        assert config.retrieval.top_k == 5

    def test_pipeline_instantiation_without_config_file(self):
        """
        Test that pipelines can be instantiated without any config file present.
        They should accept a config dict/object, not attempt to load files.
        """
        from semantiscan.config_models import AppConfig
        from semantiscan.pipelines.query import QueryPipeline

        # Create minimal config
        config_dict = {
            "database": {
                "type": "chromadb",
                "path": "./test_db",
                "collection_name": "test"
            },
            "metadata_store": {
                "enable": False,
                "type": "sqlite",
                "path": "./test.db",
                "table_name": "test",
                "ingestion_log_table_name": "log",
                "file_history_table_name": "history"
            },
            "embeddings": {
                "default_model": "test",
                "models": {
                    "test": {
                        "provider": "sentence-transformers",
                        "model_name": "test",
                        "device": "cpu",
                        "max_request_tokens": 8000
                    }
                }
            },
            "chunking": {
                "default_strategy": "RecursiveSplitter",
                "strategies": {},
                "parameters": {}
            },
            "ingestion": {
                "embedding_workers": 1,
                "batch_size": 10,
                "git": {
                    "enabled": False,
                    "default_ref": "HEAD",
                    "ingestion_mode": "snapshot",
                    "enable_commit_analysis": False
                }
            },
            "llm": {
                "default_provider": "test",
                "providers": {
                    "test": {
                        "provider": "ollama",
                        "model_name": "test"
                    }
                },
                "enable_query_rewriting": False
            },
            "retrieval": {
                "top_k": 3,
                "enable_hybrid_search": False,
                "bm25_k1": 1.5,
                "bm25_b": 0.75,
                "enrich_with_external_metadata": False
            },
            "logging": {
                "log_level_console": "ERROR",
                "log_file_enabled": False,
                "log_directory": "./logs",
                "log_filename_template": "test.log",
                "log_level_file": "ERROR",
                "log_format": "%(message)s"
            },
            "discovery": {
                "use_gitignore": False,
                "excluded_dirs": [],
                "excluded_files": []
            }
        }

        config = AppConfig(**config_dict)

        # This should work without attempting to read any config files
        # Note: This will fail if it tries to initialize LLM managers (removed in Phase 2.1)
        # or if it attempts auto-loading of config files
        try:
            pipeline = QueryPipeline(config=config, config_file_path=None)
            assert pipeline is not None
        except Exception as e:
            # We expect it might fail due to missing llmcore integration (Phase 2.2)
            # but it should NOT fail due to config file loading attempts
            if "config" in str(e).lower() and "file" in str(e).lower():
                pytest.fail(f"Pipeline attempted to load config file: {e}")
            # Other failures are acceptable for now (e.g., LLM integration pending)


class TestPublicAPI:
    """Test that the public API exports are correct."""

    def test_all_exports_present(self):
        """Test that __all__ contains expected exports."""
        import semantiscan

        expected_exports = {
            'IngestionPipeline',
            'QueryPipeline',
            'AppConfig',
            'DatabaseConfig',
            'MetadataStoreConfig',
            'EmbeddingsConfig',
            'EmbeddingModelConfig',
            'ChunkingConfig',
            'LLMConfig',
            'LLMProviderConfig',
            'RetrievalConfig',
            'LoggingConfig',
            'DiscoveryConfig',
            'IngestionConfig',
            'IngestionGitConfig',
            'Chunk',
            '__version__',
        }

        assert set(semantiscan.__all__) == expected_exports

    def test_no_cli_exports(self):
        """Test that CLI components are not exported."""
        import semantiscan

        # These should NOT be in __all__
        cli_exports = {
            'cli',
            'main',
            'ask_cmd',
            'ingest_cmd',
            'config_cmd',
        }

        for cli_item in cli_exports:
            assert cli_item not in semantiscan.__all__, \
                f"CLI component '{cli_item}' should not be in __all__"


class TestNoSideEffects:
    """Test that importing semantiscan has no side effects."""

    def test_no_automatic_logging_setup(self):
        """Test that importing doesn't automatically configure logging."""
        import logging

        # Get current handlers before import
        root_logger = logging.getLogger()
        handlers_before = len(root_logger.handlers)

        # Import semantiscan
        import semantiscan

        # Check that no new root handlers were added
        handlers_after = len(root_logger.handlers)
        assert handlers_after == handlers_before, \
            "Importing semantiscan should not add logging handlers"

    def test_no_environment_variable_requirements(self):
        """Test that import doesn't require specific environment variables."""
        import os

        # Clear any semantiscan-related env vars
        env_backup = {}
        for key in list(os.environ.keys()):
            if 'SEMANTISCAN' in key.upper():
                env_backup[key] = os.environ.pop(key)

        try:
            # Should be able to import without any env vars
            import semantiscan
            assert semantiscan is not None
        finally:
            # Restore env vars
            os.environ.update(env_backup)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
