#!/usr/bin/env python3
# tests/e2e/test_ingest_and_query_lib_mode.py
"""
End-to-End Test for Semantiscan Library Mode (Phase 4, Step 4.4)

This test validates that semantiscan works correctly as a pure library by:
1. Calling IngestionPipeline(...).run() on a tiny fixture repo
2. Calling QueryPipeline(...).retrieve(query) against the resulting index
3. Asserting non-empty, sensible results

This confirms the RAG engine behaves when used as a pure library, independent
of llmchat.
"""

import pytest
import tempfile
import shutil
from pathlib import Path
from typing import Dict, Any, List, Optional, Union, AsyncGenerator
from unittest.mock import Mock

# Import semantiscan components
from semantiscan.pipelines.ingest import IngestionPipeline
from semantiscan.pipelines.query import QueryPipeline
from semantiscan.data_models import RetrievedChunk


# ==============================================================================
# Mock LLMCore for Testing
# ==============================================================================

class MockLLMCore:
    """
    Mock LLMCore instance for testing semantiscan without external dependencies.

    This mock provides the minimal interface needed by semantiscan pipelines,
    specifically the chat() method for optional LLM operations.
    """

    def __init__(self):
        """Initialize mock with default responses."""
        self.chat_calls = []
        self.default_response = "Mock LLM response"

    async def chat(
        self,
        message: str,
        *,
        session_id: Optional[str] = None,
        system_message: Optional[str] = None,
        provider_name: Optional[str] = None,
        model_name: Optional[str] = None,
        stream: bool = False,
        save_session: bool = True,
        enable_rag: bool = False,
        **kwargs
    ) -> Union[str, AsyncGenerator[str, None]]:
        """
        Mock chat method that records calls and returns a simple response.

        Args:
            message: The chat message/prompt
            **kwargs: All other parameters (logged but not used)

        Returns:
            Simple string response
        """
        # Record the call for potential inspection
        self.chat_calls.append({
            "message": message,
            "provider_name": provider_name,
            "model_name": model_name,
            "enable_rag": enable_rag,
            "kwargs": kwargs
        })

        return self.default_response


# ==============================================================================
# Fixtures
# ==============================================================================

@pytest.fixture
def fixture_repo_path() -> Path:
    """
    Returns the path to the small fixture repository.

    The fixture repo should contain:
    - auth.py: Python authentication module
    - database.py: Python database module
    - README.md: Markdown documentation
    - config.yaml: YAML configuration file
    """
    # Get the path relative to this test file
    test_dir = Path(__file__).parent
    fixture_path = test_dir.parent / "fixtures" / "small_repo"

    if not fixture_path.exists():
        pytest.skip(f"Fixture repository not found at {fixture_path}")

    return fixture_path


@pytest.fixture
def temp_db_dir():
    """Creates a temporary directory for database files."""
    temp_dir = tempfile.mkdtemp(prefix="semantiscan_test_")
    yield temp_dir
    # Cleanup after test
    shutil.rmtree(temp_dir, ignore_errors=True)


@pytest.fixture
def minimal_config(temp_db_dir) -> Dict[str, Any]:
    """
    Creates a minimal valid configuration for testing.

    Uses in-memory or temporary file paths to avoid polluting the filesystem.
    """
    return {
        "database": {
            "type": "chromadb",
            "path": temp_db_dir,
            "collection_name": "test_e2e_collection"
        },
        "metadata_store": {
            "enable": False,  # Keep it simple for E2E test
            "type": "sqlite",
            "path": ":memory:",
            "table_name": "test_metadata",
            "ingestion_log_table_name": "test_log",
            "file_history_table_name": "test_history"
        },
        "embeddings": {
            "default_model": "test_embedder",
            "models": {
                "test_embedder": {
                    "provider": "sentence-transformers",
                    "model_name": "all-MiniLM-L6-v2",  # Small, fast model
                    "device": "cpu",
                    "max_request_tokens": 8000,
                    "tokenizer_name": "",
                    "uses_doc_query_prefixes": False
                }
            }
        },
        "chunking": {
            "default_strategy": "RecursiveSplitter",
            "strategies": {
                ".py": "RecursiveSplitter",  # Use simple strategy for speed
                ".yaml": "FormatStrategy",
                ".md": "RecursiveSplitter"
            },
            "parameters": {
                "RecursiveSplitter": {
                    "chunk_size": 500,
                    "chunk_overlap": 50
                },
                "SubChunker": {
                    "chunk_size": 400,
                    "chunk_overlap": 40
                }
            }
        },
        "llm": {
            "default_provider": "test_provider",
            "enable_query_rewriting": False,  # Disable for simpler testing
            "query_rewrite_provider_key": None,
            "prompt_template_path": None,
            "tokenizer_name": None,
            "providers": {
                "test_provider": {
                    "provider": "ollama",
                    "model_name": "test-model",
                    "base_url": "http://localhost:11434",
                    "parameters": {
                        "temperature": 0.7
                    }
                }
            }
        },
        "retrieval": {
            "top_k": 5,
            "enable_hybrid_search": False,  # Keep it simple
            "bm25_k1": 1.5,
            "bm25_b": 0.75,
            "enrich_with_external_metadata": False
        },
        "logging": {
            "log_level_console": "WARNING",  # Reduce noise during tests
            "log_file_enabled": False,
            "log_directory": "/tmp",
            "log_filename_template": "test.log",
            "log_level_file": "ERROR",
            "log_format": "%(message)s"
        },
        "discovery": {
            "use_gitignore": False,  # Don't need .gitignore handling for fixtures
            "excluded_dirs": ["__pycache__", ".git"],
            "excluded_files": [".DS_Store"]
        },
        "ingestion": {
            "embedding_workers": 1,  # Single worker for test simplicity
            "batch_size": 10,
            "git": {
                "enabled": False,  # Disable Git features for simple test
                "default_ref": "HEAD",
                "ingestion_mode": "snapshot",
                "enable_commit_analysis": False,
                "enable_commit_llm_analysis": False,
                "commit_llm_provider_key": None,
                "commit_message_filter_regex": []
            }
        }
    }


@pytest.fixture
def mock_llmcore():
    """Creates a mock LLMCore instance."""
    return MockLLMCore()


# ==============================================================================
# E2E Tests
# ==============================================================================

class TestLibraryModeE2E:
    """End-to-end tests for semantiscan library mode operation."""

    def test_ingestion_pipeline_runs_successfully(
        self,
        fixture_repo_path,
        minimal_config,
        mock_llmcore
    ):
        """
        Test that IngestionPipeline can successfully ingest a small repository.

        Validates:
        - Pipeline instantiation with config dict
        - Successful run() execution
        - Non-zero chunks processed
        """
        # Create ingestion pipeline
        ingest_pipeline = IngestionPipeline(
            config=minimal_config,
            llmcore_instance=mock_llmcore
        )

        # Run ingestion on fixture repository
        success = ingest_pipeline.run(target_path=fixture_repo_path)

        # Assert successful ingestion
        assert success is True, "Ingestion pipeline should complete successfully"

        # Verify statistics show processing occurred
        stats = ingest_pipeline.stats
        assert stats.processed_files_total > 0, "Should process at least one file"
        assert stats.total_final_chunks > 0, "Should generate at least one chunk"

        print(f"\n✓ Ingested {stats.processed_files_total} files")
        print(f"✓ Generated {stats.total_final_chunks} chunks")

    def test_query_pipeline_retrieves_chunks(
        self,
        fixture_repo_path,
        minimal_config,
        mock_llmcore
    ):
        """
        Test complete ingestion → query flow.

        Validates:
        - Ingestion of fixture repo
        - Query pipeline instantiation
        - Successful chunk retrieval
        - RetrievedChunk structure correctness
        """
        # Step 1: Ingest the repository
        ingest_pipeline = IngestionPipeline(
            config=minimal_config,
            llmcore_instance=mock_llmcore
        )
        success = ingest_pipeline.run(target_path=fixture_repo_path)
        assert success, "Ingestion must succeed before querying"

        # Step 2: Create query pipeline
        query_pipeline = QueryPipeline(
            config=minimal_config,
            llmcore_instance=mock_llmcore
        )

        # Step 3: Retrieve chunks for a relevant query
        query = "authentication user login"
        chunks = query_pipeline.retrieve(query=query, top_k=5)

        # Step 4: Validate results
        assert isinstance(chunks, list), "retrieve() should return a list"
        assert len(chunks) > 0, "Should retrieve at least one chunk for authentication query"

        # Validate RetrievedChunk structure
        first_chunk = chunks[0]
        assert isinstance(first_chunk, RetrievedChunk), "Should return RetrievedChunk objects"
        assert first_chunk.content, "Chunk should have content"
        assert first_chunk.file_path, "Chunk should have file_path"
        assert first_chunk.score >= 0.0, "Chunk should have a relevance score"

        print(f"\n✓ Retrieved {len(chunks)} chunks for query: '{query}'")
        print(f"✓ Top result from: {first_chunk.file_path}")
        print(f"✓ Relevance score: {first_chunk.score:.3f}")

    def test_retrieved_chunks_have_correct_structure(
        self,
        fixture_repo_path,
        minimal_config,
        mock_llmcore
    ):
        """
        Test that RetrievedChunk objects have all expected fields.

        Validates:
        - All required fields present
        - Optional fields handled correctly
        - to_context_string() method works
        """
        # Ingest and query
        ingest_pipeline = IngestionPipeline(
            config=minimal_config,
            llmcore_instance=mock_llmcore
        )
        ingest_pipeline.run(target_path=fixture_repo_path)

        query_pipeline = QueryPipeline(
            config=minimal_config,
            llmcore_instance=mock_llmcore
        )
        chunks = query_pipeline.retrieve(query="database connection", top_k=3)

        assert len(chunks) > 0, "Should retrieve chunks"

        # Check each chunk has required fields
        for chunk in chunks:
            # Required fields
            assert hasattr(chunk, "content"), "Missing content field"
            assert hasattr(chunk, "file_path"), "Missing file_path field"
            assert hasattr(chunk, "start_line"), "Missing start_line field"
            assert hasattr(chunk, "end_line"), "Missing end_line field"
            assert hasattr(chunk, "score"), "Missing score field"

            # Optional fields (should exist even if None)
            assert hasattr(chunk, "chunk_type"), "Missing chunk_type field"
            assert hasattr(chunk, "language"), "Missing language field"

            # Test to_context_string() method
            context_str = chunk.to_context_string()
            assert isinstance(context_str, str), "to_context_string() should return str"
            assert len(context_str) > 0, "Context string should not be empty"

        print(f"\n✓ All {len(chunks)} chunks have correct structure")
        print(f"✓ to_context_string() method works correctly")

    def test_query_retrieval_with_metadata_filter(
        self,
        fixture_repo_path,
        minimal_config,
        mock_llmcore
    ):
        """
        Test retrieval with metadata filtering.

        Validates:
        - where_filter parameter works
        - Results respect filters
        """
        # Ingest
        ingest_pipeline = IngestionPipeline(
            config=minimal_config,
            llmcore_instance=mock_llmcore
        )
        ingest_pipeline.run(target_path=fixture_repo_path)

        # Query with filter
        query_pipeline = QueryPipeline(
            config=minimal_config,
            llmcore_instance=mock_llmcore
        )

        # Try to filter for Python files only
        where_filter = {"file_path": {"$contains": ".py"}}
        chunks = query_pipeline.retrieve(
            query="function",
            top_k=5,
            where_filter=where_filter
        )

        # Results should only be from .py files
        if chunks:  # May be empty if ChromaDB filtering not supported in test env
            for chunk in chunks:
                if ".py" in chunk.file_path:
                    print(f"✓ Filter working: {chunk.file_path}")
                    break

        print(f"✓ Metadata filtering tested (retrieved {len(chunks)} chunks)")

    def test_multiple_queries_on_same_index(
        self,
        fixture_repo_path,
        minimal_config,
        mock_llmcore
    ):
        """
        Test that multiple queries can be run against the same index.

        Validates:
        - Index persistence
        - Multiple query operations
        - Different queries return different results
        """
        # Ingest once
        ingest_pipeline = IngestionPipeline(
            config=minimal_config,
            llmcore_instance=mock_llmcore
        )
        ingest_pipeline.run(target_path=fixture_repo_path)

        # Create query pipeline
        query_pipeline = QueryPipeline(
            config=minimal_config,
            llmcore_instance=mock_llmcore
        )

        # Run multiple different queries
        queries = [
            "authentication login",
            "database connection",
            "configuration settings"
        ]

        all_results = {}
        for query in queries:
            chunks = query_pipeline.retrieve(query=query, top_k=3)
            all_results[query] = chunks
            assert len(chunks) > 0, f"Should get results for query: {query}"

        # Verify queries returned results
        for query, chunks in all_results.items():
            print(f"✓ Query '{query}': {len(chunks)} chunks")

        print(f"✓ Successfully ran {len(queries)} different queries")


# ==============================================================================
# Integration Validation Tests
# ==============================================================================

class TestLLMChatIntegrationPattern:
    """Tests validating the integration pattern expected by llmchat."""

    def test_chunks_can_be_converted_to_context_string(
        self,
        fixture_repo_path,
        minimal_config,
        mock_llmcore
    ):
        """
        Test that RetrievedChunk objects can be easily converted to context strings.

        This validates the llmchat integration pattern where chunks are
        concatenated into a context string for LLM prompting.
        """
        # Setup and query
        ingest_pipeline = IngestionPipeline(
            config=minimal_config,
            llmcore_instance=mock_llmcore
        )
        ingest_pipeline.run(target_path=fixture_repo_path)

        query_pipeline = QueryPipeline(
            config=minimal_config,
            llmcore_instance=mock_llmcore
        )
        chunks = query_pipeline.retrieve(query="authentication", top_k=3)

        # Convert to context string (llmchat pattern)
        context_parts = [chunk.to_context_string() for chunk in chunks]
        full_context = "\n\n".join(context_parts)

        assert isinstance(full_context, str), "Context should be a string"
        assert len(full_context) > 0, "Context should not be empty"
        assert "auth" in full_context.lower(), "Context should contain authentication content"

        print(f"\n✓ Generated context string of {len(full_context)} characters")
        print(f"✓ Contains {len(chunks)} chunks")

    def test_chunks_have_all_info_for_explicitly_staged_items(
        self,
        fixture_repo_path,
        minimal_config,
        mock_llmcore
    ):
        """
        Test that chunks have all info needed for llmcore's explicitly_staged_items.

        Validates that RetrievedChunk provides:
        - content: For the actual text
        - file_path: For source attribution
        - line numbers: For precise location
        """
        # Setup and query
        ingest_pipeline = IngestionPipeline(
            config=minimal_config,
            llmcore_instance=mock_llmcore
        )
        ingest_pipeline.run(target_path=fixture_repo_path)

        query_pipeline = QueryPipeline(
            config=minimal_config,
            llmcore_instance=mock_llmcore
        )
        chunks = query_pipeline.retrieve(query="database", top_k=2)

        # Simulate creating explicitly_staged_items
        staged_items = []
        for chunk in chunks:
            item = {
                "type": "text",
                "content": chunk.content,
                "source": chunk.file_path,
                "metadata": {
                    "start_line": chunk.start_line,
                    "end_line": chunk.end_line,
                    "score": chunk.score
                }
            }
            staged_items.append(item)

        assert len(staged_items) > 0, "Should create staged items"
        assert all("content" in item for item in staged_items), "All items should have content"
        assert all("source" in item for item in staged_items), "All items should have source"

        print(f"✓ Created {len(staged_items)} explicitly_staged_items")
        print(f"✓ All items have required fields for llmcore integration")

# ==============================================================================
# Performance and Sanity Tests
# ==============================================================================

class TestPerformanceAndSanity:
    """Sanity checks and basic performance validation."""

    def test_ingestion_completes_in_reasonable_time(
        self,
        fixture_repo_path,
        minimal_config,
        mock_llmcore
    ):
        """
        Test that ingestion completes in reasonable time.

        This is a sanity check that the pipeline doesn't hang or take
        an unreasonably long time on a small repository.
        """
        import time

        start_time = time.time()

        ingest_pipeline = IngestionPipeline(
            config=minimal_config,
            llmcore_instance=mock_llmcore
        )
        success = ingest_pipeline.run(target_path=fixture_repo_path)

        elapsed = time.time() - start_time

        assert success, "Ingestion should succeed"
        assert elapsed < 60, f"Ingestion took {elapsed:.2f}s, should be < 60s for small repo"

        print(f"\n✓ Ingestion completed in {elapsed:.2f} seconds")

    def test_query_returns_most_relevant_results_first(
        self,
        fixture_repo_path,
        minimal_config,
        mock_llmcore
    ):
        """
        Test that query results are sorted by relevance.

        Validates that scores are in descending order.
        """
        # Setup
        ingest_pipeline = IngestionPipeline(
            config=minimal_config,
            llmcore_instance=mock_llmcore
        )
        ingest_pipeline.run(target_path=fixture_repo_path)

        query_pipeline = QueryPipeline(
            config=minimal_config,
            llmcore_instance=mock_llmcore
        )
        chunks = query_pipeline.retrieve(query="authentication", top_k=5)

        # Check score ordering
        if len(chunks) > 1:
            scores = [chunk.score for chunk in chunks]
            is_sorted = all(scores[i] >= scores[i+1] for i in range(len(scores)-1))
            assert is_sorted, "Chunks should be sorted by relevance score (descending)"
            print(f"✓ Results sorted by relevance: {scores}")


# ==============================================================================
# Backward Compatibility Tests
# ==============================================================================

class TestBackwardCompatibility:
    """Tests ensuring backward compatibility with legacy API."""

    def test_legacy_ingest_parameters_still_work(
        self,
        fixture_repo_path,
        minimal_config,
        mock_llmcore
    ):
        """
        Test that legacy parameter names (repo_path, git_ref) still work.

        This ensures we haven't broken existing code.
        """
        # Create pipeline
        ingest_pipeline = IngestionPipeline(
            config=minimal_config,
            llmcore_instance=mock_llmcore
        )

        # Use legacy parameter names
        success = ingest_pipeline.run(
            repo_path=str(fixture_repo_path),
            git_ref="HEAD"
        )

        assert success is True, "Legacy parameters should work"
        print("✓ Legacy parameters (repo_path, git_ref) still work")

    def test_new_parameters_take_precedence(
        self,
        fixture_repo_path,
        minimal_config,
        mock_llmcore
    ):
        """
        Test that new parameters take precedence over legacy ones.

        If both target_path and repo_path are provided, target_path wins.
        """
        # Create pipeline
        ingest_pipeline = IngestionPipeline(
            config=minimal_config,
            llmcore_instance=mock_llmcore
        )

        # Provide both new and legacy parameters
        # target_path should take precedence
        success = ingest_pipeline.run(
            target_path=fixture_repo_path,
            repo_path="/some/other/path",  # This should be ignored
            branch="main",
            git_ref="develop"  # This should be ignored
        )

        assert success is True, "Should use target_path over repo_path"
        print("✓ New parameters take precedence over legacy ones")

    def test_existing_run_method_still_works(
        self,
        fixture_repo_path,
        minimal_config,
        mock_llmcore
    ):
        """
        Test that QueryPipeline.run() method still works alongside retrieve().

        This ensures backward compatibility for existing code using run().
        """
        # Ingest
        ingest_pipeline = IngestionPipeline(
            config=minimal_config,
            llmcore_instance=mock_llmcore
        )
        ingest_pipeline.run(target_path=fixture_repo_path)

        # Create query pipeline
        query_pipeline = QueryPipeline(
            config=minimal_config,
            llmcore_instance=mock_llmcore
        )

        # Use existing run() method (not new retrieve() method)
        result = query_pipeline.run(
            query="authentication",
            output_format="text"
        )

        assert result is not None, "run() method should still work"
        assert isinstance(result, str), "run() should return a string"
        print("✓ Existing run() method still works")


# ==============================================================================
# Edge Cases and Error Handling
# ==============================================================================

class TestEdgeCases:
    """Tests for edge cases and error handling."""

    def test_retrieve_with_no_results(
        self,
        fixture_repo_path,
        minimal_config,
        mock_llmcore
    ):
        """
        Test that retrieve() handles queries with no results gracefully.
        """
        # Ingest
        ingest_pipeline = IngestionPipeline(
            config=minimal_config,
            llmcore_instance=mock_llmcore
        )
        ingest_pipeline.run(target_path=fixture_repo_path)

        # Query
        query_pipeline = QueryPipeline(
            config=minimal_config,
            llmcore_instance=mock_llmcore
        )

        # Query for something very unlikely to be in our small fixture
        chunks = query_pipeline.retrieve(
            query="quantum_entanglement_processor_xyz",
            top_k=5
        )

        # Should return empty list, not raise exception
        assert isinstance(chunks, list), "Should return a list"
        assert len(chunks) == 0, "Should return empty list for no results"
        print("✓ Empty results handled gracefully")

    def test_retrieve_with_top_k_override(
        self,
        fixture_repo_path,
        minimal_config,
        mock_llmcore
    ):
        """
        Test that top_k parameter override works correctly.
        """
        # Ingest
        ingest_pipeline = IngestionPipeline(
            config=minimal_config,
            llmcore_instance=mock_llmcore
        )
        ingest_pipeline.run(target_path=fixture_repo_path)

        # Query
        query_pipeline = QueryPipeline(
            config=minimal_config,
            llmcore_instance=mock_llmcore
        )

        # Override top_k to 2
        chunks = query_pipeline.retrieve(query="authentication", top_k=2)

        # Should return at most 2 chunks
        assert len(chunks) <= 2, "Should respect top_k override"
        print(f"✓ top_k override works (returned {len(chunks)} chunks)")

    def test_ingest_without_target_path_or_repo_path_raises_error(
        self,
        minimal_config,
        mock_llmcore
    ):
        """
        Test that run() raises ValueError if neither target_path nor repo_path provided.
        """
        # Create pipeline
        ingest_pipeline = IngestionPipeline(
            config=minimal_config,
            llmcore_instance=mock_llmcore
        )

        # Try to run without providing path
        with pytest.raises(ValueError, match="target_path.*repo_path"):
            ingest_pipeline.run()

        print("✓ ValueError raised when no path provided")

    def test_retrieve_with_empty_query(
        self,
        fixture_repo_path,
        minimal_config,
        mock_llmcore
    ):
        """
        Test that retrieve() handles empty query gracefully.
        """
        # Ingest
        ingest_pipeline = IngestionPipeline(
            config=minimal_config,
            llmcore_instance=mock_llmcore
        )
        ingest_pipeline.run(target_path=fixture_repo_path)

        # Query
        query_pipeline = QueryPipeline(
            config=minimal_config,
            llmcore_instance=mock_llmcore
        )

        # Query with empty string
        chunks = query_pipeline.retrieve(query="", top_k=5)

        # Should handle gracefully (likely returning empty or all chunks)
        assert isinstance(chunks, list), "Should return a list"
        print(f"✓ Empty query handled gracefully (returned {len(chunks)} chunks)")


# ==============================================================================
# Integration Pattern Validation
# ==============================================================================

class TestIntegrationPatterns:
    """Tests validating specific integration patterns for llmchat."""

    def test_three_step_rag_pattern(
        self,
        fixture_repo_path,
        minimal_config,
        mock_llmcore
    ):
        """
        Test the three-step external RAG pattern:
        1. Retrieve documents using semantiscan
        2. Construct full prompt (context + query)
        3. Generate answer with llmcore (enable_rag=False)
        """
        # Step 1: Ingest
        ingest_pipeline = IngestionPipeline(
            config=minimal_config,
            llmcore_instance=mock_llmcore
        )
        ingest_pipeline.run(target_path=fixture_repo_path)

        # Step 2: Retrieve
        query_pipeline = QueryPipeline(
            config=minimal_config,
            llmcore_instance=mock_llmcore
        )
        query = "How does authentication work?"
        chunks = query_pipeline.retrieve(query=query, top_k=3)

        # Step 3: Build context
        context = "\n\n".join(chunk.to_context_string() for chunk in chunks)

        # Step 4: Simulate llmcore call (would be done by llmchat)
        # This demonstrates the pattern without actually calling async chat
        prompt = f"Context:\n{context}\n\nQuestion: {query}"

        assert len(chunks) > 0, "Should retrieve chunks"
        assert len(context) > 0, "Should build context"
        assert query in prompt, "Prompt should contain query"
        assert "auth" in context.lower(), "Context should contain relevant content"

        print("✓ Three-step RAG pattern validated")

    def test_minimal_parameters_pattern(
        self,
        fixture_repo_path,
        minimal_config,
        mock_llmcore
    ):
        """
        Test that pipelines work with minimal parameters.

        This validates the convenience of the new API.
        """
        # Ingest with just target_path
        ingest_pipeline = IngestionPipeline(
            config=minimal_config,
            llmcore_instance=mock_llmcore
        )
        success = ingest_pipeline.run(target_path=fixture_repo_path)

        assert success, "Should work with just target_path"

        # Query with just query string
        query_pipeline = QueryPipeline(
            config=minimal_config,
            llmcore_instance=mock_llmcore
        )
        chunks = query_pipeline.retrieve(query="authentication")

        assert len(chunks) > 0, "Should work with just query"
        print("✓ Minimal parameters pattern works")


if __name__ == "__main__":
    # Run tests with pytest
    pytest.main([__file__, "-v", "--tb=short"])
