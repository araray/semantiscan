# tests/core/indexing/test_incremental_indexer.py
"""
Comprehensive tests for the IncrementalIndexer orchestrator.

Tests cover:
- IncrementalIndexResult model
- File discovery with include/exclude patterns
- Full indexing workflow (async and sync)
- Handling new, modified, and deleted files
- Progress callbacks
- Force full re-index
- Error handling and graceful degradation
- Batch processing

Uses direct module loading to avoid cascading package imports.
"""

import importlib.util
import shutil
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import pytest

# -----------------------------------------------------------------------------
# Direct Module Loading (avoids cascading imports)
# -----------------------------------------------------------------------------

workspace_root = Path(__file__).parent.parent.parent.parent


def load_module(module_path: str, module_name: str):
    """Load a module directly from file path.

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


# Load data_models for Chunk
data_models_path = workspace_root / "semantiscan" / "data_models.py"
data_models = load_module(str(data_models_path), "semantiscan.data_models")
Chunk = data_models.Chunk

# Load indexing models
indexing_models_path = workspace_root / "semantiscan" / "models" / "indexing.py"
indexing_models = load_module(str(indexing_models_path), "semantiscan.models.indexing")
IndexState = indexing_models.IndexState
FileState = indexing_models.FileState
ChangeSet = indexing_models.ChangeSet

# Load state module
state_path = workspace_root / "semantiscan" / "core" / "indexing" / "state.py"
state_module = load_module(str(state_path), "semantiscan.core.indexing.state")
IndexStateManager = state_module.IndexStateManager

# Load incremental indexer
incremental_path = workspace_root / "semantiscan" / "core" / "indexing" / "incremental.py"
incremental_module = load_module(str(incremental_path), "semantiscan.core.indexing.incremental")
IncrementalIndexer = incremental_module.IncrementalIndexer
IncrementalIndexResult = incremental_module.IncrementalIndexResult


# -----------------------------------------------------------------------------
# Mock Adapters
# -----------------------------------------------------------------------------


class MockEmbeddingAdapter:
    """Mock embedding adapter for testing."""

    def __init__(self, dimension: int = 128, fail_on_call: bool = False):
        self.dimension = dimension
        self.fail_on_call = fail_on_call
        self.call_count = 0
        self.total_texts_embedded = 0

    def _generate_embedding(self, text: str) -> list[float]:
        """Generate deterministic embedding based on text hash."""
        hash_val = hash(text) & 0xFFFFFFFF
        return [((hash_val * (i + 1)) % 1000) / 1000.0 for i in range(self.dimension)]

    async def generate_embeddings_async(self, texts: list[str]) -> list[list[float]]:
        """Generate embeddings asynchronously."""
        self.call_count += 1
        self.total_texts_embedded += len(texts)

        if self.fail_on_call:
            raise RuntimeError("Embedding generation failed")

        return [self._generate_embedding(t) for t in texts]

    def generate_embeddings(self, texts: list[str]) -> list[list[float]]:
        """Synchronous version."""
        self.call_count += 1
        self.total_texts_embedded += len(texts)

        if self.fail_on_call:
            raise RuntimeError("Embedding generation failed")

        return [self._generate_embedding(t) for t in texts]


class MockStorageAdapter:
    """Mock storage adapter for testing."""

    def __init__(self, fail_on_add: bool = False, fail_on_delete: bool = False):
        self.fail_on_add = fail_on_add
        self.fail_on_delete = fail_on_delete
        self.collections: dict[str, dict[str, dict[str, Any]]] = {}
        self.add_count = 0
        self.delete_count = 0
        self.total_docs_added = 0
        self.total_docs_deleted = 0

    async def add_async(self, collection: str, documents: list[dict[str, Any]]) -> None:
        """Add documents to storage."""
        self.add_count += 1
        self.total_docs_added += len(documents)

        if self.fail_on_add:
            raise RuntimeError("Storage add failed")

        if collection not in self.collections:
            self.collections[collection] = {}

        for doc in documents:
            self.collections[collection][doc["id"]] = doc

    def add(self, collection: str, documents: list[dict[str, Any]]) -> None:
        """Synchronous version."""
        self.add_count += 1
        self.total_docs_added += len(documents)

        if self.fail_on_add:
            raise RuntimeError("Storage add failed")

        if collection not in self.collections:
            self.collections[collection] = {}

        for doc in documents:
            self.collections[collection][doc["id"]] = doc

    async def delete_async(self, collection: str, ids: list[str]) -> None:
        """Delete documents from storage."""
        self.delete_count += 1
        self.total_docs_deleted += len(ids)

        if self.fail_on_delete:
            raise RuntimeError("Storage delete failed")

        if collection in self.collections:
            for doc_id in ids:
                self.collections[collection].pop(doc_id, None)

    def delete(self, collection: str, ids: list[str]) -> None:
        """Synchronous version."""
        self.delete_count += 1
        self.total_docs_deleted += len(ids)

        if self.fail_on_delete:
            raise RuntimeError("Storage delete failed")

        if collection in self.collections:
            for doc_id in ids:
                self.collections[collection].pop(doc_id, None)


# -----------------------------------------------------------------------------
# Test Fixtures
# -----------------------------------------------------------------------------


@pytest.fixture
def temp_dir():
    """Create temporary directory for tests."""
    path = tempfile.mkdtemp()
    yield Path(path)
    shutil.rmtree(path, ignore_errors=True)


@pytest.fixture
def state_dir(temp_dir):
    """Create state directory for IndexStateManager."""
    state_path = temp_dir / "state"
    state_path.mkdir()
    return state_path


@pytest.fixture
def project_dir(temp_dir):
    """Create project directory with test files."""
    project_path = temp_dir / "project"
    project_path.mkdir()

    # Create Python files
    (project_path / "main.py").write_text("def main():\n    print('hello')")
    (project_path / "utils.py").write_text("def helper():\n    return 42")

    # Create subdirectory with files
    sub_dir = project_path / "subdir"
    sub_dir.mkdir()
    (sub_dir / "module.py").write_text("class MyClass:\n    pass")

    # Create non-Python files
    (project_path / "README.md").write_text("# Project")
    (project_path / "config.json").write_text('{"key": "value"}')

    return project_path


@pytest.fixture
def mock_embedding():
    """Create mock embedding adapter."""
    return MockEmbeddingAdapter(dimension=128)


@pytest.fixture
def mock_storage():
    """Create mock storage adapter."""
    return MockStorageAdapter()


@pytest.fixture
def state_manager(state_dir):
    """Create state manager."""
    return IndexStateManager(state_dir=str(state_dir))


def simple_chunker(file_path: Path) -> list[Chunk]:
    """Simple chunker that creates one chunk per file."""
    try:
        content = file_path.read_text()
        return [
            Chunk(
                id=f"chunk_{file_path.stem}_{hash(content) & 0xFFFF}",
                content=content,
                metadata={
                    "file_path": str(file_path),
                    "file_name": file_path.name,
                },
            )
        ]
    except Exception:
        return []


# -----------------------------------------------------------------------------
# IncrementalIndexResult Tests
# -----------------------------------------------------------------------------


class TestIncrementalIndexResult:
    """Tests for IncrementalIndexResult model."""

    def test_basic_creation(self):
        """Test basic result creation."""
        result = IncrementalIndexResult(
            collection="test",
            root_path="/path/to/project",
            success=True,
        )

        assert result.collection == "test"
        assert result.root_path == "/path/to/project"
        assert result.success is True
        assert result.files_indexed == 0
        assert result.files_skipped == 0
        assert result.files_deleted == 0
        assert result.files_failed == 0
        assert result.chunks_added == 0
        assert result.chunks_deleted == 0

    def test_full_statistics(self):
        """Test result with all statistics."""
        result = IncrementalIndexResult(
            collection="test",
            root_path="/path",
            success=True,
            files_indexed=10,
            files_skipped=50,
            files_deleted=2,
            files_failed=1,
            chunks_added=100,
            chunks_deleted=20,
            duration_seconds=5.5,
        )

        assert result.files_indexed == 10
        assert result.files_skipped == 50
        assert result.files_deleted == 2
        assert result.files_failed == 1
        assert result.chunks_added == 100
        assert result.chunks_deleted == 20
        assert result.duration_seconds == 5.5

    def test_summary_success(self):
        """Test summary generation for successful result."""
        result = IncrementalIndexResult(
            collection="test",
            root_path="/path",
            success=True,
            files_indexed=10,
            files_skipped=50,
            files_deleted=2,
            files_failed=1,
            chunks_added=100,
            chunks_deleted=20,
            duration_seconds=5.5,
        )

        summary = result.summary()

        assert "10 files" in summary.lower() or "indexed 10" in summary.lower()
        assert "skipped" in summary.lower()
        assert "deleted" in summary.lower()

    def test_summary_failure(self):
        """Test summary generation for failed result."""
        result = IncrementalIndexResult(
            collection="test",
            root_path="/path",
            success=False,
            error_message="Something went wrong",
        )

        summary = result.summary()

        assert "failed" in summary.lower()
        assert "wrong" in summary.lower()

    def test_failed_files_tracking(self):
        """Test tracking of failed files."""
        result = IncrementalIndexResult(
            collection="test",
            root_path="/path",
            success=True,
            files_failed=2,
            failed_files=["/path/bad1.py", "/path/bad2.py"],
        )

        assert len(result.failed_files) == 2
        assert "/path/bad1.py" in result.failed_files


# -----------------------------------------------------------------------------
# IncrementalIndexer Initialization Tests
# -----------------------------------------------------------------------------


class TestIncrementalIndexerInit:
    """Tests for IncrementalIndexer initialization."""

    def test_basic_initialization(self, state_manager, mock_embedding, mock_storage):
        """Test basic initialization."""
        indexer = IncrementalIndexer(
            state_manager=state_manager,
            embedding_adapter=mock_embedding,
            storage_adapter=mock_storage,
            chunking_fn=simple_chunker,
        )

        assert indexer.state_manager == state_manager
        assert indexer.embedding == mock_embedding
        assert indexer.storage == mock_storage
        assert indexer.chunking_fn == simple_chunker
        assert indexer.batch_size == 50  # Default

    def test_custom_batch_size(self, state_manager, mock_embedding, mock_storage):
        """Test initialization with custom batch size."""
        indexer = IncrementalIndexer(
            state_manager=state_manager,
            embedding_adapter=mock_embedding,
            storage_adapter=mock_storage,
            chunking_fn=simple_chunker,
            batch_size=100,
        )

        assert indexer.batch_size == 100


# -----------------------------------------------------------------------------
# File Discovery Tests
# -----------------------------------------------------------------------------


class TestFileDiscovery:
    """Tests for file discovery functionality."""

    def test_discover_all_files(self, state_manager, mock_embedding, mock_storage, project_dir):
        """Test discovering all files without filters."""
        indexer = IncrementalIndexer(
            state_manager=state_manager,
            embedding_adapter=mock_embedding,
            storage_adapter=mock_storage,
            chunking_fn=simple_chunker,
        )

        files = indexer._discover_files(project_dir, None, None)

        # Should find all files
        assert len(files) >= 5  # main.py, utils.py, module.py, README.md, config.json

        # Check for expected files
        names = [f.name for f in files]
        assert "main.py" in names
        assert "README.md" in names

    def test_discover_with_include_patterns(
        self, state_manager, mock_embedding, mock_storage, project_dir
    ):
        """Test file discovery with include patterns."""
        indexer = IncrementalIndexer(
            state_manager=state_manager,
            embedding_adapter=mock_embedding,
            storage_adapter=mock_storage,
            chunking_fn=simple_chunker,
        )

        files = indexer._discover_files(project_dir, ["**/*.py"], None)

        # Should only find Python files
        for f in files:
            assert f.suffix == ".py"

        names = [f.name for f in files]
        assert "main.py" in names
        assert "README.md" not in names

    def test_discover_excludes_common_directories(
        self, state_manager, mock_embedding, mock_storage, project_dir
    ):
        """Test that common directories are excluded."""
        # Create __pycache__ directory
        pycache = project_dir / "__pycache__"
        pycache.mkdir()
        (pycache / "cached.pyc").write_text("cache")

        # Create .git directory
        git_dir = project_dir / ".git"
        git_dir.mkdir()
        (git_dir / "config").write_text("git config")

        indexer = IncrementalIndexer(
            state_manager=state_manager,
            embedding_adapter=mock_embedding,
            storage_adapter=mock_storage,
            chunking_fn=simple_chunker,
        )

        files = indexer._discover_files(project_dir, None, None)

        # __pycache__ and .git files should be excluded
        paths_str = [str(f) for f in files]
        assert not any("__pycache__" in p for p in paths_str)
        assert not any(".git" in p for p in paths_str)

    def test_discover_with_custom_excludes(
        self, state_manager, mock_embedding, mock_storage, project_dir
    ):
        """Test file discovery with custom exclude patterns."""
        indexer = IncrementalIndexer(
            state_manager=state_manager,
            embedding_adapter=mock_embedding,
            storage_adapter=mock_storage,
            chunking_fn=simple_chunker,
        )

        files = indexer._discover_files(
            project_dir,
            ["**/*"],
            ["**/*.md", "**/*.json"],
        )

        names = [f.name for f in files]
        assert "README.md" not in names
        assert "config.json" not in names

    def test_discover_nonexistent_path(self, state_manager, mock_embedding, mock_storage, temp_dir):
        """Test file discovery with nonexistent path."""
        indexer = IncrementalIndexer(
            state_manager=state_manager,
            embedding_adapter=mock_embedding,
            storage_adapter=mock_storage,
            chunking_fn=simple_chunker,
        )

        files = indexer._discover_files(temp_dir / "nonexistent", None, None)

        assert files == []


# -----------------------------------------------------------------------------
# Async Indexing Tests
# -----------------------------------------------------------------------------


class TestAsyncIndexing:
    """Tests for async indexing workflow."""

    @pytest.mark.asyncio
    async def test_index_fresh_collection(
        self, state_manager, mock_embedding, mock_storage, project_dir
    ):
        """Test indexing a fresh collection."""
        indexer = IncrementalIndexer(
            state_manager=state_manager,
            embedding_adapter=mock_embedding,
            storage_adapter=mock_storage,
            chunking_fn=simple_chunker,
        )

        result = await indexer.index(
            collection="test_project",
            root_path=project_dir,
            file_patterns=["**/*.py"],
        )

        assert result.success is True
        assert result.files_indexed >= 3  # main.py, utils.py, module.py
        assert result.files_skipped == 0
        assert result.chunks_added >= 3
        assert result.duration_seconds > 0

    @pytest.mark.asyncio
    async def test_index_incremental_unchanged(
        self, state_manager, mock_embedding, mock_storage, project_dir
    ):
        """Test that unchanged files are skipped on re-index."""
        indexer = IncrementalIndexer(
            state_manager=state_manager,
            embedding_adapter=mock_embedding,
            storage_adapter=mock_storage,
            chunking_fn=simple_chunker,
        )

        # First index
        await indexer.index(
            collection="test_project",
            root_path=project_dir,
            file_patterns=["**/*.py"],
        )

        # Reset counters
        mock_embedding.call_count = 0
        mock_storage.add_count = 0

        # Second index (no changes)
        result = await indexer.index(
            collection="test_project",
            root_path=project_dir,
            file_patterns=["**/*.py"],
        )

        assert result.success is True
        assert result.files_indexed == 0  # No files changed
        assert result.files_skipped >= 3  # All files skipped
        assert mock_embedding.call_count == 0  # No embeddings needed

    @pytest.mark.asyncio
    async def test_index_incremental_new_file(
        self, state_manager, mock_embedding, mock_storage, project_dir
    ):
        """Test that new files are indexed."""
        indexer = IncrementalIndexer(
            state_manager=state_manager,
            embedding_adapter=mock_embedding,
            storage_adapter=mock_storage,
            chunking_fn=simple_chunker,
        )

        # First index
        await indexer.index(
            collection="test_project",
            root_path=project_dir,
            file_patterns=["**/*.py"],
        )

        # Add new file
        (project_dir / "new_module.py").write_text("def new_func(): pass")

        # Second index
        result = await indexer.index(
            collection="test_project",
            root_path=project_dir,
            file_patterns=["**/*.py"],
        )

        assert result.success is True
        assert result.files_indexed == 1  # Only new file
        assert result.files_skipped >= 3  # Existing files skipped

    @pytest.mark.asyncio
    async def test_index_incremental_modified_file(
        self, state_manager, mock_embedding, mock_storage, project_dir
    ):
        """Test that modified files are re-indexed."""
        indexer = IncrementalIndexer(
            state_manager=state_manager,
            embedding_adapter=mock_embedding,
            storage_adapter=mock_storage,
            chunking_fn=simple_chunker,
        )

        # First index
        await indexer.index(
            collection="test_project",
            root_path=project_dir,
            file_patterns=["**/*.py"],
        )

        # Modify file
        time.sleep(0.1)  # Ensure mtime changes
        (project_dir / "main.py").write_text("def main():\n    print('modified!')")

        # Second index
        result = await indexer.index(
            collection="test_project",
            root_path=project_dir,
            file_patterns=["**/*.py"],
        )

        assert result.success is True
        assert result.files_indexed == 1  # Modified file
        assert result.chunks_deleted >= 1  # Old chunks removed
        assert result.chunks_added >= 1  # New chunks added

    @pytest.mark.asyncio
    async def test_index_incremental_deleted_file(
        self, state_manager, mock_embedding, mock_storage, project_dir
    ):
        """Test that deleted files are handled."""
        indexer = IncrementalIndexer(
            state_manager=state_manager,
            embedding_adapter=mock_embedding,
            storage_adapter=mock_storage,
            chunking_fn=simple_chunker,
        )

        # First index
        await indexer.index(
            collection="test_project",
            root_path=project_dir,
            file_patterns=["**/*.py"],
        )

        # Delete file
        (project_dir / "utils.py").unlink()

        # Second index
        result = await indexer.index(
            collection="test_project",
            root_path=project_dir,
            file_patterns=["**/*.py"],
        )

        assert result.success is True
        assert result.files_deleted == 1
        assert result.chunks_deleted >= 1

    @pytest.mark.asyncio
    async def test_index_force_full(self, state_manager, mock_embedding, mock_storage, project_dir):
        """Test force full re-index ignores state."""
        indexer = IncrementalIndexer(
            state_manager=state_manager,
            embedding_adapter=mock_embedding,
            storage_adapter=mock_storage,
            chunking_fn=simple_chunker,
        )

        # First index
        await indexer.index(
            collection="test_project",
            root_path=project_dir,
            file_patterns=["**/*.py"],
        )

        # Force full re-index
        result = await indexer.index(
            collection="test_project",
            root_path=project_dir,
            file_patterns=["**/*.py"],
            force_full=True,
        )

        assert result.success is True
        assert result.files_indexed >= 3  # All files re-indexed
        assert result.files_skipped == 0

    @pytest.mark.asyncio
    async def test_index_with_progress_callback(
        self, state_manager, mock_embedding, mock_storage, project_dir
    ):
        """Test progress callback is called."""
        progress_calls = []

        def progress_callback(current: int, total: int, message: str):
            progress_calls.append((current, total, message))

        indexer = IncrementalIndexer(
            state_manager=state_manager,
            embedding_adapter=mock_embedding,
            storage_adapter=mock_storage,
            chunking_fn=simple_chunker,
        )

        await indexer.index(
            collection="test_project",
            root_path=project_dir,
            file_patterns=["**/*.py"],
            progress_callback=progress_callback,
        )

        assert len(progress_calls) > 0

    @pytest.mark.asyncio
    async def test_index_embedding_failure(self, state_manager, mock_storage, project_dir):
        """Test handling of embedding failure."""
        failing_embedding = MockEmbeddingAdapter(fail_on_call=True)

        indexer = IncrementalIndexer(
            state_manager=state_manager,
            embedding_adapter=failing_embedding,
            storage_adapter=mock_storage,
            chunking_fn=simple_chunker,
        )

        result = await indexer.index(
            collection="test_project",
            root_path=project_dir,
            file_patterns=["**/*.py"],
        )

        # Should fail gracefully
        assert result.success is False or result.files_failed > 0

    @pytest.mark.asyncio
    async def test_index_storage_failure(self, state_manager, mock_embedding, project_dir):
        """Test handling of storage failure."""
        failing_storage = MockStorageAdapter(fail_on_add=True)

        indexer = IncrementalIndexer(
            state_manager=state_manager,
            embedding_adapter=mock_embedding,
            storage_adapter=failing_storage,
            chunking_fn=simple_chunker,
        )

        result = await indexer.index(
            collection="test_project",
            root_path=project_dir,
            file_patterns=["**/*.py"],
        )

        # Should fail gracefully
        assert result.success is False or result.files_failed > 0


# -----------------------------------------------------------------------------
# Sync Indexing Tests
# -----------------------------------------------------------------------------


class TestSyncIndexing:
    """Tests for synchronous indexing workflow."""

    def test_index_sync_basic(self, state_manager, mock_embedding, mock_storage, project_dir):
        """Test basic sync indexing."""
        indexer = IncrementalIndexer(
            state_manager=state_manager,
            embedding_adapter=mock_embedding,
            storage_adapter=mock_storage,
            chunking_fn=simple_chunker,
        )

        result = indexer.index_sync(
            collection="test_project",
            root_path=project_dir,
            file_patterns=["**/*.py"],
        )

        assert result.success is True
        assert result.files_indexed >= 3

    def test_index_sync_incremental(self, state_manager, mock_embedding, mock_storage, project_dir):
        """Test sync incremental indexing."""
        indexer = IncrementalIndexer(
            state_manager=state_manager,
            embedding_adapter=mock_embedding,
            storage_adapter=mock_storage,
            chunking_fn=simple_chunker,
        )

        # First index
        indexer.index_sync(
            collection="test_project",
            root_path=project_dir,
            file_patterns=["**/*.py"],
        )

        # Second index
        result = indexer.index_sync(
            collection="test_project",
            root_path=project_dir,
            file_patterns=["**/*.py"],
        )

        assert result.success is True
        assert result.files_indexed == 0  # No changes
        assert result.files_skipped >= 3

    def test_index_sync_force_full(self, state_manager, mock_embedding, mock_storage, project_dir):
        """Test force full sync re-index."""
        indexer = IncrementalIndexer(
            state_manager=state_manager,
            embedding_adapter=mock_embedding,
            storage_adapter=mock_storage,
            chunking_fn=simple_chunker,
        )

        # First index
        indexer.index_sync(
            collection="test_project",
            root_path=project_dir,
            file_patterns=["**/*.py"],
        )

        # Force full re-index
        result = indexer.index_sync(
            collection="test_project",
            root_path=project_dir,
            file_patterns=["**/*.py"],
            force_full=True,
        )

        assert result.success is True
        assert result.files_indexed >= 3


# -----------------------------------------------------------------------------
# Batch Processing Tests
# -----------------------------------------------------------------------------


class TestBatchProcessing:
    """Tests for batch processing logic."""

    @pytest.mark.asyncio
    async def test_batch_processing_async(
        self, state_manager, mock_embedding, mock_storage, project_dir
    ):
        """Test async batch processing."""
        # Create many files to test batching
        for i in range(10):
            (project_dir / f"file_{i}.py").write_text(f"def func_{i}(): pass")

        indexer = IncrementalIndexer(
            state_manager=state_manager,
            embedding_adapter=mock_embedding,
            storage_adapter=mock_storage,
            chunking_fn=simple_chunker,
            batch_size=3,  # Small batch size
        )

        result = await indexer.index(
            collection="test_project",
            root_path=project_dir,
            file_patterns=["**/*.py"],
        )

        assert result.success is True
        # Should process in multiple batches
        assert mock_storage.add_count >= 1

    def test_batch_processing_sync(self, state_manager, mock_embedding, mock_storage, project_dir):
        """Test sync batch processing."""
        # Create many files
        for i in range(10):
            (project_dir / f"file_{i}.py").write_text(f"def func_{i}(): pass")

        indexer = IncrementalIndexer(
            state_manager=state_manager,
            embedding_adapter=mock_embedding,
            storage_adapter=mock_storage,
            chunking_fn=simple_chunker,
            batch_size=3,
        )

        result = indexer.index_sync(
            collection="test_project",
            root_path=project_dir,
            file_patterns=["**/*.py"],
        )

        assert result.success is True
        assert mock_storage.add_count >= 1


# -----------------------------------------------------------------------------
# Edge Cases Tests
# -----------------------------------------------------------------------------


class TestEdgeCases:
    """Edge case tests."""

    @pytest.mark.asyncio
    async def test_empty_directory(self, state_manager, mock_embedding, mock_storage, temp_dir):
        """Test indexing empty directory."""
        empty_dir = temp_dir / "empty"
        empty_dir.mkdir()

        indexer = IncrementalIndexer(
            state_manager=state_manager,
            embedding_adapter=mock_embedding,
            storage_adapter=mock_storage,
            chunking_fn=simple_chunker,
        )

        result = await indexer.index(
            collection="empty_project",
            root_path=empty_dir,
        )

        assert result.success is True
        assert result.files_indexed == 0

    @pytest.mark.asyncio
    async def test_chunker_returns_empty(
        self, state_manager, mock_embedding, mock_storage, project_dir
    ):
        """Test handling when chunker returns no chunks."""

        def empty_chunker(file_path: Path) -> list[Chunk]:
            return []

        indexer = IncrementalIndexer(
            state_manager=state_manager,
            embedding_adapter=mock_embedding,
            storage_adapter=mock_storage,
            chunking_fn=empty_chunker,
        )

        result = await indexer.index(
            collection="test_project",
            root_path=project_dir,
            file_patterns=["**/*.py"],
        )

        # Should complete without error
        assert result.success is True

    @pytest.mark.asyncio
    async def test_chunker_failure_partial(
        self, state_manager, mock_embedding, mock_storage, project_dir
    ):
        """Test partial failure when chunker fails on some files."""
        call_count = [0]

        def flaky_chunker(file_path: Path) -> list[Chunk]:
            call_count[0] += 1
            if call_count[0] == 2:
                raise RuntimeError("Chunking failed")
            return simple_chunker(file_path)

        indexer = IncrementalIndexer(
            state_manager=state_manager,
            embedding_adapter=mock_embedding,
            storage_adapter=mock_storage,
            chunking_fn=flaky_chunker,
        )

        result = await indexer.index(
            collection="test_project",
            root_path=project_dir,
            file_patterns=["**/*.py"],
        )

        # Should continue with other files
        assert result.files_failed == 1
        assert result.files_indexed >= 1  # Some files processed

    @pytest.mark.asyncio
    async def test_unicode_file_paths(self, state_manager, mock_embedding, mock_storage, temp_dir):
        """Test handling of unicode in file paths."""
        unicode_dir = temp_dir / "проект"
        unicode_dir.mkdir()
        (unicode_dir / "модуль.py").write_text("# Unicode module")

        indexer = IncrementalIndexer(
            state_manager=state_manager,
            embedding_adapter=mock_embedding,
            storage_adapter=mock_storage,
            chunking_fn=simple_chunker,
        )

        result = await indexer.index(
            collection="unicode_project",
            root_path=unicode_dir,
        )

        assert result.success is True

    def test_state_persistence(self, state_manager, mock_embedding, mock_storage, project_dir):
        """Test that state is persisted after indexing."""
        indexer = IncrementalIndexer(
            state_manager=state_manager,
            embedding_adapter=mock_embedding,
            storage_adapter=mock_storage,
            chunking_fn=simple_chunker,
        )

        indexer.index_sync(
            collection="persistent_test",
            root_path=project_dir,
            file_patterns=["**/*.py"],
        )

        # Check state was saved
        state = state_manager.load_state("persistent_test")
        assert state is not None
        assert len(state.files) >= 3


# -----------------------------------------------------------------------------
# Integration Tests
# -----------------------------------------------------------------------------


class TestIntegration:
    """Integration tests combining multiple components."""

    @pytest.mark.asyncio
    async def test_full_lifecycle(self, state_manager, mock_embedding, mock_storage, project_dir):
        """Test full indexing lifecycle: create, modify, delete."""
        indexer = IncrementalIndexer(
            state_manager=state_manager,
            embedding_adapter=mock_embedding,
            storage_adapter=mock_storage,
            chunking_fn=simple_chunker,
        )

        # 1. Initial index
        result1 = await indexer.index(
            collection="lifecycle_test",
            root_path=project_dir,
            file_patterns=["**/*.py"],
        )
        initial_count = result1.files_indexed
        assert result1.success is True
        assert initial_count >= 3

        # 2. Add new file
        (project_dir / "extra.py").write_text("# new file")
        result2 = await indexer.index(
            collection="lifecycle_test",
            root_path=project_dir,
            file_patterns=["**/*.py"],
        )
        assert result2.files_indexed == 1
        assert result2.files_skipped == initial_count

        # 3. Modify existing file
        time.sleep(0.1)
        (project_dir / "main.py").write_text("# modified")
        result3 = await indexer.index(
            collection="lifecycle_test",
            root_path=project_dir,
            file_patterns=["**/*.py"],
        )
        assert result3.files_indexed == 1
        assert result3.chunks_deleted >= 1

        # 4. Delete file
        (project_dir / "extra.py").unlink()
        result4 = await indexer.index(
            collection="lifecycle_test",
            root_path=project_dir,
            file_patterns=["**/*.py"],
        )
        assert result4.files_deleted == 1

    @pytest.mark.asyncio
    async def test_multiple_collections(
        self, state_manager, mock_embedding, mock_storage, temp_dir
    ):
        """Test indexing multiple collections."""
        # Create two projects
        proj1 = temp_dir / "project1"
        proj2 = temp_dir / "project2"
        proj1.mkdir()
        proj2.mkdir()
        (proj1 / "mod1.py").write_text("# Project 1")
        (proj2 / "mod2.py").write_text("# Project 2")

        indexer = IncrementalIndexer(
            state_manager=state_manager,
            embedding_adapter=mock_embedding,
            storage_adapter=mock_storage,
            chunking_fn=simple_chunker,
        )

        # Index both projects
        result1 = await indexer.index(
            collection="project1",
            root_path=proj1,
        )
        result2 = await indexer.index(
            collection="project2",
            root_path=proj2,
        )

        assert result1.success is True
        assert result2.success is True

        # Verify separate states
        state1 = state_manager.load_state("project1")
        state2 = state_manager.load_state("project2")

        assert state1 is not None
        assert state2 is not None
        assert state1.collection != state2.collection
