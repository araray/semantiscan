# tests/core/indexing/test_indexing_state.py
"""
Comprehensive tests for Phase 5 incremental indexing state management.

Tests cover:
- IndexStateManager operations
- Change detection (new/modified/deleted/unchanged)
- State persistence (save/load)
- File hashing
- ChangeSet operations
- Edge cases

Uses temporary directories to avoid filesystem pollution.
Uses direct module loading to avoid cascading package imports.
"""

import importlib.util
import shutil
import sys
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path

import pytest

# Add workspace to path for imports
workspace_root = Path(__file__).parent.parent.parent.parent
sys.path.insert(0, str(workspace_root))


# =============================================================================
# Direct Module Loading (avoids cascading package imports)
# =============================================================================


def load_module(module_path: str, module_name: str):
    """Load a Python module directly from its file path.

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


# Load indexing models directly
indexing_models_path = workspace_root / "semantiscan" / "models" / "indexing.py"
indexing_models = load_module(str(indexing_models_path), "semantiscan.models.indexing")

# Load state manager directly
state_module_path = workspace_root / "semantiscan" / "core" / "indexing" / "state.py"
state_module = load_module(str(state_module_path), "semantiscan.core.indexing.state")


# =============================================================================
# Test Fixtures
# =============================================================================


@pytest.fixture
def temp_dir():
    """Create temporary directory for tests."""
    tmpdir = tempfile.mkdtemp()
    yield Path(tmpdir)
    # Cleanup
    shutil.rmtree(tmpdir, ignore_errors=True)


@pytest.fixture
def state_manager(temp_dir):
    """Create IndexStateManager with temp directory."""
    IndexStateManager = state_module.IndexStateManager
    return IndexStateManager(state_dir=str(temp_dir / "index_state"))


@pytest.fixture
def sample_files(temp_dir):
    """Create sample files for testing."""
    files_dir = temp_dir / "project"
    files_dir.mkdir(parents=True, exist_ok=True)

    # Create some files
    (files_dir / "main.py").write_text("def main(): pass")
    (files_dir / "utils.py").write_text("def helper(): return True")
    (files_dir / "config.json").write_text('{"debug": true}')

    sub_dir = files_dir / "lib"
    sub_dir.mkdir()
    (sub_dir / "core.py").write_text("class Core: pass")

    return files_dir


# =============================================================================
# FileState Model Tests
# =============================================================================


class TestFileState:
    """Tests for FileState data model."""

    @pytest.fixture(autouse=True)
    def setup(self):
        """Use the directly loaded model."""
        self.FileState = indexing_models.FileState

    def test_basic_creation(self):
        """Test basic FileState creation."""
        state = self.FileState(
            path="/path/to/file.py",
            content_hash="abc123",
            size_bytes=1024,
            modified_at="2025-01-01T00:00:00",
            indexed_at="2025-01-01T00:01:00",
            chunk_count=5,
            chunk_ids=["chunk1", "chunk2", "chunk3", "chunk4", "chunk5"],
        )

        assert state.path == "/path/to/file.py"
        assert state.content_hash == "abc123"
        assert state.size_bytes == 1024
        assert state.chunk_count == 5
        assert len(state.chunk_ids) == 5

    def test_to_dict(self):
        """Test dictionary serialization."""
        state = self.FileState(
            path="/test.py",
            content_hash="def456",
            size_bytes=512,
            modified_at="2025-01-01T00:00:00",
            indexed_at="2025-01-01T00:01:00",
            chunk_count=2,
            chunk_ids=["c1", "c2"],
        )

        data = state.to_dict()

        assert data["path"] == "/test.py"
        assert data["content_hash"] == "def456"
        assert data["chunk_ids"] == ["c1", "c2"]

    def test_from_dict(self):
        """Test dictionary deserialization."""
        data = {
            "path": "/test.py",
            "content_hash": "hash123",
            "size_bytes": 256,
            "modified_at": "2025-01-01T00:00:00",
            "indexed_at": "2025-01-01T00:01:00",
            "chunk_count": 1,
            "chunk_ids": ["c1"],
        }

        state = self.FileState.from_dict(data)

        assert state.path == "/test.py"
        assert state.content_hash == "hash123"
        assert state.chunk_ids == ["c1"]


# =============================================================================
# IndexState Model Tests
# =============================================================================


class TestIndexState:
    """Tests for IndexState data model."""

    @pytest.fixture(autouse=True)
    def setup(self):
        """Use the directly loaded models."""
        self.IndexState = indexing_models.IndexState
        self.FileState = indexing_models.FileState

    def test_basic_creation(self):
        """Test basic IndexState creation."""
        state = self.IndexState(
            collection="myproject",
            root_path="/home/user/myproject",
            last_indexed="2025-01-01T00:00:00",
            file_count=10,
            chunk_count=50,
            files={},
        )

        assert state.collection == "myproject"
        assert state.root_path == "/home/user/myproject"
        assert state.file_count == 10
        assert state.chunk_count == 50

    def test_update_counts(self):
        """Test count update from files dict."""
        files = {
            "/file1.py": self.FileState(
                path="/file1.py",
                content_hash="h1",
                size_bytes=100,
                modified_at="",
                indexed_at="",
                chunk_count=3,
                chunk_ids=["c1", "c2", "c3"],
            ),
            "/file2.py": self.FileState(
                path="/file2.py",
                content_hash="h2",
                size_bytes=200,
                modified_at="",
                indexed_at="",
                chunk_count=2,
                chunk_ids=["c4", "c5"],
            ),
        }

        state = self.IndexState(
            collection="test",
            root_path="/",
            last_indexed="",
            file_count=0,
            chunk_count=0,
            files=files,
        )

        state.update_counts()

        assert state.file_count == 2
        assert state.chunk_count == 5

    def test_to_dict_round_trip(self):
        """Test serialization round-trip."""
        files = {
            "/test.py": self.FileState(
                path="/test.py",
                content_hash="abc",
                size_bytes=100,
                modified_at="2025-01-01T00:00:00",
                indexed_at="2025-01-01T00:01:00",
                chunk_count=1,
                chunk_ids=["c1"],
            ),
        }

        state = self.IndexState(
            collection="myproject",
            root_path="/root",
            last_indexed="2025-01-01T00:01:00",
            file_count=1,
            chunk_count=1,
            files=files,
        )

        data = state.to_dict()
        restored = self.IndexState.from_dict(data)

        assert restored.collection == state.collection
        assert restored.root_path == state.root_path
        assert len(restored.files) == 1
        assert restored.files["/test.py"].content_hash == "abc"


# =============================================================================
# ChangeSet Model Tests
# =============================================================================


class TestChangeSet:
    """Tests for ChangeSet data model."""

    @pytest.fixture(autouse=True)
    def setup(self):
        """Use the directly loaded model."""
        self.ChangeSet = indexing_models.ChangeSet

    def test_basic_creation(self):
        """Test basic ChangeSet creation."""
        changes = self.ChangeSet()

        assert changes.new_files == []
        assert changes.modified_files == []
        assert changes.deleted_files == []
        assert changes.unchanged_files == []

    def test_files_to_index(self):
        """Test files_to_index property."""
        changes = self.ChangeSet()
        changes.new_files = [Path("new1.py"), Path("new2.py")]
        changes.modified_files = [Path("mod1.py")]

        to_index = changes.files_to_index

        assert len(to_index) == 3
        assert Path("new1.py") in to_index
        assert Path("mod1.py") in to_index

    def test_summary(self):
        """Test summary string generation."""
        changes = self.ChangeSet()
        changes.new_files = [Path("a.py"), Path("b.py")]
        changes.modified_files = [Path("c.py")]
        changes.deleted_files = [Path("d.py")]
        changes.unchanged_files = [Path("e.py")]

        summary = changes.summary()

        assert "2 new" in summary
        assert "1 modified" in summary
        assert "1 deleted" in summary
        assert "1 unchanged" in summary


# =============================================================================
# IndexStateManager Tests
# =============================================================================


class TestIndexStateManager:
    """Tests for IndexStateManager."""

    def test_initialization(self, temp_dir):
        """Test manager initialization creates directory."""
        IndexStateManager = state_module.IndexStateManager

        state_dir = temp_dir / "new_state_dir"
        assert not state_dir.exists()

        IndexStateManager(state_dir=str(state_dir))

        assert state_dir.exists()

    def test_create_state(self, state_manager, temp_dir):
        """Test creating new state."""
        state = state_manager.create_state(
            collection="testproject",
            root_path=str(temp_dir / "project"),
        )

        assert state.collection == "testproject"
        assert state.file_count == 0
        assert state.chunk_count == 0
        assert state.files == {}

    def test_save_and_load_state(self, state_manager, temp_dir):
        """Test saving and loading state."""
        FileState = indexing_models.FileState

        # Create state
        state = state_manager.create_state(
            collection="myproject",
            root_path=str(temp_dir),
        )

        # Add some file state
        state.files["/test.py"] = FileState(
            path="/test.py",
            content_hash="abc123",
            size_bytes=100,
            modified_at="2025-01-01T00:00:00",
            indexed_at="2025-01-01T00:01:00",
            chunk_count=2,
            chunk_ids=["c1", "c2"],
        )

        # Save
        success = state_manager.save_state(state)
        assert success

        # Clear cache
        state_manager._states.clear()

        # Load
        loaded = state_manager.load_state("myproject")

        assert loaded is not None
        assert loaded.collection == "myproject"
        assert len(loaded.files) == 1
        assert loaded.files["/test.py"].content_hash == "abc123"

    def test_load_nonexistent_state(self, state_manager):
        """Test loading state that doesn't exist."""
        state = state_manager.load_state("nonexistent_collection")

        assert state is None

    def test_delete_state(self, state_manager, temp_dir):
        """Test deleting state."""
        # Create and save
        state = state_manager.create_state("to_delete", str(temp_dir))
        state_manager.save_state(state)

        # Verify it exists
        assert state_manager.load_state("to_delete") is not None

        # Delete
        success = state_manager.delete_state("to_delete")
        assert success

        # Clear cache
        state_manager._states.clear()

        # Verify it's gone
        assert state_manager.load_state("to_delete") is None

    def test_list_collections(self, state_manager, temp_dir):
        """Test listing collections."""
        # Create multiple collections
        state_manager.create_state("project_a", str(temp_dir))
        state_manager.save_state(state_manager._states["project_a"])

        state_manager.create_state("project_b", str(temp_dir))
        state_manager.save_state(state_manager._states["project_b"])

        collections = state_manager.list_collections()

        assert "project_a" in collections
        assert "project_b" in collections

    def test_collection_name_sanitization(self, state_manager, temp_dir):
        """Test that collection names are sanitized for filenames."""
        # Collection name with special characters
        state = state_manager.create_state(
            collection="my/project:name!",
            root_path=str(temp_dir),
        )
        state_manager.save_state(state)

        # Check that file was created with sanitized name
        state_files = list(state_manager.state_dir.glob("*.json"))
        assert len(state_files) == 1

        # Should be loadable
        loaded = state_manager.load_state("my/project:name!")
        assert loaded is not None


# =============================================================================
# File Hashing Tests
# =============================================================================


class TestFileHashing:
    """Tests for file hashing functionality."""

    def test_compute_hash_basic(self, state_manager, temp_dir):
        """Test basic file hashing."""
        test_file = temp_dir / "test.txt"
        test_file.write_text("Hello, world!")

        hash1 = state_manager.compute_hash(test_file)

        assert hash1 != ""
        assert len(hash1) > 0

    def test_hash_consistency(self, state_manager, temp_dir):
        """Test that same content produces same hash."""
        test_file = temp_dir / "test.txt"
        test_file.write_text("Consistent content")

        hash1 = state_manager.compute_hash(test_file)
        hash2 = state_manager.compute_hash(test_file)

        assert hash1 == hash2

    def test_hash_changes_with_content(self, state_manager, temp_dir):
        """Test that different content produces different hash."""
        test_file = temp_dir / "test.txt"

        test_file.write_text("Content A")
        hash_a = state_manager.compute_hash(test_file)

        test_file.write_text("Content B")
        hash_b = state_manager.compute_hash(test_file)

        assert hash_a != hash_b

    def test_hash_empty_file(self, state_manager, temp_dir):
        """Test hashing empty file."""
        empty_file = temp_dir / "empty.txt"
        empty_file.write_text("")

        hash_val = state_manager.compute_hash(empty_file)

        # Should still produce valid hash
        assert hash_val != ""

    def test_hash_large_file(self, state_manager, temp_dir):
        """Test hashing large file (>64KB, chunked reading)."""
        large_file = temp_dir / "large.txt"

        # Create file larger than 64KB
        content = "x" * (100 * 1024)  # 100KB
        large_file.write_text(content)

        hash_val = state_manager.compute_hash(large_file)

        assert hash_val != ""

    def test_hash_nonexistent_file(self, state_manager, temp_dir):
        """Test hashing file that doesn't exist."""
        nonexistent = temp_dir / "nonexistent.txt"

        hash_val = state_manager.compute_hash(nonexistent)

        # Should return empty string on error
        assert hash_val == ""


# =============================================================================
# Change Detection Tests
# =============================================================================


class TestChangeDetection:
    """Tests for change detection functionality."""

    def test_detect_changes_fresh_index(self, state_manager, sample_files):
        """Test change detection with no previous state (fresh index)."""
        files = list(sample_files.rglob("*.py"))

        changes = state_manager.detect_changes(None, files)

        # All files should be new
        assert len(changes.new_files) == len(files)
        assert len(changes.modified_files) == 0
        assert len(changes.deleted_files) == 0
        assert len(changes.unchanged_files) == 0

    def test_detect_new_files(self, state_manager, temp_dir):
        """Test detection of new files."""
        FileState = indexing_models.FileState

        project_dir = temp_dir / "project"
        project_dir.mkdir()

        # Create initial file and state
        file1 = project_dir / "existing.py"
        file1.write_text("original content")

        state = state_manager.create_state("test", str(project_dir))
        state.files[str(file1.resolve())] = FileState(
            path=str(file1.resolve()),
            content_hash=state_manager.compute_hash(file1),
            size_bytes=file1.stat().st_size,
            modified_at=datetime.fromtimestamp(file1.stat().st_mtime).isoformat(),
            indexed_at=datetime.now(UTC).isoformat(),
            chunk_count=1,
            chunk_ids=["c1"],
        )

        # Add new file
        file2 = project_dir / "new_file.py"
        file2.write_text("new content")

        # Detect changes
        current_files = [file1, file2]
        changes = state_manager.detect_changes(state, current_files)

        assert len(changes.new_files) == 1
        assert str(file2.resolve()) in str(changes.new_files[0])
        assert len(changes.unchanged_files) == 1

    def test_detect_modified_files(self, state_manager, temp_dir):
        """Test detection of modified files."""
        FileState = indexing_models.FileState

        project_dir = temp_dir / "project"
        project_dir.mkdir()

        # Create file and state
        file1 = project_dir / "test.py"
        file1.write_text("original content")

        state = state_manager.create_state("test", str(project_dir))
        state.files[str(file1.resolve())] = FileState(
            path=str(file1.resolve()),
            content_hash=state_manager.compute_hash(file1),
            size_bytes=file1.stat().st_size,
            modified_at=datetime.fromtimestamp(file1.stat().st_mtime).isoformat(),
            indexed_at=datetime.now(UTC).isoformat(),
            chunk_count=1,
            chunk_ids=["c1"],
        )

        # Modify file (different size)
        time.sleep(0.1)  # Ensure mtime changes
        file1.write_text("modified content that is longer")

        # Detect changes
        changes = state_manager.detect_changes(state, [file1])

        assert len(changes.modified_files) == 1
        assert str(file1.resolve()) in str(changes.modified_files[0])

    def test_detect_deleted_files(self, state_manager, temp_dir):
        """Test detection of deleted files."""
        FileState = indexing_models.FileState

        project_dir = temp_dir / "project"
        project_dir.mkdir()

        # Create state with file that "existed"
        state = state_manager.create_state("test", str(project_dir))
        deleted_path = str((project_dir / "deleted.py").resolve())
        state.files[deleted_path] = FileState(
            path=deleted_path,
            content_hash="abc123",
            size_bytes=100,
            modified_at="2025-01-01T00:00:00",
            indexed_at="2025-01-01T00:01:00",
            chunk_count=1,
            chunk_ids=["c1"],
        )

        # No current files
        changes = state_manager.detect_changes(state, [])

        assert len(changes.deleted_files) == 1
        assert deleted_path in str(changes.deleted_files[0])

    def test_detect_unchanged_files(self, state_manager, temp_dir):
        """Test detection of unchanged files."""
        FileState = indexing_models.FileState

        project_dir = temp_dir / "project"
        project_dir.mkdir()

        # Create file
        file1 = project_dir / "unchanged.py"
        file1.write_text("same content")

        # Create state matching current file
        stat = file1.stat()
        state = state_manager.create_state("test", str(project_dir))
        state.files[str(file1.resolve())] = FileState(
            path=str(file1.resolve()),
            content_hash=state_manager.compute_hash(file1),
            size_bytes=stat.st_size,
            modified_at=datetime.fromtimestamp(stat.st_mtime).isoformat(),
            indexed_at=datetime.now(UTC).isoformat(),
            chunk_count=1,
            chunk_ids=["c1"],
        )

        # Detect changes
        changes = state_manager.detect_changes(state, [file1])

        assert len(changes.unchanged_files) == 1
        assert len(changes.new_files) == 0
        assert len(changes.modified_files) == 0


# =============================================================================
# State Update Tests
# =============================================================================


class TestStateUpdates:
    """Tests for state update operations."""

    def test_update_file_state(self, state_manager, temp_dir):
        """Test updating state after indexing a file."""
        project_dir = temp_dir / "project"
        project_dir.mkdir()

        file1 = project_dir / "test.py"
        file1.write_text("def test(): pass")

        state = state_manager.create_state("test", str(project_dir))

        # Update state
        chunk_ids = ["chunk1", "chunk2", "chunk3"]
        state_manager.update_file_state(state, file1, chunk_ids)

        # Verify
        file_path = str(file1.resolve())
        assert file_path in state.files
        assert state.files[file_path].chunk_count == 3
        assert state.files[file_path].chunk_ids == chunk_ids
        assert state.files[file_path].content_hash != ""

    def test_remove_file_state(self, state_manager, temp_dir):
        """Test removing file state and getting chunk IDs."""
        FileState = indexing_models.FileState

        project_dir = temp_dir / "project"
        project_dir.mkdir()

        state = state_manager.create_state("test", str(project_dir))

        # Add file state
        file_path = str((project_dir / "test.py").resolve())
        state.files[file_path] = FileState(
            path=file_path,
            content_hash="abc",
            size_bytes=100,
            modified_at="",
            indexed_at="",
            chunk_count=3,
            chunk_ids=["c1", "c2", "c3"],
        )

        # Remove and get chunk IDs
        chunk_ids = state_manager.remove_file_state(state, Path(file_path))

        assert chunk_ids == ["c1", "c2", "c3"]
        assert file_path not in state.files

    def test_get_file_chunks(self, state_manager, temp_dir):
        """Test getting chunk IDs for a file."""
        FileState = indexing_models.FileState

        project_dir = temp_dir / "project"
        project_dir.mkdir()

        state = state_manager.create_state("test", str(project_dir))

        file_path = str((project_dir / "test.py").resolve())
        state.files[file_path] = FileState(
            path=file_path,
            content_hash="abc",
            size_bytes=100,
            modified_at="",
            indexed_at="",
            chunk_count=2,
            chunk_ids=["c1", "c2"],
        )

        chunks = state_manager.get_file_chunks(state, Path(file_path))

        assert chunks == ["c1", "c2"]

    def test_get_file_chunks_not_found(self, state_manager, temp_dir):
        """Test getting chunks for non-existent file."""
        state = state_manager.create_state("test", str(temp_dir))

        chunks = state_manager.get_file_chunks(state, Path("/nonexistent/file.py"))

        assert chunks == []


# =============================================================================
# Statistics Tests
# =============================================================================


class TestStatistics:
    """Tests for statistics functionality."""

    def test_get_stats_existing_collection(self, state_manager, temp_dir):
        """Test getting stats for existing collection."""
        FileState = indexing_models.FileState

        state = state_manager.create_state("myproject", str(temp_dir))

        # Add files with different extensions
        state.files["/test.py"] = FileState(
            path="/test.py",
            content_hash="h1",
            size_bytes=100,
            modified_at="",
            indexed_at="",
            chunk_count=2,
            chunk_ids=["c1", "c2"],
        )
        state.files["/main.py"] = FileState(
            path="/main.py",
            content_hash="h2",
            size_bytes=200,
            modified_at="",
            indexed_at="",
            chunk_count=3,
            chunk_ids=["c3", "c4", "c5"],
        )
        state.files["/config.json"] = FileState(
            path="/config.json",
            content_hash="h3",
            size_bytes=50,
            modified_at="",
            indexed_at="",
            chunk_count=1,
            chunk_ids=["c6"],
        )

        state_manager.save_state(state)

        stats = state_manager.get_stats("myproject")

        assert stats["exists"] is True
        assert stats["collection"] == "myproject"
        assert stats["file_count"] == 3
        assert stats["chunk_count"] == 6
        assert ".py" in stats["extensions"]
        assert stats["extensions"][".py"] == 2
        assert ".json" in stats["extensions"]

    def test_get_stats_nonexistent_collection(self, state_manager):
        """Test getting stats for non-existent collection."""
        stats = state_manager.get_stats("nonexistent")

        assert stats["exists"] is False


# =============================================================================
# Edge Cases
# =============================================================================


class TestEdgeCases:
    """Tests for edge cases and boundary conditions."""

    def test_empty_collection_name(self, state_manager, temp_dir):
        """Test handling of empty collection name."""
        state = state_manager.create_state("", str(temp_dir))
        state_manager.save_state(state)

        loaded = state_manager.load_state("")
        assert loaded is not None

    def test_unicode_in_paths(self, state_manager, temp_dir):
        """Test handling of Unicode characters in paths."""
        project_dir = temp_dir / "проект"  # Russian "project"
        project_dir.mkdir()

        file1 = project_dir / "テスト.py"  # Japanese "test"
        file1.write_text("# Unicode test")

        state = state_manager.create_state("unicode_test", str(project_dir))
        state_manager.update_file_state(state, file1, ["chunk1"])

        assert len(state.files) == 1

        # Save and reload
        state_manager.save_state(state)
        state_manager._states.clear()
        loaded = state_manager.load_state("unicode_test")

        assert len(loaded.files) == 1

    def test_symlink_handling(self, state_manager, temp_dir):
        """Test handling of symbolic links."""
        import os

        project_dir = temp_dir / "project"
        project_dir.mkdir()

        real_file = project_dir / "real.py"
        real_file.write_text("# Real file")

        try:
            link_file = project_dir / "link.py"
            os.symlink(real_file, link_file)

            state_manager.create_state("test", str(project_dir))

            # Both should be hashable
            hash_real = state_manager.compute_hash(real_file)
            hash_link = state_manager.compute_hash(link_file)

            # Should be same (symlink resolves to same content)
            assert hash_real == hash_link
        except OSError:
            pytest.skip("Symlinks not supported on this system")

    def test_concurrent_state_access(self, state_manager, temp_dir):
        """Test that state caching handles concurrent-like access."""
        FileState = indexing_models.FileState

        state1 = state_manager.create_state("shared", str(temp_dir))
        state_manager.save_state(state1)

        # Load in "another" context (simulated by clearing cache)
        state_manager._states.clear()
        state2 = state_manager.load_state("shared")

        # Modify state2
        state2.files["/new.py"] = FileState(
            path="/new.py",
            content_hash="new",
            size_bytes=10,
            modified_at="",
            indexed_at="",
            chunk_count=1,
            chunk_ids=["c1"],
        )
        state_manager.save_state(state2)

        # Reload
        state_manager._states.clear()
        state3 = state_manager.load_state("shared")

        assert "/new.py" in state3.files

    def test_corrupted_state_file(self, state_manager, temp_dir):
        """Test handling of corrupted state file."""
        # Create state file with invalid JSON
        state_file = state_manager.state_dir / "corrupted.json"
        state_file.write_text("{ invalid json }")

        state = state_manager.load_state("corrupted")

        # Should return None, not raise
        assert state is None


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
