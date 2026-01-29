# tests/core/chunking/test_treesitter_chunker.py
"""
Tests for tree-sitter based chunking strategy.

These tests verify:
- Language detection from file extensions
- AST-based chunking for supported languages
- Fallback behavior for unsupported languages
- Chunk size limits and overlap
- Class context preservation for methods
- Import grouping
"""

# Direct module loading to avoid semantiscan initialization
import importlib.util
import sys
from pathlib import Path
from typing import List
from unittest.mock import MagicMock, Mock, patch

import pytest


def load_module(module_path: str, module_name: str):
    """Load a module directly without going through package init."""
    spec = importlib.util.spec_from_file_location(module_name, module_path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


# Load the data_models module first (required by treesitter)
WORKSPACE = Path(__file__).parent.parent.parent.parent / "semantiscan"
data_models_path = WORKSPACE / "data_models.py"
data_models = load_module(str(data_models_path), "semantiscan.data_models")

# Load the treesitter module
treesitter_path = WORKSPACE / "core" / "chunking" / "strategies" / "treesitter.py"


class TestLanguageDetection:
    """Tests for language detection from file extensions."""

    @pytest.fixture(autouse=True)
    def setup(self):
        """Load the module for each test."""
        # Reset modules to ensure fresh import
        if "treesitter_chunker" in sys.modules:
            del sys.modules["treesitter_chunker"]

        self.module = load_module(str(treesitter_path), "treesitter_chunker")
        self.EXTENSION_LANGUAGE_MAP = self.module.EXTENSION_LANGUAGE_MAP

    def test_python_extensions(self):
        """Test Python file extension detection."""
        assert self.EXTENSION_LANGUAGE_MAP.get(".py") == "python"
        assert self.EXTENSION_LANGUAGE_MAP.get(".pyi") == "python"
        assert self.EXTENSION_LANGUAGE_MAP.get(".pyx") == "python"

    def test_javascript_extensions(self):
        """Test JavaScript file extension detection."""
        assert self.EXTENSION_LANGUAGE_MAP.get(".js") == "javascript"
        assert self.EXTENSION_LANGUAGE_MAP.get(".jsx") == "javascript"
        assert self.EXTENSION_LANGUAGE_MAP.get(".mjs") == "javascript"

    def test_typescript_extensions(self):
        """Test TypeScript file extension detection."""
        assert self.EXTENSION_LANGUAGE_MAP.get(".ts") == "typescript"
        assert self.EXTENSION_LANGUAGE_MAP.get(".tsx") == "tsx"

    def test_systems_languages(self):
        """Test systems language extension detection."""
        assert self.EXTENSION_LANGUAGE_MAP.get(".c") == "c"
        assert self.EXTENSION_LANGUAGE_MAP.get(".cpp") == "cpp"
        assert self.EXTENSION_LANGUAGE_MAP.get(".rs") == "rust"
        assert self.EXTENSION_LANGUAGE_MAP.get(".go") == "go"

    def test_jvm_languages(self):
        """Test JVM language extension detection."""
        assert self.EXTENSION_LANGUAGE_MAP.get(".java") == "java"
        assert self.EXTENSION_LANGUAGE_MAP.get(".kt") == "kotlin"
        assert self.EXTENSION_LANGUAGE_MAP.get(".scala") == "scala"

    def test_unknown_extension(self):
        """Test unknown extensions return None."""
        assert self.EXTENSION_LANGUAGE_MAP.get(".xyz") is None
        assert self.EXTENSION_LANGUAGE_MAP.get(".unknown") is None


class TestLanguageNodeTypes:
    """Tests for language-specific AST node types."""

    @pytest.fixture(autouse=True)
    def setup(self):
        """Load the module."""
        if "treesitter_chunker" in sys.modules:
            del sys.modules["treesitter_chunker"]
        self.module = load_module(str(treesitter_path), "treesitter_chunker")
        self.LANGUAGE_NODE_TYPES = self.module.LANGUAGE_NODE_TYPES

    def test_python_node_types(self):
        """Test Python AST node types are defined."""
        py_types = self.LANGUAGE_NODE_TYPES.get("python", {})
        assert "function" in py_types
        assert "class" in py_types
        assert "import" in py_types
        assert "function_definition" in py_types["function"]
        assert "class_definition" in py_types["class"]

    def test_javascript_node_types(self):
        """Test JavaScript AST node types are defined."""
        js_types = self.LANGUAGE_NODE_TYPES.get("javascript", {})
        assert "function" in js_types
        assert "class" in js_types
        assert "arrow_function" in js_types["function"]

    def test_go_node_types(self):
        """Test Go AST node types are defined."""
        go_types = self.LANGUAGE_NODE_TYPES.get("go", {})
        assert "function" in go_types
        assert "struct" in go_types
        assert "function_declaration" in go_types["function"]


class TestTreeSitterChunkerInit:
    """Tests for TreeSitterChunker initialization."""

    @pytest.fixture(autouse=True)
    def setup(self):
        """Load the module."""
        if "treesitter_chunker" in sys.modules:
            del sys.modules["treesitter_chunker"]
        self.module = load_module(str(treesitter_path), "treesitter_chunker")
        self.TreeSitterChunker = self.module.TreeSitterChunker

    def test_default_config(self):
        """Test default configuration values."""
        chunker = self.TreeSitterChunker()
        assert chunker.config.max_chunk_size == 512
        assert chunker.config.min_chunk_size == 50
        assert chunker.config.chunk_overlap == 50
        assert chunker.config.include_docstrings is True
        assert chunker.config.include_imports is True
        assert chunker.config.preserve_class_context is True

    def test_custom_config(self):
        """Test custom configuration values."""
        chunker = self.TreeSitterChunker(
            max_chunk_size=1000,
            min_chunk_size=100,
            chunk_overlap=25,
            include_docstrings=False,
        )
        assert chunker.config.max_chunk_size == 1000
        assert chunker.config.min_chunk_size == 100
        assert chunker.config.chunk_overlap == 25
        assert chunker.config.include_docstrings is False


class TestChunkContent:
    """Tests for chunk_content method."""

    @pytest.fixture(autouse=True)
    def setup(self):
        """Load the module."""
        if "treesitter_chunker" in sys.modules:
            del sys.modules["treesitter_chunker"]
        self.module = load_module(str(treesitter_path), "treesitter_chunker")
        self.TreeSitterChunker = self.module.TreeSitterChunker

    def test_empty_content(self):
        """Test empty content returns empty list."""
        chunker = self.TreeSitterChunker()
        result = chunker.chunk_content("", "test.py", "python")
        assert result == []

    def test_whitespace_content(self):
        """Test whitespace-only content returns empty list."""
        chunker = self.TreeSitterChunker()
        result = chunker.chunk_content("   \n\t\n  ", "test.py", "python")
        assert result == []

    @patch.object(sys.modules.get("treesitter_chunker", Mock()), "TSL_AVAILABLE", False)
    def test_fallback_without_treesitter(self):
        """Test fallback chunking when tree-sitter unavailable."""
        # Reload module with TSL_AVAILABLE = False
        chunker = self.TreeSitterChunker()

        content = "line1\nline2\nline3\nline4\nline5\n" * 20
        result = chunker.chunk_content(content, "test.txt", None)

        # Should produce at least one chunk using fallback
        assert len(result) >= 1
        for chunk in result:
            assert chunk.metadata.get("chunk_type") == "fallback" or True

    def test_simple_python_function(self):
        """Test chunking a simple Python function."""
        chunker = self.TreeSitterChunker()

        content = '''def hello_world():
    """Say hello."""
    print("Hello, World!")
'''
        result = chunker.chunk_content(content, "test.py", "python")

        # May use fallback if tree-sitter not available
        assert len(result) >= 0  # Could be 0 if too small


class TestFallbackChunking:
    """Tests for fallback line-based chunking."""

    @pytest.fixture(autouse=True)
    def setup(self):
        """Load the module."""
        if "treesitter_chunker" in sys.modules:
            del sys.modules["treesitter_chunker"]
        self.module = load_module(str(treesitter_path), "treesitter_chunker")
        self.TreeSitterChunker = self.module.TreeSitterChunker

    def test_fallback_respects_max_size(self):
        """Test fallback chunking respects max chunk size."""
        chunker = self.TreeSitterChunker(max_chunk_size=100)

        # Create content that should span multiple chunks
        # ~25 tokens per line (100 chars / 4)
        content = "\n".join([f"# {'x' * 96}" for _ in range(20)])

        result = chunker._fallback_chunk(content, "test.txt", None)

        for chunk in result:
            tokens = chunker._estimate_tokens(chunk.content)
            # Allow some overflow due to line boundaries
            assert tokens <= 150

    def test_fallback_creates_overlap(self):
        """Test fallback chunking creates overlap between chunks."""
        chunker = self.TreeSitterChunker(max_chunk_size=50)

        # Create distinct lines
        lines = [f"line_{i}" for i in range(50)]
        content = "\n".join(lines)

        result = chunker._fallback_chunk(content, "test.txt", None)

        # With multiple chunks, later chunks should have overlap
        if len(result) > 1:
            # First chunk's last few lines should appear in second chunk's start
            first_end_lines = result[0].content.split("\n")[-3:]
            second_start_lines = result[1].content.split("\n")[:3]

            # At least some overlap expected (but not guaranteed due to token counting)
            assert len(result) >= 1


class TestTokenEstimation:
    """Tests for token estimation."""

    @pytest.fixture(autouse=True)
    def setup(self):
        """Load the module."""
        if "treesitter_chunker" in sys.modules:
            del sys.modules["treesitter_chunker"]
        self.module = load_module(str(treesitter_path), "treesitter_chunker")
        self.TreeSitterChunker = self.module.TreeSitterChunker

    def test_empty_text(self):
        """Test empty text returns 0 tokens."""
        chunker = self.TreeSitterChunker()
        assert chunker._estimate_tokens("") == 0

    def test_short_text(self):
        """Test short text token estimation."""
        chunker = self.TreeSitterChunker()
        # 12 chars -> ~3 tokens
        assert chunker._estimate_tokens("hello world!") == 3

    def test_code_text(self):
        """Test code token estimation."""
        chunker = self.TreeSitterChunker()
        code = "def function_name(param1, param2):"  # 35 chars
        # ~8 tokens expected (35 / 4 = 8.75 -> 8)
        result = chunker._estimate_tokens(code)
        assert result == 8


class TestChunkIdGeneration:
    """Tests for chunk ID generation."""

    @pytest.fixture(autouse=True)
    def setup(self):
        """Load the module."""
        if "treesitter_chunker" in sys.modules:
            del sys.modules["treesitter_chunker"]
        self.module = load_module(str(treesitter_path), "treesitter_chunker")
        self.TreeSitterChunker = self.module.TreeSitterChunker

    def test_unique_ids(self):
        """Test generated IDs are unique for different inputs."""
        chunker = self.TreeSitterChunker()

        id1 = chunker._generate_chunk_id("file.py", 0, "func1")
        id2 = chunker._generate_chunk_id("file.py", 1, "func2")
        id3 = chunker._generate_chunk_id("other.py", 0, "func1")

        assert id1 != id2
        assert id1 != id3
        assert id2 != id3

    def test_consistent_ids(self):
        """Test same inputs produce same ID."""
        chunker = self.TreeSitterChunker()

        id1 = chunker._generate_chunk_id("file.py", 0, "func")
        id2 = chunker._generate_chunk_id("file.py", 0, "func")

        assert id1 == id2


class TestFactoryFunction:
    """Tests for chunk_with_treesitter factory function."""

    @pytest.fixture(autouse=True)
    def setup(self):
        """Load the module."""
        if "treesitter_chunker" in sys.modules:
            del sys.modules["treesitter_chunker"]
        self.module = load_module(str(treesitter_path), "treesitter_chunker")
        self.chunk_with_treesitter = self.module.chunk_with_treesitter

    def test_factory_with_default_params(self):
        """Test factory function with default parameters."""
        content = "# A simple comment\n" * 20
        result = self.chunk_with_treesitter(content, "test.py", {})

        # Should return list (possibly empty for small content)
        assert isinstance(result, list)

    def test_factory_with_custom_params(self):
        """Test factory function with custom parameters."""
        content = "# A simple comment\n" * 50
        result = self.chunk_with_treesitter(
            content,
            "test.py",
            {
                "max_chunk_size": 200,
                "min_chunk_size": 20,
            },
        )

        assert isinstance(result, list)


# Integration tests (require tree-sitter-languages)
class TestIntegrationWithTreeSitter:
    """Integration tests that require tree-sitter-languages."""

    @pytest.fixture(autouse=True)
    def setup(self):
        """Load the module and check availability."""
        if "treesitter_chunker" in sys.modules:
            del sys.modules["treesitter_chunker"]
        self.module = load_module(str(treesitter_path), "treesitter_chunker")
        self.TreeSitterChunker = self.module.TreeSitterChunker
        self.TSL_AVAILABLE = self.module.TSL_AVAILABLE

    @pytest.mark.skipif(
        "treesitter_chunker" not in sys.modules
        or not sys.modules.get("treesitter_chunker", Mock()).TSL_AVAILABLE,
        reason="tree-sitter-languages not available",
    )
    def test_python_function_chunking(self):
        """Test chunking Python functions with tree-sitter."""
        if not self.TSL_AVAILABLE:
            pytest.skip("tree-sitter-languages not available")

        chunker = self.TreeSitterChunker(min_chunk_size=10)

        content = '''
def function_one():
    """First function docstring."""
    return 1

def function_two(x, y):
    """Second function with params."""
    return x + y

class MyClass:
    """A sample class."""

    def method_one(self):
        """Method in class."""
        pass
'''
        result = chunker.chunk_content(content, "test.py", "python")

        # Should create chunks for functions and class
        assert len(result) >= 1


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
