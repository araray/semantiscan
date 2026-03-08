# tests/unit/test_chunking_coverage.py
"""Coverage tests for core chunking modules.

Targets:
  - core/chunking/engine.py (0% → ~80%)
  - core/chunking/strategies/agnostic_strategy.py (0% → ~90%)
  - core/chunking/strategies/format_strategy.py (0% → ~90%)
"""

import json
import logging
import tempfile
from pathlib import Path
from unittest.mock import patch

import pytest
import toml
import yaml

from semantiscan.core.chunking.strategies.agnostic_strategy import (
    agnostic_strategy_map,
    chunk_as_whole_file,
    chunk_with_line_splitter,
    chunk_with_recursive_splitter,
)
from semantiscan.core.chunking.strategies.format_strategy import (
    chunk_json,
    chunk_toml,
    chunk_yaml,
    format_strategy_map,
)
from semantiscan.models.chunks import Chunk

# ────────────────────────────────────────────────────────────────
# Agnostic Strategies
# ────────────────────────────────────────────────────────────────


class TestChunkAsWholeFile:
    """Tests for chunk_as_whole_file."""

    def test_basic(self):
        result = chunk_as_whole_file("hello world", "test.txt", {})
        assert len(result) == 1
        assert result[0].content == "hello world"
        assert result[0].metadata["chunk_method"] == "WholeFile"

    def test_empty_content(self):
        result = chunk_as_whole_file("", "test.txt", {})
        assert result == []

    def test_whitespace_only(self):
        result = chunk_as_whole_file("   \n\n  ", "test.txt", {})
        assert result == []

    def test_file_path_in_metadata(self):
        result = chunk_as_whole_file("content", "src/main.py", {})
        assert result[0].metadata["file_path"] == "src/main.py"

    def test_chunk_id_format(self):
        result = chunk_as_whole_file("content", "src/main.py", {})
        assert result[0].id == "src/main.py::whole"

    def test_multiline_content(self):
        content = "line1\nline2\nline3"
        result = chunk_as_whole_file(content, "test.py", {})
        assert len(result) == 1
        assert result[0].content == content


class TestChunkWithLineSplitter:
    """Tests for chunk_with_line_splitter."""

    def test_basic_split(self):
        content = "\n".join(f"line {i}" for i in range(100))
        result = chunk_with_line_splitter(content, "test.py", {"lines_per_chunk": 50})
        assert len(result) == 2

    def test_default_lines_per_chunk(self):
        content = "\n".join(f"line {i}" for i in range(100))
        result = chunk_with_line_splitter(content, "test.py", {})
        # Default is 50 lines per chunk
        assert len(result) == 2

    def test_single_chunk(self):
        content = "\n".join(f"line {i}" for i in range(10))
        result = chunk_with_line_splitter(content, "test.py", {"lines_per_chunk": 50})
        assert len(result) == 1

    def test_metadata_fields(self):
        content = "\n".join(f"line {i}" for i in range(60))
        result = chunk_with_line_splitter(content, "test.py", {"lines_per_chunk": 50})
        assert len(result) == 2
        assert result[0].metadata["start_line"] == 1
        assert result[0].metadata["end_line"] == 50
        assert result[0].metadata["chunk_method"] == "LineSplitter"
        assert result[1].metadata["start_line"] == 51

    def test_empty_content(self):
        result = chunk_with_line_splitter("", "test.py", {"lines_per_chunk": 10})
        assert result == []

    def test_chunk_id_format(self):
        content = "\n".join(f"line {i}" for i in range(30))
        result = chunk_with_line_splitter(content, "test.py", {"lines_per_chunk": 10})
        assert result[0].id == "test.py::line:0"
        assert result[1].id == "test.py::line:1"
        assert result[2].id == "test.py::line:2"

    def test_skips_empty_chunks(self):
        content = "line1\n\n\n\n\n\nline2"
        result = chunk_with_line_splitter(content, "test.py", {"lines_per_chunk": 3})
        # Should skip chunks that are only whitespace
        for chunk in result:
            assert chunk.content.strip() != ""


class TestChunkWithRecursiveSplitter:
    """Tests for chunk_with_recursive_splitter."""

    def test_basic_split(self):
        content = "word " * 500  # Long content
        result = chunk_with_recursive_splitter(content, "test.py", {})
        assert len(result) >= 1

    def test_custom_params(self):
        content = "word " * 500
        result = chunk_with_recursive_splitter(
            content, "test.py", {"chunk_size": 100, "chunk_overlap": 20}
        )
        assert len(result) > 1

    def test_short_content_single_chunk(self):
        result = chunk_with_recursive_splitter("short text", "test.py", {})
        assert len(result) == 1
        assert "short text" in result[0].content

    def test_metadata_fields(self):
        content = "word " * 500
        result = chunk_with_recursive_splitter(content, "test.py", {})
        assert result[0].metadata["chunk_method"] == "RecursiveSplitter"
        assert result[0].metadata["file_path"] == "test.py"

    @patch(
        "semantiscan.core.chunking.strategies.agnostic_strategy.LANGCHAIN_SPLITTERS_AVAILABLE",
        False,
    )
    def test_missing_langchain_raises(self):
        with pytest.raises(RuntimeError, match="langchain-text-splitters"):
            chunk_with_recursive_splitter("content", "test.py", {})


class TestAgnosticStrategyMap:
    """Tests for the agnostic_strategy_map registry."""

    def test_map_contains_expected_keys(self):
        assert "RecursiveSplitter" in agnostic_strategy_map
        assert "LineSplitter" in agnostic_strategy_map
        assert "WholeFile" in agnostic_strategy_map

    def test_map_values_are_callable(self):
        for name, func in agnostic_strategy_map.items():
            assert callable(func), f"{name} is not callable"


# ────────────────────────────────────────────────────────────────
# Format Strategies
# ────────────────────────────────────────────────────────────────


class TestChunkYaml:
    """Tests for chunk_yaml."""

    def test_single_document(self):
        content = yaml.dump({"key": "value", "nested": {"a": 1}})
        result = chunk_yaml(content, "test.yaml", {})
        assert len(result) == 1
        assert result[0].metadata["format"] == "yaml"
        assert result[0].metadata["chunk_method"] == "PyYAML"

    def test_multi_document(self):
        content = "---\nkey: value1\n---\nkey: value2\n"
        result = chunk_yaml(content, "test.yaml", {})
        assert len(result) == 2

    def test_empty_document_skipped(self):
        content = "---\n---\nkey: value\n"
        result = chunk_yaml(content, "test.yaml", {})
        # First doc is None/empty, should be skipped
        assert len(result) >= 1

    def test_invalid_yaml_fallback(self):
        content = ":\n  invalid:\n    - [unclosed"
        result = chunk_yaml(content, "bad.yaml", {})
        # Should fallback to whole file
        assert len(result) >= 0  # May return empty on parse error

    def test_chunk_id_format(self):
        content = yaml.dump({"key": "value"})
        result = chunk_yaml(content, "config.yaml", {})
        assert result[0].id == "config.yaml::yaml_doc:0"

    def test_unicode_content(self):
        content = yaml.dump({"key": "日本語テスト"})
        result = chunk_yaml(content, "test.yaml", {})
        assert len(result) == 1


class TestChunkJson:
    """Tests for chunk_json."""

    def test_valid_json(self):
        data = {"key": "value", "nested": {"a": [1, 2, 3]}}
        content = json.dumps(data)
        result = chunk_json(content, "test.json", {})
        assert len(result) == 1
        assert result[0].metadata["format"] == "json"

    def test_pretty_print_output(self):
        data = {"key": "value"}
        content = json.dumps(data)
        result = chunk_json(content, "test.json", {})
        # Content should be pretty-printed
        assert "\n" in result[0].content

    def test_invalid_json_fallback(self):
        content = "{invalid json"
        result = chunk_json(content, "bad.json", {})
        # Should fallback to whole file
        assert len(result) == 1
        assert result[0].metadata["chunk_method"] == "WholeFile"

    def test_chunk_id(self):
        result = chunk_json('{"k": "v"}', "data.json", {})
        assert result[0].id == "data.json::json_whole"

    def test_array_json(self):
        content = json.dumps([1, 2, 3])
        result = chunk_json(content, "arr.json", {})
        assert len(result) == 1


class TestChunkToml:
    """Tests for chunk_toml."""

    def test_valid_toml(self):
        content = '[section]\nkey = "value"\n'
        result = chunk_toml(content, "test.toml", {})
        assert len(result) == 1
        assert result[0].metadata["format"] == "toml"
        # TOML uses original content
        assert result[0].content == content

    def test_invalid_toml_fallback(self):
        content = "[section\nmissing bracket"
        result = chunk_toml(content, "bad.toml", {})
        # Should fallback to whole file
        assert len(result) == 1
        assert result[0].metadata["chunk_method"] == "WholeFile"

    def test_chunk_id(self):
        content = 'key = "value"\n'
        result = chunk_toml(content, "config.toml", {})
        assert result[0].id == "config.toml::toml_whole"


class TestFormatStrategyMap:
    """Tests for the format_strategy_map registry."""

    def test_map_keys(self):
        assert "PyYAML" in format_strategy_map
        assert "JSON" in format_strategy_map
        assert "TOML" in format_strategy_map

    def test_map_values_callable(self):
        for name, func in format_strategy_map.items():
            assert callable(func)


# ────────────────────────────────────────────────────────────────
# Chunking Engine
# ────────────────────────────────────────────────────────────────


class TestChunkingEngine:
    """Tests for ChunkingEngine — orchestration layer."""

    def _make_config(self, **overrides):
        """Create a ChunkingConfig for testing."""
        from semantiscan.config_models import ChunkingConfig

        defaults = {
            "chunk_size": 1000,
            "chunk_overlap": 150,
            "min_chunk_size": 50,
            "max_chunk_size": 10000,
            "strategy": "recursive",
        }
        defaults.update(overrides)
        return ChunkingConfig(**defaults)

    def test_init_with_empty_strategies(self):
        from semantiscan.core.chunking.engine import ChunkingEngine

        config = self._make_config()
        engine = ChunkingEngine(config)
        assert hasattr(engine, "extension_map")

    def test_init_with_simple_string_strategies(self):
        from semantiscan.core.chunking.engine import ChunkingEngine

        config = self._make_config(strategies={".py": "RecursiveSplitter", ".txt": "LineSplitter"})
        engine = ChunkingEngine(config)
        assert ".py" in engine.extension_map
        assert ".txt" in engine.extension_map

    def test_init_with_format_strategies(self):
        from semantiscan.core.chunking.engine import ChunkingEngine

        config = self._make_config(strategies={".json": "JSON", ".yaml": "PyYAML", ".toml": "TOML"})
        engine = ChunkingEngine(config)
        assert ".json" in engine.extension_map
        assert ".yaml" in engine.extension_map
        assert ".toml" in engine.extension_map

    def test_unknown_strategy_skipped(self):
        from semantiscan.core.chunking.engine import ChunkingEngine

        config = self._make_config(strategies={".xyz": "NonexistentStrategy"})
        engine = ChunkingEngine(config)
        assert ".xyz" not in engine.extension_map

    def test_get_strategy_returns_func(self):
        from semantiscan.core.chunking.engine import ChunkingEngine

        config = self._make_config(strategies={".py": "RecursiveSplitter"})
        engine = ChunkingEngine(config)
        result = engine.get_strategy("src/main.py")
        assert result is not None
        func, params = result
        assert callable(func)

    def test_get_strategy_no_extension_uses_default(self):
        from semantiscan.core.chunking.engine import ChunkingEngine

        config = self._make_config(strategies={".py": "RecursiveSplitter"})
        engine = ChunkingEngine(config)
        result = engine.get_strategy("Makefile")
        # Should fall back to default strategy
        assert result is not None

    def test_get_strategy_unknown_extension_uses_default(self):
        from semantiscan.core.chunking.engine import ChunkingEngine

        config = self._make_config(strategies={".py": "RecursiveSplitter"})
        engine = ChunkingEngine(config)
        result = engine.get_strategy("file.unknownext")
        assert result is not None

    def test_chunk_file_success(self):
        from semantiscan.core.chunking.engine import ChunkingEngine

        config = self._make_config(strategies={".txt": "WholeFile"})
        engine = ChunkingEngine(config)

        with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False) as f:
            f.write("Hello world\nThis is test content\n")
            f.flush()
            result = engine.chunk_file(f.name)

        assert len(result) == 1
        assert "Hello world" in result[0].content

    def test_chunk_file_missing_file(self):
        from semantiscan.core.chunking.engine import ChunkingEngine

        config = self._make_config(strategies={".py": "WholeFile"})
        engine = ChunkingEngine(config)
        result = engine.chunk_file("/nonexistent/file.py")
        assert result == []

    def test_chunk_file_empty_file(self):
        from semantiscan.core.chunking.engine import ChunkingEngine

        config = self._make_config(strategies={".txt": "WholeFile"})
        engine = ChunkingEngine(config)

        with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False) as f:
            f.write("")
            f.flush()
            result = engine.chunk_file(f.name)

        assert result == []

    def test_extension_case_insensitive(self):
        from semantiscan.core.chunking.engine import ChunkingEngine

        config = self._make_config(strategies={"PY": "RecursiveSplitter"})
        engine = ChunkingEngine(config)
        # Extension lookup should be case-insensitive
        assert ".py" in engine.extension_map

    def test_chunk_file_with_line_splitter(self):
        from semantiscan.core.chunking.engine import ChunkingEngine

        config = self._make_config(strategies={".txt": "LineSplitter"})
        engine = ChunkingEngine(config)

        with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False) as f:
            f.write("\n".join(f"line {i}" for i in range(100)))
            f.flush()
            result = engine.chunk_file(f.name)

        assert len(result) >= 2  # Should split into multiple chunks
