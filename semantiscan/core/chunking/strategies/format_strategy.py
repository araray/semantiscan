# semantiscan/core/chunking/strategies/format_strategy.py
import json
import logging
from typing import Any

import toml
import yaml

# Import base data model
from semantiscan.data_models import Chunk

# Import fallback strategy
from .agnostic_strategy import chunk_as_whole_file

logger = logging.getLogger(__name__)

# --- Format-Specific Chunking Strategies ---


def chunk_yaml(content: str, file_path: str, params: dict[str, Any]) -> list[Chunk]:
    """
    Chunks a YAML file. Current strategy: one chunk per document in the stream.
    Alternative: could chunk based on top-level keys if only one document.
    """
    logger.debug(f"Applying PyYAML parser to {file_path}")
    chunks = []
    try:
        # PyYAML safe_load_all handles multi-document streams
        yaml_docs = list(yaml.safe_load_all(content))
        for i, doc in enumerate(yaml_docs):
            if doc is None:
                continue  # Skip empty documents

            # Convert the parsed doc back to a string for the chunk content
            # Use sort_keys=False to maintain original order where possible
            # Use default_flow_style=None for block style where appropriate
            try:
                doc_content = yaml.dump(
                    doc, sort_keys=False, default_flow_style=None, allow_unicode=True
                )
            except Exception as dump_e:
                logger.warning(
                    f"Could not dump YAML doc {i} for {file_path}, using basic string representation: {dump_e}"
                )
                doc_content = str(doc)  # Fallback

            if doc_content.strip():
                chunk_id = f"{file_path}::yaml_doc:{i}"
                metadata = {
                    "file_path": file_path,
                    "document_index": i,
                    "chunk_method": "PyYAML",
                    "format": "yaml",
                }
                chunks.append(Chunk(id=chunk_id, content=doc_content, metadata=metadata))

        logger.debug(f"Created {len(chunks)} chunks using PyYAML for {file_path}")
        return chunks
    except yaml.YAMLError as e:
        # Log the specific YAML error
        logger.error(
            f"Error parsing YAML file {file_path}: {e}", exc_info=False
        )  # Keep traceback concise
        # Fallback: treat as whole file
        logger.warning(f"Falling back to WholeFile chunking for invalid YAML: {file_path}")
        return chunk_as_whole_file(content, file_path, {})  # Use imported fallback
    except Exception as e:
        logger.error(f"Unexpected error chunking YAML {file_path}: {e}", exc_info=True)
        return []


def chunk_json(content: str, file_path: str, params: dict[str, Any]) -> list[Chunk]:
    """
    Chunks a JSON file. Current strategy: treat the whole file as one chunk.
    Includes fallback for JSONDecodeError.
    """
    logger.debug(f"Applying JSON parser to {file_path}")
    try:
        # Validate JSON first
        json_data = json.loads(content)  # This is where the original error occurred
        # For now, treat the whole valid JSON as one chunk
        # Re-serialize for consistent formatting in the chunk content
        chunk_content = json.dumps(json_data, indent=2)  # Pretty print

        chunk_id = f"{file_path}::json_whole"
        metadata = {"file_path": file_path, "chunk_method": "JSON", "format": "json"}
        chunk = Chunk(id=chunk_id, content=chunk_content, metadata=metadata)
        logger.debug(f"Created 1 chunk using JSON parser for {file_path}")
        return [chunk]

    except json.JSONDecodeError as e:
        # Log the specific JSON error
        logger.error(
            f"Error parsing JSON file {file_path}: {e}", exc_info=False
        )  # Keep traceback concise
        # Fallback: treat as whole file
        logger.warning(f"Falling back to WholeFile chunking for invalid JSON: {file_path}")
        return chunk_as_whole_file(content, file_path, {})  # Use imported fallback
    except Exception as e:
        logger.error(f"Unexpected error chunking JSON {file_path}: {e}", exc_info=True)
        return []


def chunk_toml(content: str, file_path: str, params: dict[str, Any]) -> list[Chunk]:
    """
    Chunks a TOML file. Current strategy: treat the whole file as one chunk.
    Includes fallback for TomlDecodeError.
    """
    logger.debug(f"Applying TOML parser to {file_path}")
    try:
        # Validate TOML
        toml_data = toml.loads(content)
        # Treat the whole valid TOML as one chunk
        # Use the original content as TOML serialization can change comments/order
        chunk_id = f"{file_path}::toml_whole"
        metadata = {"file_path": file_path, "chunk_method": "TOML", "format": "toml"}
        chunk = Chunk(id=chunk_id, content=content, metadata=metadata)  # Use original content
        logger.debug(f"Created 1 chunk using TOML parser for {file_path}")
        return [chunk]

    except toml.TomlDecodeError as e:
        # Log the specific TOML error
        logger.error(
            f"Error parsing TOML file {file_path}: {e}", exc_info=False
        )  # Keep traceback concise
        # Fallback: treat as whole file
        logger.warning(f"Falling back to WholeFile chunking for invalid TOML: {file_path}")
        return chunk_as_whole_file(content, file_path, {})  # Use imported fallback
    except Exception as e:
        logger.error(f"Unexpected error chunking TOML {file_path}: {e}", exc_info=True)
        return []


# Mapping from parser names in config to functions
format_strategy_map = {
    "PyYAML": chunk_yaml,
    "JSON": chunk_json,
    "TOML": chunk_toml,
}
