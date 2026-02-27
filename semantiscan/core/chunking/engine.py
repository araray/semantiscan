# semantiscan/core/chunking/engine.py
import logging
from pathlib import Path
from typing import Any

# Import config and data models
from semantiscan.config_models import ChunkingConfig

# Import strategy functions
from semantiscan.core.chunking.strategies.agnostic_strategy import agnostic_strategy_map
from semantiscan.core.chunking.strategies.antlr_strategy import chunk_with_antlr
from semantiscan.core.chunking.strategies.format_strategy import format_strategy_map
from semantiscan.models.chunks import Chunk

logger = logging.getLogger(__name__)


class ChunkingEngine:
    """Determines and applies the appropriate chunking strategy for a file."""

    def __init__(self, config: ChunkingConfig):
        """
        Initializes the ChunkingEngine with chunking configuration.

        Args:
            config: The chunking configuration object.
        """
        self.config = config
        self._build_extension_map()

    def _build_extension_map(self):
        """Builds a map from file extensions to strategy details for quick lookup."""
        self.extension_map: dict[str, dict[str, Any]] = {}
        strategies = self.config.strategies or {}

        for strategy_name, strategy_conf in strategies.items():
            strategy_type: str | None = None
            func: callable | None = None
            params: dict[str, Any] = {}
            params_key: str | None = None  # Key to look up in config.parameters

            # Handle simple string strategy values (dict[str, str] config format)
            # In this format, strategy_name is the file extension and strategy_conf
            # is the strategy method name (e.g., ".py": "RecursiveSplitter")
            if isinstance(strategy_conf, str):
                method_name = strategy_conf
                # Check agnostic strategies first (most common)
                if method_name in agnostic_strategy_map:
                    strategy_type = "agnostic"
                    func = agnostic_strategy_map[method_name]
                    params_key = method_name
                elif method_name in format_strategy_map:
                    strategy_type = "format"
                    func = format_strategy_map[method_name]
                else:
                    logger.warning(
                        f"Strategy '{method_name}' for extension '{strategy_name}' not found "
                        f"in any strategy map. Skipping."
                    )
                    continue

                # In simple mode, strategy_name IS the extension
                ext_lower = strategy_name.lower()
                if not ext_lower.startswith("."):
                    ext_lower = f".{ext_lower}"

                # Get parameters from config.parameters dict
                if params_key:
                    strategy_params = (
                        self.config.parameters.get(params_key, {})
                        if isinstance(self.config.parameters, dict)
                        else {}
                    )
                    if isinstance(strategy_params, dict):
                        params.update(strategy_params)

                self.extension_map[ext_lower] = {
                    "name": method_name,
                    "type": strategy_type,
                    "function": func,
                    "params": params,
                }
                logger.debug(
                    f"Mapping extension '{ext_lower}' to {strategy_type} strategy '{method_name}'"
                )
                continue

            # Rich strategy object format (original path)
            if strategy_conf.grammar and strategy_conf.entry_points:
                strategy_type = "antlr"
                func = chunk_with_antlr
                # ANTLR params are directly in the strategy config (grammar, entry_points)
                params = {
                    "grammar": strategy_conf.grammar,
                    "entry_points": strategy_conf.entry_points,
                }
                params_key = None  # No generic params for ANTLR in config.parameters
                logger.debug(
                    f"Mapping ANTLR strategy '{strategy_name}' for extensions {strategy_conf.extensions}"
                )

            elif strategy_conf.parser:
                strategy_type = "format"
                func = format_strategy_map.get(strategy_conf.parser)
                params_key = None  # Format parsers don't have specific params in this phase
                logger.debug(
                    f"Mapping Format strategy '{strategy_name}' (parser: {strategy_conf.parser}) for extensions {strategy_conf.extensions}"
                )

            elif strategy_conf.method:
                strategy_type = "agnostic"
                func = agnostic_strategy_map.get(strategy_conf.method)
                params_key = strategy_conf.method  # e.g., "RecursiveSplitter"
                logger.debug(
                    f"Mapping Agnostic strategy '{strategy_name}' (method: {strategy_conf.method}) for extensions {strategy_conf.extensions}"
                )

            else:
                logger.warning(
                    f"Strategy '{strategy_name}' has no defined parser, method, or grammar/entry_points. Skipping."
                )
                continue

            if func is None:
                logger.warning(
                    f"No implementation found for strategy '{strategy_name}' (type: {strategy_type}, detail: {strategy_conf.parser or strategy_conf.method or strategy_conf.grammar}). Skipping extensions {strategy_conf.extensions}"
                )
                continue

            # Get parameters for the strategy method if applicable (only for agnostic now)
            if params_key and hasattr(self.config.parameters, params_key):
                # Merge specific params (like grammar/entry_points) with generic ones if needed in future
                # For now, params_key only exists for agnostic, so this just gets agnostic params
                params.update(getattr(self.config.parameters, params_key).model_dump())

            for ext in strategy_conf.extensions:
                ext_lower = ext.lower()
                if ext_lower in self.extension_map:
                    logger.warning(
                        f"Extension '{ext_lower}' is defined in multiple strategies. Overwriting with '{strategy_name}'. Previous: '{self.extension_map[ext_lower].get('name')}'"
                    )

                self.extension_map[ext_lower] = {
                    "function": func,
                    "params": params.copy(),  # Use copy to avoid modification issues
                    "type": strategy_type,
                    "name": strategy_name,  # Store the original strategy name
                }

        logger.info(f"Built extension map with {len(self.extension_map)} entries.")
        logger.debug(f"Extension map keys: {list(self.extension_map.keys())}")

    def get_strategy(self, file_path: str) -> tuple[callable, dict[str, Any]] | None:
        """
        Determines the chunking function and parameters for a given file path.

        Args:
            file_path: The path to the file.

        Returns:
            A tuple containing the chunking function and its parameters, or None if no strategy applies.
        """
        extension = Path(file_path).suffix.lower()
        if not extension:
            logger.debug(f"File has no extension: {file_path}. Using default strategy.")
            strategy_info = None
        else:
            strategy_info = self.extension_map.get(extension)

        if strategy_info:
            logger.debug(
                f"Strategy found for {file_path} (ext: {extension}): {strategy_info.get('name')} (type: {strategy_info.get('type')})"
            )
            return strategy_info["function"], strategy_info["params"]
        else:
            # Fallback to default strategy (must be an agnostic method name)
            default_method = self.config.default_strategy
            logger.debug(
                f"No specific strategy for {file_path} (ext: {extension}). Using default agnostic method: {default_method}"
            )
            func = agnostic_strategy_map.get(default_method)
            if func:
                params = {}
                # Support both dict and object-based parameters
                if isinstance(self.config.parameters, dict):
                    strategy_params = self.config.parameters.get(default_method, {})
                    if isinstance(strategy_params, dict):
                        params.update(strategy_params)
                elif hasattr(self.config.parameters, default_method):
                    params = getattr(self.config.parameters, default_method).model_dump()
                return func, params
            else:
                logger.error(
                    f"Default chunking strategy method '{default_method}' not found in agnostic implementations."
                )
                return None

    def chunk_file(self, file_path: str) -> list[Chunk]:
        """
        Reads a file, determines the strategy, and chunks its content.

        Args:
            file_path: The path to the file to chunk.

        Returns:
            A list of Chunk objects generated from the file.
        """
        strategy_info = self.get_strategy(file_path)
        if not strategy_info:
            logger.warning(f"Could not determine chunking strategy for {file_path}. Skipping.")
            return []

        chunk_func, params = strategy_info

        try:
            # Read file content (handle potential encoding issues)
            try:
                with open(file_path, encoding="utf-8") as f:
                    content = f.read()
            except UnicodeDecodeError:
                logger.warning(f"UTF-8 decoding failed for {file_path}. Trying 'latin-1'.")
                with open(file_path, encoding="latin-1") as f:
                    content = f.read()
            except Exception as read_e:
                logger.error(f"Failed to read file {file_path}: {read_e}", exc_info=True)
                return []

            if not content:
                logger.debug(f"File is empty, skipping chunking: {file_path}")
                return []

            # Execute the selected chunking function
            return chunk_func(content=content, file_path=file_path, params=params)

        except FileNotFoundError:
            logger.error(f"File not found during chunking: {file_path}")
            return []
        except Exception as e:
            logger.error(
                f"Failed to chunk file {file_path} using strategy {chunk_func.__name__}: {e}",
                exc_info=True,
            )
            return []
