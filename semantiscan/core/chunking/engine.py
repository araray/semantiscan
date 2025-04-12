import os
import logging
from pathlib import Path
from typing import List, Optional, Tuple, Dict, Any

# Import config and data models
from ...config.models import ChunkingConfig
from ...data_models import Chunk

# Import strategy functions
from .strategies.agnostic_strategy import agnostic_strategy_map
from .strategies.format_strategy import format_strategy_map
# ANTLR import will be added in Phase 3
# from .strategies.antlr_strategy import antlr_strategy_map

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
        self.extension_map = {}
        strategies = self.config.strategies or {}

        for strategy_name, strategy_conf in strategies.items():
            # Determine type (format, agnostic, later antlr)
            strategy_type = None
            if strategy_conf.parser:
                strategy_type = "format"
                func = format_strategy_map.get(strategy_conf.parser)
                params_key = None # Format parsers don't have specific params in this phase
            elif strategy_conf.method:
                strategy_type = "agnostic"
                func = agnostic_strategy_map.get(strategy_conf.method)
                params_key = strategy_conf.method # e.g., "RecursiveSplitter"
            # Add ANTLR condition later
            # elif strategy_conf.grammar:
            #     strategy_type = "antlr"
            #     func = antlr_strategy_map.get(strategy_name) # Assuming map keys match strategy names
            #     params_key = strategy_name # Use strategy name for ANTLR params? TBD
            else:
                logger.warning(f"Strategy '{strategy_name}' has no defined parser, method, or grammar. Skipping.")
                continue

            if func is None:
                logger.warning(f"No implementation found for strategy/parser/method '{strategy_name}/{strategy_conf.parser or strategy_conf.method}'. Skipping extensions {strategy_conf.extensions}")
                continue

            # Get parameters for the strategy method if applicable
            params = {}
            if params_key and hasattr(self.config.parameters, params_key):
                 params = getattr(self.config.parameters, params_key).model_dump()


            for ext in strategy_conf.extensions:
                if ext in self.extension_map:
                    logger.warning(f"Extension '{ext}' is defined in multiple strategies. Overwriting with '{strategy_name}'.")
                self.extension_map[ext.lower()] = {
                    "function": func,
                    "params": params,
                    "type": strategy_type,
                    "name": strategy_name # Store the original strategy name
                }
        logger.info(f"Built extension map with {len(self.extension_map)} entries.")


    def get_strategy(self, file_path: str) -> Optional[Tuple[callable, Dict[str, Any]]]:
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
            logger.debug(f"Strategy found for {file_path} (ext: {extension}): {strategy_info.get('name')}")
            return strategy_info["function"], strategy_info["params"]
        else:
            # Fallback to default strategy
            default_method = self.config.default_strategy
            logger.debug(f"No specific strategy for {file_path} (ext: {extension}). Using default: {default_method}")
            func = agnostic_strategy_map.get(default_method)
            if func:
                params = {}
                if hasattr(self.config.parameters, default_method):
                    params = getattr(self.config.parameters, default_method).model_dump()
                return func, params
            else:
                logger.error(f"Default chunking strategy method '{default_method}' not found in implementations.")
                return None


    def chunk_file(self, file_path: str) -> List[Chunk]:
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
            with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
                content = f.read()
            if not content:
                 logger.debug(f"File is empty, skipping chunking: {file_path}")
                 return []

            return chunk_func(content=content, file_path=file_path, params=params)

        except FileNotFoundError:
            logger.error(f"File not found during chunking: {file_path}")
            return []
        except Exception as e:
            logger.error(f"Failed to read or chunk file {file_path}: {e}", exc_info=True)
            return []
