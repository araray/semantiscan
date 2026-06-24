# semantiscan/pipelines/query_utils.py
"""
Utility functions for the Query Pipeline.

This module provides helper functions for tokenization, text estimation,
and other utility operations used by the query pipeline.
"""

import logging
from collections.abc import Callable

from llmcore.tokens import count_tokens

logger = logging.getLogger(__name__)


def get_tokenizer(
    tokenizer_name: str | None, model_name: str | None = None
) -> Callable[[str], int]:
    """Return a token-counting callable backed by LLMCore.

    ``tokenizer_name`` is retained for configuration compatibility; tokenizer
    selection now belongs to :mod:`llmcore.tokens` and is model-aware when
    ``model_name`` is provided.

    Args:
        tokenizer_name: The specific name of the tokenizer to load (e.g., "cl100k_base").
                       If None, attempts to infer from `model_name` or use fallback.
        model_name: The name of the LLM model (e.g., "gpt-4", "gpt-3.5-turbo").
                    Used to infer the appropriate tokenizer if `tokenizer_name` is not provided.

    Returns:
        A callable function that takes a string and returns an integer token
        count using LLMCore's precise/fallback ladder.
    """
    if tokenizer_name:
        logger.debug(
            "Ignoring tokenizer_name=%r; LLMCore selects token counters from model_name=%r",
            tokenizer_name,
            model_name,
        )

    return lambda text: count_tokens(text, model=model_name)


def estimate_tokens_heuristic(text: str) -> int:
    """Compatibility wrapper for LLMCore token counting.

    Args:
        text: The text string to estimate tokens for.

    Returns:
        A token count from LLMCore's precise/fallback ladder.
    """
    return count_tokens(text)
