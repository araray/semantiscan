# semantiscan/pipelines/query_utils.py
"""
Utility functions for the Query Pipeline.

This module provides helper functions for tokenization, text estimation,
and other utility operations used by the query pipeline.
"""

import logging
from typing import Optional, Callable

# Import tokenizer library (optional)
try:
    import tiktoken
except ImportError:
    tiktoken = None

logger = logging.getLogger(__name__)


def get_tokenizer(
    tokenizer_name: Optional[str],
    model_name: Optional[str] = None
) -> Optional[Callable[[str], int]]:
    """
    Gets a tokenizer function for estimating token counts, preferring tiktoken if available.

    This function attempts to load a tokenizer in the following order:
    1. The specific tokenizer name provided in the configuration (`tokenizer_name`).
    2. Inferring the tokenizer based on the LLM model name (`model_name`), common for OpenAI models.
    3. Falling back to a standard tokenizer like "cl100k_base".
    4. If tiktoken is unavailable or all loading attempts fail, it uses a simple character count heuristic.

    Args:
        tokenizer_name: The specific name of the tokenizer to load (e.g., "cl100k_base").
                       If None, attempts to infer from `model_name` or use fallback.
        model_name: The name of the LLM model (e.g., "gpt-4", "gpt-3.5-turbo").
                    Used to infer the appropriate tokenizer if `tokenizer_name` is not provided.

    Returns:
        A callable function that takes a string and returns an integer token count.
        Returns None if tiktoken is not available, in which case a simple heuristic
        function will be used as fallback by the caller.

    Notes:
        - tiktoken is only readily available for OpenAI models.
        - For non-OpenAI models, this will fall back to a character-based estimation.
    """
    if not tiktoken:
        logger.warning(
            "tiktoken library not available. Token estimation will use a simple character-based heuristic. "
            "Install tiktoken for more accurate counts: pip install tiktoken"
        )
        return None

    encoding = None

    # Strategy 1: Try the explicitly specified tokenizer name
    if tokenizer_name:
        try:
            encoding = tiktoken.get_encoding(tokenizer_name)
            logger.info(f"Loaded tiktoken encoding: {tokenizer_name}")
        except Exception as e:
            logger.warning(
                f"Failed to load specified tokenizer '{tokenizer_name}': {e}. "
                f"Will try inference or fallback."
            )

    # Strategy 2: Try to infer tokenizer from model name
    if not encoding and model_name:
        try:
            encoding = tiktoken.encoding_for_model(model_name)
            logger.info(
                f"Inferred tiktoken encoding from model '{model_name}': "
                f"{encoding.name}"
            )
        except Exception as e:
            logger.warning(
                f"Failed to infer tokenizer for model '{model_name}': {e}. "
                f"Will use fallback."
            )

    # Strategy 3: Use a common fallback tokenizer
    if not encoding:
        fallback_name = "cl100k_base"  # GPT-4, GPT-3.5-turbo, text-embedding-ada-002
        try:
            encoding = tiktoken.get_encoding(fallback_name)
            logger.info(
                f"Using fallback tiktoken encoding: {fallback_name} "
                f"(tokenizer_name={tokenizer_name}, model_name={model_name})"
            )
        except Exception as e:
            logger.error(
                f"Failed to load fallback tokenizer '{fallback_name}': {e}. "
                f"Token estimation will be inaccurate."
            )
            return None

    # Return a lambda that wraps the encoding.encode method
    if encoding:
        return lambda text: len(encoding.encode(text))

    return None


def estimate_tokens_heuristic(text: str) -> int:
    """
    Provides a simple heuristic for token count estimation based on character count.

    This is a fallback when tiktoken or model-specific tokenizers are unavailable.
    The rule of thumb: ~4 characters per token for English text.

    Args:
        text: The text string to estimate tokens for.

    Returns:
        An estimated token count (integer).

    Notes:
        This is a rough approximation and can be significantly inaccurate for:
        - Non-English text
        - Code (which can have different token densities)
        - Special characters and formatting
    """
    # Simple heuristic: approximately 4 characters per token for English text
    return max(1, len(text) // 4)
