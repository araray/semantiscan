# semantiscan/pipelines/query_prompts.py
"""
Prompt template management for the Query Pipeline.

This module handles loading, rendering, and managing prompt templates
for RAG queries, including built-in placeholders and custom user values.
"""

import logging
import os
import re
import socket
from datetime import datetime
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

# Default Prompt Template String
DEFAULT_PROMPT_TEMPLATE = """
You are an AI assistant specialized in answering questions about codebases based on provided context.
Use ONLY the following pieces of retrieved context to answer the user's question.
If the answer is not found in the context, state that you cannot answer based on the provided information.
Do not make up an answer or use external knowledge. Keep the answer concise and relevant to the question.
Include relevant source file paths and line numbers if possible, based *only* on the provided context metadata.

Context:
---------------------
{context}
---------------------

Question: {question}

Answer:
"""

# Default Query Rewrite Prompt
DEFAULT_REWRITE_PROMPT_TEMPLATE = """
Rewrite the following user query to be more effective for searching a codebase using semantic search.
Focus on extracting key technical terms, concepts, function names, or class names mentioned.
Keep the rewritten query concise and directly related to the user's intent.

User Query: "{original_query}"

Rewritten Query:
"""

# Default template filename to look for
DEFAULT_TEMPLATE_FILENAME = "default_rag.tmpl"


def load_prompt_template(config_template_path: str | None) -> str:
    """
    Loads the prompt template from configuration or default locations.

    .. deprecated:: 0.32.0
        Use :class:`~semantiscan.prompts.PromptManager` instead.
        This function will be removed in v0.33.

    This function implements a fallback strategy for loading prompt templates:
    1. If a specific path is provided in config, load from there
    2. Search for a default template file in standard locations
    3. Fall back to the built-in default template string

    Args:
        config_template_path: Optional path from configuration to a custom template file.

    Returns:
        The prompt template string to use for RAG queries.

    Notes:
        The function validates that mandatory placeholders {context} and {question}
        are present in custom templates.
    """
    import warnings

    warnings.warn(
        "load_prompt_template() is deprecated since v0.32.0. "
        "Use semantiscan.prompts.PromptManager instead. "
        "Will be removed in v0.33.",
        DeprecationWarning,
        stacklevel=2,
    )
    # 1. Try the explicitly configured path first
    if config_template_path:
        template_path = Path(config_template_path).resolve()
        if template_path.is_file():
            try:
                template = template_path.read_text(encoding="utf-8")
                logger.info(f"Loaded custom prompt template from: {template_path}")
                # Basic validation for mandatory placeholders
                if "{context}" not in template or "{question}" not in template:
                    logger.warning(
                        f"Custom prompt template '{template_path}' might be missing "
                        f"mandatory '{{context}}' or '{{question}}' placeholders. "
                        f"This may cause errors during prompt rendering."
                    )
                return template
            except Exception as e:
                logger.error(
                    f"Failed to load configured prompt template from {template_path}: {e}. "
                    f"Falling back to default template."
                )
        else:
            logger.warning(
                f"Configured prompt template path does not exist: {config_template_path}. "
                f"Falling back to default template search."
            )

    # 2. Search for default template file in standard locations
    search_dirs = []
    # Check for a 'prompts' subdirectory in the current working directory
    search_dirs.append(Path.cwd() / "prompts")
    # Check for a 'prompts' subdirectory in the user's config directory
    search_dirs.append(Path.home() / ".config" / "semantiscan" / "prompts")

    # Iterate through the search directories
    for prompts_dir in search_dirs:
        default_file_path = (prompts_dir / DEFAULT_TEMPLATE_FILENAME).resolve()
        if default_file_path.is_file():
            try:
                # If the default file is found, read its content
                template = default_file_path.read_text(encoding="utf-8")
                logger.info(
                    f"Loaded default prompt template file from standard location: "
                    f"{default_file_path}"
                )
                # Basic validation
                if "{context}" not in template or "{question}" not in template:
                    logger.warning(
                        f"Default prompt template file '{default_file_path}' might be missing "
                        f"mandatory '{{context}}' or '{{question}}' placeholders."
                    )
                return template
            except Exception as e:
                # Log errors reading the default file but continue searching other locations
                logger.warning(
                    f"Failed to load default template file {default_file_path}: {e}. "
                    f"Continuing search."
                )

    # 3. Fallback to the built-in default string if no file was found
    logger.info(
        "No prompt template file found in config or default locations. "
        "Using built-in default prompt template string."
    )
    return DEFAULT_PROMPT_TEMPLATE


def get_builtin_placeholder_values(run_metadata: dict[str, Any]) -> dict[str, str]:
    """
    Generates values for built-in placeholders that are automatically provided.

    .. deprecated:: 0.32.0
        Use :func:`~semantiscan.prompts.manager.get_builtin_vars` instead.
        This function will be removed in v0.33.

    Args:
        run_metadata: Dictionary containing runtime information like query details,
                     repo name, and git ref from the retrieval results.

    Returns:
        A dictionary mapping placeholder names to their string values.
    """
    import warnings

    warnings.warn(
        "get_builtin_placeholder_values() is deprecated since v0.32.0. "
        "Use semantiscan.prompts.get_builtin_vars() instead. "
        "Will be removed in v0.33.",
        DeprecationWarning,
        stacklevel=2,
    )
    now = datetime.now()

    # Extract runtime metadata with safe fallbacks
    repo_name = run_metadata.get("repo_name")
    git_ref = run_metadata.get("git_ref")
    query_original = run_metadata.get("query_original", "")
    query_rewritten = run_metadata.get("query_rewritten", query_original)

    return {
        "current_date": now.strftime("%Y-%m-%d"),
        "current_time": now.strftime("%H:%M:%S"),
        "current_datetime_iso": now.isoformat(),
        "username": os.getenv("USER") or os.getenv("USERNAME") or "unknown",
        "hostname": socket.gethostname(),
        "cwd": str(Path.cwd()),
        "repo_name": repo_name if repo_name else "[Not Applicable]",
        "git_ref": git_ref if git_ref else "[Not Applicable]",
        "query_original": query_original,
        "query_rewritten": query_rewritten,
    }


def render_prompt_template(
    template_content: str,
    context_str: str,
    question: str,
    prompt_template_values: dict[str, Any],
    run_metadata: dict[str, Any],
) -> str:
    """
    Renders the prompt template by substituting all placeholders with their values.

    .. deprecated:: 0.32.0
        Use :meth:`~semantiscan.prompts.PromptManager.render` instead.
        This function will be removed in v0.33.

    This function performs safe template rendering with the following features:
    - Substitutes mandatory placeholders: {context} and {question}
    - Substitutes built-in placeholders (date, time, username, etc.)
    - Substitutes user-provided custom placeholders
    - Validates that all placeholders in the template have corresponding values
    - Raises descriptive errors for missing placeholders

    Args:
        template_content: The prompt template string to render.
        context_str: The retrieved context string to insert.
        question: The user's query/question to insert.
        prompt_template_values: User-provided custom placeholder values.
        run_metadata: Runtime metadata for built-in placeholders.

    Returns:
        The fully rendered prompt string.

    Raises:
        ValueError: If the template contains placeholders without corresponding values.

    Notes:
        Placeholder syntax is Python format string style: {placeholder_name}
    """
    import warnings

    warnings.warn(
        "render_prompt_template() is deprecated since v0.32.0. "
        "Use semantiscan.prompts.PromptManager.render() instead. "
        "Will be removed in v0.33.",
        DeprecationWarning,
        stacklevel=2,
    )
    # Build the complete values dictionary
    render_values = {}

    # 1. Add mandatory placeholders
    render_values["context"] = context_str
    render_values["question"] = question

    # 2. Add built-in placeholders
    builtin_values = get_builtin_placeholder_values(run_metadata)
    render_values.update(builtin_values)

    # 3. Add user-provided custom values (these can override built-ins if needed)
    render_values.update(prompt_template_values)

    # Find all placeholders in the template
    placeholder_pattern = re.compile(r"\{([a-zA-Z_][a-zA-Z0-9_]*)\}")
    placeholders_in_template = set(placeholder_pattern.findall(template_content))

    # Check for missing placeholder values
    missing_placeholders = placeholders_in_template - set(render_values.keys())

    if missing_placeholders:
        missing_list = ", ".join(sorted(missing_placeholders))
        available_list = ", ".join(sorted(render_values.keys()))
        error_msg = (
            f"Prompt template contains placeholders without values: {missing_list}. "
            f"Available placeholders: {available_list}. "
            f"Please provide values for custom placeholders via --set or --values-file CLI options."
        )
        logger.error(error_msg)
        raise ValueError(error_msg)

    # Perform the substitution
    try:
        rendered_prompt = template_content.format(**render_values)
        return rendered_prompt
    except KeyError as e:
        # This shouldn't happen given our validation above, but catch just in case
        error_msg = f"Template rendering failed due to missing key: {e}"
        logger.error(error_msg)
        raise ValueError(error_msg)
    except Exception as e:
        error_msg = f"Unexpected error during template rendering: {e}"
        logger.error(error_msg, exc_info=True)
        raise ValueError(error_msg)
