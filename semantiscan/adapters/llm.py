# semantiscan/adapters/llm.py
"""
LLM adapter for llmcore integration.

This module provides adapter classes that allow semantiscan to use LLM
services without tight coupling to specific implementations:

1. LLMCoreLLMAdapter - Delegates to llmcore's provider system
2. StandaloneLLMAdapter - Direct OpenAI API calls for standalone mode

The adapters implement LLMAdapterProtocol to ensure consistent interfaces.

Usage:
    # With llmcore (recommended)
    from semantiscan.adapters import get_llm_adapter
    adapter = get_llm_adapter(llmcore_instance=my_llmcore)
    response = adapter.generate("Summarize this code...")

    # Standalone mode (requires openai package)
    adapter = get_llm_adapter()  # Uses OPENAI_API_KEY from env
    response = adapter.generate("Summarize this code...")
"""

from __future__ import annotations

import asyncio
import logging
import os
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Protocol, runtime_checkable

logger = logging.getLogger(__name__)


@runtime_checkable
class LLMAdapterProtocol(Protocol):
    """Protocol defining the LLM adapter interface.

    All LLM adapters must implement these methods to ensure
    consistent usage across different backends.

    Note: Phase 5 retrievers (HyDE, MultiQuery) use complete/complete_async
    which are convenience wrappers around generate.
    """

    def generate(
        self,
        prompt: str,
        system_prompt: str | None = None,
        max_tokens: int = 1024,
        temperature: float = 0.7,
        **kwargs: Any,
    ) -> str:
        """Generate text from a prompt.

        Args:
            prompt: The user prompt.
            system_prompt: Optional system prompt.
            max_tokens: Maximum tokens to generate.
            temperature: Sampling temperature (0-2).
            **kwargs: Additional provider-specific arguments.

        Returns:
            Generated text response.
        """
        ...

    def generate_with_messages(
        self,
        messages: list[dict[str, str]],
        max_tokens: int = 1024,
        temperature: float = 0.7,
        **kwargs: Any,
    ) -> str:
        """Generate text from a list of messages.

        Args:
            messages: List of message dicts with 'role' and 'content'.
            max_tokens: Maximum tokens to generate.
            temperature: Sampling temperature (0-2).
            **kwargs: Additional provider-specific arguments.

        Returns:
            Generated text response.
        """
        ...

    def complete(self, prompt: str, temperature: float = 0.7, max_tokens: int = 1024) -> str:
        """Simple completion interface (Phase 5 compatibility).

        Args:
            prompt: The prompt to complete.
            temperature: Sampling temperature.
            max_tokens: Maximum tokens to generate.

        Returns:
            Generated text.
        """
        ...

    async def complete_async(
        self, prompt: str, temperature: float = 0.7, max_tokens: int = 1024
    ) -> str:
        """Async completion interface (Phase 5 compatibility).

        Args:
            prompt: The prompt to complete.
            temperature: Sampling temperature.
            max_tokens: Maximum tokens to generate.

        Returns:
            Generated text.
        """
        ...

    @property
    def model_name(self) -> str:
        """Get the current model name."""
        ...

    @property
    def provider_name(self) -> str:
        """Get the provider name (e.g., 'openai', 'anthropic')."""
        ...


class LLMCoreLLMAdapter:
    """LLM adapter that delegates to llmcore's provider system.

    This adapter wraps llmcore's LLM providers (OpenAI, Anthropic, Google,
    Ollama, etc.) to provide text generation. It handles the translation
    between semantiscan's interface and llmcore's async API.

    Attributes:
        llmcore: The llmcore instance providing LLM services.
        _executor: ThreadPoolExecutor for async-to-sync conversion.
    """

    def __init__(
        self,
        llmcore_instance: Any,
        model: str | None = None,
        provider: str | None = None,
    ) -> None:
        """Initialize the adapter with an llmcore instance.

        Args:
            llmcore_instance: An initialized llmcore instance.
            model: Optional model override.
            provider: Optional provider override.

        Raises:
            ValueError: If llmcore instance is invalid.
        """
        self.llmcore = llmcore_instance
        self._model = model
        self._provider = provider
        self._executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="llm_adapter")

        # Try to get provider info from llmcore
        if hasattr(llmcore_instance, "default_model"):
            self._model = self._model or llmcore_instance.default_model
        if hasattr(llmcore_instance, "default_provider"):
            self._provider = self._provider or llmcore_instance.default_provider

    def _run_async(self, coro):
        """Run an async coroutine synchronously."""
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = None

        if loop is not None:
            # Already in async context, use executor
            future = self._executor.submit(asyncio.run, coro)
            return future.result(timeout=120)
        else:
            # No running loop, can use asyncio.run directly
            return asyncio.run(coro)

    def generate(
        self,
        prompt: str,
        system_prompt: str | None = None,
        max_tokens: int = 1024,
        temperature: float = 0.7,
        **kwargs: Any,
    ) -> str:
        """Generate text via llmcore."""
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        return self.generate_with_messages(
            messages=messages,
            max_tokens=max_tokens,
            temperature=temperature,
            **kwargs,
        )

    def generate_with_messages(
        self,
        messages: list[dict[str, str]],
        max_tokens: int = 1024,
        temperature: float = 0.7,
        **kwargs: Any,
    ) -> str:
        """Generate text from messages via llmcore."""
        try:
            # Check for different llmcore API patterns
            if hasattr(self.llmcore, "chat"):
                # Modern llmcore with chat method
                chat_kwargs = dict(kwargs)
                chat_kwargs["enable_rag"] = False

                async def _generate():
                    response = await self.llmcore.chat(
                        messages=messages,
                        model=self._model,
                        max_tokens=max_tokens,
                        temperature=temperature,
                        **chat_kwargs,
                    )
                    if hasattr(response, "content"):
                        return response.content
                    elif isinstance(response, dict):
                        return response.get("content", str(response))
                    return str(response)

                return self._run_async(_generate())

            elif hasattr(self.llmcore, "generate"):
                # Older llmcore with generate method
                async def _generate():
                    response = await self.llmcore.generate(
                        messages=messages,
                        max_tokens=max_tokens,
                        temperature=temperature,
                        **kwargs,
                    )
                    if hasattr(response, "content"):
                        return response.content
                    return str(response)

                return self._run_async(_generate())

            elif hasattr(self.llmcore, "complete"):
                # Completion-style API
                prompt = self._messages_to_prompt(messages)

                async def _generate():
                    response = await self.llmcore.complete(
                        prompt=prompt,
                        max_tokens=max_tokens,
                        temperature=temperature,
                        **kwargs,
                    )
                    if hasattr(response, "text"):
                        return response.text
                    return str(response)

                return self._run_async(_generate())

            else:
                raise ValueError(
                    "llmcore instance doesn't have a recognized generation method "
                    "(chat, generate, or complete)"
                )

        except Exception as e:
            logger.error(f"LLM generation failed: {e}")
            raise

    def _messages_to_prompt(self, messages: list[dict[str, str]]) -> str:
        """Convert messages to a single prompt string."""
        parts = []
        for msg in messages:
            role = msg.get("role", "user")
            content = msg.get("content", "")
            if role == "system":
                parts.append(f"System: {content}")
            elif role == "assistant":
                parts.append(f"Assistant: {content}")
            else:
                parts.append(f"User: {content}")
        parts.append("Assistant:")
        return "\n\n".join(parts)

    @property
    def model_name(self) -> str:
        """Get the current model name."""
        return self._model or "unknown"

    @property
    def provider_name(self) -> str:
        """Get the provider name."""
        return self._provider or "llmcore"

    # -------------------------------------------------------------------------
    # Phase 5 Compatibility Methods (HyDE, MultiQuery)
    # -------------------------------------------------------------------------

    def complete(self, prompt: str, temperature: float = 0.7, max_tokens: int = 1024) -> str:
        """Simple completion interface (Phase 5 compatibility).

        Args:
            prompt: The prompt to complete.
            temperature: Sampling temperature.
            max_tokens: Maximum tokens to generate.

        Returns:
            Generated text.
        """
        return self.generate(prompt=prompt, temperature=temperature, max_tokens=max_tokens)

    async def complete_async(
        self, prompt: str, temperature: float = 0.7, max_tokens: int = 1024
    ) -> str:
        """Async completion interface (Phase 5 compatibility).

        Used by HyDERetriever and MultiQueryRetriever for generating
        hypothetical documents and query expansions.

        Args:
            prompt: The prompt to complete.
            temperature: Sampling temperature.
            max_tokens: Maximum tokens to generate.

        Returns:
            Generated text.
        """
        messages = [{"role": "user", "content": prompt}]

        # Use the appropriate llmcore method
        if hasattr(self.llmcore, "chat"):
            response = await self.llmcore.chat(
                messages=messages,
                model=self._model,
                max_tokens=max_tokens,
                temperature=temperature,
                enable_rag=False,
            )
            if hasattr(response, "content"):
                return response.content
            elif isinstance(response, dict):
                return response.get("content", str(response))
            return str(response)

        elif hasattr(self.llmcore, "generate"):
            response = await self.llmcore.generate(
                messages=messages,
                max_tokens=max_tokens,
                temperature=temperature,
            )
            if hasattr(response, "content"):
                return response.content
            return str(response)

        elif hasattr(self.llmcore, "complete"):
            response = await self.llmcore.complete(
                prompt=prompt,
                max_tokens=max_tokens,
                temperature=temperature,
            )
            if hasattr(response, "text"):
                return response.text
            return str(response)

        else:
            raise ValueError("llmcore instance doesn't have a recognized async generation method")

    def __del__(self):
        """Clean up executor."""
        if hasattr(self, "_executor"):
            self._executor.shutdown(wait=False)


class StandaloneLLMAdapter:
    """LLM adapter using OpenAI API directly without llmcore.

    This adapter provides LLM text generation using the OpenAI API
    when llmcore is not available. Useful for standalone semantiscan usage.

    Attributes:
        client: OpenAI client instance.
        model: Model to use for generation.
    """

    def __init__(
        self,
        api_key: str | None = None,
        model: str = "gpt-4o-mini",
        base_url: str | None = None,
    ) -> None:
        """Initialize the standalone LLM adapter.

        Args:
            api_key: OpenAI API key (uses OPENAI_API_KEY env var if not provided).
            model: Model to use (default: gpt-4o-mini).
            base_url: Optional base URL for OpenAI-compatible APIs.

        Raises:
            ImportError: If openai is not installed.
            ValueError: If no API key is available.
        """
        try:
            from openai import OpenAI
        except ImportError as e:
            raise ImportError(
                "openai package required for standalone LLM adapter. "
                "Install with: pip install semantiscan[standalone]"
            ) from e

        api_key = api_key or os.environ.get("OPENAI_API_KEY")
        if not api_key:
            raise ValueError(
                "OpenAI API key required. Set OPENAI_API_KEY environment variable "
                "or pass api_key parameter."
            )

        client_kwargs = {"api_key": api_key}
        if base_url:
            client_kwargs["base_url"] = base_url

        self.client = OpenAI(**client_kwargs)
        self._model = model
        self._base_url = base_url

        logger.info(f"Initialized standalone LLM adapter (model={model})")

    def generate(
        self,
        prompt: str,
        system_prompt: str | None = None,
        max_tokens: int = 1024,
        temperature: float = 0.7,
        **kwargs: Any,
    ) -> str:
        """Generate text using OpenAI API."""
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        return self.generate_with_messages(
            messages=messages,
            max_tokens=max_tokens,
            temperature=temperature,
            **kwargs,
        )

    def generate_with_messages(
        self,
        messages: list[dict[str, str]],
        max_tokens: int = 1024,
        temperature: float = 0.7,
        **kwargs: Any,
    ) -> str:
        """Generate text from messages using OpenAI API."""
        try:
            response = self.client.chat.completions.create(
                model=self._model,
                messages=messages,
                max_tokens=max_tokens,
                temperature=temperature,
                **kwargs,
            )

            return response.choices[0].message.content or ""

        except Exception as e:
            logger.error(f"OpenAI API call failed: {e}")
            raise

    @property
    def model_name(self) -> str:
        """Get the current model name."""
        return self._model

    @property
    def provider_name(self) -> str:
        """Get the provider name."""
        if self._base_url:
            return f"openai-compatible ({self._base_url})"
        return "openai"

    # -------------------------------------------------------------------------
    # Phase 5 Compatibility Methods (HyDE, MultiQuery)
    # -------------------------------------------------------------------------

    def complete(self, prompt: str, temperature: float = 0.7, max_tokens: int = 1024) -> str:
        """Simple completion interface (Phase 5 compatibility).

        Args:
            prompt: The prompt to complete.
            temperature: Sampling temperature.
            max_tokens: Maximum tokens to generate.

        Returns:
            Generated text.
        """
        return self.generate(prompt=prompt, temperature=temperature, max_tokens=max_tokens)

    async def complete_async(
        self, prompt: str, temperature: float = 0.7, max_tokens: int = 1024
    ) -> str:
        """Async completion interface (Phase 5 compatibility).

        Note: This runs synchronously under the hood since the OpenAI client
        used in standalone mode is synchronous. For true async, use llmcore.

        Args:
            prompt: The prompt to complete.
            temperature: Sampling temperature.
            max_tokens: Maximum tokens to generate.

        Returns:
            Generated text.
        """
        # Run sync method - standalone mode doesn't have true async
        return self.generate(prompt=prompt, temperature=temperature, max_tokens=max_tokens)


def get_llm_adapter(
    llmcore_instance: Any | None = None,
    api_key: str | None = None,
    model: str | None = None,
    provider: str | None = None,
) -> LLMAdapterProtocol:
    """Factory function to get the appropriate LLM adapter.

    Returns an LLMCoreLLMAdapter if llmcore_instance is provided,
    otherwise returns a StandaloneLLMAdapter.

    Args:
        llmcore_instance: Optional llmcore instance for delegation.
        api_key: OpenAI API key (standalone mode only).
        model: Model to use.
        provider: Provider name (llmcore mode only).

    Returns:
        An LLM adapter implementing LLMAdapterProtocol.

    Examples:
        # With llmcore
        adapter = get_llm_adapter(llmcore_instance=my_llmcore)

        # Standalone
        adapter = get_llm_adapter(model="gpt-4o")
    """
    if llmcore_instance is not None:
        logger.info("Using LLMCore LLM adapter")
        return LLMCoreLLMAdapter(
            llmcore_instance,
            model=model,
            provider=provider,
        )
    else:
        logger.info("Using standalone LLM adapter (OpenAI)")
        return StandaloneLLMAdapter(
            api_key=api_key,
            model=model or "gpt-4o-mini",
        )
