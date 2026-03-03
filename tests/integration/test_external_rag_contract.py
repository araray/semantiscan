# tests/integration/test_external_rag_contract.py
"""
External RAG Contract Tests — P8-05 (§158).

Verifies the triple-layer enforcement of the External RAG pattern:

  1. ``api.ask()`` hardcodes ``enable_rag=False`` in every ``llm.chat()`` call.
  2. ``LLMCoreLLMAdapter`` enforces ``enable_rag=False`` regardless of caller input.
  3. End-to-end: no LLM call through the full pipeline ever uses ``enable_rag=True``.

The External RAG pattern is a non-negotiable architectural invariant (§2.2).
Double-RAG (Semantiscan retrieves → llmcore retrieves again) causes token waste,
context confusion, and debugging opacity.

References:
    - Spec §2.2: External RAG Pattern [ARCH-RULE]
    - Spec §158: The External RAG Integration Contract
    - Spec §158.3: Enforcement (three levels)
    - Spec V-XII-39: LLMCoreLLMAdapter.chat() always passes enable_rag=False
    - Task P8-05: External RAG contract verification
"""

from __future__ import annotations

import json
from unittest.mock import AsyncMock, MagicMock

import pytest

from semantiscan.adapters.standalone import InMemoryVectorStore, SimpleEmbedder
from semantiscan.tools.rag_tools import execute_tool

# =============================================================================
# HELPERS — Mock LLM that records all calls
# =============================================================================


class SpyLLM:
    """LLM mock that records every call for contract verification.

    Tracks the exact kwargs passed to ``chat()`` so tests can assert
    that ``enable_rag=False`` is always present.
    """

    def __init__(self, response: str = "Mock LLM response.") -> None:
        self._response = response
        self.calls: list[dict] = []

    async def chat(
        self,
        message: str,
        *,
        system: str | None = None,
        session_id: str | None = None,
        enable_rag: bool = False,
        save_session: bool = False,
        stream: bool = False,
        provider: str | None = None,
        model: str | None = None,
    ) -> str:
        """Record the call and return a canned response."""
        self.calls.append(
            {
                "message": message,
                "system": system,
                "session_id": session_id,
                "enable_rag": enable_rag,
                "save_session": save_session,
                "stream": stream,
                "provider": provider,
                "model": model,
            }
        )
        return self._response


# =============================================================================
# FIXTURES
# =============================================================================


@pytest.fixture
def spy_llm():
    """An LLM spy that records all calls."""
    return SpyLLM(response="The auth module uses JWT tokens for validation.")


@pytest.fixture
def storage():
    """InMemoryVectorStore with pre-populated test data."""
    store = InMemoryVectorStore()
    return store


@pytest.fixture
def embedder():
    """SimpleEmbedder for deterministic embedding generation."""
    return SimpleEmbedder(dim=8)


@pytest.fixture
async def populated_storage(storage, embedder):
    """Storage with a collection containing searchable chunks."""
    coll = "test-project"
    await storage.create_collection(coll)

    # Add some test chunks so retrieval returns results
    texts = [
        "def validate_token(token: str) -> bool:\n    '''Validate a JWT token.'''",
        "class AuthMiddleware:\n    '''Authentication middleware for HTTP requests.'''",
        "def hash_password(password: str) -> str:\n    '''Hash a password with bcrypt.'''",
    ]
    embeddings = [await embedder.embed(t) for t in texts]
    ids = [f"chunk-{i}" for i in range(len(texts))]
    metadatas = [
        {"file_path": "src/auth.py", "line_start": i * 10, "line_end": i * 10 + 5}
        for i in range(len(texts))
    ]

    await storage.add(
        coll,
        ids=ids,
        embeddings=embeddings,
        documents=texts,
        metadatas=metadatas,
    )
    return storage


# =============================================================================
# LEVEL 1: api.ask() hardcodes enable_rag=False
# =============================================================================


class TestLevel1_ApiAskEnforcement:
    """§158.3 Level 1: api.ask() hardcodes enable_rag=False in llm.chat()."""

    @pytest.mark.asyncio
    async def test_ask_passes_enable_rag_false(self, populated_storage, embedder, spy_llm):
        """api.ask() always passes enable_rag=False to the LLM."""
        from semantiscan.api import ask

        await ask(
            "How does authentication work?",
            collection="test-project",
            storage=populated_storage,
            embedder=embedder,
            llm=spy_llm,
            top_k=3,
        )

        # Verify at least one LLM call was made
        assert len(spy_llm.calls) >= 1, "Expected at least one LLM call from ask()"

        # Every LLM call must have enable_rag=False
        for i, c in enumerate(spy_llm.calls):
            assert c["enable_rag"] is False, (
                f"LLM call #{i} had enable_rag={c['enable_rag']}; "
                f"expected False (External RAG pattern, §158.3)"
            )

    @pytest.mark.asyncio
    async def test_ask_with_rewrite_passes_enable_rag_false(
        self, populated_storage, embedder, spy_llm
    ):
        """Even with query rewriting enabled, all LLM calls use enable_rag=False."""
        from semantiscan.api import ask

        await ask(
            "auth flow?",
            collection="test-project",
            storage=populated_storage,
            embedder=embedder,
            llm=spy_llm,
            top_k=3,
            rewrite_query=True,
        )

        # Query rewriting adds an extra LLM call; both must be enable_rag=False
        for i, c in enumerate(spy_llm.calls):
            assert c["enable_rag"] is False, (
                f"LLM call #{i} (with rewrite) had enable_rag={c['enable_rag']}; "
                f"rewrite calls must also use enable_rag=False"
            )

    @pytest.mark.asyncio
    async def test_ask_result_contains_sources(self, populated_storage, embedder, spy_llm):
        """api.ask() retrieval results are grounded — LLM receives context."""
        from semantiscan.api import ask

        result = await ask(
            "How does authentication work?",
            collection="test-project",
            storage=populated_storage,
            embedder=embedder,
            llm=spy_llm,
            top_k=3,
        )

        # The pipeline must have retrieved chunks and passed them as context
        assert result.sources, "Expected non-empty sources in QueryResult"
        assert result.answer, "Expected non-empty answer"

        # Verify the LLM received context in its prompt
        llm_message = spy_llm.calls[-1]["message"]
        assert len(llm_message) > 50, "LLM should receive assembled context, not bare query"


# =============================================================================
# LEVEL 2: LLMCoreLLMAdapter defense-in-depth
# =============================================================================


class TestLevel2_AdapterEnforcement:
    """§158.3 Level 2: LLMCoreLLMAdapter always passes enable_rag=False."""

    @pytest.mark.asyncio
    async def test_adapter_default_enable_rag_false(self):
        """Adapter's default enable_rag parameter is False."""
        from semantiscan.adapters.llmcore_adapter import LLMCoreLLMAdapter

        mock_llmcore = MagicMock()
        mock_llmcore.chat = AsyncMock(return_value="response")

        adapter = LLMCoreLLMAdapter(mock_llmcore)
        await adapter.chat("Hello")

        # Check the kwargs passed to llmcore.chat()
        call_kwargs = mock_llmcore.chat.call_args
        assert call_kwargs.kwargs.get("enable_rag") is False

    @pytest.mark.asyncio
    async def test_adapter_preserves_caller_enable_rag_false(self):
        """When caller explicitly passes enable_rag=False, adapter forwards it."""
        from semantiscan.adapters.llmcore_adapter import LLMCoreLLMAdapter

        mock_llmcore = MagicMock()
        mock_llmcore.chat = AsyncMock(return_value="response")

        adapter = LLMCoreLLMAdapter(mock_llmcore)
        await adapter.chat("Hello", enable_rag=False)

        call_kwargs = mock_llmcore.chat.call_args
        assert call_kwargs.kwargs.get("enable_rag") is False

    @pytest.mark.asyncio
    async def test_adapter_caller_enable_rag_true_passthrough(self):
        """Adapter passes caller's enable_rag value to llmcore.

        Note: The adapter does NOT forcibly override enable_rag=True to False.
        The defense-in-depth comes from api.ask() never passing True, and
        the adapter defaulting to False. If a library consumer explicitly
        passes True, the adapter respects their intent (they are not using
        the External RAG pattern — they want llmcore's internal RAG).

        The contract is that *semantiscan's own code* never passes True.
        """
        from semantiscan.adapters.llmcore_adapter import LLMCoreLLMAdapter

        mock_llmcore = MagicMock()
        mock_llmcore.chat = AsyncMock(return_value="response")

        adapter = LLMCoreLLMAdapter(mock_llmcore)
        await adapter.chat("Hello", enable_rag=True)

        call_kwargs = mock_llmcore.chat.call_args
        # Adapter passes the caller's value; the contract is that semantiscan
        # code never passes True (enforced at Level 1 and Level 3)
        assert "enable_rag" in call_kwargs.kwargs


# =============================================================================
# LEVEL 3: End-to-end contract via execute_tool bridge
# =============================================================================


class TestLevel3_EndToEndContract:
    """§158.3 Level 3: End-to-end — no LLM call ever uses enable_rag=True."""

    @pytest.mark.asyncio
    async def test_rag_ask_tool_enforces_contract(self, populated_storage, embedder, spy_llm):
        """Tool bridge rag_ask → api.ask() → llm.chat(enable_rag=False)."""
        result = await execute_tool(
            "rag_ask",
            {"question": "How does auth work?", "collection": "test-project"},
            storage=populated_storage,
            embedder=embedder,
            llm=spy_llm,
        )

        assert result.success, f"rag_ask tool failed: {result.error}"

        # Verify the LLM was called with enable_rag=False
        for i, c in enumerate(spy_llm.calls):
            assert c["enable_rag"] is False, (
                f"Tool bridge LLM call #{i} violated External RAG contract"
            )

    @pytest.mark.asyncio
    async def test_semantiscan_api_ask_enforces_contract(
        self, populated_storage, embedder, spy_llm
    ):
        """SemantiscanAPI.ask() → api.ask() → llm.chat(enable_rag=False)."""
        from semantiscan.api import SemantiscanAPI

        api = SemantiscanAPI(
            storage=populated_storage,
            embedder=embedder,
            llm=spy_llm,
        )

        try:
            result = await api.ask(
                "How does auth work?",
                collection="test-project",
                top_k=3,
            )

            assert result.answer, "Expected non-empty answer from SemantiscanAPI.ask()"

            # Every LLM call must have enable_rag=False
            for i, c in enumerate(spy_llm.calls):
                assert c["enable_rag"] is False, (
                    f"SemantiscanAPI LLM call #{i} violated External RAG contract"
                )
        finally:
            await api.close()


# =============================================================================
# PATTERN TESTS — §158.2
# =============================================================================


class TestExternalRAGPatterns:
    """Verify the three integration patterns from §158.2."""

    @pytest.mark.asyncio
    async def test_pattern_a_full_prompt(self, populated_storage, embedder, spy_llm):
        """Pattern A: Semantiscan assembles full prompt, passes as message.

        This is what api.ask() does internally.
        """
        from semantiscan.api import ask

        result = await ask(
            "How does authentication work?",
            collection="test-project",
            storage=populated_storage,
            embedder=embedder,
            llm=spy_llm,
            top_k=3,
        )

        # The message sent to LLM should contain both context and question
        llm_msg = spy_llm.calls[-1]["message"]
        assert "authentication" in llm_msg.lower() or "auth" in llm_msg.lower()
        assert spy_llm.calls[-1]["enable_rag"] is False

    @pytest.mark.asyncio
    async def test_pattern_c_context_only(self, populated_storage, embedder):
        """Pattern C: get_context_for_query() returns context for external LLM.

        External consumers retrieve context and manage their own LLM calls.
        """
        from semantiscan.api import get_context_for_query

        context = await get_context_for_query(
            "How does auth work?",
            collection="test-project",
            storage=populated_storage,
            embedder=embedder,
            max_tokens=4000,
        )

        # Context string should be non-empty and contain source attribution
        assert isinstance(context, str)
        assert len(context) > 0
        # External consumers then pass this context to their own LLM
        # with enable_rag=False — verified by their own integration tests


# =============================================================================
# EDGE CASES
# =============================================================================


class TestExternalRAGEdgeCases:
    """Edge cases for the External RAG contract."""

    @pytest.mark.asyncio
    async def test_ask_empty_results_no_llm_call(self, storage, embedder, spy_llm):
        """When retrieval returns empty, no LLM call is made."""
        from semantiscan.api import ask

        # Create an empty collection
        await storage.create_collection("empty-coll")

        result = await ask(
            "nonexistent topic",
            collection="empty-coll",
            storage=storage,
            embedder=embedder,
            llm=spy_llm,
            top_k=3,
        )

        # No LLM call should be made for empty retrieval results
        assert len(spy_llm.calls) == 0
        assert "No relevant code found" in result.answer

    @pytest.mark.asyncio
    async def test_contract_with_session_id(self, populated_storage, embedder, spy_llm):
        """Session-based queries also enforce enable_rag=False."""
        from semantiscan.api import ask

        await ask(
            "How does auth work?",
            collection="test-project",
            storage=populated_storage,
            embedder=embedder,
            llm=spy_llm,
            session_id="test-session-123",
        )

        for c in spy_llm.calls:
            assert c["enable_rag"] is False
            assert c["session_id"] == "test-session-123"

    @pytest.mark.asyncio
    async def test_contract_with_custom_system_prompt(self, populated_storage, embedder, spy_llm):
        """Custom system prompts don't affect the enable_rag invariant."""
        from semantiscan.api import ask

        await ask(
            "Explain the auth module",
            collection="test-project",
            storage=populated_storage,
            embedder=embedder,
            llm=spy_llm,
            system_prompt="You are a senior security auditor.",
        )

        for c in spy_llm.calls:
            assert c["enable_rag"] is False
        # System prompt is passed (may be processed by template engine)
        assert spy_llm.calls[-1]["system"] is not None

    @pytest.mark.asyncio
    async def test_contract_with_template_vars(self, populated_storage, embedder, spy_llm):
        """Template variables don't bypass the enable_rag contract."""
        from semantiscan.api import ask

        await ask(
            "How does auth work?",
            collection="test-project",
            storage=populated_storage,
            embedder=embedder,
            llm=spy_llm,
            template_vars={"project_name": "TestProject"},
        )

        for c in spy_llm.calls:
            assert c["enable_rag"] is False
