# tests/unit/test_protocol_adapters.py
"""
Comprehensive unit tests for the retrieval protocol adapter shims.

Covers:
- EmbedderProtocolShim: delegation to EmbeddingAdapterProtocol, dimension property
- VectorStoreProtocolShim:
  - query(): async → sync fallback
  - add(): async → sync fallback, metadata handling
  - delete(): async → sync fallback, filter passthrough
  - get(): plural → singular → NotImplementedError fallback chain (IP-AUDIT-0005)
  - count(): via get_collection_stats
  - list_collections(): delegation
  - create_collection(): delegation with metadata
  - delete_collection(): delegation
  - collection_info(): normalisation with injected name
- LLMProtocolShim:
  - chat(): enable_rag always False (external RAG pattern)
  - chat(stream=True): NotImplementedError (IP-AUDIT-0009)
  - optional kwarg passthrough (system, session_id, provider, model)

References:
    IP-AUDIT-0001 — 8 shim stubs now fully delegated
    IP-AUDIT-0005 — get() fallback chain
    IP-AUDIT-0009 — stream=True guard
"""

from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock, MagicMock

import pytest

from semantiscan.retrieval._protocol_adapters import (
    EmbedderProtocolShim,
    LLMProtocolShim,
    VectorStoreProtocolShim,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _run(coro):
    """Run an async coroutine synchronously for test convenience.

    Uses ``asyncio.run()`` to create a fresh event loop each time, avoiding
    conflicts with pytest-asyncio's loop management in the full test suite.
    """
    return asyncio.run(coro)


def _make_storage_adapter(**extras):
    """Build a mock StorageAdapterProtocol with standard methods.

    Any extra attributes (e.g. ``query_async``, ``add_async``) can be
    injected via keyword arguments.
    """
    adapter = MagicMock()
    # Standard sync methods (always present on StorageAdapterProtocol)
    adapter.query.return_value = [{"id": "1", "score": 0.9}]
    adapter.add_documents.return_value = None
    adapter.delete_documents.return_value = 2
    adapter.get_collection_stats.return_value = {"count": 42}
    adapter.list_collections.return_value = ["coll_a", "coll_b"]
    adapter.create_collection.return_value = None
    adapter.delete_collection.return_value = None

    # Remove async paths by default — tests add them explicitly
    for attr in ("query_async", "add_async", "delete_async", "get_documents", "get_document"):
        if attr not in extras:
            # hasattr() check in shim must return False
            if hasattr(adapter, attr):
                delattr(adapter, attr)

    for attr, val in extras.items():
        setattr(adapter, attr, val)
    return adapter


# ---------------------------------------------------------------------------
# EmbedderProtocolShim
# ---------------------------------------------------------------------------


class TestEmbedderProtocolShim:
    """Tests for the EmbedderProtocolShim wrapper."""

    def test_embed_delegates_to_generate_embeddings_async(self):
        """embed() should call adapter.generate_embeddings_async."""
        adapter = MagicMock()
        adapter.generate_embeddings_async = AsyncMock(return_value=[[0.1, 0.2], [0.3, 0.4]])
        adapter.dimension = 2

        shim = EmbedderProtocolShim(adapter)
        result = _run(shim.embed(["hello", "world"]))

        adapter.generate_embeddings_async.assert_awaited_once_with(["hello", "world"])
        assert result == [[0.1, 0.2], [0.3, 0.4]]

    def test_embed_ignores_model_kwarg(self):
        """The model kwarg should be accepted but not forwarded."""
        adapter = MagicMock()
        adapter.generate_embeddings_async = AsyncMock(return_value=[[1.0]])

        shim = EmbedderProtocolShim(adapter)
        _run(shim.embed(["text"], model="text-embedding-ada-002"))

        # model not forwarded
        adapter.generate_embeddings_async.assert_awaited_once_with(["text"])

    def test_dimension_property(self):
        """dimension should passthrough from the adapter."""
        adapter = MagicMock()
        adapter.dimension = 768

        shim = EmbedderProtocolShim(adapter)
        assert shim.dimension == 768

    def test_embed_empty_list(self):
        """Embedding an empty list should delegate normally."""
        adapter = MagicMock()
        adapter.generate_embeddings_async = AsyncMock(return_value=[])

        shim = EmbedderProtocolShim(adapter)
        result = _run(shim.embed([]))
        assert result == []


# ---------------------------------------------------------------------------
# VectorStoreProtocolShim — query()
# ---------------------------------------------------------------------------


class TestVectorStoreShimQuery:
    """Tests for VectorStoreProtocolShim.query() delegation."""

    def test_query_prefers_async(self):
        """When query_async exists, it should be preferred over sync query."""
        async_mock = AsyncMock(return_value=[{"id": "a1"}])
        adapter = _make_storage_adapter(query_async=async_mock)

        shim = VectorStoreProtocolShim(adapter)
        result = _run(shim.query("my_coll", [0.1, 0.2], top_k=5, filters={"lang": "py"}))

        async_mock.assert_awaited_once_with(
            collection="my_coll",
            query_embedding=[0.1, 0.2],
            top_k=5,
            filter={"lang": "py"},
        )
        assert result == [{"id": "a1"}]

    def test_query_falls_back_to_sync(self):
        """Without query_async, the sync query method should be used."""
        adapter = _make_storage_adapter()
        adapter.query.return_value = [{"id": "s1"}]

        shim = VectorStoreProtocolShim(adapter)
        result = _run(shim.query("coll", [0.5], top_k=3, filters={"x": 1}))

        adapter.query.assert_called_once_with(
            collection="coll",
            query_embedding=[0.5],
            top_k=3,
            filter_metadata={"x": 1},
        )
        assert result == [{"id": "s1"}]

    def test_query_no_filters(self):
        """Filters=None should be passed through cleanly."""
        adapter = _make_storage_adapter()
        shim = VectorStoreProtocolShim(adapter)
        _run(shim.query("coll", [0.0], top_k=1))

        adapter.query.assert_called_once_with(
            collection="coll",
            query_embedding=[0.0],
            top_k=1,
            filter_metadata=None,
        )


# ---------------------------------------------------------------------------
# VectorStoreProtocolShim — add()
# ---------------------------------------------------------------------------


class TestVectorStoreShimAdd:
    """Tests for VectorStoreProtocolShim.add() delegation."""

    def test_add_prefers_async(self):
        """When add_async exists, documents should be batched into dicts."""
        async_mock = AsyncMock()
        adapter = _make_storage_adapter(add_async=async_mock)

        shim = VectorStoreProtocolShim(adapter)
        _run(
            shim.add(
                "coll",
                ids=["id1", "id2"],
                embeddings=[[0.1], [0.2]],
                documents=["doc1", "doc2"],
                metadatas=[{"a": 1}, {"b": 2}],
            )
        )

        async_mock.assert_awaited_once()
        args = async_mock.call_args
        assert args[0][0] == "coll"
        docs = args[0][1]
        assert len(docs) == 2
        assert docs[0] == {
            "id": "id1",
            "document": "doc1",
            "embedding": [0.1],
            "metadata": {"a": 1},
        }
        assert docs[1] == {
            "id": "id2",
            "document": "doc2",
            "embedding": [0.2],
            "metadata": {"b": 2},
        }

    def test_add_falls_back_to_sync(self):
        """Without add_async, sync add_documents should be called."""
        adapter = _make_storage_adapter()

        shim = VectorStoreProtocolShim(adapter)
        _run(
            shim.add(
                "coll",
                ids=["id1"],
                embeddings=[[0.5]],
                documents=["hello"],
                metadatas=[{"k": "v"}],
            )
        )

        adapter.add_documents.assert_called_once_with(
            "coll",
            texts=["hello"],
            embeddings=[[0.5]],
            metadata=[{"k": "v"}],
            ids=["id1"],
        )

    def test_add_no_metadata(self):
        """metadatas=None should produce empty dicts in async path."""
        async_mock = AsyncMock()
        adapter = _make_storage_adapter(add_async=async_mock)

        shim = VectorStoreProtocolShim(adapter)
        _run(shim.add("coll", ids=["x"], embeddings=[[1.0]], documents=["txt"], metadatas=None))

        docs = async_mock.call_args[0][1]
        assert docs[0]["metadata"] == {}

    def test_add_metadata_shorter_than_ids(self):
        """If metadatas list is shorter than ids, out-of-range items get {}."""
        async_mock = AsyncMock()
        adapter = _make_storage_adapter(add_async=async_mock)

        shim = VectorStoreProtocolShim(adapter)
        _run(
            shim.add(
                "coll",
                ids=["a", "b", "c"],
                embeddings=[[1.0], [2.0], [3.0]],
                documents=["d1", "d2", "d3"],
                metadatas=[{"x": 1}],  # Only 1 metadata for 3 docs
            )
        )

        docs = async_mock.call_args[0][1]
        assert docs[0]["metadata"] == {"x": 1}
        assert docs[1]["metadata"] == {}
        assert docs[2]["metadata"] == {}


# ---------------------------------------------------------------------------
# VectorStoreProtocolShim — delete()
# ---------------------------------------------------------------------------


class TestVectorStoreShimDelete:
    """Tests for VectorStoreProtocolShim.delete() delegation."""

    def test_delete_prefers_async_when_ids_provided(self):
        """delete_async used when both it exists and ids are given."""
        async_mock = AsyncMock(return_value=3)
        adapter = _make_storage_adapter(delete_async=async_mock)

        shim = VectorStoreProtocolShim(adapter)
        result = _run(shim.delete("coll", ids=["a", "b", "c"]))

        async_mock.assert_awaited_once_with("coll", ["a", "b", "c"])
        assert result == 3

    def test_delete_falls_back_to_sync(self):
        """Without delete_async, sync delete_documents should be called."""
        adapter = _make_storage_adapter()
        adapter.delete_documents.return_value = 1

        shim = VectorStoreProtocolShim(adapter)
        result = _run(shim.delete("coll", ids=["x"], filters={"f": 1}))

        adapter.delete_documents.assert_called_once_with(
            "coll", ids=["x"], filter_metadata={"f": 1}
        )
        assert result == 1

    def test_delete_no_ids_uses_sync(self):
        """Even if delete_async exists, ids=None forces sync path."""
        async_mock = AsyncMock()
        adapter = _make_storage_adapter(delete_async=async_mock)
        adapter.delete_documents.return_value = 5

        shim = VectorStoreProtocolShim(adapter)
        result = _run(shim.delete("coll", ids=None, filters={"status": "old"}))

        # delete_async NOT called because ids is None
        async_mock.assert_not_awaited()
        adapter.delete_documents.assert_called_once()
        assert result == 5


# ---------------------------------------------------------------------------
# VectorStoreProtocolShim — get() (IP-AUDIT-0005 fallback chain)
# ---------------------------------------------------------------------------


class TestVectorStoreShimGet:
    """Tests for VectorStoreProtocolShim.get() fallback chain."""

    def test_get_uses_plural_get_documents(self):
        """Strategy 1: get_documents (plural) should be preferred."""
        adapter = _make_storage_adapter(
            get_documents=MagicMock(return_value=[{"id": "a", "document": "txt", "metadata": {}}])
        )

        shim = VectorStoreProtocolShim(adapter)
        result = _run(shim.get("coll", ["a"]))

        adapter.get_documents.assert_called_once_with("coll", ["a"])
        assert result == [{"id": "a", "document": "txt", "metadata": {}}]

    def test_get_falls_back_to_singular_get_document(self):
        """Strategy 2: iterate get_document when get_documents missing."""
        adapter = _make_storage_adapter(
            get_document=MagicMock(
                side_effect=[
                    {"id": "a", "document": "doc_a", "metadata": {"k": 1}},
                    {"id": "b", "document": "doc_b", "metadata": {}},
                ]
            )
        )

        shim = VectorStoreProtocolShim(adapter)
        result = _run(shim.get("coll", ["a", "b"]))

        assert len(result) == 2
        assert result[0]["id"] == "a"
        assert result[1]["document"] == "doc_b"

    def test_get_singular_skips_none(self):
        """get_document returning None should skip that ID."""
        adapter = _make_storage_adapter(
            get_document=MagicMock(
                side_effect=[None, {"id": "b", "document": "ok", "metadata": {}}]
            )
        )

        shim = VectorStoreProtocolShim(adapter)
        result = _run(shim.get("coll", ["a", "b"]))

        assert len(result) == 1
        assert result[0]["id"] == "b"

    def test_get_singular_skips_on_error(self):
        """get_document raising should skip that ID (logged at debug)."""
        adapter = _make_storage_adapter(
            get_document=MagicMock(
                side_effect=[RuntimeError("boom"), {"id": "b", "document": "ok", "metadata": {}}]
            )
        )

        shim = VectorStoreProtocolShim(adapter)
        result = _run(shim.get("coll", ["a", "b"]))

        assert len(result) == 1
        assert result[0]["id"] == "b"

    def test_get_raises_not_implemented_when_no_methods(self):
        """Neither get_documents nor get_document → NotImplementedError."""
        adapter = _make_storage_adapter()

        shim = VectorStoreProtocolShim(adapter)
        with pytest.raises(NotImplementedError, match="does not support"):
            _run(shim.get("coll", ["a"]))

    def test_get_singular_handles_non_dict_return(self):
        """Non-dict return from get_document uses fallback field values."""
        adapter = _make_storage_adapter(get_document=MagicMock(return_value="raw_string"))

        shim = VectorStoreProtocolShim(adapter)
        result = _run(shim.get("coll", ["x"]))

        assert len(result) == 1
        # Non-dict: id comes from the requested doc_id, others are defaults
        assert result[0]["id"] == "x"
        assert result[0]["document"] == ""
        assert result[0]["metadata"] == {}


# ---------------------------------------------------------------------------
# VectorStoreProtocolShim — count, list, create, delete, info
# ---------------------------------------------------------------------------


class TestVectorStoreShimLifecycle:
    """Tests for remaining VectorStoreProtocolShim lifecycle methods."""

    def test_count_extracts_from_stats(self):
        """count() should extract 'count' key from get_collection_stats."""
        adapter = _make_storage_adapter()
        adapter.get_collection_stats.return_value = {"count": 100, "name": "coll"}

        shim = VectorStoreProtocolShim(adapter)
        assert _run(shim.count("coll")) == 100

    def test_count_defaults_to_zero(self):
        """If stats dict has no 'count', should return 0."""
        adapter = _make_storage_adapter()
        adapter.get_collection_stats.return_value = {"name": "coll"}

        shim = VectorStoreProtocolShim(adapter)
        assert _run(shim.count("coll")) == 0

    def test_list_collections(self):
        """list_collections delegates directly."""
        adapter = _make_storage_adapter()
        shim = VectorStoreProtocolShim(adapter)

        result = _run(shim.list_collections())
        adapter.list_collections.assert_called_once()
        assert result == ["coll_a", "coll_b"]

    def test_create_collection(self):
        """create_collection passes name and metadata through."""
        adapter = _make_storage_adapter()
        shim = VectorStoreProtocolShim(adapter)

        _run(shim.create_collection("new_coll", metadata={"dim": 384}))
        adapter.create_collection.assert_called_once_with("new_coll", metadata={"dim": 384})

    def test_create_collection_no_metadata(self):
        """metadata=None should be passed through."""
        adapter = _make_storage_adapter()
        shim = VectorStoreProtocolShim(adapter)

        _run(shim.create_collection("coll"))
        adapter.create_collection.assert_called_once_with("coll", metadata=None)

    def test_delete_collection(self):
        """delete_collection delegates to adapter."""
        adapter = _make_storage_adapter()
        shim = VectorStoreProtocolShim(adapter)

        _run(shim.delete_collection("old_coll"))
        adapter.delete_collection.assert_called_once_with("old_coll")

    def test_collection_info_injects_name(self):
        """collection_info should inject 'name' if missing from stats."""
        adapter = _make_storage_adapter()
        adapter.get_collection_stats.return_value = {"count": 10}

        shim = VectorStoreProtocolShim(adapter)
        info = _run(shim.collection_info("my_coll"))

        assert info["name"] == "my_coll"
        assert info["count"] == 10

    def test_collection_info_preserves_existing_name(self):
        """If stats already has 'name', it should not be overwritten."""
        adapter = _make_storage_adapter()
        adapter.get_collection_stats.return_value = {"name": "orig", "count": 5}

        shim = VectorStoreProtocolShim(adapter)
        info = _run(shim.collection_info("my_coll"))

        assert info["name"] == "orig"  # Not overwritten


# ---------------------------------------------------------------------------
# LLMProtocolShim
# ---------------------------------------------------------------------------


class TestLLMProtocolShim:
    """Tests for the LLMProtocolShim wrapper."""

    def test_chat_enforces_enable_rag_false(self):
        """enable_rag=False must always be passed regardless of input."""
        llmcore = MagicMock()
        llmcore.chat = AsyncMock(return_value="answer")

        shim = LLMProtocolShim(llmcore)
        result = _run(shim.chat("hello", enable_rag=True))

        # The shim MUST override to False
        llmcore.chat.assert_awaited_once()
        kwargs = llmcore.chat.call_args.kwargs
        assert kwargs["enable_rag"] is False
        assert result == "answer"

    def test_chat_stream_collects_response(self):
        """stream=True should collect response (streaming now supported)."""
        llmcore = MagicMock()
        llmcore.chat = AsyncMock(return_value="streamed output")
        shim = LLMProtocolShim(llmcore)

        result = _run(shim.chat("hello", stream=True))
        assert result == "streamed output"

    def test_chat_passes_system_prompt(self):
        """system kwarg should be forwarded when provided."""
        llmcore = MagicMock()
        llmcore.chat = AsyncMock(return_value="ok")

        shim = LLMProtocolShim(llmcore)
        _run(shim.chat("msg", system="You are a code expert"))

        kwargs = llmcore.chat.call_args.kwargs
        assert kwargs["system"] == "You are a code expert"

    def test_chat_passes_session_id(self):
        """session_id should be forwarded."""
        llmcore = MagicMock()
        llmcore.chat = AsyncMock(return_value="ok")

        shim = LLMProtocolShim(llmcore)
        _run(shim.chat("msg", session_id="sess-123"))

        kwargs = llmcore.chat.call_args.kwargs
        assert kwargs["session_id"] == "sess-123"

    def test_chat_omits_none_kwargs(self):
        """None-valued optional kwargs should NOT be passed through."""
        llmcore = MagicMock()
        llmcore.chat = AsyncMock(return_value="ok")

        shim = LLMProtocolShim(llmcore)
        _run(shim.chat("msg"))

        kwargs = llmcore.chat.call_args.kwargs
        assert "system" not in kwargs
        assert "session_id" not in kwargs
        assert "provider_name" not in kwargs
        assert "model_name" not in kwargs

    def test_chat_maps_provider_to_provider_name(self):
        """provider → provider_name translation."""
        llmcore = MagicMock()
        llmcore.chat = AsyncMock(return_value="ok")

        shim = LLMProtocolShim(llmcore)
        _run(shim.chat("msg", provider="anthropic"))

        kwargs = llmcore.chat.call_args.kwargs
        assert kwargs["provider_name"] == "anthropic"
        assert "provider" not in kwargs

    def test_chat_maps_model_to_model_name(self):
        """model → model_name translation."""
        llmcore = MagicMock()
        llmcore.chat = AsyncMock(return_value="ok")

        shim = LLMProtocolShim(llmcore)
        _run(shim.chat("msg", model="gpt-4"))

        kwargs = llmcore.chat.call_args.kwargs
        assert kwargs["model_name"] == "gpt-4"
        assert "model" not in kwargs

    def test_chat_save_session(self):
        """save_session=True should be forwarded."""
        llmcore = MagicMock()
        llmcore.chat = AsyncMock(return_value="ok")

        shim = LLMProtocolShim(llmcore)
        _run(shim.chat("msg", save_session=True))

        kwargs = llmcore.chat.call_args.kwargs
        assert kwargs["save_session"] is True

    def test_chat_save_session_false_omitted(self):
        """save_session=False (default) should NOT be passed."""
        llmcore = MagicMock()
        llmcore.chat = AsyncMock(return_value="ok")

        shim = LLMProtocolShim(llmcore)
        _run(shim.chat("msg"))

        kwargs = llmcore.chat.call_args.kwargs
        assert "save_session" not in kwargs
