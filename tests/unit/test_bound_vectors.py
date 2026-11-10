"""Bound vector operations required by Convergence; no provider/network."""
from unittest.mock import AsyncMock

import pytest

from semantiscan.api import SemantiscanAPI
from semantiscan.adapters.standalone import InMemoryVectorStore, SimpleEmbedder


@pytest.fixture
def api():
    return SemantiscanAPI(storage=InMemoryVectorStore(), embedder=SimpleEmbedder(16))


async def test_mutable_text_roundtrip_preserves_ids_metadata_and_deletes(api):
    await api.create_collection('owned')
    assert await api.add_texts('owned', ['First', 'Second'], ids=['a', 'b'], metadatas=[{'owner': 'one', 'revision': 1}, {'owner': 'two'}]) == ['a', 'b']
    assert (await api.get_vectors('owned', ['a']))[0]['metadata'] == {'owner': 'one', 'revision': 1}
    await api.add_texts('owned', ['Corrected'], ids=['a'], metadatas=[{'owner': 'one', 'revision': 2}])
    assert (await api.get_vectors('owned', ['a']))[0]['document'] == 'Corrected'
    assert await api.delete_vectors('owned', filters={'owner': 'two'}) == 1
    assert await api.delete_vectors('owned', ids=['b']) == 0
    assert await api.delete_vectors('owned', ids=['a']) == 1
    assert await api.get_vectors('owned', ['a', 'b']) == []
    assert api.vector_capabilities()['persistence'] == 'ephemeral'


@pytest.mark.parametrize('kwargs', [
    {'texts': ['x'], 'ids': []},
    {'texts': ['x', 'y'], 'ids': ['a', 'a']},
    {'texts': [' ']},
    {'texts': ['x'], 'metadatas': [{'private': None}]},
    {'texts': ['x'], 'metadatas': [{'invalid': float('nan')}]},
])
async def test_invalid_batches_do_not_embed_or_write(api, kwargs):
    api._embedder.embed = AsyncMock()
    with pytest.raises(ValueError):
        await api.add_texts('owned', **kwargs)
    api._embedder.embed.assert_not_called()
    assert await api.list_collections() == []


async def test_unsupported_filter_delete_is_not_zero_or_dispatched():
    class UnknownStore:
        delete = AsyncMock(return_value=0)
    store = UnknownStore()
    api = SemantiscanAPI(storage=store, embedder=SimpleEmbedder(16))
    assert api.vector_capabilities()['persistence'] == 'unknown'
    with pytest.raises(NotImplementedError):
        await api.delete_vectors('owned', filters={'owner': 'one'})
    store.delete.assert_not_called()


@pytest.mark.parametrize('kwargs', [{}, {'ids': ['a'], 'filters': {'x': 1}}, {'filters': {}}])
async def test_delete_requires_one_nonempty_selector(api, kwargs):
    with pytest.raises(ValueError):
        await api.delete_vectors('owned', **kwargs)


async def test_delete_collection_forwards_force():
    class Store:
        delete_collection = AsyncMock()
    store = Store()
    api = SemantiscanAPI(storage=store, embedder=SimpleEmbedder(16))
    await api.delete_collection('owned', force=True)
    store.delete_collection.assert_awaited_once_with('owned')


async def test_bad_embedder_output_never_writes(api):
    api._embedder.embed = AsyncMock(return_value=[[float('inf')]])
    with pytest.raises(ValueError, match='invalid vector'):
        await api.add_texts('owned', ['x'])
    assert await api.list_collections() == []
