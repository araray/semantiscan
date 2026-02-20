# tests/core/retrieval/test_hyde_multiquery.py
"""
Comprehensive tests for HyDE and MultiQuery retrieval strategies.

Tests cover:
- HyDERetriever: hypothetical document generation, embedding averaging
- MultiQueryRetriever: query expansion, score aggregation strategies
- Error handling and graceful degradation
- Edge cases and integration scenarios

Uses direct module loading to avoid cascading package imports.
"""

import importlib.util
import sys
from pathlib import Path
from typing import Any

import pytest

# -----------------------------------------------------------------------------
# Direct Module Loading (avoids cascading imports)
# -----------------------------------------------------------------------------

workspace_root = Path(__file__).parent.parent.parent.parent


# Load retrieval models directly
def load_module(module_path: str, module_name: str):
    """Load a module directly from file path.

    Returns the existing module from ``sys.modules`` if already loaded,
    to prevent class identity splits across the test suite.
    """
    if module_name in sys.modules:
        return sys.modules[module_name]
    spec = importlib.util.spec_from_file_location(module_name, module_path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


# Load required modules
retrieval_models_path = workspace_root / "semantiscan" / "models" / "retrieval.py"
retrieval_models = load_module(str(retrieval_models_path), "semantiscan.models.retrieval")

RetrievalResult = retrieval_models.RetrievalResult
RetrievalBatch = retrieval_models.RetrievalBatch
RetrievalMethod = retrieval_models.RetrievalMethod

# Load HyDE module
hyde_path = workspace_root / "semantiscan" / "core" / "retrieval" / "strategies" / "hyde.py"
hyde_module = load_module(str(hyde_path), "semantiscan.core.retrieval.strategies.hyde")

HyDERetriever = hyde_module.HyDERetriever
MultiQueryRetriever = hyde_module.MultiQueryRetriever


# -----------------------------------------------------------------------------
# Mock Adapters
# -----------------------------------------------------------------------------


class MockEmbeddingAdapter:
    """Mock embedding adapter for testing."""

    def __init__(self, dimension: int = 128, fail_on_call: bool = False):
        self.dimension = dimension
        self.fail_on_call = fail_on_call
        self.call_count = 0
        self.last_texts: list[str] = []

    def _generate_embedding(self, text: str) -> list[float]:
        """Generate deterministic embedding based on text hash."""
        hash_val = hash(text) & 0xFFFFFFFF
        embedding = []
        for i in range(self.dimension):
            val = ((hash_val * (i + 1)) % 1000) / 1000.0
            embedding.append(val)
        return embedding

    async def generate_embeddings_async(self, texts: list[str]) -> list[list[float]]:
        """Generate embeddings asynchronously."""
        self.call_count += 1
        self.last_texts = texts

        if self.fail_on_call:
            raise RuntimeError("Embedding generation failed")

        return [self._generate_embedding(t) for t in texts]

    def generate_embeddings(self, texts: list[str]) -> list[list[float]]:
        """Synchronous version."""
        self.call_count += 1
        self.last_texts = texts

        if self.fail_on_call:
            raise RuntimeError("Embedding generation failed")

        return [self._generate_embedding(t) for t in texts]


class MockLLMAdapter:
    """Mock LLM adapter for testing."""

    def __init__(self, responses: dict[str, str] | None = None, fail_on_call: bool = False):
        self.responses = responses or {}
        self.fail_on_call = fail_on_call
        self.call_count = 0
        self.last_prompt: str | None = None
        self.last_temperature: float | None = None

    async def complete_async(
        self,
        prompt: str,
        temperature: float = 0.7,
        max_tokens: int = 1000,
    ) -> str:
        """Mock completion."""
        self.call_count += 1
        self.last_prompt = prompt
        self.last_temperature = temperature

        if self.fail_on_call:
            raise RuntimeError("LLM completion failed")

        # Check for specific response
        for key, response in self.responses.items():
            if key in prompt:
                return response

        # Default response for HyDE
        if "hypothetical" in prompt.lower() or "documentation" in prompt.lower():
            return """Here's a hypothetical authentication module that handles user login:

The authenticate() function takes username and password parameters...

---

The auth module provides JWT token validation for API requests:

Token validation is performed on each request by the auth middleware...

---

For secure password storage, the system uses bcrypt with salt rounds:

Passwords are never stored in plain text, only the bcrypt hash..."""

        # Default response for MultiQuery
        if "alternative" in prompt.lower():
            return """How does the authentication system validate users?
What is the login mechanism in the codebase?
How are user credentials verified?
What authentication methods are supported?"""

        return "Default response"


class MockStorageAdapter:
    """Mock storage adapter for testing."""

    def __init__(self, documents: list[dict[str, Any]] | None = None, fail_on_query: bool = False):
        self.documents = documents or []
        self.fail_on_query = fail_on_query
        self.query_count = 0
        self.last_collection: str | None = None
        self.last_query_embedding: list[float] | None = None

    def _score_document(self, doc: dict[str, Any], query_embedding: list[float]) -> float:
        """Calculate simple similarity score."""
        # Simple dot product similarity for testing
        doc_embedding = doc.get("embedding", [])
        if not doc_embedding or not query_embedding:
            return 0.5

        min_len = min(len(doc_embedding), len(query_embedding))
        score = sum(a * b for a, b in zip(doc_embedding[:min_len], query_embedding[:min_len]))
        return min(1.0, max(0.0, score / min_len))

    async def query_async(
        self,
        collection: str,
        query_embedding: list[float],
        top_k: int = 10,
        filter: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        """Query documents."""
        self.query_count += 1
        self.last_collection = collection
        self.last_query_embedding = query_embedding

        if self.fail_on_query:
            raise RuntimeError("Storage query failed")

        # Score and sort documents
        scored = []
        for doc in self.documents:
            score = self._score_document(doc, query_embedding)
            scored.append(
                {
                    "id": doc.get("id", ""),
                    "document": doc.get("document", doc.get("content", "")),
                    "metadata": doc.get("metadata", {}),
                    "score": score,
                }
            )

        scored.sort(key=lambda x: x["score"], reverse=True)
        return scored[:top_k]


# -----------------------------------------------------------------------------
# Test Fixtures
# -----------------------------------------------------------------------------


@pytest.fixture
def mock_embedding():
    """Create mock embedding adapter."""
    return MockEmbeddingAdapter(dimension=128)


@pytest.fixture
def mock_llm():
    """Create mock LLM adapter."""
    return MockLLMAdapter()


@pytest.fixture
def sample_documents():
    """Create sample documents for testing."""
    docs = [
        {
            "id": "doc1",
            "document": "Authentication module for user login and session management",
            "embedding": [0.1] * 128,
            "metadata": {"file": "auth.py", "type": "module"},
        },
        {
            "id": "doc2",
            "document": "JWT token validation and refresh logic",
            "embedding": [0.2] * 128,
            "metadata": {"file": "tokens.py", "type": "module"},
        },
        {
            "id": "doc3",
            "document": "Password hashing using bcrypt with salt",
            "embedding": [0.3] * 128,
            "metadata": {"file": "security.py", "type": "module"},
        },
        {
            "id": "doc4",
            "document": "User registration and profile management",
            "embedding": [0.15] * 128,
            "metadata": {"file": "users.py", "type": "module"},
        },
        {
            "id": "doc5",
            "document": "Database connection pooling configuration",
            "embedding": [0.5] * 128,
            "metadata": {"file": "database.py", "type": "module"},
        },
    ]
    return docs


@pytest.fixture
def mock_storage(sample_documents):
    """Create mock storage with sample documents."""
    return MockStorageAdapter(documents=sample_documents)


# -----------------------------------------------------------------------------
# HyDERetriever Tests
# -----------------------------------------------------------------------------


class TestHyDERetrieverInit:
    """Tests for HyDERetriever initialization."""

    def test_basic_initialization(self, mock_embedding, mock_llm, mock_storage):
        """Test basic initialization with required parameters."""
        retriever = HyDERetriever(
            embedding_adapter=mock_embedding,
            llm_adapter=mock_llm,
            storage_adapter=mock_storage,
        )

        assert retriever.embedding == mock_embedding
        assert retriever.llm == mock_llm
        assert retriever.storage == mock_storage
        assert retriever.num_hypotheticals == 3  # Default
        assert retriever.temperature == 0.7  # Default
        assert retriever.include_original_query is True  # Default

    def test_custom_parameters(self, mock_embedding, mock_llm, mock_storage):
        """Test initialization with custom parameters."""
        retriever = HyDERetriever(
            embedding_adapter=mock_embedding,
            llm_adapter=mock_llm,
            storage_adapter=mock_storage,
            num_hypotheticals=5,
            temperature=0.9,
            include_original_query=False,
        )

        assert retriever.num_hypotheticals == 5
        assert retriever.temperature == 0.9
        assert retriever.include_original_query is False


class TestHyDEHypotheticalGeneration:
    """Tests for hypothetical document generation."""

    @pytest.mark.asyncio
    async def test_generate_hypotheticals_basic(self, mock_embedding, mock_llm, mock_storage):
        """Test basic hypothetical generation."""
        retriever = HyDERetriever(
            embedding_adapter=mock_embedding,
            llm_adapter=mock_llm,
            storage_adapter=mock_storage,
            num_hypotheticals=3,
        )

        hypotheticals = await retriever._generate_hypotheticals("How does auth work?")

        assert mock_llm.call_count == 1
        assert "auth" in mock_llm.last_prompt.lower()
        assert len(hypotheticals) <= 3
        assert all(len(h) > 50 for h in hypotheticals)  # Minimum length filter

    @pytest.mark.asyncio
    async def test_generate_hypotheticals_parsing(self, mock_embedding, mock_storage):
        """Test parsing of LLM response into separate documents."""
        mock_llm = MockLLMAdapter(
            responses={
                "authentication": (
                    "Doc 1: The authentication handler provides secure user verification through bcrypt password hashing.\n"
                    "---\n"
                    "Doc 2: The login system validates user credentials and creates secure session tokens for access control.\n"
                    "---\n"
                    "Doc 3: The session manager handles user sessions including creation, validation, and automatic expiration."
                )
            }
        )

        retriever = HyDERetriever(
            embedding_adapter=mock_embedding,
            llm_adapter=mock_llm,
            storage_adapter=mock_storage,
            num_hypotheticals=3,
        )

        hypotheticals = await retriever._generate_hypotheticals("authentication")

        # Should split on "---" and all pass 50-char minimum
        assert len(hypotheticals) == 3

    @pytest.mark.asyncio
    async def test_generate_hypotheticals_filters_short(self, mock_embedding, mock_storage):
        """Test that short responses are filtered out."""
        mock_llm = MockLLMAdapter(
            responses={
                "test": "Short.\n---\nThis is a sufficiently long hypothetical document that should pass the minimum length filter.\n---\nToo brief."
            }
        )

        retriever = HyDERetriever(
            embedding_adapter=mock_embedding,
            llm_adapter=mock_llm,
            storage_adapter=mock_storage,
            num_hypotheticals=3,
        )

        hypotheticals = await retriever._generate_hypotheticals("test")

        # Only the long one should pass
        assert len(hypotheticals) == 1
        assert "sufficiently long" in hypotheticals[0]

    @pytest.mark.asyncio
    async def test_generate_hypotheticals_llm_failure(self, mock_embedding, mock_storage):
        """Test graceful handling of LLM failure."""
        mock_llm = MockLLMAdapter(fail_on_call=True)

        retriever = HyDERetriever(
            embedding_adapter=mock_embedding,
            llm_adapter=mock_llm,
            storage_adapter=mock_storage,
        )

        hypotheticals = await retriever._generate_hypotheticals("test query")

        # Should return empty list on failure
        assert hypotheticals == []


class TestHyDEEmbeddingAveraging:
    """Tests for embedding averaging logic."""

    def test_average_single_embedding(self, mock_embedding, mock_llm, mock_storage):
        """Test averaging with single embedding returns it unchanged."""
        retriever = HyDERetriever(
            embedding_adapter=mock_embedding,
            llm_adapter=mock_llm,
            storage_adapter=mock_storage,
        )

        embeddings = [[1.0, 2.0, 3.0]]
        result = retriever._average_embeddings(embeddings)

        assert result == [1.0, 2.0, 3.0]

    def test_average_multiple_embeddings(self, mock_embedding, mock_llm, mock_storage):
        """Test proper averaging of multiple embeddings."""
        retriever = HyDERetriever(
            embedding_adapter=mock_embedding,
            llm_adapter=mock_llm,
            storage_adapter=mock_storage,
        )

        embeddings = [
            [1.0, 2.0, 3.0],
            [2.0, 4.0, 6.0],
            [3.0, 6.0, 9.0],
        ]
        result = retriever._average_embeddings(embeddings)

        # Expected: [2.0, 4.0, 6.0]
        assert result == [2.0, 4.0, 6.0]

    def test_average_empty_embeddings(self, mock_embedding, mock_llm, mock_storage):
        """Test averaging empty list returns empty list."""
        retriever = HyDERetriever(
            embedding_adapter=mock_embedding,
            llm_adapter=mock_llm,
            storage_adapter=mock_storage,
        )

        result = retriever._average_embeddings([])
        assert result == []


class TestHyDERetrieval:
    """Tests for full HyDE retrieval flow."""

    @pytest.mark.asyncio
    async def test_retrieve_basic(self, mock_embedding, mock_llm, mock_storage):
        """Test basic retrieval flow."""
        retriever = HyDERetriever(
            embedding_adapter=mock_embedding,
            llm_adapter=mock_llm,
            storage_adapter=mock_storage,
        )

        batch = await retriever.retrieve(
            query="How does authentication work?",
            collection="test_collection",
            top_k=5,
        )

        assert isinstance(batch, RetrievalBatch)
        assert batch.query == "How does authentication work?"
        assert batch.retrieval_method == RetrievalMethod.HYDE.value
        assert len(batch.results) <= 5
        assert batch.hypotheticals is not None
        assert batch.execution_time_ms > 0

    @pytest.mark.asyncio
    async def test_retrieve_includes_original_query(self, mock_embedding, mock_llm, mock_storage):
        """Test that original query is embedded when include_original_query=True."""
        retriever = HyDERetriever(
            embedding_adapter=mock_embedding,
            llm_adapter=mock_llm,
            storage_adapter=mock_storage,
            include_original_query=True,
        )

        await retriever.retrieve(
            query="test query",
            collection="test",
            top_k=5,
        )

        # First text should be the original query
        assert mock_embedding.last_texts[0] == "test query"

    @pytest.mark.asyncio
    async def test_retrieve_without_original_query(self, mock_embedding, mock_llm, mock_storage):
        """Test retrieval without including original query."""
        retriever = HyDERetriever(
            embedding_adapter=mock_embedding,
            llm_adapter=mock_llm,
            storage_adapter=mock_storage,
            include_original_query=False,
        )

        await retriever.retrieve(
            query="test query",
            collection="test",
            top_k=5,
        )

        # Original query should not be in embedded texts
        assert "test query" not in mock_embedding.last_texts

    @pytest.mark.asyncio
    async def test_retrieve_deduplicates_results(self, mock_embedding, mock_llm):
        """Test that duplicate results are deduplicated."""
        # Storage with duplicate IDs
        docs = [
            {"id": "dup1", "document": "Doc 1", "embedding": [0.1] * 128},
            {"id": "dup1", "document": "Doc 1 copy", "embedding": [0.11] * 128},
            {"id": "doc2", "document": "Doc 2", "embedding": [0.2] * 128},
        ]
        mock_storage = MockStorageAdapter(documents=docs)

        retriever = HyDERetriever(
            embedding_adapter=mock_embedding,
            llm_adapter=mock_llm,
            storage_adapter=mock_storage,
        )

        batch = await retriever.retrieve(
            query="test",
            collection="test",
            top_k=5,
        )

        # Check no duplicate IDs in results
        ids = [r.id for r in batch.results]
        assert len(ids) == len(set(ids))

    @pytest.mark.asyncio
    async def test_retrieve_embedding_failure(self, mock_llm, mock_storage):
        """Test graceful handling of embedding failure."""
        mock_embedding = MockEmbeddingAdapter(fail_on_call=True)

        retriever = HyDERetriever(
            embedding_adapter=mock_embedding,
            llm_adapter=mock_llm,
            storage_adapter=mock_storage,
        )

        batch = await retriever.retrieve(
            query="test query",
            collection="test",
            top_k=5,
        )

        assert len(batch.results) == 0
        assert batch.retrieval_method == RetrievalMethod.HYDE.value

    @pytest.mark.asyncio
    async def test_retrieve_storage_failure(self, mock_embedding, mock_llm):
        """Test graceful handling of storage failure."""
        mock_storage = MockStorageAdapter(fail_on_query=True)

        retriever = HyDERetriever(
            embedding_adapter=mock_embedding,
            llm_adapter=mock_llm,
            storage_adapter=mock_storage,
        )

        batch = await retriever.retrieve(
            query="test query",
            collection="test",
            top_k=5,
        )

        assert len(batch.results) == 0
        assert batch.retrieval_method == RetrievalMethod.HYDE.value

    @pytest.mark.asyncio
    async def test_retrieve_with_filter(self, mock_embedding, mock_llm, mock_storage):
        """Test retrieval with metadata filter."""
        retriever = HyDERetriever(
            embedding_adapter=mock_embedding,
            llm_adapter=mock_llm,
            storage_adapter=mock_storage,
        )

        batch = await retriever.retrieve(
            query="auth",
            collection="test",
            top_k=5,
            filter={"type": "module"},
        )

        assert isinstance(batch, RetrievalBatch)


# -----------------------------------------------------------------------------
# MultiQueryRetriever Tests
# -----------------------------------------------------------------------------


class TestMultiQueryRetrieverInit:
    """Tests for MultiQueryRetriever initialization."""

    def test_basic_initialization(self, mock_embedding, mock_llm, mock_storage):
        """Test basic initialization with defaults."""
        retriever = MultiQueryRetriever(
            embedding_adapter=mock_embedding,
            llm_adapter=mock_llm,
            storage_adapter=mock_storage,
        )

        assert retriever.embedding == mock_embedding
        assert retriever.llm == mock_llm
        assert retriever.storage == mock_storage
        assert retriever.num_expansions == 3  # Default
        assert retriever.include_original is True  # Default
        assert retriever.score_aggregation == "average"  # Default

    def test_custom_parameters(self, mock_embedding, mock_llm, mock_storage):
        """Test initialization with custom parameters."""
        retriever = MultiQueryRetriever(
            embedding_adapter=mock_embedding,
            llm_adapter=mock_llm,
            storage_adapter=mock_storage,
            num_expansions=5,
            include_original=False,
            score_aggregation="max",
        )

        assert retriever.num_expansions == 5
        assert retriever.include_original is False
        assert retriever.score_aggregation == "max"


class TestMultiQueryExpansion:
    """Tests for query expansion logic."""

    @pytest.mark.asyncio
    async def test_expand_query_includes_original(self, mock_embedding, mock_llm, mock_storage):
        """Test query expansion includes original when configured."""
        retriever = MultiQueryRetriever(
            embedding_adapter=mock_embedding,
            llm_adapter=mock_llm,
            storage_adapter=mock_storage,
            include_original=True,
            num_expansions=3,
        )

        queries = await retriever._expand_query("How does auth work?")

        assert "How does auth work?" in queries
        assert len(queries) <= 4  # Original + 3 expansions

    @pytest.mark.asyncio
    async def test_expand_query_without_original(self, mock_embedding, mock_llm, mock_storage):
        """Test query expansion without original."""
        retriever = MultiQueryRetriever(
            embedding_adapter=mock_embedding,
            llm_adapter=mock_llm,
            storage_adapter=mock_storage,
            include_original=False,
            num_expansions=3,
        )

        queries = await retriever._expand_query("How does auth work?")

        assert "How does auth work?" not in queries

    @pytest.mark.asyncio
    async def test_expand_query_strips_prefixes(self, mock_embedding, mock_storage):
        """Test that query variations have prefixes stripped."""
        mock_llm = MockLLMAdapter(
            responses={
                "alternative": "1. How does auth validate users?\n2) What is the login flow?\n- How are credentials verified?"
            }
        )

        retriever = MultiQueryRetriever(
            embedding_adapter=mock_embedding,
            llm_adapter=mock_llm,
            storage_adapter=mock_storage,
            include_original=False,
            num_expansions=3,
        )

        queries = await retriever._expand_query("test")

        # Should strip numeric prefixes
        for q in queries:
            assert not q.startswith("1")
            assert not q.startswith("2")
            assert not q.startswith("-")

    @pytest.mark.asyncio
    async def test_expand_query_llm_failure_fallback(self, mock_embedding, mock_storage):
        """Test fallback to original query on LLM failure."""
        mock_llm = MockLLMAdapter(fail_on_call=True)

        retriever = MultiQueryRetriever(
            embedding_adapter=mock_embedding,
            llm_adapter=mock_llm,
            storage_adapter=mock_storage,
        )

        queries = await retriever._expand_query("test query")

        assert queries == ["test query"]


class TestMultiQueryScoreAggregation:
    """Tests for score aggregation strategies."""

    def test_aggregate_average(self, mock_embedding, mock_llm, mock_storage):
        """Test average score aggregation."""
        retriever = MultiQueryRetriever(
            embedding_adapter=mock_embedding,
            llm_adapter=mock_llm,
            storage_adapter=mock_storage,
            score_aggregation="average",
        )

        all_results = {
            "doc1": {
                "id": "doc1",
                "content": "Test doc 1",
                "metadata": {},
                "scores": [0.8, 0.6, 0.4],
                "ranks": [0, 1, 2],
            },
            "doc2": {
                "id": "doc2",
                "content": "Test doc 2",
                "metadata": {},
                "scores": [0.5, 0.5],
                "ranks": [1, 0],
            },
        }

        results = retriever._aggregate_results(all_results, top_k=5)

        # doc1 average: 0.6, doc2 average: 0.5
        assert results[0].id == "doc1"

    def test_aggregate_max(self, mock_embedding, mock_llm, mock_storage):
        """Test max score aggregation."""
        retriever = MultiQueryRetriever(
            embedding_adapter=mock_embedding,
            llm_adapter=mock_llm,
            storage_adapter=mock_storage,
            score_aggregation="max",
        )

        all_results = {
            "doc1": {
                "id": "doc1",
                "content": "Test doc 1",
                "metadata": {},
                "scores": [0.8, 0.2],
                "ranks": [0, 5],
            },
            "doc2": {
                "id": "doc2",
                "content": "Test doc 2",
                "metadata": {},
                "scores": [0.9],
                "ranks": [0],
            },
        }

        results = retriever._aggregate_results(all_results, top_k=5)

        # doc2 max: 0.9 > doc1 max: 0.8
        assert results[0].id == "doc2"

    def test_aggregate_rrf(self, mock_embedding, mock_llm, mock_storage):
        """Test RRF score aggregation."""
        retriever = MultiQueryRetriever(
            embedding_adapter=mock_embedding,
            llm_adapter=mock_llm,
            storage_adapter=mock_storage,
            score_aggregation="rrf",
        )

        all_results = {
            "doc1": {
                "id": "doc1",
                "content": "Test doc 1",
                "metadata": {},
                "scores": [0.5],
                "ranks": [0, 0, 0],  # Rank 0 in all 3 queries
            },
            "doc2": {
                "id": "doc2",
                "content": "Test doc 2",
                "metadata": {},
                "scores": [0.9],
                "ranks": [5],  # Only appeared once at rank 5
            },
        }

        results = retriever._aggregate_results(all_results, top_k=5)

        # doc1 should win due to RRF favoring consistent appearance
        assert results[0].id == "doc1"

    def test_aggregate_normalizes_scores(self, mock_embedding, mock_llm, mock_storage):
        """Test that scores are normalized to 0-1 range."""
        retriever = MultiQueryRetriever(
            embedding_adapter=mock_embedding,
            llm_adapter=mock_llm,
            storage_adapter=mock_storage,
            score_aggregation="average",
        )

        all_results = {
            "doc1": {"id": "doc1", "content": "1", "metadata": {}, "scores": [1.0], "ranks": [0]},
            "doc2": {"id": "doc2", "content": "2", "metadata": {}, "scores": [0.5], "ranks": [1]},
        }

        results = retriever._aggregate_results(all_results, top_k=5)

        # All scores should be <= 1.0
        for r in results:
            assert 0.0 <= r.score <= 1.0

        # Top result should have score 1.0 (normalized)
        assert results[0].score == 1.0


class TestMultiQueryRetrieval:
    """Tests for full MultiQuery retrieval flow."""

    @pytest.mark.asyncio
    async def test_retrieve_basic(self, mock_embedding, mock_llm, mock_storage):
        """Test basic retrieval flow."""
        retriever = MultiQueryRetriever(
            embedding_adapter=mock_embedding,
            llm_adapter=mock_llm,
            storage_adapter=mock_storage,
        )

        batch = await retriever.retrieve(
            query="How does authentication work?",
            collection="test",
            top_k=5,
        )

        assert isinstance(batch, RetrievalBatch)
        assert batch.query == "How does authentication work?"
        assert batch.retrieval_method == RetrievalMethod.MULTIQUERY.value
        assert len(batch.results) <= 5
        assert batch.expanded_queries is not None
        assert batch.execution_time_ms > 0

    @pytest.mark.asyncio
    async def test_retrieve_multiple_embeddings(self, mock_embedding, mock_llm, mock_storage):
        """Test that multiple embeddings are generated."""
        retriever = MultiQueryRetriever(
            embedding_adapter=mock_embedding,
            llm_adapter=mock_llm,
            storage_adapter=mock_storage,
            num_expansions=3,
            include_original=True,
        )

        await retriever.retrieve(
            query="auth test",
            collection="test",
            top_k=5,
        )

        # Should embed multiple queries
        assert len(mock_embedding.last_texts) > 1

    @pytest.mark.asyncio
    async def test_retrieve_embedding_failure(self, mock_llm, mock_storage):
        """Test graceful handling of embedding failure."""
        mock_embedding = MockEmbeddingAdapter(fail_on_call=True)

        retriever = MultiQueryRetriever(
            embedding_adapter=mock_embedding,
            llm_adapter=mock_llm,
            storage_adapter=mock_storage,
        )

        batch = await retriever.retrieve(
            query="test",
            collection="test",
            top_k=5,
        )

        assert len(batch.results) == 0
        assert batch.retrieval_method == RetrievalMethod.MULTIQUERY.value

    @pytest.mark.asyncio
    async def test_retrieve_merges_results_across_queries(
        self, mock_embedding, mock_llm, mock_storage
    ):
        """Test that results from all queries are merged."""
        retriever = MultiQueryRetriever(
            embedding_adapter=mock_embedding,
            llm_adapter=mock_llm,
            storage_adapter=mock_storage,
            num_expansions=3,
        )

        await retriever.retrieve(
            query="auth",
            collection="test",
            top_k=10,
        )

        # Multiple queries made to storage
        assert mock_storage.query_count > 1


# -----------------------------------------------------------------------------
# Edge Cases and Integration Tests
# -----------------------------------------------------------------------------


class TestEdgeCases:
    """Edge case tests for both retrievers."""

    @pytest.mark.asyncio
    async def test_hyde_empty_query(self, mock_embedding, mock_llm, mock_storage):
        """Test HyDE with empty query."""
        retriever = HyDERetriever(
            embedding_adapter=mock_embedding,
            llm_adapter=mock_llm,
            storage_adapter=mock_storage,
        )

        batch = await retriever.retrieve(query="", collection="test", top_k=5)

        assert isinstance(batch, RetrievalBatch)

    @pytest.mark.asyncio
    async def test_multiquery_empty_query(self, mock_embedding, mock_llm, mock_storage):
        """Test MultiQuery with empty query."""
        retriever = MultiQueryRetriever(
            embedding_adapter=mock_embedding,
            llm_adapter=mock_llm,
            storage_adapter=mock_storage,
        )

        batch = await retriever.retrieve(query="", collection="test", top_k=5)

        assert isinstance(batch, RetrievalBatch)

    @pytest.mark.asyncio
    async def test_hyde_very_long_query(self, mock_embedding, mock_llm, mock_storage):
        """Test HyDE with very long query."""
        retriever = HyDERetriever(
            embedding_adapter=mock_embedding,
            llm_adapter=mock_llm,
            storage_adapter=mock_storage,
        )

        long_query = "authentication " * 100
        batch = await retriever.retrieve(query=long_query, collection="test", top_k=5)

        assert isinstance(batch, RetrievalBatch)

    @pytest.mark.asyncio
    async def test_hyde_empty_storage(self, mock_embedding, mock_llm):
        """Test HyDE with empty storage."""
        mock_storage = MockStorageAdapter(documents=[])

        retriever = HyDERetriever(
            embedding_adapter=mock_embedding,
            llm_adapter=mock_llm,
            storage_adapter=mock_storage,
        )

        batch = await retriever.retrieve(query="test", collection="test", top_k=5)

        assert len(batch.results) == 0

    @pytest.mark.asyncio
    async def test_multiquery_zero_expansions(self, mock_embedding, mock_llm, mock_storage):
        """Test MultiQuery with zero expansions."""
        retriever = MultiQueryRetriever(
            embedding_adapter=mock_embedding,
            llm_adapter=mock_llm,
            storage_adapter=mock_storage,
            num_expansions=0,
            include_original=True,
        )

        batch = await retriever.retrieve(query="test", collection="test", top_k=5)

        # Should still work with just original query
        assert isinstance(batch, RetrievalBatch)

    @pytest.mark.asyncio
    async def test_special_characters_in_query(self, mock_embedding, mock_llm, mock_storage):
        """Test handling of special characters."""
        retriever = HyDERetriever(
            embedding_adapter=mock_embedding,
            llm_adapter=mock_llm,
            storage_adapter=mock_storage,
        )

        special_query = "How does @auth.validate() handle {user: 'test'}?"
        batch = await retriever.retrieve(query=special_query, collection="test", top_k=5)

        assert isinstance(batch, RetrievalBatch)


class TestIntegration:
    """Integration tests combining components."""

    @pytest.mark.asyncio
    async def test_hyde_full_pipeline(self, mock_embedding, mock_llm, mock_storage):
        """Test full HyDE pipeline with all components."""
        retriever = HyDERetriever(
            embedding_adapter=mock_embedding,
            llm_adapter=mock_llm,
            storage_adapter=mock_storage,
            num_hypotheticals=2,
            include_original_query=True,
        )

        batch = await retriever.retrieve(
            query="How does user authentication work in this system?",
            collection="myproject",
            top_k=5,
        )

        # Verify pipeline execution
        assert mock_llm.call_count == 1  # Hypothetical generation
        assert mock_embedding.call_count == 1  # Embedding generation
        assert mock_storage.query_count == 1  # Storage query

        # Verify result structure
        assert batch.hypotheticals is not None
        assert len(batch.hypotheticals) > 0
        for result in batch.results:
            assert result.retrieval_method == RetrievalMethod.HYDE.value

    @pytest.mark.asyncio
    async def test_multiquery_full_pipeline(self, mock_embedding, mock_llm, mock_storage):
        """Test full MultiQuery pipeline with all components."""
        retriever = MultiQueryRetriever(
            embedding_adapter=mock_embedding,
            llm_adapter=mock_llm,
            storage_adapter=mock_storage,
            num_expansions=3,
            include_original=True,
            score_aggregation="average",
        )

        batch = await retriever.retrieve(
            query="How does authentication work?",
            collection="myproject",
            top_k=5,
        )

        # Verify pipeline execution
        assert mock_llm.call_count == 1  # Query expansion
        assert mock_embedding.call_count == 1  # Embedding generation
        assert mock_storage.query_count > 1  # Multiple queries

        # Verify result structure
        assert batch.expanded_queries is not None
        assert len(batch.expanded_queries) > 0
        for result in batch.results:
            assert result.retrieval_method == RetrievalMethod.MULTIQUERY.value

    @pytest.mark.asyncio
    async def test_batch_context_generation(self, mock_embedding, mock_llm, mock_storage):
        """Test that retrieved batches can generate context strings."""
        retriever = HyDERetriever(
            embedding_adapter=mock_embedding,
            llm_adapter=mock_llm,
            storage_adapter=mock_storage,
        )

        batch = await retriever.retrieve(
            query="auth",
            collection="test",
            top_k=5,
        )

        context = batch.to_context_string()

        # Should have content from results
        assert len(context) > 0 or len(batch.results) == 0
