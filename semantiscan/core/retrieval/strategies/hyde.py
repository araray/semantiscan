# semantiscan/core/retrieval/strategies/hyde.py
"""
HyDE (Hypothetical Document Embeddings) and MultiQuery retrieval strategies.

HyDE: Instead of embedding the query directly, generates hypothetical
documents that would answer the query, then embeds those. This bridges
the semantic gap between questions and answers.

MultiQuery: Expands the query into multiple variations and combines
results for better coverage.

Reference:
    HyDE paper: https://arxiv.org/abs/2212.10496
"""

import logging
import time
from typing import TYPE_CHECKING, Any, Dict, List, Optional

if TYPE_CHECKING:
    from semantiscan.adapters.embedding import EmbeddingAdapter
    from semantiscan.adapters.llm import LLMAdapter
    from semantiscan.adapters.storage import StorageAdapter

from semantiscan.models.retrieval import RetrievalBatch, RetrievalMethod, RetrievalResult

logger = logging.getLogger(__name__)


class HyDERetriever:
    """
    HyDE (Hypothetical Document Embeddings) retrieval strategy.

    Instead of embedding the query directly, HyDE:
    1. Uses an LLM to generate hypothetical documents that would answer the query
    2. Embeds those hypothetical documents
    3. Uses the average embedding to find similar real documents

    This improves retrieval by bridging the semantic gap between
    how users phrase questions and how documentation/code is written.

    Usage:
        retriever = HyDERetriever(
            embedding_adapter=embedding,
            llm_adapter=llm,
            storage_adapter=storage,
            num_hypotheticals=3,
        )

        results = await retriever.retrieve(
            query="How does authentication work?",
            collection="myproject",
            top_k=10,
        )
    """

    HYDE_PROMPT_TEMPLATE = """You are a helpful assistant that generates hypothetical code documentation.

Given this question about a codebase, write {num_docs} different hypothetical documentation passages that would perfectly answer it.

Each passage should:
- Be detailed and technical
- Include code examples where relevant
- Sound like it's from actual documentation
- Be self-contained and informative

Question: {query}

Write {num_docs} passages, separated by "---":"""

    def __init__(
        self,
        embedding_adapter: "EmbeddingAdapter",
        llm_adapter: "LLMAdapter",
        storage_adapter: "StorageAdapter",
        num_hypotheticals: int = 3,
        temperature: float = 0.7,
        include_original_query: bool = True,
    ):
        """
        Initialize HyDE retriever.

        Args:
            embedding_adapter: Adapter for generating embeddings
            llm_adapter: Adapter for LLM completions
            storage_adapter: Adapter for vector storage
            num_hypotheticals: Number of hypothetical docs to generate
            temperature: LLM temperature for generation
            include_original_query: Also embed the original query
        """
        self.embedding = embedding_adapter
        self.llm = llm_adapter
        self.storage = storage_adapter
        self.num_hypotheticals = num_hypotheticals
        self.temperature = temperature
        self.include_original_query = include_original_query

    async def retrieve(
        self,
        query: str,
        collection: str,
        top_k: int = 10,
        filter: Optional[Dict[str, Any]] = None,
    ) -> RetrievalBatch:
        """
        Retrieve documents using HyDE strategy.

        Args:
            query: User's search query
            collection: Collection to search
            top_k: Number of results to return
            filter: Optional metadata filter

        Returns:
            RetrievalBatch with results and hypotheticals
        """
        start_time = time.time()

        # Step 1: Generate hypothetical documents
        try:
            hypotheticals = await self._generate_hypotheticals(query)
            logger.debug(f"Generated {len(hypotheticals)} hypothetical documents")
        except Exception as e:
            logger.warning(f"Failed to generate hypotheticals: {e}")
            hypotheticals = []

        # Step 2: Build list of texts to embed
        texts_to_embed = []
        if self.include_original_query:
            texts_to_embed.append(query)
        texts_to_embed.extend(hypotheticals)

        if not texts_to_embed:
            texts_to_embed = [query]  # Fallback to just query

        # Step 3: Embed all texts
        try:
            embeddings = await self.embedding.generate_embeddings_async(texts_to_embed)
        except Exception as e:
            logger.error(f"Failed to generate embeddings: {e}")
            return RetrievalBatch(
                query=query,
                results=[],
                retrieval_method=RetrievalMethod.HYDE.value,
                hypotheticals=hypotheticals,
            )

        # Step 4: Average embeddings
        combined_embedding = self._average_embeddings(embeddings)

        # Step 5: Query storage
        try:
            raw_results = await self.storage.query_async(
                collection=collection,
                query_embedding=combined_embedding,
                top_k=top_k * 2,  # Fetch extra for dedup
                filter=filter,
            )
        except Exception as e:
            logger.error(f"Vector query failed: {e}")
            return RetrievalBatch(
                query=query,
                results=[],
                retrieval_method=RetrievalMethod.HYDE.value,
                hypotheticals=hypotheticals,
            )

        # Step 6: Convert and deduplicate results
        seen_ids = set()
        results = []

        for raw in raw_results:
            doc_id = raw.get("id", "")
            if doc_id in seen_ids:
                continue
            seen_ids.add(doc_id)

            results.append(RetrievalResult.from_raw_result(raw, method=RetrievalMethod.HYDE.value))

            if len(results) >= top_k:
                break

        execution_time = (time.time() - start_time) * 1000

        return RetrievalBatch(
            query=query,
            results=results,
            total_found=len(raw_results),
            retrieval_method=RetrievalMethod.HYDE.value,
            execution_time_ms=execution_time,
            hypotheticals=hypotheticals,
        )

    async def _generate_hypotheticals(self, query: str) -> List[str]:
        """Generate hypothetical documents for the query."""
        prompt = self.HYDE_PROMPT_TEMPLATE.format(
            query=query,
            num_docs=self.num_hypotheticals,
        )

        try:
            response = await self.llm.complete_async(
                prompt=prompt,
                temperature=self.temperature,
                max_tokens=1500,
            )
        except Exception as e:
            logger.error(f"LLM completion failed: {e}")
            return []

        # Parse response into separate documents
        documents = []
        for doc in response.split("---"):
            doc = doc.strip()
            if doc and len(doc) > 50:  # Filter too-short results
                documents.append(doc)

        return documents[: self.num_hypotheticals]

    def _average_embeddings(self, embeddings: List[List[float]]) -> List[float]:
        """Compute element-wise average of embeddings."""
        if not embeddings:
            return []

        if len(embeddings) == 1:
            return embeddings[0]

        # Element-wise average
        dim = len(embeddings[0])
        averaged = [0.0] * dim

        for emb in embeddings:
            for i, val in enumerate(emb):
                averaged[i] += val

        n = len(embeddings)
        averaged = [v / n for v in averaged]

        return averaged


class MultiQueryRetriever:
    """
    Multi-query retrieval strategy using query expansion.

    Generates multiple variations of the query and combines results
    from all variations for better coverage. This helps when the
    original query might not match the exact terminology used in
    the documents.

    Usage:
        retriever = MultiQueryRetriever(
            embedding_adapter=embedding,
            llm_adapter=llm,
            storage_adapter=storage,
            num_expansions=3,
        )

        results = await retriever.retrieve(
            query="How does auth work?",
            collection="myproject",
            top_k=10,
        )
    """

    EXPANSION_PROMPT = """Generate {num_queries} alternative ways to ask this question about code.

Each alternative should:
- Capture different aspects of the question
- Use different terminology (e.g., synonyms, technical terms)
- Be specific and searchable
- Be phrased as a question or search query

Original question: {query}

Write {num_queries} alternative questions, one per line (no numbers or bullets):"""

    def __init__(
        self,
        embedding_adapter: "EmbeddingAdapter",
        llm_adapter: "LLMAdapter",
        storage_adapter: "StorageAdapter",
        num_expansions: int = 3,
        include_original: bool = True,
        score_aggregation: str = "average",  # "average", "max", or "rrf"
    ):
        """
        Initialize multi-query retriever.

        Args:
            embedding_adapter: Adapter for generating embeddings
            llm_adapter: Adapter for LLM completions
            storage_adapter: Adapter for vector storage
            num_expansions: Number of query variations to generate
            include_original: Include original query in search
            score_aggregation: How to combine scores ("average", "max", "rrf")
        """
        self.embedding = embedding_adapter
        self.llm = llm_adapter
        self.storage = storage_adapter
        self.num_expansions = num_expansions
        self.include_original = include_original
        self.score_aggregation = score_aggregation

    async def retrieve(
        self,
        query: str,
        collection: str,
        top_k: int = 10,
        filter: Optional[Dict[str, Any]] = None,
    ) -> RetrievalBatch:
        """
        Retrieve documents using multi-query expansion.

        Args:
            query: User's search query
            collection: Collection to search
            top_k: Number of results to return
            filter: Optional metadata filter

        Returns:
            RetrievalBatch with combined results
        """
        start_time = time.time()

        # Step 1: Expand query
        try:
            queries = await self._expand_query(query)
            logger.debug(f"Expanded to {len(queries)} queries")
        except Exception as e:
            logger.warning(f"Query expansion failed: {e}")
            queries = [query]

        # Step 2: Embed all queries
        try:
            embeddings = await self.embedding.generate_embeddings_async(queries)
        except Exception as e:
            logger.error(f"Failed to generate embeddings: {e}")
            return RetrievalBatch(
                query=query,
                results=[],
                retrieval_method=RetrievalMethod.MULTIQUERY.value,
                expanded_queries=queries,
            )

        # Step 3: Query for each embedding and collect results
        all_results: Dict[str, Dict[str, Any]] = {}

        for i, q_embedding in enumerate(embeddings):
            try:
                raw_results = await self.storage.query_async(
                    collection=collection,
                    query_embedding=q_embedding,
                    top_k=top_k,
                    filter=filter,
                )

                for raw in raw_results:
                    doc_id = raw.get("id", "")
                    if not doc_id:
                        continue

                    if doc_id not in all_results:
                        all_results[doc_id] = {
                            "id": doc_id,
                            "content": raw.get("document", raw.get("content", "")),
                            "metadata": raw.get("metadata", {}),
                            "scores": [],
                            "ranks": [],
                        }

                    score = raw.get("score", 0.0)
                    distance = raw.get("distance")
                    if distance is not None and score == 0.0:
                        score = max(0.0, 1.0 - (distance / 2.0))

                    all_results[doc_id]["scores"].append(score)
                    # Track rank for RRF
                    rank = len([r for r in raw_results if r.get("id") == doc_id]) - 1
                    all_results[doc_id]["ranks"].append(i * top_k + rank)

            except Exception as e:
                logger.warning(f"Query {i} failed: {e}")
                continue

        # Step 4: Aggregate scores
        results = self._aggregate_results(all_results, top_k)

        execution_time = (time.time() - start_time) * 1000

        return RetrievalBatch(
            query=query,
            results=results,
            total_found=len(all_results),
            retrieval_method=RetrievalMethod.MULTIQUERY.value,
            execution_time_ms=execution_time,
            expanded_queries=queries,
        )

    async def _expand_query(self, query: str) -> List[str]:
        """Generate query variations."""
        queries = []

        if self.include_original:
            queries.append(query)

        prompt = self.EXPANSION_PROMPT.format(
            query=query,
            num_queries=self.num_expansions,
        )

        try:
            response = await self.llm.complete_async(
                prompt=prompt,
                temperature=0.7,
                max_tokens=500,
            )

            for line in response.strip().split("\n"):
                line = line.strip()
                # Remove common prefixes
                line = line.lstrip("0123456789.-) •*")
                line = line.strip()

                if line and len(line) > 10 and line not in queries:
                    queries.append(line)

        except Exception as e:
            logger.warning(f"Query expansion LLM call failed: {e}")

        # Ensure we have at least the original
        if not queries:
            queries = [query]

        return queries[: self.num_expansions + (1 if self.include_original else 0)]

    def _aggregate_results(
        self,
        all_results: Dict[str, Dict[str, Any]],
        top_k: int,
    ) -> List[RetrievalResult]:
        """Aggregate scores from multiple queries."""
        scored_results = []

        for doc_id, data in all_results.items():
            scores = data["scores"]

            if self.score_aggregation == "max":
                final_score = max(scores) if scores else 0.0
            elif self.score_aggregation == "rrf":
                # RRF based on ranks
                k = 60
                rrf_score = sum(1.0 / (k + r) for r in data["ranks"])
                final_score = rrf_score
            else:  # average
                final_score = sum(scores) / len(scores) if scores else 0.0

            scored_results.append(
                RetrievalResult(
                    id=data["id"],
                    content=data["content"],
                    score=final_score,
                    metadata=data["metadata"],
                    retrieval_method=RetrievalMethod.MULTIQUERY.value,
                )
            )

        # Sort by score descending
        scored_results.sort(key=lambda x: x.score, reverse=True)

        # Normalize scores to 0-1 range
        if scored_results:
            max_score = scored_results[0].score
            if max_score > 0:
                for result in scored_results:
                    result.score = result.score / max_score

        return scored_results[:top_k]
