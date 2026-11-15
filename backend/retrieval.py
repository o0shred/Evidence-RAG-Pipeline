"""Tri-Brid Retrieval Engine.

Implements the core retrieval logic including Qdrant Hybrid Search (Dense + Sparse)
and Reciprocal Rank Fusion (RRF) via the Qdrant Universal Query API. Supports
article-scoped filtering to restrict search to specific Wikipedia articles
identified by the article discovery step.
"""

import asyncio
import logging
import threading
from typing import Any, Dict, List, Optional

from flashrank import Ranker, RerankRequest
from qdrant_client.http import models

from backend.config import get_settings
from backend.embeddings import embed_query_dense, embed_query_sparse
from backend.qdrant_client import get_async_qdrant

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Cross-Encoder Reranker
# ---------------------------------------------------------------------------

_ranker: Optional[Ranker] = None
# Serializes model construction and inference. Reranking is CPU-bound, so
# overlapping calls would only contend for the same cores anyway.
_ranker_lock = threading.Lock()


def get_reranker() -> Ranker:
    """Lazy initialize the FlashRank cross-encoder model."""
    global _ranker
    if _ranker is None:
        settings = get_settings()
        logger.info("Initializing FlashRank reranker model: %s", settings.reranker_model)
        _ranker = Ranker(model_name=settings.reranker_model, cache_dir="data/flashrank_cache")
    return _ranker


def _rerank(query: str, passages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Run the cross-encoder (blocking; call via ``asyncio.to_thread``)."""
    with _ranker_lock:
        return get_reranker().rerank(RerankRequest(query=query, passages=passages))


# ---------------------------------------------------------------------------
# Hybrid Search with Optional Article Scoping
# ---------------------------------------------------------------------------


async def hybrid_search(
    query: str,
    article_titles: Optional[List[str]] = None,
) -> tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Execute a hybrid dense+sparse search using Qdrant Prefetch API for RRF.

    When ``article_titles`` is provided, the search is scoped to only chunks
    whose ``title`` payload field matches one of the given titles. This
    dramatically reduces noise by restricting retrieval to the specific
    Wikipedia articles identified by the article discovery step.

    The cross-encoder reranker is always applied to ensure maximum precision.

    Args:
        query: The natural language search query.
        article_titles: Optional list of Wikipedia article titles to scope
            the search to. When None, searches the entire collection.

    Returns:
        Tuple of (List of candidate documents, Metadata dict).
    """
    settings = get_settings()

    logger.debug("Generating dual embeddings for query: %s", query)

    # Embeddings are CPU-bound: run both off the event loop, in parallel.
    dense_vec, (sparse_indices, sparse_values) = await asyncio.gather(
        asyncio.to_thread(embed_query_dense, query),
        asyncio.to_thread(embed_query_sparse, query),
    )
    dense_vector = list(dense_vec)
    sparse_vector = models.SparseVector(
        indices=list(sparse_indices),
        values=list(sparse_values),
    )

    # Build filter conditions
    filter_conditions = []

    # Article scope filter
    if article_titles:
        filter_conditions.append(
            models.FieldCondition(
                key="title",
                match=models.MatchAny(any=article_titles),
            )
        )
        logger.info(
            "Scoping hybrid search to %d article(s): %s",
            len(article_titles),
            ", ".join(article_titles[:5]),
        )

    query_filter = models.Filter(must=filter_conditions) if filter_conditions else None

    # Qdrant Prefetch API for server-side Reciprocal Rank Fusion
    prefetch_dense = models.Prefetch(
        query=dense_vector,
        using="dense",
        limit=settings.rrf_k,
        filter=query_filter,
    )

    prefetch_sparse = models.Prefetch(
        query=sparse_vector,
        using="sparse",
        limit=settings.rrf_k,
        filter=query_filter,
    )

    logger.debug(
        "Executing Qdrant Universal Query API with RRF fusion (k=%d, scoped=%s)",
        settings.rrf_k,
        bool(article_titles),
    )

    metadata = {
        "rrf_candidates": 0,
        "reranker_applied": True,
        "article_scoped": bool(article_titles),
        "scoped_articles": article_titles or [],
    }

    try:
        # get_async_qdrant() returns a thread-backed adapter in embedded mode,
        # so the same call works for both local and remote deployments.
        results = await get_async_qdrant().query_points(
            collection_name=settings.qdrant_collection,
            prefetch=[prefetch_dense, prefetch_sparse],
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            limit=settings.retrieval_top_k,
            with_payload=True,
        )

        # Format results
        documents = []
        for point in results.points:
            documents.append(
                {
                    "id": str(point.id),
                    "score": float(point.score),
                    "title": point.payload.get("title", ""),
                    "text": point.payload.get("page_content", ""),  # FlashRank expects "text" key
                    "url": point.payload.get("url", ""),
                    "chunk_index": point.payload.get("chunk_index", 0),
                }
            )

        metadata["rrf_candidates"] = len(documents)
        logger.info("Hybrid search returned %d RRF candidates.", len(documents))

        # Always apply cross-encoder reranker for maximum precision
        if documents:
            logger.debug("Applying FlashRank reranker...")
            # Cross-encoder inference is CPU-bound; keep it off the event loop.
            reranked_results = await asyncio.to_thread(_rerank, query, documents)

            # FlashRank returns the list sorted by score (descending)
            top_documents = reranked_results[: settings.reranker_top_k]

            # Map "text" back to "content" for consistency
            for doc in top_documents:
                doc["content"] = doc.pop("text")

            logger.info("Reranked to top %d candidates.", len(top_documents))
            metadata["retrieval_status"] = "ok"
            return top_documents, metadata
        else:
            metadata["retrieval_status"] = "no_results"
            return [], metadata

    except Exception as exc:
        logger.error("Hybrid search failed: %s", exc)
        metadata["retrieval_status"] = "unavailable"
        metadata["retrieval_error"] = type(exc).__name__
        return [], metadata
