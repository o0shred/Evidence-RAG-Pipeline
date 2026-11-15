"""Dual-layer semantic caching module for WikiMind.

Implements a two-tier caching strategy to minimize redundant LLM invocations:

- **L1 (Exact Match)**: SHA-256 hash of the normalized query string stored as
  a Redis string key. Provides sub-millisecond lookups for identical queries.
- **L2 (Semantic Similarity)**: RedisVL ``SemanticCache`` backed by a HNSW
  vector index. Matches semantically equivalent queries that differ in surface
  form using cosine similarity with a configurable threshold (default 0.92).

Cache hits bypass the entire LangGraph pipeline, dramatically reducing latency
and compute costs for repeated or near-duplicate queries.
"""

import asyncio
import hashlib
import json
import logging
import time
from typing import Optional

import redis.asyncio as aioredis

from backend.config import get_settings

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Redis connection singleton
# ---------------------------------------------------------------------------

_redis_client: Optional[aioredis.Redis] = None


async def get_redis_client() -> aioredis.Redis:
    """Return a cached async Redis client instance.

    Creates the connection on first call and reuses it for the application
    lifetime. Connection parameters are read from the centralized settings.

    Returns:
        aioredis.Redis: Connected Redis client.
    """
    global _redis_client
    if _redis_client is None:
        settings = get_settings()
        _redis_client = aioredis.from_url(
            settings.redis_url,
            decode_responses=True,
        )
    return _redis_client


async def close_redis() -> None:
    """Close the Redis connection during application shutdown."""
    global _redis_client
    if _redis_client is not None:
        await _redis_client.aclose()
        _redis_client = None
        logger.info("Redis connection closed.")


# ---------------------------------------------------------------------------
# L1 Exact-Match Cache
# ---------------------------------------------------------------------------


def _normalize_query(query: str) -> str:
    """Normalize a query string for consistent cache key generation.

    Strips whitespace, lowercases, and removes trailing punctuation to
    ensure that trivially different formulations produce the same hash.

    Args:
        query: Raw user query string.

    Returns:
        Normalized query string.
    """
    return query.strip().lower().rstrip("?.!")


_CACHE_GENERATION_KEY = "wikimind:cache:knowledge_generation"


def _strategy_scope(strategies: dict = None, generation: str = "0") -> str:
    """Return a stable cache namespace for strategy flags and KB generation."""
    active = sorted(k for k, value in (strategies or {}).items() if value)
    strategy_name = ",".join(active) or "default"
    return f"generation={generation};strategies={strategy_name}"


async def get_cache_generation() -> str:
    """Read the shared knowledge-base generation used to invalidate answers."""
    try:
        client = await get_redis_client()
        generation = await client.get(_CACHE_GENERATION_KEY)
        if generation is None:
            await client.set(_CACHE_GENERATION_KEY, "0", nx=True)
            return "0"
        return str(generation)
    except Exception as exc:
        logger.warning("Cache generation lookup failed: %s", exc)
        return "0"


async def bump_cache_generation() -> str:
    """Invalidate all answer-cache namespaces after a source update."""
    try:
        client = await get_redis_client()
        generation = await client.incr(_CACHE_GENERATION_KEY)
        logger.info("Advanced knowledge-base cache generation to %s", generation)
        return str(generation)
    except Exception as exc:
        logger.warning("Cache generation invalidation failed: %s", exc)
        return "0"


def _hash_query(query: str, strategies: dict = None, generation: str = "0") -> str:
    """Generate a SHA-256 hash key for a normalized query + strategies.

    Includes active strategies in the hash so the same query with different
    strategy configurations produces distinct cache keys.

    Args:
        query: Raw query string.
        strategies: Optional dict of strategy toggles (e.g., {"multi_query": True}).

    Returns:
        Hex-encoded SHA-256 hash prefixed with ``wikimind:cache:l1:``.
    """
    normalized = _normalize_query(query)
    normalized += "|" + _strategy_scope(strategies, generation)
    digest = hashlib.sha256(normalized.encode("utf-8")).hexdigest()
    return f"wikimind:cache:l1:{digest}"


async def l1_get(query: str, strategies: dict = None) -> Optional[dict]:
    """Look up an exact-match cached response for the given query.

    Args:
        query: The user's query string.
        strategies: Optional strategy toggles to include in cache key.

    Returns:
        Cached response dict if found, None otherwise.
    """
    try:
        generation = await get_cache_generation()
        key = _hash_query(query, strategies, generation)
        client = await get_redis_client()
        cached = await client.get(key)
        if cached is not None:
            logger.info("L1 cache HIT for query hash %s", key[-12:])
            return json.loads(cached)
    except Exception as exc:
        logger.warning("L1 cache lookup failed: %s", exc)

    return None


async def l1_set(
    query: str, response: dict, ttl: Optional[int] = None, strategies: dict = None
) -> None:
    """Store a response in the L1 exact-match cache.

    Args:
        query: The user's query string (will be normalized and hashed).
        response: The response dict to cache.
        ttl: Time-to-live in seconds. Defaults to the static TTL from settings.
        strategies: Optional strategy toggles to include in cache key.
    """
    try:
        settings = get_settings()
        generation = await get_cache_generation()
        client = await get_redis_client()
        key = _hash_query(query, strategies, generation)
        effective_ttl = ttl or settings.cache_ttl_static
        await client.setex(key, effective_ttl, json.dumps(response))
        logger.debug("L1 cache SET for query hash %s (TTL=%ds)", key[-12:], effective_ttl)
    except Exception as exc:
        logger.warning("L1 cache write failed: %s", exc)


# ---------------------------------------------------------------------------
# L2 Semantic Cache (dual-strategy: RedisVL primary, pure-Redis fallback)
# ---------------------------------------------------------------------------
# Strategy 1 (Primary): RedisVL SemanticCache with HNSW index (requires Redis Stack)
# Strategy 2 (Fallback): Pure-Redis with FastEmbed embeddings + brute-force cosine
# Strategy 3 (Degraded): L2 disabled entirely (standard logging)
#
# Both strategies embed queries with the shared FastEmbed model from
# ``backend.embeddings``; no second model is loaded for the cache.

_L2_INDEX_NAME = "wikimind_l2_cache"
_semantic_cache = None  # single RedisVL index; scopes are isolated by a tag field
_l2_strategy: Optional[str] = None  # "redisvl", "pure_redis", or "disabled"
_l2_init_lock = asyncio.Lock()

# Pool size cap for pure-Redis L2 fallback
_L2_POOL_PREFIX = "wikimind:cache:l2:pool"
_L2_MAX_POOL_SIZE = 500
_L2_MGET_CHUNK = 100


def _scope_tag(scope: str) -> str:
    """Stable alphanumeric tag for a strategy/generation scope."""
    return hashlib.sha256(scope.encode("utf-8")).hexdigest()[:32]


def _l2_entry_key(scope: str, query: str) -> str:
    """Redis key of one pure-Redis L2 pool entry."""
    digest = hashlib.sha256(f"{scope}|{query}".encode("utf-8")).hexdigest()[:32]
    return f"{_L2_POOL_PREFIX}:{digest}"


async def _embed_query(query: str) -> list[float]:
    """Embed a query off the event loop (memoized in backend.embeddings)."""
    from backend.embeddings import embed_query_dense

    return list(await asyncio.to_thread(embed_query_dense, query))


def _best_cosine_match(query_embedding: list[float], candidates: list[list[float]]) -> tuple:
    """Return ``(index, similarity)`` of the candidate closest to the query.

    Vectorized with NumPy: one matrix-vector product instead of a Python
    loop per stored embedding. Candidates with a mismatched dimension or a
    zero norm score 0.0.
    """
    import numpy as np

    dim = len(query_embedding)
    valid = [i for i, c in enumerate(candidates) if len(c) == dim]
    if not valid or dim == 0:
        return -1, 0.0

    q = np.asarray(query_embedding, dtype=np.float32)
    matrix = np.asarray([candidates[i] for i in valid], dtype=np.float32)
    norms = np.linalg.norm(matrix, axis=1) * np.linalg.norm(q)
    with np.errstate(divide="ignore", invalid="ignore"):
        sims = np.where(norms > 0, (matrix @ q) / norms, 0.0)
    best = int(np.argmax(sims))
    return valid[best], float(sims[best])


def _build_redisvl_cache():
    """Create the RedisVL semantic cache backed by the shared FastEmbed model."""
    from redisvl.extensions.llmcache import SemanticCache
    from redisvl.utils.vectorize import CustomTextVectorizer

    from backend.embeddings import embed_query_dense, get_dense_model

    def _embed(text: str) -> list[float]:
        return list(embed_query_dense(text))

    def _embed_many(texts: list[str]) -> list[list[float]]:
        return [vector.tolist() for vector in get_dense_model().embed(list(texts))]

    settings = get_settings()
    return SemanticCache(
        name=_L2_INDEX_NAME,
        redis_url=settings.redis_url,
        distance_threshold=1.0 - settings.cache_similarity_threshold,
        ttl=settings.cache_ttl_static,
        vectorizer=CustomTextVectorizer(embed=_embed, embed_many=_embed_many),
        # One index for every strategy/generation scope. Entries are isolated
        # by this tag, so advancing the knowledge-base generation does not
        # create a new RediSearch index; stale entries simply expire by TTL.
        filterable_fields=[{"name": "scope", "type": "tag"}],
    )


async def _init_l2_strategy():
    """Determine and initialize the best available L2 strategy."""
    global _l2_strategy, _semantic_cache

    if _l2_strategy is not None:
        return _l2_strategy

    async with _l2_init_lock:
        if _l2_strategy is not None:
            return _l2_strategy

        # Strategy 1: Try RedisVL (requires Redis Stack with RediSearch)
        try:
            _semantic_cache = await asyncio.to_thread(_build_redisvl_cache)
            _l2_strategy = "redisvl"
            logger.info(
                "L2 semantic cache: RedisVL strategy (threshold=%.2f).",
                get_settings().cache_similarity_threshold,
            )
            return _l2_strategy
        except ImportError:
            logger.info("RedisVL not installed. Trying pure-Redis L2 fallback...")
        except Exception as exc:
            logger.info("RedisVL init failed (%s). Trying pure-Redis L2 fallback...", exc)

        # Strategy 2: Pure-Redis with FastEmbed
        try:
            from backend.embeddings import get_dense_model

            await asyncio.to_thread(get_dense_model)
            client = await get_redis_client()
            await client.ping()
            _l2_strategy = "pure_redis"
            logger.info("L2 semantic cache: pure-Redis fallback strategy active.")
            return _l2_strategy
        except Exception as exc:
            logger.info("Pure-Redis L2 fallback failed: %s", exc)

        # Strategy 3: Disabled
        _l2_strategy = "disabled"
        logger.warning("L2 semantic cache disabled (no Redis Stack or FastEmbed available).")
        return _l2_strategy


async def l2_get(query: str, strategies: dict = None) -> Optional[dict]:
    """Look up a semantically similar cached response.

    Tries RedisVL first (HNSW index), falls back to pure-Redis
    brute-force cosine similarity if Redis Stack is unavailable.

    Args:
        query: The user's query string.
        strategies: Optional strategy toggles for cache partitioning.

    Returns:
        Cached response dict if a semantic match is found, None otherwise.
    """
    strategy = await _init_l2_strategy()

    if strategy == "disabled":
        return None

    scope = _strategy_scope(strategies, await get_cache_generation())

    if strategy == "redisvl":
        try:
            from redisvl.query.filter import Tag

            results = await _semantic_cache.acheck(
                vector=await _embed_query(query),
                filter_expression=Tag("scope") == _scope_tag(scope),
            )
            if results:
                best = results[0]
                logger.info(
                    "L2 cache HIT [redisvl] (dist=%.4f) for: %s",
                    float(best.get("vector_distance", 0.0)),
                    query[:60],
                )
                response_str = best.get("response", "")
                if response_str:
                    return json.loads(response_str)
        except Exception as exc:
            logger.warning("L2 [redisvl] lookup failed: %s", exc)
        return None

    # Pure-Redis fallback
    try:
        query_embedding = await _embed_query(query)
        client = await get_redis_client()
        threshold = get_settings().cache_similarity_threshold

        pool_keys = [key async for key in client.scan_iter(match=f"{_L2_POOL_PREFIX}:*", count=100)]
        if not pool_keys:
            return None

        # Fetch entries in batches (one round trip per chunk, not per key)
        embeddings: list[list[float]] = []
        responses: list = []
        for start in range(0, len(pool_keys), _L2_MGET_CHUNK):
            for data in await client.mget(pool_keys[start : start + _L2_MGET_CHUNK]):
                if data is None:
                    continue
                try:
                    entry = json.loads(data)
                except ValueError:
                    continue
                if entry.get("scope") != scope:
                    continue
                embeddings.append(entry.get("embedding", []))
                responses.append(entry.get("response"))

        best_index, best_score = _best_cosine_match(query_embedding, embeddings)
        if best_index >= 0 and best_score >= threshold and responses[best_index]:
            logger.info(
                "L2 cache HIT [pure_redis] (sim=%.4f) for: %s",
                best_score,
                query[:60],
            )
            best_response = responses[best_index]
            return json.loads(best_response) if isinstance(best_response, str) else best_response

    except Exception as exc:
        logger.warning("L2 [pure_redis] lookup failed: %s", exc)

    return None


async def l2_set(
    query: str,
    response: dict,
    ttl: Optional[int] = None,
    strategies: dict = None,
) -> None:
    """Store a response in the L2 semantic cache.

    Uses RedisVL if available, otherwise falls back to pure-Redis
    with FastEmbed embeddings.

    Args:
        query: The user's query string.
        response: The response dict to cache.
        ttl: Time-to-live in seconds.
        strategies: Optional strategy toggles for cache partitioning.
    """
    strategy = await _init_l2_strategy()

    if strategy == "disabled":
        return

    settings = get_settings()
    effective_ttl = ttl or settings.cache_ttl_static
    scope = _strategy_scope(strategies, await get_cache_generation())

    if strategy == "redisvl":
        try:
            await _semantic_cache.astore(
                prompt=query,
                response=json.dumps(response),
                vector=await _embed_query(query),
                filters={"scope": _scope_tag(scope)},
                ttl=effective_ttl,
            )
            logger.debug("L2 [redisvl] SET for: %s", query[:60])
        except Exception as exc:
            logger.warning("L2 [redisvl] write failed: %s", exc)
        return

    # Pure-Redis fallback
    try:
        query_embedding = await _embed_query(query)
        client = await get_redis_client()

        entry_key = _l2_entry_key(scope, query)
        entry_data = json.dumps(
            {
                "embedding": query_embedding,
                "response": json.dumps(response),
                "query": query[:200],
                "scope": scope,
            }
        )

        await client.setex(entry_key, effective_ttl, entry_data)

        # Enforce pool size cap (evict arbitrary entries once over the limit)
        pool_keys = [key async for key in client.scan_iter(match=f"{_L2_POOL_PREFIX}:*", count=100)]
        overflow = len(pool_keys) - _L2_MAX_POOL_SIZE
        if overflow > 0:
            victims = [key for key in pool_keys if key != entry_key][: overflow + 10]
            if victims:
                await client.delete(*victims)

        logger.debug("L2 [pure_redis] SET for: %s", query[:60])
    except Exception as exc:
        logger.warning("L2 [pure_redis] write failed: %s", exc)


# ---------------------------------------------------------------------------
# Unified Cache Interface
# ---------------------------------------------------------------------------


async def cache_lookup(query: str, strategies: dict = None) -> tuple[Optional[dict], Optional[str]]:
    """Perform a tiered cache lookup (L1 first, then L2).

    The caller should check the returned cache level to log appropriate
    metrics (exact-match vs semantic-match).

    Args:
        query: The user's query string.
        strategies: Optional strategy toggles for cache key partitioning.

    Returns:
        A tuple of (cached_response, cache_level) where cache_level is
        ``"l1"``, ``"l2"``, or None if no cache hit.
    """
    start = time.monotonic()

    # L1: exact match (fastest)
    result = await l1_get(query, strategies)
    if result is not None:
        elapsed = (time.monotonic() - start) * 1000
        logger.info("Cache resolved via L1 in %.1fms", elapsed)
        return result, "l1"

    # L2: semantic similarity (partitioned by strategy flags and KB generation)
    result = await l2_get(query, strategies)
    if result is not None:
        elapsed = (time.monotonic() - start) * 1000
        logger.info("Cache resolved via L2 in %.1fms", elapsed)
        return result, "l2"

    elapsed = (time.monotonic() - start) * 1000
    logger.debug("Cache MISS (checked L1+L2 in %.1fms)", elapsed)
    return None, None


async def cache_store(
    query: str, response: dict, ttl: Optional[int] = None, strategies: dict = None
) -> None:
    """Store a response in both L1 and L2 caches.

    Writing to both layers ensures that identical queries are served from
    L1 (sub-millisecond) while semantically similar queries benefit from
    L2 vector matching.

    Args:
        query: The user's query string.
        response: The response dict to cache.
        ttl: Time-to-live in seconds. Defaults to the static TTL from settings.
        strategies: Optional strategy toggles for cache key partitioning.
    """
    await l1_set(query, response, ttl=ttl, strategies=strategies)
    await l2_set(query, response, ttl=ttl, strategies=strategies)


async def cache_invalidate(query: str, strategies: dict = None) -> None:
    """Invalidate cached entries for a specific query.

    Removes the L1 exact-match entry and, for the pure-Redis strategy, the
    matching L2 pool entry. RedisVL L2 entries expire via TTL.

    Args:
        query: The query string whose cache entries should be invalidated.
        strategies: Optional strategy toggles for cache key partitioning.
    """
    try:
        generation = await get_cache_generation()
        client = await get_redis_client()
        key = _hash_query(query, strategies, generation)
        await client.delete(key)
        logger.debug("L1 cache invalidated for query hash %s", key[-12:])
        if _l2_strategy == "pure_redis":
            scope = _strategy_scope(strategies, generation)
            await client.delete(_l2_entry_key(scope, query))
    except Exception as exc:
        logger.warning("L1 cache invalidation failed: %s", exc)
