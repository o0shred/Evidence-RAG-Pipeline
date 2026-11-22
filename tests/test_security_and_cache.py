"""Regression tests for the API access controls, cache layer, and worker health.

Everything here runs without Redis, Qdrant, or an LLM: external services are
replaced with small in-memory fakes.
"""

import asyncio
import fnmatch
import json
from types import SimpleNamespace
from typing import get_type_hints

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from backend import agent as backend_agent
from backend import cache as backend_cache
from backend import main as backend_main
from backend import query_expansion
from backend.models import CompareRequest, QueryStrategies
from data_pipeline import pipeline_health

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _settings(**overrides):
    values = {
        "api_key": "",
        "rate_limit_per_minute": 0,
        "request_timeout_seconds": 5.0,
        "qdrant_mode": "local",
        "max_generation_docs": 5,
        "cache_similarity_threshold": 0.92,
        "cache_ttl_static": 60,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


@pytest.fixture
def client(monkeypatch):
    """TestClient without the lifespan (no Redis/Qdrant/Guardrails startup)."""
    backend_main._rate_limit_windows.clear()
    backend_main._trace_log.clear()
    return TestClient(backend_main.app)


class FakeAsyncRedis:
    """Minimal async Redis stand-in covering what the cache layer uses."""

    def __init__(self):
        self.store = {}
        self.ttls = {}
        self.mget_calls = 0
        self.get_calls = 0

    async def ping(self):
        return True

    async def get(self, key):
        self.get_calls += 1
        return self.store.get(key)

    async def set(self, key, value, nx=False):
        if nx and key in self.store:
            return None
        self.store[key] = value
        return True

    async def setex(self, key, ttl, value):
        self.store[key] = value
        self.ttls[key] = ttl

    async def mget(self, keys):
        self.mget_calls += 1
        return [self.store.get(key) for key in keys]

    async def incr(self, key):
        self.store[key] = str(int(self.store.get(key, "0")) + 1)
        return int(self.store[key])

    async def delete(self, *keys):
        for key in keys:
            self.store.pop(key, None)

    async def scan_iter(self, match="*", count=100):
        for key in list(self.store):
            if fnmatch.fnmatch(key, match):
                yield key


@pytest.fixture
def pure_redis_cache(monkeypatch):
    """Cache module wired to a fake Redis with deterministic embeddings."""
    fake = FakeAsyncRedis()

    async def fake_client():
        return fake

    vectors = {
        "capital of france": [1.0, 0.0, 0.0],
        "what is the capital of france": [0.99, 0.05, 0.0],
        "how do volcanoes erupt": [0.0, 1.0, 0.0],
    }

    async def fake_embed(query):
        return vectors[backend_cache._normalize_query(query)]

    monkeypatch.setattr(backend_cache, "get_redis_client", fake_client)
    monkeypatch.setattr(backend_cache, "_embed_query", fake_embed)
    monkeypatch.setattr(backend_cache, "_l2_strategy", "pure_redis")
    monkeypatch.setattr(backend_cache, "get_settings", lambda: _settings())
    return fake


# ---------------------------------------------------------------------------
# API authentication
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("path", ["/api/traces", "/api/metrics", "/api/eval-results"])
def test_dashboard_data_endpoints_require_api_key_when_configured(client, monkeypatch, path):
    monkeypatch.setattr(backend_main, "get_settings", lambda: _settings(api_key="s3cret"))

    assert client.get(path).status_code == 401
    assert client.get(path, headers={"X-API-Key": "wrong"}).status_code == 401
    assert client.get(path, headers={"X-API-Key": "s3cret"}).status_code == 200


def test_endpoints_are_open_when_no_api_key_is_configured(client, monkeypatch):
    monkeypatch.setattr(backend_main, "get_settings", lambda: _settings())
    assert client.get("/api/traces").status_code == 200


def test_chat_rejects_missing_api_key_before_doing_any_work(client, monkeypatch):
    monkeypatch.setattr(backend_main, "get_settings", lambda: _settings(api_key="s3cret"))

    async def must_not_run(*args, **kwargs):
        raise AssertionError("cache lookup ran for an unauthenticated request")

    monkeypatch.setattr(backend_main, "cache_lookup", must_not_run)
    response = client.post("/chat", json={"query": "What is Paris?"})
    assert response.status_code == 401


# ---------------------------------------------------------------------------
# Rate limiting
# ---------------------------------------------------------------------------


def test_rate_limit_returns_429_after_the_per_minute_budget(client, monkeypatch):
    monkeypatch.setattr(backend_main, "get_settings", lambda: _settings(rate_limit_per_minute=2))

    async def cached(query, strategies=None):
        return {"answer": "cached", "sources": [], "metadata": {}}, "l1"

    monkeypatch.setattr(backend_main, "cache_lookup", cached)

    assert client.post("/chat", json={"query": "q"}).status_code == 200
    assert client.post("/chat", json={"query": "q"}).status_code == 200
    limited = client.post("/chat", json={"query": "q"})
    assert limited.status_code == 429
    assert limited.headers["Retry-After"] == "60"


def test_rate_limit_table_drops_idle_clients():
    """The per-client table must not grow without bound."""
    backend_main._rate_limit_windows.clear()
    now = 1000.0
    for i in range(50):
        backend_main._rate_limit_windows[f"10.0.0.{i}"] = backend_main.deque([now - 120])
    backend_main._rate_limit_windows["active"] = backend_main.deque([now - 1])

    backend_main._sweep_rate_limit_windows(now)

    assert list(backend_main._rate_limit_windows) == ["active"]
    backend_main._rate_limit_windows.clear()


# ---------------------------------------------------------------------------
# Information disclosure
# ---------------------------------------------------------------------------


def test_health_check_does_not_leak_exception_details(client, monkeypatch):
    secret_url = "redis://admin:hunter2@internal-redis.corp:6379"

    async def broken_redis():
        raise ConnectionError(f"Error connecting to {secret_url}")

    monkeypatch.setattr(backend_main, "get_redis_client", broken_redis)
    monkeypatch.setattr(backend_main, "get_langfuse_client", lambda: None)
    monkeypatch.setattr(backend_main, "get_settings", lambda: _settings())

    import backend.qdrant_client as qdrant_client

    def broken_qdrant():
        raise RuntimeError("cannot open /srv/secret/path")

    monkeypatch.setattr(qdrant_client, "get_sync_qdrant", broken_qdrant)

    body = client.get("/health").text
    assert "hunter2" not in body
    assert "internal-redis" not in body
    assert "/srv/secret" not in body
    assert "unreachable (ConnectionError)" in body


def test_compare_endpoint_does_not_leak_exception_details(client, monkeypatch):
    monkeypatch.setattr(backend_main, "get_settings", lambda: _settings())

    class ExplodingGraph:
        async def ainvoke(self, state, config=None):
            raise RuntimeError("401 from https://api.example/v1 key=sk-live-abc123")

    monkeypatch.setattr(backend_agent, "agent_app", ExplodingGraph())

    response = client.post(
        "/chat/compare",
        json={"query": "q", "configs": [{"name": "a"}, {"name": "b", "hyde": True}]},
    )
    assert response.status_code == 200
    assert "sk-live-abc123" not in response.text
    for result in response.json()["results"]:
        assert result["error"].startswith("An internal error occurred. Reference: ")


def test_compare_request_validates_config_shape():
    request = CompareRequest(query="q", configs=[{"name": "a", "hyde": True}, {"name": "b"}])
    assert request.configs[0].hyde is True
    assert request.configs[1].name == "b"

    with pytest.raises(ValidationError):
        CompareRequest(query="q", configs=[{"name": "a", "hyde": "not-a-bool"}, {"name": "b"}])
    with pytest.raises(ValidationError):
        CompareRequest(query="q", configs=[{"name": "x" * 500}, {"name": "b"}])
    with pytest.raises(ValidationError):
        CompareRequest(query="q", configs=[{"name": str(i)} for i in range(6)])


# ---------------------------------------------------------------------------
# Semantic cache
# ---------------------------------------------------------------------------


def test_best_cosine_match_picks_closest_and_skips_bad_vectors():
    index, score = backend_cache._best_cosine_match(
        [1.0, 0.0],
        [[0.0, 1.0], [0.9, 0.1], [1.0, 0.0, 0.0], [0.0, 0.0]],
    )
    assert index == 1
    assert score == pytest.approx(0.9939, abs=1e-3)

    assert backend_cache._best_cosine_match([1.0, 0.0], []) == (-1, 0.0)
    assert backend_cache._best_cosine_match([1.0, 0.0], [[1.0, 2.0, 3.0]]) == (-1, 0.0)


def test_pure_redis_l2_round_trip_is_scoped_and_batched(pure_redis_cache):
    fake = pure_redis_cache
    response = {"answer": "Paris [1].", "sources": [], "metadata": {}}

    async def scenario():
        await backend_cache.l2_set("Capital of France?", response, strategies={})
        fake.get_calls = 0

        hit = await backend_cache.l2_get("What is the capital of France?", strategies={})
        unrelated = await backend_cache.l2_get("How do volcanoes erupt?", strategies={})
        other_scope = await backend_cache.l2_get(
            "What is the capital of France?", strategies={"hyde": True}
        )

        await backend_cache.bump_cache_generation()
        after_bump = await backend_cache.l2_get("What is the capital of France?", strategies={})
        return hit, unrelated, other_scope, after_bump

    hit, unrelated, other_scope, after_bump = asyncio.run(scenario())

    assert hit == response
    assert unrelated is None
    assert other_scope is None, "entries must not leak across strategy configurations"
    assert after_bump is None, "a knowledge-base update must invalidate cached answers"

    pool_keys = [k for k in fake.store if k.startswith(backend_cache._L2_POOL_PREFIX)]
    assert len(pool_keys) == 1
    assert fake.ttls[pool_keys[0]] == 60, "pool entries must expire"
    assert fake.mget_calls >= 1
    # Only the generation counter is read with GET; pool entries use MGET.
    assert all(json.loads(fake.store[k])["scope"] for k in pool_keys)


def test_pure_redis_l2_pool_is_capped(pure_redis_cache, monkeypatch):
    fake = pure_redis_cache
    monkeypatch.setattr(backend_cache, "_L2_MAX_POOL_SIZE", 5)
    for i in range(30):
        fake.store[f"{backend_cache._L2_POOL_PREFIX}:old{i}"] = json.dumps(
            {"embedding": [0.0, 0.0, 1.0], "response": "{}", "scope": "other"}
        )

    asyncio.run(backend_cache.l2_set("Capital of France?", {"answer": "Paris"}, strategies={}))

    pool_keys = [k for k in fake.store if k.startswith(backend_cache._L2_POOL_PREFIX)]
    assert len(pool_keys) <= 5
    assert (
        backend_cache._l2_entry_key(backend_cache._strategy_scope({}, "0"), "Capital of France?")
        in pool_keys
    ), "the entry just written must survive eviction"


# ---------------------------------------------------------------------------
# Agent graph
# ---------------------------------------------------------------------------


def test_initial_state_covers_every_agent_state_field():
    state = backend_agent.build_initial_state("q", QueryStrategies())
    assert set(state) == set(get_type_hints(backend_agent.AgentState))


def test_llm_clients_are_reused_per_configuration(monkeypatch):
    settings = _settings(
        openrouter_model="test-model",
        openrouter_api_key="test-key",
        llm_base_url="http://127.0.0.1:1/v1",
    )
    monkeypatch.setattr(backend_agent, "get_settings", lambda: settings)
    backend_agent._get_llm.cache_clear()
    try:
        first = backend_agent._get_llm(temperature=0.0, max_tokens=20)
        assert backend_agent._get_llm(temperature=0.0, max_tokens=20) is first
        assert backend_agent._get_llm(temperature=0.0, max_tokens=100) is not first
    finally:
        backend_agent._get_llm.cache_clear()


def test_retrieve_searches_expanded_queries_concurrently_and_dedupes(monkeypatch):
    in_flight = 0
    peak = 0

    async def fake_search(query, article_titles=None):
        nonlocal in_flight, peak
        in_flight += 1
        peak = max(peak, in_flight)
        await asyncio.sleep(0.01)
        in_flight -= 1
        docs = [
            {"id": "shared", "score": 0.5, "content": "shared"},
            {"id": f"only-{query}", "score": 0.9 if query == "b" else 0.1, "content": query},
        ]
        return docs, {"retrieval_status": "ok"}

    monkeypatch.setattr(backend_agent, "hybrid_search", fake_search)
    monkeypatch.setattr(backend_agent, "get_settings", lambda: _settings())

    state = backend_agent.build_initial_state("a", QueryStrategies())
    state["expanded_queries"] = ["a", "b", "c"]
    result = asyncio.run(backend_agent.node_retrieve(state))

    assert peak == 3, "expanded queries should be searched concurrently"
    ids = [doc["id"] for doc in result["documents"]]
    assert ids.count("shared") == 1
    assert ids[0] == "only-b", "results must stay ordered by score"
    assert result["retrieval_status"] == "ok"


def test_retrieve_reports_unavailable_when_any_search_fails(monkeypatch):
    async def fake_search(query, article_titles=None):
        if query == "bad":
            return [], {"retrieval_status": "unavailable"}
        return [{"id": "x", "score": 1.0, "content": "x"}], {"retrieval_status": "ok"}

    monkeypatch.setattr(backend_agent, "hybrid_search", fake_search)
    monkeypatch.setattr(backend_agent, "get_settings", lambda: _settings())

    state = backend_agent.build_initial_state("ok", QueryStrategies())
    state["expanded_queries"] = ["ok", "bad"]
    assert asyncio.run(backend_agent.node_retrieve(state))["retrieval_status"] == "unavailable"


def test_query_expansion_runs_strategies_concurrently_in_stable_order(monkeypatch):
    started = []

    def make(name, delay, output):
        async def strategy(query, llm):
            started.append(name)
            await asyncio.sleep(delay)
            return output

        return strategy

    # multi_query finishes last but must still come first in the result.
    monkeypatch.setattr(query_expansion, "_generate_multi_queries", make("mq", 0.03, ["m1", "M1"]))
    monkeypatch.setattr(query_expansion, "_generate_hyde", make("hyde", 0.0, ["h1"]))
    monkeypatch.setattr(
        query_expansion, "_generate_decomposition", make("decomp", 0.0, ['{"name": "tool"}', "d1"])
    )
    monkeypatch.setattr(backend_agent, "_get_llm", lambda **kwargs: object())

    result = asyncio.run(
        query_expansion.expand_query(
            "original", QueryStrategies(multi_query=True, hyde=True, decomposition=True)
        )
    )

    assert started == ["mq", "hyde", "decomp"]
    # Case-insensitive duplicates and tool-call hallucinations are dropped.
    assert result == ["original", "m1", "h1", "d1"]


def test_query_expansion_makes_no_llm_calls_when_disabled(monkeypatch):
    def fail(**kwargs):
        raise AssertionError("LLM client requested with no strategies enabled")

    monkeypatch.setattr(backend_agent, "_get_llm", fail)
    assert asyncio.run(query_expansion.expand_query("q", QueryStrategies())) == ["q"]


# ---------------------------------------------------------------------------
# Worker health snapshots
# ---------------------------------------------------------------------------


def test_worker_health_snapshot_is_readable_from_another_process(tmp_path, monkeypatch):
    monkeypatch.setattr(pipeline_health, "_DLQ_DIR", str(tmp_path))

    assert pipeline_health.read_health_snapshot("wiki-updater")["status"] == "unknown"

    tracker = pipeline_health.PipelineHealthTracker(name="wiki-updater")
    tracker.record_success(event_id="Paris")
    tracker.add_to_dlq(event={"title": "Lyon"}, error_msg="timeout")
    tracker.flush()

    # A second tracker (what the API process would previously have created)
    # must not be needed to observe the worker's state.
    snapshot = pipeline_health.read_health_snapshot("wiki-updater")
    assert snapshot["worker"] == "wiki-updater"
    assert snapshot["events_processed"] == 1
    assert snapshot["events_failed"] == 1
    assert snapshot["dlq_size"] == 1
    assert snapshot["snapshot_age_seconds"] >= 0


def test_health_snapshot_writes_are_throttled(tmp_path, monkeypatch):
    monkeypatch.setattr(pipeline_health, "_DLQ_DIR", str(tmp_path))
    tracker = pipeline_health.PipelineHealthTracker(name="reconciler")

    tracker.save_snapshot(force=True)
    for _ in range(100):
        tracker.record_success()

    # Still the forced snapshot: 100 rapid events did not cause 100 writes.
    assert pipeline_health.read_health_snapshot("reconciler")["events_processed"] == 0
    tracker.flush()
    assert pipeline_health.read_health_snapshot("reconciler")["events_processed"] == 100


def test_pipeline_health_endpoint_reads_worker_snapshots(client, tmp_path, monkeypatch):
    monkeypatch.setattr(pipeline_health, "_DLQ_DIR", str(tmp_path))
    monkeypatch.setattr(backend_main, "get_settings", lambda: _settings())

    assert client.get("/api/pipeline-health").json()["status"] == "unknown"

    tracker = pipeline_health.PipelineHealthTracker(name="wiki-updater")
    for _ in range(10):
        tracker.record_failure(error="boom")
    tracker.flush()

    body = client.get("/api/pipeline-health").json()
    assert body["status"] == "degraded"
    assert {w["worker"] for w in body["workers"]} == {"wiki-updater", "reconciler"}


# ---------------------------------------------------------------------------
# Langfuse integration
# ---------------------------------------------------------------------------


def test_langfuse_is_fully_inert_without_credentials(monkeypatch):
    """No tracing config and no @observe export when keys are not set."""
    from backend import llmops

    monkeypatch.setattr(llmops, "_langfuse_configured", lambda: False)
    monkeypatch.setattr(llmops, "get_guardrails", lambda: None)

    def must_not_trace(**kwargs):
        raise AssertionError("@observe was applied without Langfuse credentials")

    monkeypatch.setattr(llmops, "observe", must_not_trace)

    assert llmops.get_langfuse_run_config("wikimind_query", session_id="s") == {}
    assert asyncio.run(llmops.safe_generate(query="q", context="c")) is None


def test_langfuse_run_config_uses_supported_handler_arguments(monkeypatch):
    """The v3+ handler takes only public_key; trace attributes go in metadata."""
    from backend import llmops

    created = {}

    class FakeHandler:
        def __init__(self, *, public_key=None, trace_context=None):
            created["public_key"] = public_key

    monkeypatch.setattr(llmops, "_langfuse_configured", lambda: True)
    monkeypatch.setattr(llmops, "get_langfuse_client", lambda: object())
    monkeypatch.setattr(llmops, "LangfuseCallbackHandler", FakeHandler)

    config = llmops.get_langfuse_run_config("compare_a", session_id="s1", metadata={"k": "v"})

    assert isinstance(config["callbacks"][0], FakeHandler)
    assert config["run_name"] == "compare_a"
    assert config["metadata"] == {
        "k": "v",
        "langfuse_trace_name": "compare_a",
        "langfuse_session_id": "s1",
    }
