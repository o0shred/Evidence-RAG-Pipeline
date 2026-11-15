# WikiMind audit report

Date: 2026-11-15. Scope: the whole repository at commit `087c227`
(backend, data pipeline, evaluation, frontend, dashboard, Docker, CI,
dependencies).

Every finding below is marked **verified** (reproduced or measured) or
**suspected** (read from the code, not reproduced). Nothing here claims the
project is free of other defects.

## Summary

| Area | Result |
| --- | --- |
| Dependency advisories (pip-audit, locked runtime set) | 148 in 15 packages → 42 in 1 package (pillow, blocked upstream) |
| Unit tests | 8 → 32, all passing; none need running services |
| Uncached query, no strategies (stub LLM, 150 ms/call) | 1073 ms → 924 ms |
| Uncached query, all four expansion strategies | 3157 ms → 2004 ms |
| Semantic cache lookup, 500-entry pure-Redis pool | 160 ms → 94 ms |
| Semantic cache lookup, RedisVL (previously never active) | ~7 ms |
| Import `backend.main` + `backend.agent` | 3.8 s / 329 MB → 2.8 s / 219 MB |
| Frontend image | 2.37 GB → 706 MB |
| Backend image | 2.37 GB → 1.37 GB (now including the spaCy model) |
| Docker build context | ~870 MB (incl. `.venv`, `.git`, `.env`) → ~1 MB |

## How it was checked

- **Baseline.** `pytest` (8 passed), `ruff check` (clean), `compileall`,
  `node --check` on the dashboard. `ruff format --check` failed only on an
  untracked personal notes file, not on project code.
- **Unit tests.** 32 tests, run after every stage.
- **End to end.** The real FastAPI app was run against an embedded Qdrant
  index seeded through `data_pipeline.ingest.process_batch`, a throwaway
  Redis Stack container, and a deterministic OpenAI-compatible stub LLM.
  Exercised: 401 without key, 422 on bad input, SSE cache miss, L1 hit, L2
  semantic hit, all four expansion strategies, abstention, `/chat/compare`,
  `/api/metrics`, `/api/traces`, `/api/eval-results`, `/api/pipeline-health`,
  `/dashboard`.
- **Live sync.** `process_event` and the reconciler's revision check were run
  against the live MediaWiki API with a scratch index: edit ingest, drift
  detection, delete event, missing-article failure.
- **Cache.** Both L2 strategies were run against Redis Stack.
- **Before/after timings.** The original commit was checked out in a separate
  worktree and run under identical conditions (same index, same stub LLM,
  semantic cache hits disabled, median of 6 requests, 3 runs each).
- **Images.** The frontend and backend images were built; the frontend
  container was started and the Streamlit app executed inside it.

## Findings

### Security

| # | Severity | Finding | Status |
| --- | --- | --- | --- |
| S1 | High | `/api/metrics`, `/api/traces`, `/api/eval-results`, `/api/pipeline-health` had no authentication even with `API_KEY` set. They return every user query and generated answer. **Verified.** | Fixed |
| S2 | High | 148 published advisories in 15 locked packages (aiohttp 14, gitpython 39, pillow 67, filelock 9, others). **Verified** with pip-audit. | Fixed except pillow (42 remain; 13.0.0 is excluded by `fastembed` and `streamlit` upper bounds) |
| S3 | Medium | With Langfuse unconfigured, `@observe` on `safe_generate` still created a default client and tried to export each generation (query and retrieved context in the payload) to `cloud.langfuse.com`, failing with 401. **Verified:** 16 failed exports in the baseline run, 0 after. | Fixed |
| S4 | Medium | `/chat/compare` returned raw exception text; unauthenticated `/health` returned raw connection errors. Both can carry internal hostnames or credentials embedded in URLs. **Verified** by test. | Fixed |
| S5 | Medium | docker-compose published Qdrant (6333/6334), Redis (6379) and Langfuse (3000) on all interfaces. Qdrant and Redis have no authentication in this setup. **Verified** from the compose file and the running containers. | Fixed (loopback only) |
| S6 | Medium | Langfuse `NEXTAUTH_SECRET`, `SALT`, admin password and project keys were hard-coded in docker-compose. **Verified.** | Mitigated: overridable from `.env`; the defaults remain for development and must be changed for any shared deployment |
| S7 | Low | API key compared with `!=` (timing side channel). **Verified** in code. | Fixed |
| S8 | Low | Rate limiter kept a deque per client IP forever (unbounded memory under many source addresses). **Verified** in code and by test. | Fixed |
| S9 | Low | `/chat/compare` accepted untyped dicts for configs. | Fixed (typed, length-limited) |
| S10 | Low | No `.dockerignore`: `.env`, `.git` and `.venv` were sent to the Docker daemon on every build. They were not copied into images. **Verified.** | Fixed |
| S11 | Low | Runtime images contained gcc/g++. | Fixed (builder stage only) |
| S12 | Low | `mock_llm_server.py` bound to `0.0.0.0`. | Fixed |
| S13 | Low | MD5 used for cache entry keys. Not security-relevant, but flagged by scanners. MD5 is still used for deterministic Qdrant point IDs; changing that would orphan every stored point. | Cache keys fixed; point IDs left as is |
| S14 | Info | `/metrics` (Prometheus) is unauthenticated. | Open: documented; keep it off the public network |
| S15 | Info | Dashboard loads Chart.js and Lucide from public CDNs without Subresource Integrity hashes. Versions are pinned. | Open |
| S16 | Info | `download_llama.py` downloads and extracts executables from the latest GitHub release with no checksum. Windows-only helper, run manually. | Open |

No secrets were found in tracked files or in git history for `.env` (it is
ignored and was never committed). The local `.env` contains live provider
keys; nothing indicates they were exposed, so no rotation is required on
account of this audit.

### Correctness

| # | Severity | Finding | Status |
| --- | --- | --- | --- |
| C1 | High | RedisVL semantic cache never initialized: its default vectorizer requires `sentence-transformers`, which is not installed. Every deployment silently used the brute-force fallback. **Verified.** | Fixed |
| C2 | High | RedisVL entries never expired (TTL was stored as metadata), and a new RediSearch index was created per strategy/generation scope and never dropped. Reachable only once C1 is fixed. **Verified** in code; the fixed behaviour is verified against Redis Stack. | Fixed |
| C3 | Medium | Langfuse callback handler was built with arguments the pinned SDK (4.10) does not accept, so LangGraph tracing never attached when Langfuse was configured. **Verified** against the SDK signature. | Fixed; not verified against a live Langfuse project |
| C4 | Medium | `push_eval_scores` called `client.trace()`, which does not exist in the pinned SDK. **Verified.** | Fixed; not verified against a live Langfuse project |
| C5 | Medium | `/api/pipeline-health` imported the worker modules into the API process and reported new, always-healthy trackers rather than the real workers. **Verified.** | Fixed (heartbeat snapshots in `data/`) |
| C6 | Medium | Updater and reconciler containers had no volume, so the "persistent" DLQ was lost on container recreation. **Verified** from the compose file. | Fixed |
| C7 | Medium | `uv.lock` did not match `pyproject.toml` (the `dev` extra was missing), so `uv sync` removed pytest and ruff. **Verified.** | Fixed; CI now checks |
| C8 | Low | A/B page treated cache-hit JSON responses as an SSE stream and showed an empty result. **Verified** in code. | Fixed |
| C9 | Low | Frontend sent no API key, so it broke as soon as `API_KEY` was set; the main chat request had no timeout. | Fixed |
| C10 | Low | Background cache writes were unreferenced tasks (may be garbage-collected before finishing). | Fixed |
| C11 | Low | Reconciler passed an int timeout to aiohttp (deprecated). | Fixed |
| C12 | Low | Frontend image did not contain `evaluation/results`, so the Eval Results page was empty in Docker. | Fixed |
| C13 | Medium | Every processed live edit advances the cache generation. While the updater runs (several edits per second on English Wikipedia) the answer cache is invalidated continuously. **Suspected** from the code path; not measured under a live stream. | Open: needs a design decision (per-article invalidation, or debounced bumps) |
| C14 | Low | Query embeddings use `embed()`; FastEmbed exposes `query_embed()` for BM25 and BGE models, which may rank better. Changing it alters retrieval results. **Suspected.** | Open: needs an evaluation run |
| C15 | Low | Backend image does not include the spaCy `en_core_web_sm` model, so the `knowledge_graph` strategy silently does nothing in Docker. | Fixed (checksum-pinned wheel); NER verified inside the container |
| C16 | Low | A worker that has stopped still shows its last snapshot. `snapshot_age_seconds` is reported so a consumer can detect it; the API does not mark it stale itself. | Open |

### Performance

| # | Finding | Status |
| --- | --- | --- |
| P1 | A new `ChatOpenAI` client (and HTTP connection pool) was created for every LLM call. | Fixed (cached per configuration) |
| P2 | Query-expansion strategies and the per-query searches ran sequentially. | Fixed (concurrent) |
| P3 | The reranker and one embedding call ran on the event loop inside async handlers, blocking all other requests. | Fixed |
| P4 | The same query was embedded up to four times per request, and the cache loaded a second copy of the embedding model. | Fixed |
| P5 | The API server imported the batch-ingestion module (and `datasets`, pandas) to reach the embedding models. | Fixed |
| P6 | Pure-Redis cache lookup issued one `GET` per pool entry and scored in a Python loop. | Fixed |
| P7 | `/api/eval-results` parsed every result file, then returned ten. | Fixed |

### Size

| # | Finding | Status |
| --- | --- | --- |
| Z1 | `chown -R` after copying the virtualenv duplicated it in a second layer (713 MB twice in the old backend image). **Verified** with `docker history`. | Fixed |
| Z2 | Frontend image installed the entire backend dependency set. | Fixed (`frontend` dependency group) |
| Z3 | Unused dependencies: `langchain-community`, `rank_bm25`, `tavily` and `eval` extras. | Removed |
| Z4 | No `.dockerignore`. | Fixed |

### Maintainability

- The initial graph state was written out three times (two endpoints and the
  evaluation harness). Now one `build_initial_state()`.
- Removed dead code with no remaining references: Tavily `web_snippets`
  state and fallback, `extract_title_from_wikipedia_url`, the unused
  `ChatResponse` / `RetrievalMetadata` / `SourceDocument` models, and the
  Tavily and `CACHE_TTL_DYNAMIC` settings.
- `langchain` looked unused (no project import) but is imported by
  `langfuse.langchain` at load time. Removing it broke test collection, so it
  was restored with a comment.

## Behaviour changes to be aware of

- With `API_KEY` set, `/api/*` now returns 401 without the key. The dashboard
  prompts for it; other consumers must send `X-API-Key`.
- Qdrant, Redis and Langfuse are reachable from the Docker host only, not
  from other machines.
- Error responses from `/chat/compare` and `/health` no longer contain
  exception text.
- When Redis Stack is available the semantic cache now uses RedisVL (index
  `wikimind_l2_cache`). Old `wikimind_l2_cache_*` indexes and old L2 pool
  keys are not read; they can be dropped or left to expire.
- `TAVILY_*` and `CACHE_TTL_DYNAMIC` settings are gone. Leaving them in an
  existing `.env` is harmless.
- `/api/pipeline-health` reports `unknown` for a worker that has never
  written a heartbeat.

## Not verified

- Tracing and score upload against a real Langfuse project (no test project
  was available; the user's live keys were not used).
- A real LLM provider. All pipeline runs used a stub.
- The knowledge-graph strategy end to end. Entity extraction was verified
  in the backend container; graph traversal needs a graph built by
  `data_pipeline.graph_builder`, which was not run.
- `data_pipeline.verify_pipeline` and the evaluation harness, because they
  target the populated production index.
- The full `docker compose up` stack, and the updater image.
- Windows GPU ingestion. The CUDA DLL setup moved from `ingest.py` to
  `backend/embeddings.py` unchanged, but could only be exercised on Linux/CPU.
- Behaviour under a sustained live edit stream.

## Follow-up

1. Decide how cache invalidation should work under live sync (C13).
2. Raise pillow to 13.x once `fastembed` and `streamlit` allow it (S2).
3. Set real values for the Langfuse compose secrets before any shared
   deployment (S6), and put `/metrics` behind the network boundary (S14).
4. Run the NQ/TriviaQA harness to compare `embed()` and `query_embed()` (C14).
5. Add SRI hashes for the dashboard's CDN scripts, or vendor them (S15).
