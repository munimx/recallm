# Changelog

All notable changes to Recallm will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [0.4.0] — 2026-12-21

Upgrading from 0.3.x: the cache key changed again (prompt message fields and position, `extra_headers`, Pydantic `response_format` schemas), so existing entries stop matching. With Redis, call `invalidate_namespace()` or `clear()` after upgrading to free the space they use.

### Performance
- Redis lookups read only the entries that can match (same namespace, embedding model and context) instead of every entry in the namespace: 255 ms → 2 ms per lookup with 5,000 entries across 500 contexts. Before, a lookup at that size exceeded the default 200 ms `cache_timeout_seconds`, so the async path bypassed the cache on every request.

### Added
- User messages sent as OpenAI content parts (`[{"type": "text", "text": ...}]`) are now cached when every part is text; they share entries with the same plain-string prompt. Messages with image, audio or file parts still bypass the cache.
- The Redis backend is now tested against a real Redis server in CI (`tests/storage/test_redis_live.py`, enabled by `RECALLM_REDIS_URL`).
- Concurrent identical async requests are coalesced: while one is in flight, identical requests on the same event loop wait for its result instead of each calling the LLM. If that call fails, the waiting requests make their own call instead of receiving its error. Each caller gets its own copy of the response.

### Fixed
- More cases where one request could get another's answer: the prompt message's own fields (e.g. OpenAI `name`) and its position (an assistant prefill after it vs. an earlier assistant turn) were not part of the key; `extra_headers` (e.g. `anthropic-beta`) was ignored; and a Pydantic `response_format` class was keyed by its name, so editing its schema reused old answers. **Entries written before this change no longer match.**
- A coalesced follower could receive edits the leading caller made to its response after the call returned. The leader now publishes a copy taken before returning.
- The once-a-minute namespace size check (large-namespace warning, size gauge) was skipped for the first minute after the machine booted, because it compared `time.monotonic()` against 0. Common on fresh containers and CI runners.
- `InMemoryStorage` stored and returned the caller's response object itself, so editing a response after a miss or a hit changed what later hits returned. It now stores a JSON copy (rejecting non-JSON values, as `RedisStorage` does) and gives each hit its own copy.
- Three Grafana dashboard panels never showed data: Embedding Latency queried a metric name the code doesn't emit, and Namespace Entry Counts / Total Cache Entries queried a gauge that didn't exist. The dashboard now uses `semantic_cache_embedding_latency_seconds`, and a new `semantic_cache_namespace_size` gauge is emitted. A test checks every dashboard query against the emitted metrics.

### Documentation
- README: fixed the CI badge, added a "Going to production" checklist, and made all links absolute so they work on PyPI; the pyproject `Documentation` URL no longer 404s.
- Documented `wrap(response_model=...)`, `InMemoryStorage(max_entries_per_namespace=...)`, Anthropic SDK usage, and corrected the default model size (about 65 MB, not 20 MB).

### Changed
- Recallm no longer prints every cache hit and miss to stdout. Log events go to the standard-library logger `recallm` and are silent until the application configures logging (`logging.basicConfig(level=logging.INFO)`). Apps that configure structlog still get its processors applied.

## [0.3.0] — 2026-12-21

### Fixed
- **Wrong answers across models, prompts and conversations.** The cache key covered only the last user message and `cache_context`, so a request with a different `model`, system prompt, conversation history, `temperature`, `tools` or `response_format` could be served another request's answer. The key now includes every non-prompt message and every request parameter except transport-only ones (`timeout`, `extra_headers`, `extra_query`, `user`, `metadata`, `stream`, `stream_options`). **Entries written by 0.2.x no longer match.**
- Cache hits returned a plain `dict` when the wrapped function returns a Pydantic model (e.g. OpenAI's `ChatCompletion`). Hits now return the same type; pass `wrap(..., response_model=ChatCompletion)` so this also holds right after a restart.
- The async path blocked the event loop while embedding. Embedding now runs in a worker thread.
- `stats()` raised `RuntimeError` for a `RedisStorage` without `sync_client`.
- The async Redis search left a vanished entry in the namespace index (the sync path already removed it).
- `CacheConfig(threshold=1)` was rejected as an unknown profile.
- A multimodal last user message now bypasses the cache cleanly instead of logging an error.

### Added
- `RedisStorage(prefix=...)`, so apps sharing one Redis don't share keys or wipe each other on `clear()`.
- `InMemoryStorage(max_entries_per_namespace=10_000)`: evicts the oldest entry when full (also on `ThreadSafeInMemoryStorage`).
- `benchmarks/pairs.py` and a "Where semantic matching goes wrong" section in the benchmark docs.
- Python 3.13 support.

### Changed
- In-memory lookups are about 14× faster (2.3 ms instead of 32 ms at 5,000 entries).
- The hit-rate benchmark now uses the real default embedder.
- The `redis` extra no longer installs `fakeredis`.
- `cache_timeout_seconds` covers storage operations only, as the code always did; the docstring claimed it also covered embedding.

### Removed
- Unused internal modules and helpers: `models.ChatCompletionRequest`, `ChatCompletionResponse`, `Choice`, `UsageInfo`, `similarity.cosine_similarity`, `metrics.configure_logging`.

## [0.2.0] — 2026-03-10

### Added
- `SemanticCache.stats()` returns a `CacheStats` dataclass with `hits`, `misses`, `hit_rate`, `avg_similarity`, and `namespace_sizes` for development-time visibility into cache behaviour
- `ThreadSafeInMemoryStorage` — RLock-protected drop-in replacement for `InMemoryStorage`, safe for multi-threaded and async-framework use
- `recallm` top-level package: `pip install recallm` now maps directly to `from recallm import ...`, eliminating the install/import name mismatch

### Changed
- Default embedding model changed from `all-MiniLM-L6-v2` to `BAAI/bge-small-en-v1.5` for improved first-run reliability
- Default `cache_timeout_seconds` raised from `0.05` to `0.2` (200 ms) to reduce silent cold-start bypasses
- Cache timeout now emits a structlog `warning` (`cache.timeout_exceeded`) with `elapsed_ms`, `timeout_ms`, and `action=bypass` instead of a silent error

## [0.1.0] — 2026-03-06

### Added
- `SemanticCache.wrap()` with sync and async support
- `InMemoryStorage` — zero-dependency in-process backend
- `RedisStorage` — persistent backend with lazy tombstone cleanup
- `FastEmbedEmbedder` — ONNX-based, ~20MB default embedder
- `SentenceTransformerEmbedder` — optional torch-based embedder
- Three similarity threshold profiles: `strict` (0.97), `balanced` (0.92), `loose` (0.85)
- Namespace-based cache invalidation
- TTL support on cache entries
- Prometheus metrics: hits, misses, errors, embedding latency, similarity scores, stream bypass
- Structlog structured logging on all cache events with rich operational fields
- `stream=True` bypass with per-namespace counter
- Fail-open on all cache operation failures
- `CacheContext` type alias for type-checking convenience
- `SemanticCache.async_warmup()` for non-blocking model load in async frameworks
- Grafana dashboard (8 panels, `$namespace` variable)
- Benchmark suite with four realistic prompt distributions
