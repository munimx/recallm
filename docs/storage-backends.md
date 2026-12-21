# Storage backends

## `InMemoryStorage`

Use `InMemoryStorage` for development, tests, and single-process single-thread deployments where you want zero dependencies and very low overhead. Do not use it for multi-threaded apps, multi-process workers, or any workload that needs persistence across restarts. It runs numpy-vectorized brute-force cosine search in memory and does no network I/O.

Each namespace holds at most `max_entries_per_namespace` entries (default `10_000`); storing one more evicts the oldest. Pass `None` for no limit. Responses are stored as JSON copies, so the same values are accepted as with Redis and editing a returned response never changes the cache.

```python
from recallm import InMemoryStorage

storage = InMemoryStorage(max_entries_per_namespace=50_000)
```

## `ThreadSafeInMemoryStorage`

`ThreadSafeInMemoryStorage` is an RLock-protected drop-in replacement for `InMemoryStorage`. Use it when multiple threads or concurrent async tasks share the same cache instance — for example in FastAPI, Starlette, or any other framework that dispatches requests on a thread pool or an event loop with concurrent coroutines.

```python
from recallm import CacheConfig, SemanticCache, ThreadSafeInMemoryStorage

cache = SemanticCache(
    storage=ThreadSafeInMemoryStorage(),
    config=CacheConfig(threshold="balanced"),
)
```

Use `InMemoryStorage` for single-threaded scripts and tests where you want minimal overhead. Use `ThreadSafeInMemoryStorage` everywhere else that stays in-process.

## `RedisStorage`

For async-first apps, initialize `RedisStorage` with only an async Redis client and use wrapped async callables:

```python
import redis.asyncio as redis
from recallm import RedisStorage

async_client = redis.Redis(host="localhost", port=6379, decode_responses=False)
storage = RedisStorage(client=async_client)
```

If you need both sync and async call paths, provide `sync_client` too:

```python
import redis
import redis.asyncio as redis_async
from recallm import RedisStorage

async_client = redis_async.Redis(host="localhost", port=6379, decode_responses=False)
sync_client = redis.Redis(host="localhost", port=6379, decode_responses=False)
storage = RedisStorage(client=async_client, sync_client=sync_client)
```

Production settings worth setting on day one:

- **`prefix`**: every key starts with `llmsc:` by default. If several apps or environments share one Redis, give each its own, e.g. `RedisStorage(client, prefix="myapp:prod:")`, so `clear()` only deletes its own keys.
- **A TTL**: entries never expire unless you set `CacheConfig(default_ttl=...)`, so the cache grows forever. Set a TTL, or a Redis `maxmemory` with an eviction policy such as `allkeys-lru`.
- **`socket_timeout`** on the sync client: the sync path has no cache timeout of its own, so `redis.Redis(..., socket_timeout=0.2)` is what stops a slow Redis from blocking your request.

RedisStorage performs client-side cosine similarity: entries are indexed per namespace, embedding model and context (your `cache_context` plus the rest of the request), and a lookup fetches only the vectors in its own index to score them in Python. Lookup cost therefore grows with the number of entries that share one context, not with the whole namespace: about 2 ms with 5,000 entries spread over 500 contexts. A single context with many thousands of entries gets slow; split it with `cache_context` or namespaces. Tombstone cleanup is lazy: missing or expired entry IDs are pruned during searches, so `namespace_size()` can temporarily overcount. Cache hits also cost two round trips: one for candidate metadata scanning and one to fetch the winning entry payload.

## Implementing a custom backend

Implement the `StorageBackend` abstract methods:

- `store(entry: CacheEntry) -> None`
- `search(embedding, namespace, embedding_model_id, context_hash, threshold) -> SearchResult | None`
- `invalidate_namespace(namespace: str) -> int`
- `clear() -> None`
- `namespace_size(namespace: str) -> int`

Minimal SQLite-style stub:

```python
from llm_semantic_cache.storage.base import CacheEntry, SearchResult, StorageBackend

class SQLiteStorage(StorageBackend):
    def store(self, entry: CacheEntry) -> None:
        ...

    def search(self, embedding, namespace, embedding_model_id, context_hash, threshold) -> SearchResult | None:
        ...

    def invalidate_namespace(self, namespace: str) -> int:
        ...

    def clear(self) -> None:
        ...

    def namespace_size(self, namespace: str) -> int:
        ...
```

By default, async methods delegate to `asyncio.to_thread()` wrappers around sync methods. Override async methods when your backend has native async I/O so you avoid thread-pool overhead and keep behavior predictable under load.
