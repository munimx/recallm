"""RedisStorage — persistent cache backend using redis.asyncio."""
from __future__ import annotations

import hashlib
import json
import time
from typing import Any, cast

import numpy as np

from llm_semantic_cache.storage.base import CacheEntry, SearchResult, StorageBackend

_FILTER_FIELDS = (
    "id",
    "embedding",
    "embedding_model_id",
    "context_hash",
    "ttl",
    "created_at",
    "prompt_text",
    "namespace",
)


class RedisStorage(StorageBackend):
    """Redis-backed storage for SemanticCache.

    Uses native redis.asyncio for async operations and optional redis.Redis for
    sync operations.

    Scaling note: entries are indexed per (namespace, embedding model, context
    hash), and a lookup fetches only the vectors in its own index to score them
    in Python. Cost grows with the entries sharing one context, not with the
    whole namespace; keep any single context below a few thousand entries.

    Sync timeout: RedisStorage sync methods (store, search, clear, etc.) have no
    timeout protection — if Redis is unresponsive, they block indefinitely. Use
    the async a*() methods in production with SemanticCache.cache_timeout_seconds.
    """

    def __init__(self, client: Any, sync_client: Any = None, prefix: str = "llmsc:") -> None:
        """Initialize with async (redis.asyncio) and optional sync (redis.Redis) clients.

        Args:
            client: An async redis.asyncio client for async operations.
            sync_client: A synchronous redis.Redis client for sync operations.
                If None, sync methods (store, search, invalidate_namespace, clear,
                namespace_size) will raise RuntimeError. Use the async a*() methods
                in async frameworks (FastAPI, Starlette) instead.
            prefix: Prefix for every key this backend writes. Give each app or
                environment sharing one Redis its own prefix (e.g. "myapp:prod:")
                so that clear() only deletes its own keys. A prefix must not be
                the start of another app's prefix.
        """
        self._client = client
        self._sync_client = sync_client
        self._prefix = prefix

    def _entry_key(self, entry_id: str) -> str:
        return f"{self._prefix}entry:{entry_id}"

    def _ns_index_key(self, namespace: str) -> str:
        return f"{self._prefix}ns:{namespace}"

    def _ctx_index_key(self, namespace: str, embedding_model_id: str, context_hash: str) -> str:
        """Set of entry ids that one lookup can match."""
        digest = hashlib.sha256(
            json.dumps([namespace, embedding_model_id, context_hash]).encode()
        ).hexdigest()[:32]
        return f"{self._prefix}ctx:{digest}"

    def _ns_ctx_list_key(self, namespace: str) -> str:
        """Set of the context index keys in a namespace, for invalidation."""
        return f"{self._prefix}nsctx:{namespace}"

    def _queue_store(self, pipe: Any, entry: CacheEntry) -> None:
        key = self._entry_key(entry.id)
        ctx_key = self._ctx_index_key(entry.namespace, entry.embedding_model_id, entry.context_hash)
        pipe.hset(key, mapping=_serialize_entry(entry))
        pipe.sadd(self._ns_index_key(entry.namespace), entry.id)
        pipe.sadd(ctx_key, entry.id)
        pipe.sadd(self._ns_ctx_list_key(entry.namespace), ctx_key)
        if entry.ttl is not None:
            pipe.pexpire(key, max(1, int(entry.ttl * 1000)))

    def _require_sync_client(self) -> Any:
        """Return sync client or raise RuntimeError."""
        if self._sync_client is None:
            raise RuntimeError(
                "RedisStorage was initialized without a sync_client. "
                "Pass sync_client=redis.Redis(...) to use sync methods, "
                "or use the async a*() methods in async frameworks."
            )
        return self._sync_client

    def store(self, entry: CacheEntry) -> None:
        pipe = self._require_sync_client().pipeline()
        self._queue_store(pipe, entry)
        pipe.execute()

    def search(
        self,
        embedding: list[float],
        namespace: str,
        embedding_model_id: str,
        context_hash: str,
        threshold: float,
    ) -> SearchResult | None:
        sync_client = self._require_sync_client()
        ns_key = self._ns_index_key(namespace)
        ctx_key = self._ctx_index_key(namespace, embedding_model_id, context_hash)
        entry_ids = sync_client.smembers(ctx_key)
        if not entry_ids:
            return None

        decoded_ids = [
            raw_id.decode() if isinstance(raw_id, bytes) else raw_id for raw_id in entry_ids
        ]
        pipe = sync_client.pipeline()
        for entry_id in decoded_ids:
            pipe.hmget(self._entry_key(entry_id), *_FILTER_FIELDS)
        results = pipe.execute()

        candidate_ids, candidate_embeddings, dead_ids = _filter_candidates(
            decoded_ids, results, embedding_model_id, context_hash
        )
        if dead_ids:
            sync_client.srem(ns_key, *dead_ids)
            sync_client.srem(ctx_key, *dead_ids)
        if not candidate_ids:
            return None

        best_idx, best_score = _best_match(embedding, candidate_embeddings)
        if best_score < threshold:
            return SearchResult(entry=None, best_score=best_score)

        winner_id = candidate_ids[best_idx]
        winner_data = sync_client.hgetall(self._entry_key(winner_id))
        if not winner_data:
            sync_client.srem(ns_key, winner_id)
            sync_client.srem(ctx_key, winner_id)
            return SearchResult(entry=None, best_score=best_score)
        return SearchResult(entry=_deserialize_entry(winner_data), best_score=best_score)

    def invalidate_namespace(self, namespace: str) -> int:
        sync_client = self._require_sync_client()
        ns_key = self._ns_index_key(namespace)
        entry_ids = sync_client.smembers(ns_key)
        if not entry_ids:
            return 0

        entry_keys = [
            self._entry_key(eid.decode() if isinstance(eid, bytes) else eid) for eid in entry_ids
        ]
        ctx_keys = list(sync_client.smembers(self._ns_ctx_list_key(namespace)))
        pipe = sync_client.pipeline()
        for key in [*entry_keys, *ctx_keys]:
            pipe.delete(key)
        pipe.delete(ns_key, self._ns_ctx_list_key(namespace))
        pipe.execute()
        return len(entry_ids)

    def clear(self) -> None:
        """Delete all keys under this backend's prefix using SCAN to avoid blocking Redis.

        Uses scan_iter() to avoid blocking the Redis event loop, which KEYS
        would do for large keyspaces.
        """
        sync_client = self._require_sync_client()
        keys = list(sync_client.scan_iter(match=f"{self._prefix}*", count=100))
        if keys:
            sync_client.delete(*keys)

    def namespace_size(self, namespace: str) -> int:
        sync_client = self._require_sync_client()
        return cast(int, sync_client.scard(self._ns_index_key(namespace)))

    async def astore(self, entry: CacheEntry) -> None:
        """Store a cache entry in Redis."""
        pipe = self._client.pipeline()
        self._queue_store(pipe, entry)
        await pipe.execute()

    async def asearch(
        self,
        embedding: list[float],
        namespace: str,
        embedding_model_id: str,
        context_hash: str,
        threshold: float,
    ) -> SearchResult | None:
        """Search for best matching entry in Redis with lazy tombstone cleanup."""
        ns_key = self._ns_index_key(namespace)
        ctx_key = self._ctx_index_key(namespace, embedding_model_id, context_hash)
        entry_ids = await self._client.smembers(ctx_key)
        if not entry_ids:
            return None

        decoded_ids = [
            raw_id.decode() if isinstance(raw_id, bytes) else raw_id for raw_id in entry_ids
        ]
        pipe = self._client.pipeline()
        for entry_id in decoded_ids:
            pipe.hmget(self._entry_key(entry_id), *_FILTER_FIELDS)
        results = await pipe.execute()

        candidate_ids, candidate_embeddings, dead_ids = _filter_candidates(
            decoded_ids, results, embedding_model_id, context_hash
        )
        if dead_ids:
            await self._client.srem(ns_key, *dead_ids)
            await self._client.srem(ctx_key, *dead_ids)
        if not candidate_ids:
            return None

        best_idx, best_score = _best_match(embedding, candidate_embeddings)
        if best_score < threshold:
            return SearchResult(entry=None, best_score=best_score)

        winner_id = candidate_ids[best_idx]
        winner_data = await self._client.hgetall(self._entry_key(winner_id))
        if not winner_data:
            await self._client.srem(ns_key, winner_id)
            await self._client.srem(ctx_key, winner_id)
            return SearchResult(entry=None, best_score=best_score)
        return SearchResult(entry=_deserialize_entry(winner_data), best_score=best_score)

    async def ainvalidate_namespace(self, namespace: str) -> int:
        """Delete all entries in a namespace atomically via pipeline."""
        ns_key = self._ns_index_key(namespace)
        entry_ids = await self._client.smembers(ns_key)
        if not entry_ids:
            return 0

        entry_keys = [
            self._entry_key(eid.decode() if isinstance(eid, bytes) else eid)
            for eid in entry_ids
        ]

        ctx_keys = list(await self._client.smembers(self._ns_ctx_list_key(namespace)))
        pipe = self._client.pipeline()
        for key in [*entry_keys, *ctx_keys]:
            pipe.delete(key)
        pipe.delete(ns_key, self._ns_ctx_list_key(namespace))
        await pipe.execute()

        return len(entry_ids)

    async def aclear(self) -> None:
        """Delete all keys under this backend's prefix using SCAN to avoid blocking Redis.

        Uses SCAN iteration to avoid blocking the Redis event loop, which
        KEYS would do for large keyspaces.
        """
        cursor = 0
        while True:
            cursor, keys = await self._client.scan(cursor, match=f"{self._prefix}*", count=100)
            if keys:
                await self._client.delete(*keys)
            if cursor == 0:
                break

    async def anamespace_size(self, namespace: str) -> int:
        """Return the number of (potentially live) entries in a namespace."""
        return cast(int, await self._client.scard(self._ns_index_key(namespace)))


def _serialize_entry(entry: CacheEntry) -> dict[str, str]:
    return {
        "id": entry.id,
        "embedding": json.dumps(entry.embedding),
        "prompt_text": entry.prompt_text,
        "context_hash": entry.context_hash,
        "namespace": entry.namespace,
        "embedding_model_id": entry.embedding_model_id,
        "response": json.dumps(entry.response),
        "created_at": str(entry.created_at),
        "ttl": str(entry.ttl) if entry.ttl is not None else "",
    }


def _filter_candidates(
    entry_ids: list[str],
    rows: list[Any],
    embedding_model_id: str,
    context_hash: str,
) -> tuple[list[str], list[list[float]], list[str]]:
    """Split HMGET rows into live candidates and dead (expired or missing) ids."""
    candidate_ids: list[str] = []
    candidate_embeddings: list[list[float]] = []
    dead_ids: list[str] = []
    now = time.time()
    for entry_id, data in zip(entry_ids, rows, strict=False):
        if data is None or all(value is None for value in data):
            dead_ids.append(entry_id)
            continue
        row = dict(
            zip(
                _FILTER_FIELDS,
                [v.decode() if isinstance(v, bytes) else (v or "") for v in data],
                strict=False,
            )
        )
        if row["embedding_model_id"] != embedding_model_id or row["context_hash"] != context_hash:
            continue
        ttl = float(row["ttl"]) if row["ttl"] else None
        created_at = float(row["created_at"]) if row["created_at"] else None
        if ttl and created_at and (now - created_at) > ttl:
            dead_ids.append(entry_id)
            continue
        candidate_ids.append(entry_id)
        candidate_embeddings.append(json.loads(row["embedding"]))
    return candidate_ids, candidate_embeddings, dead_ids


def _best_match(query: list[float], embeddings: list[list[float]]) -> tuple[int, float]:
    """Index and score of the most similar vector (all vectors are unit length)."""
    scores = np.array(embeddings, dtype=np.float64) @ np.array(query, dtype=np.float64)
    best_idx = int(np.argmax(scores))
    return best_idx, float(scores[best_idx])


def _deserialize_entry(data: dict[bytes | str, bytes | str]) -> CacheEntry:
    """Deserialize a Redis hash into a CacheEntry."""

    def d(key: str) -> str:
        value = data.get(key) or data.get(key.encode(), b"")
        return value.decode() if isinstance(value, bytes) else value

    ttl_str = d("ttl")
    ttl = float(ttl_str) if ttl_str else None

    return CacheEntry(
        id=d("id"),
        embedding=json.loads(d("embedding")),
        prompt_text=d("prompt_text"),
        context_hash=d("context_hash"),
        namespace=d("namespace"),
        embedding_model_id=d("embedding_model_id"),
        response=json.loads(d("response")),
        created_at=float(d("created_at")),
        ttl=ttl,
    )
