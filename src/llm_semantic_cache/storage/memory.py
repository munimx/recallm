"""InMemoryStorage — dict-based storage with numpy-vectorized similarity search."""
from __future__ import annotations

import copy
import dataclasses
import json
import threading

import numpy as np

from llm_semantic_cache.storage.base import CacheEntry, SearchResult, StorageBackend


class InMemoryStorage(StorageBackend):
    """Zero-dependency in-memory storage for SemanticCache.

    IMPORTANT: Not safe for concurrent use from multiple threads.
    Concurrent writes from different threads can silently lose entries
    due to a read-modify-write race in search(): thread A reads the
    namespace list, thread B appends to it, then thread A overwrites
    with its live-only list, losing thread B's entry.

    This is by design — InMemoryStorage is the development and testing
    backend. No locking is added because the overhead is inappropriate
    for a zero-dependency dev backend.

    For multi-threaded or multi-process production deployments, use
    RedisStorage. For single-threaded async frameworks (FastAPI, etc.),
    InMemoryStorage is safe — async tasks are cooperative and do not
    race at the Python level.
    """

    def __init__(self, max_entries_per_namespace: int | None = 10_000) -> None:
        """Args:
        max_entries_per_namespace: When a namespace is full, storing a new
            entry evicts its oldest one. None means unbounded (memory then
            only shrinks through TTL expiry or invalidation).
        """
        # namespace -> list of CacheEntry, oldest first
        self._store: dict[str, list[CacheEntry]] = {}
        # entry id -> embedding as a float32 array, so search doesn't convert lists
        self._vectors: dict[str, np.ndarray] = {}
        self._max_entries = max_entries_per_namespace

    def store(self, entry: CacheEntry) -> None:
        """Store a cache entry, evicting the namespace's oldest entry when full."""
        # JSON round trip: detach from the caller's object and accept exactly
        # what RedisStorage accepts (TypeError for non-JSON values).
        entry = dataclasses.replace(entry, response=json.loads(json.dumps(entry.response)))
        entries = self._store.setdefault(entry.namespace, [])
        entries.append(entry)
        self._vectors[entry.id] = np.asarray(entry.embedding, dtype=np.float32)
        if self._max_entries is not None:
            while len(entries) > self._max_entries:
                self._vectors.pop(entries.pop(0).id, None)

    def search(
        self,
        embedding: list[float],
        namespace: str,
        embedding_model_id: str,
        context_hash: str,
        threshold: float,
    ) -> SearchResult | None:
        """Find the best matching entry using numpy-vectorized cosine similarity.

        Filters candidates by namespace, embedding_model_id, context_hash,
        and non-expiry. Expired entries are evicted from the store during search.
        Uses a single matrix dot product for all similarity computations.
        Assumes embeddings are L2-normalized unit vectors.
        """
        all_entries = self._store.get(namespace, [])
        if not all_entries:
            return None

        # Separate live from expired; write back only live entries (eviction).
        live: list[CacheEntry] = []
        expired: list[CacheEntry] = []
        for entry in all_entries:
            if entry.is_expired():
                expired.append(entry)
            else:
                live.append(entry)

        if expired:
            self._store[namespace] = live
            for entry in expired:
                self._vectors.pop(entry.id, None)

        # Filter by model_id and context_hash.
        candidates = [
            e
            for e in live
            if e.embedding_model_id == embedding_model_id and e.context_hash == context_hash
        ]
        if not candidates:
            return None

        # Vectorized cosine similarity: all embeddings are already L2-normalized,
        # so dot product equals cosine similarity.
        query = np.asarray(embedding, dtype=np.float32)
        matrix = np.stack([self._vectors[e.id] for e in candidates])
        scores = matrix @ query  # shape: (n_candidates,)

        best_idx = int(np.argmax(scores))
        best_score = float(scores[best_idx])
        if best_score >= threshold:
            # Each hit gets its own copy, so a caller editing it can't change the cache.
            best = candidates[best_idx]
            hit = dataclasses.replace(best, response=copy.deepcopy(best.response))
            return SearchResult(entry=hit, best_score=best_score)
        return SearchResult(entry=None, best_score=best_score)

    def invalidate_namespace(self, namespace: str) -> int:
        """Delete all entries in a namespace. Returns count of deleted entries."""
        entries = self._store.pop(namespace, [])
        for entry in entries:
            self._vectors.pop(entry.id, None)
        return len(entries)

    def clear(self) -> None:
        """Delete all entries in all namespaces."""
        self._store.clear()
        self._vectors.clear()

    def namespace_size(self, namespace: str) -> int:
        """Return the count of live (non-expired) entries in a namespace."""
        return sum(1 for e in self._store.get(namespace, []) if not e.is_expired())

    # Async overrides — call sync methods directly without thread pool.
    # InMemoryStorage operations are instant dict/list operations;
    # running them through asyncio.to_thread() adds unnecessary overhead.

    async def astore(self, entry: CacheEntry) -> None:
        self.store(entry)

    async def asearch(
        self,
        embedding: list[float],
        namespace: str,
        embedding_model_id: str,
        context_hash: str,
        threshold: float,
    ) -> SearchResult | None:
        return self.search(embedding, namespace, embedding_model_id, context_hash, threshold)

    async def ainvalidate_namespace(self, namespace: str) -> int:
        return self.invalidate_namespace(namespace)

    async def aclear(self) -> None:
        self.clear()

    async def anamespace_size(self, namespace: str) -> int:
        return self.namespace_size(namespace)


class ThreadSafeInMemoryStorage(InMemoryStorage):
    """Thread-safe variant of InMemoryStorage for concurrent access.

    Uses an RLock to protect all reads and writes. Safe for use in
    multi-threaded applications (FastAPI with multiple workers, background
    threads, concurrent test suites).

    Async methods run through asyncio.to_thread() so the lock is acquired
    inside the thread pool, not on the event loop thread.

    When to use which:
    - InMemoryStorage: single-threaded scripts, synchronous test suites.
    - ThreadSafeInMemoryStorage: anything that calls the cache from more than
      one thread (threaded web servers, background workers). A single-threaded
      asyncio app is fine with InMemoryStorage.
    """

    def __init__(self, max_entries_per_namespace: int | None = 10_000) -> None:
        super().__init__(max_entries_per_namespace)
        self._lock = threading.RLock()

    def store(self, entry: CacheEntry) -> None:
        with self._lock:
            super().store(entry)

    def search(
        self,
        embedding: list[float],
        namespace: str,
        embedding_model_id: str,
        context_hash: str,
        threshold: float,
    ) -> SearchResult | None:
        with self._lock:
            return super().search(embedding, namespace, embedding_model_id, context_hash, threshold)

    def invalidate_namespace(self, namespace: str) -> int:
        with self._lock:
            return super().invalidate_namespace(namespace)

    def clear(self) -> None:
        with self._lock:
            super().clear()

    def namespace_size(self, namespace: str) -> int:
        with self._lock:
            return super().namespace_size(namespace)

    # Async methods delegate to asyncio.to_thread (not InMemoryStorage's direct-call
    # shortcuts) so the lock is acquired inside a worker thread, not the event loop.

    async def astore(self, entry: CacheEntry) -> None:
        import asyncio
        await asyncio.to_thread(self.store, entry)

    async def asearch(
        self,
        embedding: list[float],
        namespace: str,
        embedding_model_id: str,
        context_hash: str,
        threshold: float,
    ) -> SearchResult | None:
        import asyncio
        return await asyncio.to_thread(
            self.search, embedding, namespace, embedding_model_id, context_hash, threshold
        )

    async def ainvalidate_namespace(self, namespace: str) -> int:
        import asyncio
        return await asyncio.to_thread(self.invalidate_namespace, namespace)

    async def aclear(self) -> None:
        import asyncio
        await asyncio.to_thread(self.clear)

    async def anamespace_size(self, namespace: str) -> int:
        import asyncio
        return await asyncio.to_thread(self.namespace_size, namespace)
