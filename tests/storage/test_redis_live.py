"""End-to-end tests against a real Redis server.

Skipped unless RECALLM_REDIS_URL is set, e.g.
    RECALLM_REDIS_URL=redis://localhost:6379/15 pytest tests/storage/test_redis_live.py
Each test uses its own key prefix and deletes only its own keys.
"""
from __future__ import annotations

import asyncio
import os
import time
import uuid
from typing import Any

import pytest

from llm_semantic_cache import CacheConfig, SemanticCache
from llm_semantic_cache.storage.redis import RedisStorage

URL = os.environ.get("RECALLM_REDIS_URL")
pytestmark = pytest.mark.skipif(not URL, reason="RECALLM_REDIS_URL not set")

MESSAGES = [{"role": "user", "content": "What is the capital of France?"}]


@pytest.fixture
async def storage():
    import redis
    import redis.asyncio as aredis

    async_client = aredis.Redis.from_url(URL)
    sync_client = redis.Redis.from_url(URL, socket_timeout=1)
    store = RedisStorage(async_client, sync_client, prefix=f"recallm-test:{uuid.uuid4()}:")
    yield store
    await store.aclear()
    await async_client.aclose()
    sync_client.close()


def make(storage: RedisStorage, fake_embedder: Any, **config: Any) -> SemanticCache:
    return SemanticCache(storage, CacheConfig(**config), embedder=fake_embedder)


def test_sync_miss_then_hit(storage: RedisStorage, fake_embedder: Any) -> None:
    calls = []
    wrapped = make(storage, fake_embedder).wrap(
        lambda **kw: calls.append(1) or {"answer": "Paris"}, mode="sync"
    )
    assert wrapped(messages=MESSAGES, cache_context={}) == {"answer": "Paris"}
    assert wrapped(messages=MESSAGES, cache_context={}) == {"answer": "Paris"}
    assert len(calls) == 1
    assert storage.namespace_size("default") == 1


async def test_async_miss_hit_and_coalescing(storage: RedisStorage, fake_embedder: Any) -> None:
    calls = 0

    async def create(**_: Any) -> dict[str, Any]:
        nonlocal calls
        calls += 1
        await asyncio.sleep(0.05)
        return {"answer": "Paris"}

    wrapped = make(storage, fake_embedder).wrap(create)
    first = await asyncio.gather(*(wrapped(messages=MESSAGES, cache_context={}) for _ in range(5)))
    again = await wrapped(messages=MESSAGES, cache_context={})
    assert calls == 1
    assert all(r == {"answer": "Paris"} for r in [*first, again])


async def test_ttl_expires_entries(storage: RedisStorage, fake_embedder: Any) -> None:
    calls = 0

    async def create(**_: Any) -> dict[str, Any]:
        nonlocal calls
        calls += 1
        return {"n": calls}

    wrapped = make(storage, fake_embedder, default_ttl=0.3).wrap(create)
    await wrapped(messages=MESSAGES, cache_context={})
    time.sleep(0.5)
    await wrapped(messages=MESSAGES, cache_context={})
    assert calls == 2


async def test_invalidate_and_prefix_isolation(storage: RedisStorage, fake_embedder: Any) -> None:
    import redis.asyncio as aredis

    other_client = aredis.Redis.from_url(URL)
    other = RedisStorage(other_client, prefix=f"recallm-test:{uuid.uuid4()}:")
    try:
        for s in (storage, other):
            await make(s, fake_embedder).wrap(lambda **_: _async({"ok": 1}), mode="async")(
                messages=MESSAGES, cache_context={}
            )
        assert await storage.ainvalidate_namespace("default") == 1
        await storage.aclear()
        assert await storage.anamespace_size("default") == 0
        assert await other.anamespace_size("default") == 1
    finally:
        await other.aclear()
        await other_client.aclose()


async def _async(value: Any) -> Any:
    return value
