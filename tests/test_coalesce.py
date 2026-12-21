"""Concurrent identical async requests should make one LLM call, not N."""
from __future__ import annotations

import asyncio
from typing import Any

import pytest

from llm_semantic_cache.cache import SemanticCache
from llm_semantic_cache.config import CacheConfig
from llm_semantic_cache.storage.memory import InMemoryStorage

MESSAGES = [{"role": "user", "content": "What is Python?"}]


def make(fake_embedder: Any) -> SemanticCache:
    return SemanticCache(InMemoryStorage(), CacheConfig(), embedder=fake_embedder)


@pytest.mark.asyncio
async def test_concurrent_identical_misses_call_llm_once(fake_embedder: Any) -> None:
    calls = 0

    async def create(**_: Any) -> dict[str, Any]:
        nonlocal calls
        calls += 1
        await asyncio.sleep(0.05)
        return {"answer": [1, 2]}

    wrapped = make(fake_embedder).wrap(create)
    results = await asyncio.gather(
        *(wrapped(messages=MESSAGES, cache_context={}) for _ in range(5))
    )

    assert calls == 1
    assert all(r == {"answer": [1, 2]} for r in results)
    assert len({id(r) for r in results}) == 5  # callers don't share one mutable object


@pytest.mark.asyncio
async def test_different_requests_are_not_coalesced(fake_embedder: Any) -> None:
    calls = 0

    async def create(**_: Any) -> dict[str, Any]:
        nonlocal calls
        calls += 1
        await asyncio.sleep(0.05)
        return {"ok": 1}

    wrapped = make(fake_embedder).wrap(create)
    await asyncio.gather(
        wrapped(messages=MESSAGES, cache_context={"user": "a"}),
        wrapped(messages=MESSAGES, cache_context={"user": "b"}),
    )
    assert calls == 2


@pytest.mark.asyncio
async def test_followers_call_llm_themselves_when_leader_fails(fake_embedder: Any) -> None:
    calls = 0

    async def create(**_: Any) -> dict[str, Any]:
        nonlocal calls
        calls += 1
        await asyncio.sleep(0.05)
        if calls == 1:
            raise RuntimeError("rate limited")
        return {"ok": calls}

    wrapped = make(fake_embedder).wrap(create)
    results = await asyncio.gather(
        *(wrapped(messages=MESSAGES, cache_context={}) for _ in range(3)),
        return_exceptions=True,
    )

    # Which caller leads depends on scheduling: exactly one sees the error.
    assert sum(isinstance(r, RuntimeError) for r in results) == 1
    assert sum(isinstance(r, dict) for r in results) == 2


@pytest.mark.asyncio
async def test_uncopyable_response_falls_back_to_own_call(fake_embedder: Any) -> None:
    import threading

    calls = 0

    async def create(**_: Any) -> dict[str, Any]:
        nonlocal calls
        calls += 1
        await asyncio.sleep(0.05)
        return {"lock": threading.Lock()}  # deepcopy raises TypeError

    wrapped = make(fake_embedder).wrap(create)
    results = await asyncio.gather(
        *(wrapped(messages=MESSAGES, cache_context={}) for _ in range(3))
    )
    assert all("lock" in r for r in results)
    assert calls == 3


@pytest.mark.asyncio
async def test_followers_do_not_see_leaders_later_edits(fake_embedder: Any) -> None:
    async def create(**_: Any) -> dict[str, Any]:
        await asyncio.sleep(0.05)
        return {"text": "original"}

    wrapped = make(fake_embedder).wrap(create)

    async def leader() -> dict[str, Any]:
        r = await wrapped(messages=MESSAGES, cache_context={})
        r["text"] = "LEADER-PRIVATE-EDIT"  # runs before followers wake up
        return r

    async def follower() -> dict[str, Any]:
        await asyncio.sleep(0.01)
        return await wrapped(messages=MESSAGES, cache_context={})

    _, got = await asyncio.gather(leader(), follower())
    assert got == {"text": "original"}
