"""Pydantic responses must come back as the same type on a cache hit."""
from __future__ import annotations

from typing import Any

import pytest
from pydantic import BaseModel

from llm_semantic_cache.cache import SemanticCache
from llm_semantic_cache.config import CacheConfig
from llm_semantic_cache.storage.memory import InMemoryStorage

MESSAGES = [{"role": "user", "content": "q"}]


class Resp(BaseModel):
    text: str


def make(fake_embedder: Any, storage: InMemoryStorage | None = None) -> SemanticCache:
    return SemanticCache(storage or InMemoryStorage(), CacheConfig(), embedder=fake_embedder)


def test_hit_returns_same_pydantic_type_as_miss(fake_embedder: Any) -> None:
    wrapped = make(fake_embedder).wrap(lambda **_: Resp(text="x"), mode="sync")
    miss = wrapped(messages=MESSAGES, cache_context={})
    hit = wrapped(messages=MESSAGES, cache_context={})
    assert isinstance(miss, Resp)
    assert hit == miss


def test_response_model_restores_type_in_new_process(fake_embedder: Any) -> None:
    storage = InMemoryStorage()
    make(fake_embedder, storage).wrap(lambda **_: Resp(text="x"), mode="sync")(
        messages=MESSAGES, cache_context={}
    )

    def never(**_: Any) -> Resp:
        raise AssertionError("should be a hit")

    # A fresh cache/wrapper has never seen a miss, so only response_model can tell the type.
    wrapped = make(fake_embedder, storage).wrap(never, mode="sync", response_model=Resp)
    assert wrapped(messages=MESSAGES, cache_context={}) == Resp(text="x")


@pytest.mark.asyncio
async def test_async_hit_returns_same_pydantic_type(fake_embedder: Any) -> None:
    async def create(**_: Any) -> Resp:
        return Resp(text="y")

    wrapped = make(fake_embedder).wrap(create)
    await wrapped(messages=MESSAGES, cache_context={})
    assert await wrapped(messages=MESSAGES, cache_context={}) == Resp(text="y")


def test_invalid_cached_payload_falls_back_to_llm(fake_embedder: Any) -> None:
    class Other(BaseModel):
        required: int

    storage = InMemoryStorage()
    make(fake_embedder, storage).wrap(lambda **_: Resp(text="x"), mode="sync")(
        messages=MESSAGES, cache_context={}
    )
    wrapped = make(fake_embedder, storage).wrap(
        lambda **_: Other(required=1), mode="sync", response_model=Other
    )
    assert wrapped(messages=MESSAGES, cache_context={}) == Other(required=1)
