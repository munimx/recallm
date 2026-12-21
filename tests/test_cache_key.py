"""The cache key must cover everything that changes the answer, not only the prompt."""
from __future__ import annotations

from typing import Any

import pytest

from llm_semantic_cache.cache import SemanticCache
from llm_semantic_cache.config import CacheConfig
from llm_semantic_cache.storage.memory import InMemoryStorage

USER = {"role": "user", "content": "hi there"}


def run_twice(fake_embedder: Any, first: dict[str, Any], second: dict[str, Any]) -> int:
    """Call the wrapped fn with two requests; return how many times the LLM ran."""
    cache = SemanticCache(InMemoryStorage(), CacheConfig(), embedder=fake_embedder)
    calls = []

    def create(**kwargs: Any) -> dict[str, Any]:
        calls.append(kwargs)
        return {"n": len(calls)}

    wrapped = cache.wrap(create, mode="sync")
    wrapped(**first, cache_context={})
    wrapped(**second, cache_context={})
    return len(calls)


def test_identical_requests_hit(fake_embedder: Any) -> None:
    req = {"model": "m", "messages": [USER], "temperature": 0}
    assert run_twice(fake_embedder, req, req) == 1


@pytest.mark.parametrize(
    ("first", "second"),
    [
        ({"model": "gpt-4o"}, {"model": "gpt-4o-mini"}),
        ({"temperature": 0}, {"temperature": 1}),
        ({"tools": [{"type": "function", "function": {"name": "a"}}]}, {}),
        ({"response_format": {"type": "json_object"}}, {}),
    ],
)
def test_output_changing_params_miss(
    fake_embedder: Any, first: dict[str, Any], second: dict[str, Any]
) -> None:
    a = {**first, "messages": [USER]}
    b = {**second, "messages": [USER]}
    assert run_twice(fake_embedder, a, b) == 2


def test_different_system_prompt_misses(fake_embedder: Any) -> None:
    a = {"messages": [{"role": "system", "content": "Reply in French"}, USER]}
    b = {"messages": [{"role": "system", "content": "Reply in Klingon"}, USER]}
    assert run_twice(fake_embedder, a, b) == 2


def test_followup_in_different_conversation_misses(fake_embedder: Any) -> None:
    more = {"role": "user", "content": "tell me more"}
    rome = [{"role": "user", "content": "Rome"}, {"role": "assistant", "content": "x"}]
    tcp = [{"role": "user", "content": "TCP"}, {"role": "assistant", "content": "y"}]
    a = {"messages": [*rome, more]}
    b = {"messages": [*tcp, more]}
    assert run_twice(fake_embedder, a, b) == 2


def test_transport_params_do_not_affect_key(fake_embedder: Any) -> None:
    a = {"messages": [USER], "timeout": 5, "extra_headers": {"X-Request-Id": "1"}, "user": "a"}
    b = {"messages": [USER], "timeout": 30, "extra_headers": {"X-Request-Id": "2"}, "user": "b"}
    assert run_twice(fake_embedder, a, b) == 1


def test_unserializable_param_still_caches(fake_embedder: Any) -> None:
    class NotGiven:
        def __repr__(self) -> str:
            return "NOT_GIVEN"

    req = {"messages": [USER], "seed": NotGiven()}
    assert run_twice(fake_embedder, req, req) == 1


def test_multimodal_last_user_message_bypasses(fake_embedder: Any) -> None:
    image_msg = {
        "role": "user",
        "content": [{"type": "text", "text": "what is this"}, {"type": "image_url"}],
    }
    req = {"messages": [USER, image_msg]}
    assert run_twice(fake_embedder, req, req) == 2
