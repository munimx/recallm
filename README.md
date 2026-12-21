# Recallm
Semantic caching for LLMs. Ask once, recall forever.

![PyPI](https://img.shields.io/pypi/v/recallm) ![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue) ![MIT License](https://img.shields.io/badge/license-MIT-green) ![CI](https://img.shields.io/github/actions/workflow/status/munimx/recallm/ci.yml?label=CI)

Exact-match caching is useless for LLMs — two users asking the same question in slightly different words both pay the full API cost. Recallm uses sentence embeddings to find near-matches and return cached responses instantly. The result: lower API costs, reduced latency, and no changes to your existing LLM client code.

## Install

```bash
pip install recallm
pip install "recallm[redis]"   # persistent cache, shared across workers
pip install "recallm[torch]"   # sentence-transformers embedder (700MB, PyTorch)
```

Once installed, import directly from the `recallm` package:

```python
from recallm import SemanticCache, CacheConfig, InMemoryStorage
```

## Quickstart

```bash
pip install recallm
```

```python
from recallm import CacheConfig, InMemoryStorage, SemanticCache

storage = InMemoryStorage()
cache = SemanticCache(storage=storage, config=CacheConfig(threshold="balanced"))

def fake_llm(**kwargs):
    return {"id": "resp-1", "choices": [{"message": {"content": "Paris"}}]}

cached = cache.wrap(fake_llm, mode="sync")

request = {
    "model": "gpt-4o-mini",
    "messages": [{"role": "user", "content": "What is the capital of France?"}],
    "cache_context": {"user_id": "u-1", "document_id": "geo-v1"},
}

first = cached(**request)   # miss: calls fake_llm and stores response
second = cached(**request)  # hit: returns cached response
print(first["choices"][0]["message"]["content"], second["choices"][0]["message"]["content"])
```

## Debugging

Inspect cache behaviour during development with `cache.stats()`:

```python
stats = cache.stats()
print(stats.hit_rate)         # fraction of requests served from cache
print(stats.hits, stats.misses)
print(stats.avg_similarity)   # mean cosine similarity of cache hits
print(stats.namespace_sizes)  # entry counts per namespace
```

`stats()` returns a `CacheStats` dataclass and is intended for development and debugging. Use the Prometheus metrics for production observability.

> **Deployment note:** `SemanticCache(...)` loads the embedding model synchronously.
> In async frameworks (FastAPI, etc.), use `await cache.async_warmup()` during startup
> instead of relying on the constructor — see [getting started](https://recallm.dev/getting-started/).

| Use case | Expected hit rate | Why |
|---|---|---|
| FAQ / support bot | 40–70% | High repetition, forgiving similarity |
| Document summarization | 20–50% | Same docs re-processed, template prompts |
| General chat assistant | 5–15% | High diversity, dynamic context |
| Code generation | 3–10% | Exact problem statements vary, strict threshold |

## What counts as "the same request"

Only the **last user message** is compared by meaning. Everything else must match exactly: `model`, the system prompt, earlier turns, parameters like `temperature` or `tools`, and your `cache_context`. A follow-up like "tell me more" in one conversation never gets the answer from another.

With the OpenAI SDK, pass the response type so hits come back as the same object a miss returns:

```python
from openai.types.chat import ChatCompletion

create = cache.wrap(client.chat.completions.create, response_model=ChatCompletion)
```

It works with any client whose call takes `messages=[...]`, e.g. the Anthropic SDK (`system=` and other parameters are part of the key):

```python
from anthropic.types import Message

create = cache.wrap(anthropic_client.messages.create, response_model=Message)
```

## Known limitations

- Embeddings miss small but important differences: "Convert 10 miles to km" and "Convert 10 km to miles" score 0.99. Put the part that must match exactly into `cache_context`, and check your threshold with `benchmarks/pairs.py` ([details](https://recallm.dev/benchmarks/#where-semantic-matching-goes-wrong)).
- `stream=True` bypasses the cache entirely
- Lookups score candidates in Python: keep any single context (same `cache_context`, system prompt, model, …) below a few thousand entries
- Sync callers using `RedisStorage` have no cache timeout; set `socket_timeout` on the sync Redis client
- Concurrent identical requests are coalesced in the async path only; sync callers in different threads each call the LLM

[Full docs](https://recallm.dev) · [Contributing](https://recallm.dev/contributing/) · [MIT License](https://github.com/munimx/recallm/blob/main/LICENSE)
