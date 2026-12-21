"""A library must not print to stdout unless the application asks for logs."""
from __future__ import annotations

import subprocess
import sys
import textwrap
from pathlib import Path

ROOT = Path(__file__).parent.parent

SCRIPT = textwrap.dedent(
    """
    import sys
    sys.path[:0] = ["src", "tests"]
    {setup}
    from conftest import FakeEmbedder
    from llm_semantic_cache import SemanticCache, CacheConfig, InMemoryStorage
    cache = SemanticCache(InMemoryStorage(), CacheConfig(), embedder=FakeEmbedder())
    wrapped = cache.wrap(lambda **_: {{"ok": 1}}, mode="sync")
    wrapped(messages=[{{"role": "user", "content": "q"}}], cache_context={{}})
    wrapped(messages=[{{"role": "user", "content": "q"}}], cache_context={{}})
    """
)


def run(setup: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-c", SCRIPT.format(setup=setup)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )


def test_silent_by_default() -> None:
    result = run("")
    assert result.stdout == ""
    assert result.stderr == ""


def test_events_reach_stdlib_logging_when_enabled() -> None:
    result = run("import logging; logging.basicConfig(level=logging.INFO)")
    assert "cache.miss" in result.stderr
    assert "cache.hit" in result.stderr
