"""Prompt extraction from chat messages."""
from __future__ import annotations

from typing import Any

from llm_semantic_cache.models import ChatMessage


def split_prompt(messages: list[Any]) -> tuple[str, list[Any]] | None:
    """Split messages into the prompt to embed and everything else.

    The prompt is the last non-empty message with role='user'. The rest
    (system prompts, earlier turns, trailing messages) is returned so it can
    be hashed into the cache key: two requests only share a cache entry when
    all of it matches exactly.

    Content given as OpenAI content parts is joined when every part is text.
    Returns None when there is no usable text prompt, including when the last
    user message has non-text parts (images, audio, files).
    """
    for i in range(len(messages) - 1, -1, -1):
        m = messages[i]
        role: Any
        content: Any
        if isinstance(m, ChatMessage):
            role, content = m.role, m.content
        elif isinstance(m, dict):
            role, content = m.get("role", ""), m.get("content")
        else:
            continue
        if role != "user":
            continue
        if isinstance(content, list):
            # OpenAI content parts: cacheable only when every part is text.
            if not all(isinstance(p, dict) and p.get("type") == "text" for p in content):
                return None
            content = "\n".join(str(p.get("text") or "") for p in content)
        elif content is not None and not isinstance(content, str):
            return None
        if content and content.strip():
            return content.strip(), messages[:i] + messages[i + 1 :]
    return None


def extract_prompt_text(messages: list[ChatMessage] | list[dict[str, str]]) -> str | None:
    """Return the text of the last non-empty user message, or None."""
    split = split_prompt(list(messages or []))
    return split[0] if split else None
