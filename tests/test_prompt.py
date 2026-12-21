from llm_semantic_cache.models import ChatMessage
from llm_semantic_cache.prompt import extract_prompt_text


def test_returns_last_user_message() -> None:
    messages = [
        ChatMessage(role="system", content="You are helpful"),
        ChatMessage(role="user", content="first"),
        ChatMessage(role="assistant", content="ok"),
        ChatMessage(role="user", content="second"),
    ]
    assert extract_prompt_text(messages) == "second"


def test_returns_none_when_no_user_message() -> None:
    messages = [ChatMessage(role="system", content="rules")]
    assert extract_prompt_text(messages) is None


def test_returns_none_when_user_content_empty() -> None:
    messages = [ChatMessage(role="user", content="")]
    assert extract_prompt_text(messages) is None


def test_returns_none_when_user_content_whitespace_only() -> None:
    messages = [ChatMessage(role="user", content="   ")]
    assert extract_prompt_text(messages) is None


def test_multiple_user_messages_returns_last() -> None:
    messages = [
        ChatMessage(role="user", content="one"),
        ChatMessage(role="user", content="two"),
    ]
    assert extract_prompt_text(messages) == "two"


def test_strips_whitespace() -> None:
    messages = [ChatMessage(role="user", content="  hello  ")]
    assert extract_prompt_text(messages) == "hello"


def test_mixed_roles_returns_correct_user_message() -> None:
    messages = [
        ChatMessage(role="assistant", content="a"),
        ChatMessage(role="user", content="target"),
        ChatMessage(role="assistant", content="b"),
    ]
    assert extract_prompt_text(messages) == "target"


def test_extract_prompt_from_dicts() -> None:
    messages = [
        {"role": "system", "content": "rules"},
        {"role": "user", "content": "first"},
        {"role": "user", "content": "second"},
    ]
    assert extract_prompt_text(messages) == "second"


def test_extract_prompt_skips_empty_user_then_finds_earlier() -> None:
    messages = [
        {"role": "user", "content": "real"},
        {"role": "user", "content": ""},
    ]
    assert extract_prompt_text(messages) == "real"


def test_extract_prompt_skips_non_user_messages_in_reverse() -> None:
    messages = [{"role": "assistant", "content": f"msg-{i}"} for i in range(25)]
    messages.extend({"role": "system", "content": f"rule-{i}"} for i in range(25))
    messages.append({"role": "user", "content": "final question"})

    assert extract_prompt_text(messages) == "final question"


def test_text_only_content_parts_are_joined() -> None:
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "What is"},
                {"type": "text", "text": "Python?"},
            ],
        }
    ]
    assert extract_prompt_text(messages) == "What is\nPython?"


def test_content_parts_with_image_are_not_cacheable() -> None:
    messages = [
        {"role": "user", "content": "earlier text question"},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "What is in this image?"},
                {"type": "image_url", "image_url": {"url": "https://example.com/a.png"}},
            ],
        },
    ]
    assert extract_prompt_text(messages) is None


def test_text_parts_and_plain_string_share_cache_entry(fake_embedder) -> None:
    from llm_semantic_cache import CacheConfig, InMemoryStorage, SemanticCache

    calls = []
    wrapped = SemanticCache(InMemoryStorage(), CacheConfig(), embedder=fake_embedder).wrap(
        lambda **_: calls.append(1) or {"ok": 1}, mode="sync"
    )
    wrapped(messages=[{"role": "user", "content": "What is Python?"}], cache_context={})
    parts = [{"type": "text", "text": "What is Python?"}]
    wrapped(messages=[{"role": "user", "content": parts}], cache_context={})
    assert len(calls) == 1
