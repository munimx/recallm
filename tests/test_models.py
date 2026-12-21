from llm_semantic_cache.models import ChatMessage


def test_chat_message_basic() -> None:
    message = ChatMessage(role="user", content="Hello")
    assert message.role == "user"
    assert message.content == "Hello"


def test_chat_message_with_optional_fields() -> None:
    message = ChatMessage(
        role="assistant",
        content="Hi",
        name="bot",
        tool_calls=[{"id": "1", "type": "function"}],
    )
    assert message.name == "bot"
    assert message.tool_calls is not None

