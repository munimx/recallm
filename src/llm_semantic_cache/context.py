"""hash_context — deterministic SHA-256 fingerprint of a context dict."""
from __future__ import annotations

import datetime
import hashlib
import json
import uuid
from typing import Any


def _canonical_default(obj: object) -> object:
    """JSON serialization hook for deterministic context hashing.

    Handles common non-JSON-serializable Python types. Unknown types raise
    TypeError with an actionable message so callers know what to convert.
    """
    if isinstance(obj, datetime.datetime):
        return obj.isoformat()
    if isinstance(obj, datetime.date):
        return obj.isoformat()
    if isinstance(obj, uuid.UUID):
        return str(obj)
    if isinstance(obj, bytes):
        return obj.hex()
    if isinstance(obj, frozenset):
        return sorted(str(item) for item in obj)
    if isinstance(obj, set):
        return sorted(str(item) for item in obj)
    if hasattr(obj, "model_dump"):  # Pydantic v2
        return obj.model_dump(mode="json")
    if hasattr(obj, "dict") and hasattr(obj, "__fields__"):  # Pydantic v1
        # obj.dict() returns Python-native types; recursively normalize for
        # consistent serialization regardless of field types.
        return {k: _canonical_default(v) for k, v in obj.dict().items()}
    raise TypeError(
        f"Context value of type {type(obj).__name__!r} is not serializable. "
        f"Convert it to a JSON-compatible type (str, int, float, bool, list, dict) "
        f"before passing it as context."
    )


def hash_context(context: dict[str, Any]) -> str:
    """Compute a deterministic SHA-256 hash of a context dict.

    The hash is stable across Python restarts. Key ordering does not affect
    the result. Common non-JSON types (datetime, UUID, bytes, sets, Pydantic
    models) are handled. Unknown types raise TypeError.
    """
    serialized = json.dumps(
        context,
        sort_keys=True,
        separators=(",", ":"),
        default=_canonical_default,
        ensure_ascii=True,
    )
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


# Request kwargs that affect delivery, not the answer. Everything else is keyed.
TRANSPORT_KWARGS: frozenset[str] = frozenset(
    {"timeout", "extra_query", "user", "metadata", "stream", "stream_options"}
)


def _lenient_default(obj: object) -> object:
    if isinstance(obj, type) and hasattr(obj, "model_json_schema"):
        # A Pydantic class (e.g. response_format=Answer): key on its schema, so
        # editing the class between deploys doesn't reuse old answers.
        return obj.model_json_schema()
    try:
        return _canonical_default(obj)
    except TypeError:
        # e.g. the OpenAI SDK's NOT_GIVEN sentinel. An unstable repr only costs hits.
        return repr(obj)


def hash_request(
    cache_context: dict[str, Any],
    other_messages: list[Any],
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> str:
    """Hash everything except the embedded prompt that can change the answer.

    Combines the user-supplied cache_context (strict: unknown types raise),
    the non-prompt messages, positional args, and all kwargs except
    ``messages`` and TRANSPORT_KWARGS.
    """
    request = {
        "messages": other_messages,
        "args": list(args),
        "kwargs": {
            k: v for k, v in kwargs.items() if k != "messages" and k not in TRANSPORT_KWARGS
        },
    }
    serialized = json.dumps(
        request, sort_keys=True, separators=(",", ":"), default=_lenient_default
    )
    return hash_context({"context": hash_context(cache_context), "request": serialized})
