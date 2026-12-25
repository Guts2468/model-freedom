"""Local token counting with a conservative, dependency-free fallback.

The fallback intentionally over-estimates for typical English/code text:
``max(1, ceil(len(text) / 3.6))``.  Successful llama-server tokenize responses
are cached in a 512-entry in-process LRU keyed by SHA1 of the text.
"""

from __future__ import annotations

import hashlib
import math
from collections import OrderedDict
from typing import Any

import httpx

_TOKEN_CACHE: OrderedDict[str, int] = OrderedDict()
_TOKEN_CACHE_SIZE = 512


def _provider_details(provider: Any) -> tuple[dict[str, Any], int | None, Any]:
    if provider is None:
        return {}, None, httpx
    if isinstance(provider, dict):
        status = provider
        raw_provider = None
    elif callable(getattr(provider, "status", None)):
        status = provider.status()
        raw_provider = getattr(provider, "provider", None)
    elif callable(getattr(provider, "health", None)):
        status = provider.health()
        raw_provider = provider
    else:
        return {}, None, httpx
    port = status.get("port") or getattr(raw_provider, "port", None)
    http = getattr(raw_provider, "http", httpx)
    return status, int(port) if port else None, http


def _estimated_tokens(text: str) -> int:
    return max(1, math.ceil(len(text) / 3.6))


def count_tokens(text: str, provider: Any = None) -> int:
    """Count tokens locally, falling back to the documented character estimate."""
    text = str(text)
    digest = hashlib.sha1(text.encode("utf-8")).hexdigest()
    cached = _TOKEN_CACHE.get(digest)
    if cached is not None:
        _TOKEN_CACHE.move_to_end(digest)
        return cached

    status, port, http = _provider_details(provider)
    backend = status.get("backend")
    backend = getattr(backend, "value", backend)
    healthy = bool(status.get("loaded", status.get("ok", False)))
    if healthy and backend == "llama_server" and port:
        try:
            response = http.post(
                f"http://127.0.0.1:{port}/tokenize",
                json={"content": text},
                timeout=5.0,
            )
            response.raise_for_status()
            tokens = response.json()["tokens"]
            result = len(tokens)
            _TOKEN_CACHE[digest] = result
            _TOKEN_CACHE.move_to_end(digest)
            if len(_TOKEN_CACHE) > _TOKEN_CACHE_SIZE:
                _TOKEN_CACHE.popitem(last=False)
            return result
        except Exception:
            pass
    return _estimated_tokens(text)


def count_messages_tokens(messages: list[dict[str, Any]], provider: Any = None) -> int:
    """Sum message content tokens; chat-template overhead is left to the server."""
    return sum(count_tokens(str(message.get("content") or ""), provider) for message in messages)
