"""Local token counting with a conservative, dependency-free fallback.

The fallback intentionally over-estimates for typical English/code text:
``max(1, ceil(len(text) / 3.6))``.  Successful llama-server tokenize responses
are cached in a bounded LRU scoped to the model and tokenizer lifetime.
"""

from __future__ import annotations

import hashlib
import math
import threading
import weakref
from collections import OrderedDict
from typing import Any

import httpx

_TOKEN_CACHE: OrderedDict[tuple, int] = OrderedDict()
_CACHE_LOCK = threading.Lock()
_TOKEN_CACHE_SIZE = 512


def _provider_details(provider: Any) -> tuple[dict[str, Any], int | None, Any, Any]:
    if provider is None:
        return {}, None, httpx, None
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
        return {}, None, httpx, None
    port = status.get("port") or getattr(raw_provider, "port", None)
    http = getattr(raw_provider, "http", httpx)
    return status, int(port) if port else None, http, raw_provider


def _estimated_tokens(text: str) -> int:
    return max(1, math.ceil(len(text) / 3.6))


def _cache_key(text: str, status: dict, port: int, raw: Any) -> tuple | None:
    model = status.get("model_path")
    instance = None
    if raw is not None:
        # A restarted server can reuse both the port and the file path.
        process = getattr(raw, "process", None)
        try:
            instance = weakref.ref(process if process is not None else raw)
            hash(instance)
        except TypeError:
            return None
    elif not model:
        return None
    return (instance, str(model), port, hashlib.sha1(text.encode("utf-8")).digest())


def count_tokens(text: str, provider: Any = None) -> int:
    """Count tokens locally, falling back to the documented character estimate."""
    text = str(text)
    status, port, http, raw = _provider_details(provider)
    backend = status.get("backend")
    backend = getattr(backend, "value", backend)
    healthy = bool(status.get("loaded", status.get("ok", False)))
    if healthy and backend == "llama_server" and port:
        key = _cache_key(text, status, port, raw)
        if key is not None:
            with _CACHE_LOCK:
                cached = _TOKEN_CACHE.get(key)
                if cached is not None:
                    _TOKEN_CACHE.move_to_end(key)
                    return cached
        try:
            response = http.post(
                f"http://127.0.0.1:{port}/tokenize",
                json={"content": text},
                timeout=5.0,
            )
            response.raise_for_status()
            tokens = response.json()["tokens"]
            result = len(tokens)
            if key is not None:
                with _CACHE_LOCK:
                    _TOKEN_CACHE[key] = result
                    _TOKEN_CACHE.move_to_end(key)
                    if len(_TOKEN_CACHE) > _TOKEN_CACHE_SIZE:
                        _TOKEN_CACHE.popitem(last=False)
            return result
        except Exception:
            pass
    return _estimated_tokens(text)


def count_messages_tokens(messages: list[dict[str, Any]], provider: Any = None) -> int:
    """Sum message content tokens; chat-template overhead is left to the server."""
    return sum(count_tokens(str(message.get("content") or ""), provider) for message in messages)
