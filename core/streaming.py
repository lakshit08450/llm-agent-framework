"""
core/streaming.py

Provider-independent streaming interface.

A StreamChunk is the minimal unit every provider's stream yields, whether
it's really streaming token-by-token (OpenAI, Anthropic) or just faking
it by yielding one chunk (any provider that hasn't implemented native
streaming yet — see BaseProvider.stream_complete's default below).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator, Optional


@dataclass
class StreamChunk:
    delta: str                       # the new text since the last chunk
    is_final: bool = False           # True on the last chunk of the stream
    finish_reason: Optional[str] = None


def fallback_stream_from_complete(provider, request) -> Iterator[StreamChunk]:
    """
    Backward-compatible fallback: calls the provider's existing
    complete() and yields the whole response as a single chunk. Used by
    BaseProvider.stream_complete's default implementation so providers
    that haven't added native streaming still satisfy the streaming
    interface without any code changes on their part.
    """
    response = provider.complete(request)
    yield StreamChunk(delta=response.text, is_final=True, finish_reason="stop")
