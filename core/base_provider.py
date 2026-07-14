"""
core/base_provider.py

ASSUMED DEFAULT — replace with your actual BaseProvider if it differs.

Abstract base class every provider adapter inherits. Two responsibilities:
    1. complete(request: GenericRequest) -> GenericResponse
    2. supports_tool_calling() -> bool, so prompt_builder knows whether to
       send native tool schemas or fall back to prompt-injected JSON
       instructions (needed for Ollama and any model without function
       calling).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Iterator

from core.request import GenericRequest
from core.response import GenericResponse
from core.streaming import StreamChunk, fallback_stream_from_complete


class BaseProvider(ABC):
    name: str = "base"

    @abstractmethod
    def complete(self, request: GenericRequest) -> GenericResponse:
        """Send the request to the underlying LLM API and return a
        GenericResponse. Must populate `tool_calls` if the model made
        any tool calls."""
        raise NotImplementedError

    def stream_complete(self, request: GenericRequest) -> Iterator[StreamChunk]:
        """
        Streaming variant of complete(). Default implementation falls
        back to calling complete() once and yielding the whole response
        as a single chunk — this is what keeps every existing provider
        working without any changes. Override this in a specific
        provider adapter to get real token-by-token streaming.
        """
        yield from fallback_stream_from_complete(self, request)

    def supports_streaming(self) -> bool:
        """True only for providers that override stream_complete with a
        real (non-fallback) implementation."""
        return False

    def supports_tool_calling(self) -> bool:
        """
        Override to True in providers with native function/tool calling
        (OpenAI, Anthropic, Gemini, Groq, Mistral, OpenRouter typically
        all support it). Ollama defaults to False unless a specific
        tool-calling-capable local model is confirmed.
        """
        return False
