"""
providers/openai_provider.py

OpenAI adapter with native tool-calling support.

Requires: pip install openai
Requires: OPENAI_API_KEY available via KeyStore (env var by default).
"""

from __future__ import annotations

import json
from typing import Any, Dict, Iterator, List, Optional

from core.base_provider import BaseProvider
from core.keystore import KeyStore
from core.request import GenericRequest
from core.response import GenericResponse
from core.streaming import StreamChunk
from core.exceptions import translate_provider_exception


class OpenAIProvider(BaseProvider):
    name = "openai"

    def __init__(self, model: str = "gpt-4o-mini") -> None:
        self.model = model
        self._client = None  # lazy init: don't import/require key until used

    def supports_tool_calling(self) -> bool:
        return True

    def supports_streaming(self) -> bool:
        return True

    def stream_complete(self, request: GenericRequest) -> Iterator[StreamChunk]:
        """
        Real token-by-token streaming via OpenAI's SDK stream=True mode.
        Note: tool-calling isn't combined with streaming here — if
        request.tools is set, fall back to the non-streaming path so tool
        calls stay reliable (streamed tool-call deltas need to be
        stitched back together, which the agent loop doesn't need since
        it already works fine on the non-streaming path).
        """
        if request.tools:
            yield from super().stream_complete(request)
            return

        client = self._get_client()
        messages = to_openai_messages(request.get_messages())

        kwargs: Dict[str, Any] = {
            "model": request.model or self.model,
            "messages": messages,
            "temperature": request.temperature,
            "stream": True,
        }
        if request.max_tokens:
            kwargs["max_tokens"] = request.max_tokens
        kwargs.update(request.extra_params)

        stream = client.chat.completions.create(**kwargs)
        for event in stream:
            choice = event.choices[0] if event.choices else None
            if choice is None:
                continue
            delta_text = choice.delta.content or ""
            finish_reason = choice.finish_reason
            if delta_text or finish_reason:
                yield StreamChunk(
                    delta=delta_text,
                    is_final=finish_reason is not None,
                    finish_reason=finish_reason,
                )

    def _get_client(self):
        if self._client is None:
            from openai import OpenAI  # lazy import

            api_key = KeyStore.require("OPENAI_API_KEY")
            self._client = OpenAI(api_key=api_key)
        return self._client

    def complete(self, request: GenericRequest) -> GenericResponse:
        client = self._get_client()
        messages = to_openai_messages(request.get_messages())

        kwargs: Dict[str, Any] = {
            "model": request.model or self.model,
            "messages": messages,
            "temperature": request.temperature,
        }
        if request.max_tokens:
            kwargs["max_tokens"] = request.max_tokens
        if request.tools:
            kwargs["tools"] = request.tools
            kwargs["tool_choice"] = "auto"
        kwargs.update(request.extra_params)

        try:
            completion = client.chat.completions.create(**kwargs)
        except Exception as exc:
            raise translate_provider_exception(exc, provider=self.name) from exc

        choice = completion.choices[0]
        message = choice.message

        tool_calls: Optional[List[Dict[str, Any]]] = None
        if getattr(message, "tool_calls", None):
            tool_calls = [
                {
                    "id": tc.id,
                    "name": tc.function.name,
                    "arguments": _safe_json_loads(tc.function.arguments),
                }
                for tc in message.tool_calls
            ]

        usage = None
        if getattr(completion, "usage", None):
            usage = {
                "prompt_tokens": completion.usage.prompt_tokens,
                "completion_tokens": completion.usage.completion_tokens,
                "total_tokens": completion.usage.total_tokens,
            }

        return GenericResponse(
            text=message.content or "",
            provider=self.name,
            model=completion.model,
            tool_calls=tool_calls,
            usage=usage,
            raw=completion,
        )


def _safe_json_loads(s: str) -> dict:
    try:
        return json.loads(s)
    except Exception:
        return {}


def to_openai_messages(common_messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Converts the framework's common message format:
        {"role": "user"/"assistant"/"tool"/"system", "content": ...,
         "tool_calls": [{"id","name","arguments"}, ...]  (assistant only)
         "tool_call_id": ...                              (tool only)}
    into OpenAI's expected chat.completions message shape.

    This exact conversion is reused as-is by Groq, OpenRouter, and
    Mistral's OpenAI-compatible mode, since they all speak this dialect.
    """
    openai_messages: List[Dict[str, Any]] = []

    for m in common_messages:
        role = m.get("role")

        if role == "assistant" and m.get("tool_calls"):
            openai_messages.append(
                {
                    "role": "assistant",
                    "content": m.get("content") or None,
                    "tool_calls": [
                        {
                            "id": call["id"],
                            "type": "function",
                            "function": {
                                "name": call["name"],
                                "arguments": json.dumps(call.get("arguments", {})),
                            },
                        }
                        for call in m["tool_calls"]
                    ],
                }
            )
        elif role == "tool":
            openai_messages.append(
                {
                    "role": "tool",
                    "tool_call_id": m.get("tool_call_id", "call_0"),
                    "content": m.get("content", ""),
                }
            )
        else:
            openai_messages.append({"role": role, "content": m.get("content", "")})

    return openai_messages
