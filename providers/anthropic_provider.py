"""
providers/anthropic_provider.py

Anthropic adapter with native tool-calling support.

Anthropic's wire format differs from OpenAI's in two important ways:
    1. Tool schemas use {"name", "description", "input_schema"} instead
       of the nested {"type": "function", "function": {...}} shape.
    2. There's no separate "tool" role — a tool result is a "user"-role
       message containing a {"type": "tool_result", "tool_use_id": ...,
       "content": ...} block, and the assistant's tool call is a
       {"type": "tool_use", "id", "name", "input"} content block, not a
       separate `tool_calls` field.

request.tools arrives in OpenAI schema shape (built once, generically, in
agent/prompt_builder.py) — this adapter converts it to Anthropic's shape
internally so prompt_builder doesn't need to know about every provider's
dialect.

Requires: pip install anthropic
Requires: ANTHROPIC_API_KEY available via KeyStore.
"""

from __future__ import annotations

from typing import Any, Dict, Iterator, List, Optional

from core.base_provider import BaseProvider
from core.keystore import KeyStore
from core.request import GenericRequest
from core.response import GenericResponse
from core.streaming import StreamChunk
from core.exceptions import translate_provider_exception


class AnthropicProvider(BaseProvider):
    name = "anthropic"

    def __init__(self, model: str = "claude-sonnet-4-6") -> None:
        self.model = model
        self._client = None

    def supports_tool_calling(self) -> bool:
        return True

    def supports_streaming(self) -> bool:
        return True

    def stream_complete(self, request: GenericRequest) -> Iterator[StreamChunk]:
        """
        Real streaming via Anthropic's client.messages.stream() context
        manager. Same tool-calling caveat as OpenAI: if tools are
        attached, fall back to the non-streaming path.
        """
        if request.tools:
            yield from super().stream_complete(request)
            return

        client = self._get_client()
        system_prompt, messages = to_anthropic_messages(request.get_messages())

        kwargs: Dict[str, Any] = {
            "model": request.model or self.model,
            "messages": messages,
            "max_tokens": request.max_tokens or 1024,
            "temperature": request.temperature,
        }
        if system_prompt:
            kwargs["system"] = system_prompt
        kwargs.update(request.extra_params)

        with client.messages.stream(**kwargs) as stream:
            for text in stream.text_stream:
                yield StreamChunk(delta=text, is_final=False)
            yield StreamChunk(delta="", is_final=True, finish_reason="stop")

    def _get_client(self):
        if self._client is None:
            from anthropic import Anthropic  # lazy import

            api_key = KeyStore.require("ANTHROPIC_API_KEY")
            self._client = Anthropic(api_key=api_key)
        return self._client

    def complete(self, request: GenericRequest) -> GenericResponse:
        client = self._get_client()

        system_prompt, messages = to_anthropic_messages(request.get_messages())

        kwargs: Dict[str, Any] = {
            "model": request.model or self.model,
            "messages": messages,
            "max_tokens": request.max_tokens or 1024,
            "temperature": request.temperature,
        }
        if system_prompt:
            kwargs["system"] = system_prompt
        if request.tools:
            kwargs["tools"] = [openai_tool_to_anthropic(t) for t in request.tools]
        kwargs.update(request.extra_params)

        try:
            response = client.messages.create(**kwargs)
        except Exception as exc:
            raise translate_provider_exception(exc, provider=self.name) from exc

        text_parts: List[str] = []
        tool_calls: Optional[List[Dict[str, Any]]] = None

        for block in response.content:
            if block.type == "text":
                text_parts.append(block.text)
            elif block.type == "tool_use":
                if tool_calls is None:
                    tool_calls = []
                tool_calls.append(
                    {"id": block.id, "name": block.name, "arguments": block.input}
                )

        usage = None
        if getattr(response, "usage", None):
            usage = {
                "prompt_tokens": response.usage.input_tokens,
                "completion_tokens": response.usage.output_tokens,
                "total_tokens": response.usage.input_tokens + response.usage.output_tokens,
            }

        return GenericResponse(
            text="\n".join(text_parts),
            provider=self.name,
            model=response.model,
            tool_calls=tool_calls,
            usage=usage,
            raw=response,
        )


def openai_tool_to_anthropic(tool_schema: Dict[str, Any]) -> Dict[str, Any]:
    """Converts one OpenAI-shaped tool schema into Anthropic's shape."""
    fn = tool_schema["function"]
    return {
        "name": fn["name"],
        "description": fn.get("description", ""),
        "input_schema": fn.get("parameters", {"type": "object", "properties": {}}),
    }


def to_anthropic_messages(
    common_messages: List[Dict[str, Any]],
) -> tuple[Optional[str], List[Dict[str, Any]]]:
    """
    Converts the framework's common message format into Anthropic's
    messages array (+ separate top-level system prompt string, since
    Anthropic doesn't accept a "system" role inline).

    Assistant tool calls become a `tool_use` content block; tool results
    become a `user`-role message with a `tool_result` content block
    (Anthropic has no dedicated "tool" role).
    """
    system_prompt: Optional[str] = None
    anthropic_messages: List[Dict[str, Any]] = []

    for m in common_messages:
        role = m.get("role")

        if role == "system":
            # Anthropic takes one top-level system string; concatenate if
            # multiple system messages exist.
            system_prompt = (system_prompt + "\n\n" + m["content"]) if system_prompt else m["content"]
            continue

        if role == "assistant" and m.get("tool_calls"):
            content_blocks = []
            if m.get("content"):
                content_blocks.append({"type": "text", "text": m["content"]})
            for call in m["tool_calls"]:
                content_blocks.append(
                    {
                        "type": "tool_use",
                        "id": call["id"],
                        "name": call["name"],
                        "input": call.get("arguments", {}),
                    }
                )
            anthropic_messages.append({"role": "assistant", "content": content_blocks})
            continue

        if role == "tool":
            anthropic_messages.append(
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": m.get("tool_call_id", "call_0"),
                            "content": m.get("content", ""),
                        }
                    ],
                }
            )
            continue

        # plain user/assistant text message
        anthropic_messages.append({"role": role, "content": m.get("content", "")})

    return system_prompt, anthropic_messages
