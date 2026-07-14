"""
providers/ollama_provider.py

Ollama adapter — local models, no native tool-calling assumed.
`supports_tool_calling()` returns False, so agent/prompt_builder.py
injects the tool list + JSON-format instructions as a system message
instead of populating request.tools, and agent/agent_runner.py falls
back to tool_call_parser.parse_from_text() to extract any tool call the
model emitted as embedded JSON.

Requires: a running local Ollama server (default http://localhost:11434).
No API key needed.
"""

from __future__ import annotations

import json
import urllib.request
from typing import Any, Dict, List

from core.base_provider import BaseProvider
from core.request import GenericRequest
from core.response import GenericResponse
from core.exceptions import translate_provider_exception


class OllamaProvider(BaseProvider):
    name = "ollama"

    def __init__(self, model: str = "llama3.1", host: str = "http://localhost:11434") -> None:
        self.model = model
        self.host = host.rstrip("/")

    def supports_tool_calling(self) -> bool:
        # Set True only if you've confirmed your specific local model
        # supports Ollama's native /api/chat `tools` field.
        return False

    def complete(self, request: GenericRequest) -> GenericResponse:
        messages = _to_ollama_messages(request.get_messages())

        payload: Dict[str, Any] = {
            "model": request.model or self.model,
            "messages": messages,
            "stream": False,
            "options": {"temperature": request.temperature},
        }
        payload.update(request.extra_params)

        req = urllib.request.Request(
            f"{self.host}/api/chat",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except Exception as exc:
            raise translate_provider_exception(exc, provider=self.name) from exc

        text = data.get("message", {}).get("content", "")

        return GenericResponse(
            text=text,
            provider=self.name,
            model=self.model,
            tool_calls=None,  # fallback parsing happens in agent_runner
            raw=data,
        )


def _to_ollama_messages(common_messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Ollama's /api/chat expects plain {"role", "content"} messages with
    roles user/assistant/system. Since this provider has no native tool
    role, tool results are folded into a user-role message labeled
    clearly so the model can still read them as context.
    """
    ollama_messages: List[Dict[str, Any]] = []

    for m in common_messages:
        role = m.get("role")

        if role == "tool":
            ollama_messages.append(
                {
                    "role": "user",
                    "content": f"[Tool result for {m.get('name', 'tool')}]: {m.get('content', '')}",
                }
            )
        elif role == "assistant" and m.get("tool_calls"):
            # Re-serialize the prior tool-call turn as the same JSON
            # convention the model was instructed to produce, so the
            # conversation stays coherent on the next turn.
            ollama_messages.append(
                {
                    "role": "assistant",
                    "content": json.dumps({"tool_calls": m["tool_calls"]}),
                }
            )
        else:
            ollama_messages.append({"role": role, "content": m.get("content", "")})

    return ollama_messages
