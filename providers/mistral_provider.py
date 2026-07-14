"""
providers/mistral_provider.py

Mistral adapter. Uses Mistral's OpenAI-compatible endpoint
(https://api.mistral.ai/v1) via the OpenAI SDK client, same pattern as
Groq/OpenRouter — avoids depending on the separate `mistralai` package
whose tool-calling API has shifted across versions.

Requires: pip install openai
Requires: MISTRAL_API_KEY available via KeyStore.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from core.base_provider import BaseProvider
from core.keystore import KeyStore
from core.request import GenericRequest
from core.response import GenericResponse
from providers.openai_provider import to_openai_messages, _safe_json_loads
from core.exceptions import translate_provider_exception


class MistralProvider(BaseProvider):
    name = "mistral"
    _BASE_URL = "https://api.mistral.ai/v1"

    def __init__(self, model: str = "mistral-large-latest") -> None:
        self.model = model
        self._client = None

    def supports_tool_calling(self) -> bool:
        return True

    def _get_client(self):
        if self._client is None:
            from openai import OpenAI

            api_key = KeyStore.require("MISTRAL_API_KEY")
            self._client = OpenAI(api_key=api_key, base_url=self._BASE_URL)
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
        message = completion.choices[0].message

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

        return GenericResponse(
            text=message.content or "",
            provider=self.name,
            model=completion.model,
            tool_calls=tool_calls,
            raw=completion,
        )
