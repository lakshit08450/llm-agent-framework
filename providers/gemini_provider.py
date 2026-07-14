"""
providers/gemini_provider.py

Gemini adapter with native function-calling support.

Gemini's dialect differences from OpenAI:
    - Tool schemas are grouped under a single {"function_declarations": [...]}
      block, each declaration shaped like {"name","description","parameters"}.
    - Messages use "contents" with role "user"/"model" (not "assistant"),
      each holding a list of "parts". A function call is a part:
      {"functionCall": {"name", "args"}}. A function result is a part:
      {"functionResponse": {"name", "response"}} sent back with role "user".
    - No "system" role in contents — passed separately as
      system_instruction.

request.tools arrives in OpenAI schema shape from prompt_builder; this
adapter converts it internally.

Requires: pip install google-genai
Requires: GEMINI_API_KEY available via KeyStore.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from core.base_provider import BaseProvider
from core.keystore import KeyStore
from core.request import GenericRequest
from core.response import GenericResponse
from core.exceptions import translate_provider_exception


class GeminiProvider(BaseProvider):
    name = "gemini"

    def __init__(self, model: str = "gemini-2.0-flash") -> None:
        self.model = model
        self._client = None

    def supports_tool_calling(self) -> bool:
        return True

    def _get_client(self):
        if self._client is None:
            from google import genai  # lazy import

            api_key = KeyStore.require("GEMINI_API_KEY")
            self._client = genai.Client(api_key=api_key)
        return self._client

    def complete(self, request: GenericRequest) -> GenericResponse:
        client = self._get_client()

        system_instruction, contents = to_gemini_contents(request.get_messages())

        config: Dict[str, Any] = {"temperature": request.temperature}
        if request.max_tokens:
            config["max_output_tokens"] = request.max_tokens
        if system_instruction:
            config["system_instruction"] = system_instruction
        if request.tools:
            config["tools"] = [
                {"function_declarations": [openai_tool_to_gemini(t) for t in request.tools]}
            ]
        config.update(request.extra_params)

        try:
            response = client.models.generate_content(
                model=request.model or self.model,
                contents=contents,
                config=config,
            )
        except Exception as exc:
            raise translate_provider_exception(exc, provider=self.name) from exc

        text_parts: List[str] = []
        tool_calls: Optional[List[Dict[str, Any]]] = None

        candidate = response.candidates[0]
        for part in candidate.content.parts:
            if getattr(part, "text", None):
                text_parts.append(part.text)
            elif getattr(part, "function_call", None):
                if tool_calls is None:
                    tool_calls = []
                fc = part.function_call
                tool_calls.append(
                    {
                        # Gemini has no native call id — the name doubles
                        # as the correlation key for the function_response.
                        "id": fc.name,
                        "name": fc.name,
                        "arguments": dict(fc.args) if fc.args else {},
                    }
                )

        return GenericResponse(
            text="\n".join(text_parts),
            provider=self.name,
            model=self.model,
            tool_calls=tool_calls,
            raw=response,
        )


def openai_tool_to_gemini(tool_schema: Dict[str, Any]) -> Dict[str, Any]:
    """Converts one OpenAI-shaped tool schema into a Gemini function declaration."""
    fn = tool_schema["function"]
    return {
        "name": fn["name"],
        "description": fn.get("description", ""),
        "parameters": fn.get("parameters", {"type": "object", "properties": {}}),
    }


def to_gemini_contents(
    common_messages: List[Dict[str, Any]],
) -> tuple[Optional[str], List[Dict[str, Any]]]:
    """
    Converts the framework's common message format into Gemini's
    `contents` list (+ separate system_instruction string).
    """
    system_instruction: Optional[str] = None
    contents: List[Dict[str, Any]] = []

    for m in common_messages:
        role = m.get("role")

        if role == "system":
            system_instruction = (
                (system_instruction + "\n\n" + m["content"])
                if system_instruction
                else m["content"]
            )
            continue

        if role == "assistant" and m.get("tool_calls"):
            parts = []
            if m.get("content"):
                parts.append({"text": m["content"]})
            for call in m["tool_calls"]:
                parts.append(
                    {"function_call": {"name": call["name"], "args": call.get("arguments", {})}}
                )
            contents.append({"role": "model", "parts": parts})
            continue

        if role == "tool":
            contents.append(
                {
                    "role": "user",
                    "parts": [
                        {
                            "function_response": {
                                "name": m.get("name", "unknown_tool"),
                                "response": {"result": m.get("content", "")},
                            }
                        }
                    ],
                }
            )
            continue

        if role == "assistant":
            contents.append({"role": "model", "parts": [{"text": m.get("content", "")}]})
            continue

        # user
        contents.append({"role": "user", "parts": [{"text": m.get("content", "")}]})

    return system_instruction, contents
