"""
providers/mock_provider.py

A fake provider that simulates tool-calling behavior without hitting any
real API. Useful for:
    - Testing AgentRunner's loop logic in this sandbox (no network access
      to real LLM APIs here).
    - As a reference implementation showing exactly what `complete()`
      must return for the agent loop to work.

Simulated behavior: looks at the latest user message for keywords and
decides whether to emit a tool call or a final answer. On the second
pass (once a tool result message is present), it always returns a final
answer using the tool result.
"""

from __future__ import annotations

import re
from typing import Any, Dict, Iterator, List, Optional

from core.base_provider import BaseProvider
from core.request import GenericRequest
from core.response import GenericResponse
from core.streaming import StreamChunk


class MockProvider(BaseProvider):
    name = "mock"

    def supports_tool_calling(self) -> bool:
        return True

    def supports_streaming(self) -> bool:
        return True

    def stream_complete(self, request: GenericRequest) -> Iterator[StreamChunk]:
        """Fakes token-by-token streaming by chopping the mock response
        into words — useful for exercising streaming consumer code with
        no network/API keys."""
        response = self.complete(request)
        words = response.text.split(" ")
        for i, word in enumerate(words):
            is_last = i == len(words) - 1
            yield StreamChunk(
                delta=(word + ("" if is_last else " ")),
                is_final=is_last,
                finish_reason="stop" if is_last else None,
            )

    def complete(self, request: GenericRequest) -> GenericResponse:
        messages = request.get_messages()

        # If the most recent message is a tool result, synthesize a final
        # natural-language answer instead of calling another tool.
        if messages and messages[-1].get("role") == "tool":
            tool_result = messages[-1].get("content", "")
            return GenericResponse(
                text=f"Based on the tool result, here's the answer: {tool_result}",
                provider=self.name,
                model="mock-v1",
                tool_calls=None,
                raw={"messages": messages},
            )

        latest_user_msg = self._latest_user_text(messages)
        tool_calls = self._detect_tool_calls(latest_user_msg, request.tools)

        if tool_calls:
            return GenericResponse(
                text="",
                provider=self.name,
                model="mock-v1",
                tool_calls=tool_calls,
                raw={"messages": messages},
            )

        return GenericResponse(
            text=f"(mock) You said: {latest_user_msg}",
            provider=self.name,
            model="mock-v1",
            tool_calls=None,
            raw={"messages": messages},
        )

    @staticmethod
    def _latest_user_text(messages: List[Dict[str, Any]]) -> str:
        for m in reversed(messages):
            if m.get("role") == "user":
                return m.get("content", "")
        return ""

    @staticmethod
    def _detect_tool_calls(
        text: str, available_tools: Optional[List[Dict[str, Any]]]
    ) -> List[Dict[str, Any]]:
        """Very naive keyword-based simulation of an LLM deciding to call a tool."""
        if not available_tools:
            return []

        tool_names = {t["function"]["name"] for t in available_tools if "function" in t}
        calls: List[Dict[str, Any]] = []

        if "calculator" in tool_names:
            match = re.search(r"[\d\.\s\+\-\*/%\(\)]{3,}", text)
            if match and any(c.isdigit() for c in match.group()):
                expr = match.group().strip()
                calls.append({"name": "calculator", "arguments": {"expression": expr}})

        if "weather" in tool_names and "weather" in text.lower():
            city_match = re.search(r"in ([A-Za-z\s]+)", text)
            city = city_match.group(1).strip() if city_match else "Chennai"
            calls.append({"name": "weather", "arguments": {"city": city}})

        if "web_search" in tool_names and (
            "search" in text.lower() or "latest" in text.lower()
        ):
            calls.append({"name": "web_search", "arguments": {"query": text}})

        return calls
