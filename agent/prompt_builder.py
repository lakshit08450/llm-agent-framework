"""
agent/prompt_builder.py

Given a ToolRegistry and a provider, decides HOW to advertise tools:
    - Native tool-calling providers (supports_tool_calling() == True):
      attach schemas to request.tools (OpenAI-style shape, which OpenAI,
      Groq, OpenRouter, and Mistral's OpenAI-compat mode consume as-is;
      Anthropic/Gemini adapters translate it internally to their own
      shape).
    - Fallback providers (no native tool-calling, e.g. Ollama): inject a
      system message listing tools and demanding the exact common JSON
      format for a tool call, instead of populating request.tools.

This keeps the Router/provider layer untouched for plain chat — tools
are opt-in extras layered on top of an existing GenericRequest.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from core.base_provider import BaseProvider
from core.request import GenericRequest
from tools.registry import ToolRegistry

_FALLBACK_INSTRUCTIONS = """You have access to the following tools:

{tool_list}

If you need to use a tool to answer the user, respond with ONLY a JSON \
object in exactly this format and nothing else:

{{"tool_calls": [{{"name": "<tool_name>", "arguments": {{...}}}}]}}

If you do NOT need a tool, just answer normally in plain text.
"""


def build_request(
    user_query: str,
    provider: BaseProvider,
    tool_registry: ToolRegistry,
    conversation: Optional[List[Dict[str, Any]]] = None,
) -> GenericRequest:
    """
    Builds a GenericRequest for one turn of the agent loop.

    Args:
        user_query: only used to seed a brand-new conversation. Ignored
            if `conversation` is already provided (i.e. we're mid-loop).
        provider: the resolved provider instance, used to decide native
            vs fallback tool exposure.
        tool_registry: source of available tools.
        conversation: existing message history for multi-turn/tool-loop
            continuation. None means "start a new conversation".
    """
    messages = conversation if conversation is not None else [
        {"role": "user", "content": user_query}
    ]

    if not tool_registry.all_tools():
        return GenericRequest(prompt=user_query, messages=messages, tools=None)

    if provider.supports_tool_calling():
        return GenericRequest(
            prompt=user_query,
            messages=messages,
            tools=tool_registry.to_openai_schemas(),
        )

    # Fallback path: no native tool-calling, inject instructions as a
    # system message (only once, at the start of the conversation).
    has_system_instructions = any(
        m.get("role") == "system" and "tool_calls" in m.get("content", "")
        for m in messages
    )
    if not has_system_instructions:
        system_msg = {
            "role": "system",
            "content": _FALLBACK_INSTRUCTIONS.format(
                tool_list=tool_registry.to_text_block()
            ),
        }
        messages = [system_msg] + messages

    return GenericRequest(prompt=user_query, messages=messages, tools=None)
