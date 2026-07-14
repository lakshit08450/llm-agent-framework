"""
core/response.py

Generic, provider-independent response object. Every Provider Adapter is
responsible for mapping its native API response into this shape.

Extended (for the agent framework) with:
    - tool_calls: normalized to the common format described in the spec:
          [{"name": "...", "arguments": {...}}, ...]
      Populated by the adapter from whatever native tool-call shape that
      provider returns (OpenAI `tool_calls`, Anthropic `tool_use` blocks,
      Gemini `functionCall`, or parsed-from-text for Ollama). Empty list
      or None means "no tool call, this is a final answer."
    - raw: the untouched provider response, kept for debugging.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class GenericResponse:
    # --- existing fields (kept for backward compatibility) ---
    text: str
    provider: Optional[str] = None
    model: Optional[str] = None
    raw: Optional[Any] = None

    # --- new, for agent/tool-calling support ---
    tool_calls: Optional[List[Dict[str, Any]]] = None

    # --- new, for logging/cost tracking ---
    # Expected shape when populated: {"prompt_tokens": int, "completion_tokens": int,
    # "total_tokens": int}. None means the provider didn't report usage.
    usage: Optional[Dict[str, int]] = None

    def has_tool_calls(self) -> bool:
        return bool(self.tool_calls)
