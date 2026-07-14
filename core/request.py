"""
core/request.py

Generic, provider-independent request object. This is what the Router
passes to a Provider Adapter, which then translates it into whatever
shape that provider's SDK/API expects.

Extended (for the agent framework) with:
    - messages: full conversation history, so multi-turn tool exchanges
      have somewhere to live. If you previously only had `prompt: str`,
      that's kept too for backward compatibility — providers should
      prefer `messages` when present and fall back to wrapping `prompt`
      into a single user message otherwise.
    - tools: list of provider-formatted tool schemas to advertise to the
      LLM. Populated by agent/prompt_builder.py. None/[] means "no tools
      offered this call" — plain chat still works exactly as before.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class GenericRequest:
    # --- existing fields (kept for backward compatibility) ---
    prompt: str
    model: Optional[str] = None
    temperature: float = 0.7
    max_tokens: Optional[int] = None
    extra_params: Dict[str, Any] = field(default_factory=dict)

    # --- new, for agent/tool-calling support ---
    messages: Optional[List[Dict[str, Any]]] = None
    tools: Optional[List[Dict[str, Any]]] = None

    def get_messages(self) -> List[Dict[str, Any]]:
        """
        Normalizes access: if `messages` was explicitly set (multi-turn /
        tool-loop case), use it. Otherwise wrap `prompt` into a single
        user message so single-shot callers keep working unchanged.
        """
        if self.messages is not None:
            return self.messages
        return [{"role": "user", "content": self.prompt}]

    def has_tools(self) -> bool:
        return bool(self.tools)
