"""
memory/conversation_memory.py

Simple in-memory conversation store. Holds the same message shape
AgentRunner already builds internally ({"role", "content", ...}), so it
can be dropped in as the seed/sink for AgentRunner's conversation list
with no format translation needed.

This is intentionally minimal (a list in RAM) — swap `ConversationMemory`
for a subclass backed by Redis/SQLite/etc. later without touching
AgentRunner, since it only depends on `add()` / `get_messages()` / `clear()`.
"""

from __future__ import annotations

from typing import Any, Dict, List


class ConversationMemory:
    def __init__(self) -> None:
        self._messages: List[Dict[str, Any]] = []

    def add(self, role: str, content: str, **kwargs: Any) -> None:
        """
        Store one message. Extra fields (tool_calls, tool_call_id, name,
        etc.) are passed through via kwargs so tool/assistant tool-call
        messages round-trip exactly like AgentRunner already builds them.
        """
        message: Dict[str, Any] = {"role": role, "content": content}
        message.update(kwargs)
        self._messages.append(message)

    def add_message(self, message: Dict[str, Any]) -> None:
        """Store an already-built message dict as-is (used by AgentRunner
        to persist assistant/tool turns without reshaping them)."""
        self._messages.append(message)

    def get_messages(self) -> List[Dict[str, Any]]:
        return list(self._messages)

    def clear(self) -> None:
        self._messages.clear()

    def __len__(self) -> int:
        return len(self._messages)
