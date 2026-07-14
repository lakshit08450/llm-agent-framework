"""
agent/agent_runner.py

The agent loop, sitting on top of the (unchanged) Router:

    User query
        -> LLM (via Router)
        -> Tool call? --no--> return final answer
              |yes
              v
        Execute tool(s) via ToolRegistry
        Append tool result(s) to conversation
        -> LLM again (via Router)
        -> ... repeat until no tool call or max_iterations hit
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from agent import tool_call_parser
from agent.prompt_builder import build_request
from core.logger import get_logger
from core.router import Router
from memory.conversation_memory import ConversationMemory
from tools.registry import ToolRegistry

logger = get_logger("agent_runner")


@dataclass
class AgentResult:
    final_text: str
    conversation: List[Dict[str, Any]]
    iterations_used: int
    tool_calls_made: List[Dict[str, Any]] = field(default_factory=list)


class AgentRunner:
    def __init__(
        self,
        router: Router,
        tool_registry: ToolRegistry,
        max_iterations: int = 5,
        memory: Optional[ConversationMemory] = None,
    ) -> None:
        self._router = router
        self._tool_registry = tool_registry
        self._max_iterations = max_iterations
        # Optional — omit it and behavior is identical to before (a fresh,
        # throwaway conversation per .run() call). Pass a ConversationMemory
        # to persist history across multiple .run() calls (multi-turn chat).
        self._memory = memory

    def run(self, user_query: str, provider_name: str) -> AgentResult:
        provider = self._router._registry.get(provider_name)  # noqa: SLF001

        # Seed conversation from memory if present, otherwise start fresh
        # (unchanged behavior when no memory is attached).
        if self._memory is not None:
            conversation: List[Dict[str, Any]] = self._memory.get_messages()
            user_message = {"role": "user", "content": user_query}
            conversation.append(user_message)
            self._memory.add_message(user_message)
        else:
            conversation = [{"role": "user", "content": user_query}]

        all_tool_calls: List[Dict[str, Any]] = []

        for iteration in range(1, self._max_iterations + 1):
            request = build_request(
                user_query=user_query,
                provider=provider,
                tool_registry=self._tool_registry,
                conversation=conversation,
            )

            start_time = time.monotonic()
            response = self._router.route(provider_name, request)
            elapsed = time.monotonic() - start_time

            logger.info(
                "provider=%s iteration=%d response_time=%.3fs usage=%s",
                provider_name,
                iteration,
                elapsed,
                response.usage,
            )

            # Normalize tool calls, covering both native (response.tool_calls)
            # and fallback text-embedded JSON (Ollama-style) providers.
            tool_calls = tool_call_parser.normalize(response.tool_calls)
            if not tool_calls and response.text:
                tool_calls = tool_call_parser.parse_from_text(response.text)

            if not tool_calls:
                final_text = tool_call_parser.strip_tool_call_json(response.text)
                final_message = {"role": "assistant", "content": final_text}
                conversation.append(final_message)
                if self._memory is not None:
                    self._memory.add_message(final_message)
                return AgentResult(
                    final_text=final_text,
                    conversation=conversation,
                    iterations_used=iteration,
                    tool_calls_made=all_tool_calls,
                )

            # Assign a synthetic id to any call that didn't come with one
            # (fallback/text-parsed providers), so assistant/tool messages
            # can reference each other consistently regardless of provider.
            for idx, call in enumerate(tool_calls):
                if not call.get("id"):
                    call["id"] = f"call_{iteration}_{idx}"

            # Record the assistant's tool-call turn in history.
            assistant_tool_message = {
                "role": "assistant",
                "content": "",
                "tool_calls": tool_calls,
            }
            conversation.append(assistant_tool_message)
            if self._memory is not None:
                self._memory.add_message(assistant_tool_message)

            for call in tool_calls:
                all_tool_calls.append(call)
                tool = self._tool_registry.get(call["name"])

                tool_start = time.monotonic()
                if tool is None:
                    result: Any = {"error": f"Unknown tool '{call['name']}'"}
                else:
                    result = tool.execute(call.get("arguments", {}))
                tool_elapsed = time.monotonic() - tool_start

                logger.info(
                    "tool_call name=%s arguments=%s duration=%.3fs error=%s",
                    call["name"],
                    call.get("arguments", {}),
                    tool_elapsed,
                    isinstance(result, dict) and result.get("error"),
                )

                tool_message = {
                    "role": "tool",
                    "name": call["name"],
                    "tool_call_id": call["id"],
                    "content": json.dumps(result, default=str),
                }
                conversation.append(tool_message)
                if self._memory is not None:
                    self._memory.add_message(tool_message)

        # Hard iteration cap reached without a final answer.
        return AgentResult(
            final_text=(
                "Agent stopped: reached max iterations "
                f"({self._max_iterations}) without a final answer."
            ),
            conversation=conversation,
            iterations_used=self._max_iterations,
            tool_calls_made=all_tool_calls,
        )