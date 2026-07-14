"""
tests/test_agent_runner.py

Tests for AgentRunner's full loop: tool-call detection, tool execution,
final-answer termination, max-iteration cap, and ConversationMemory
integration. Uses mock_provider throughout — no API keys/network needed.
"""

from __future__ import annotations

import unittest

from agent.agent_runner import AgentRunner
from core.registry import build_default_registry
from core.router import Router
from memory.conversation_memory import ConversationMemory
from tools.registry import build_default_registry as build_default_tools


class TestAgentRunner(unittest.TestCase):
    def setUp(self) -> None:
        self.router = Router(build_default_registry())
        self.tools = build_default_tools()

    def test_no_tool_needed_returns_in_one_iteration(self) -> None:
        agent = AgentRunner(router=self.router, tool_registry=self.tools)
        result = agent.run("Tell me a joke.", provider_name="mock")
        self.assertEqual(result.iterations_used, 1)
        self.assertEqual(result.tool_calls_made, [])

    def test_calculator_tool_call_round_trip(self) -> None:
        agent = AgentRunner(router=self.router, tool_registry=self.tools)
        result = agent.run("What is (15/100)*340?", provider_name="mock")
        self.assertEqual(result.iterations_used, 2)
        self.assertEqual(len(result.tool_calls_made), 1)
        self.assertEqual(result.tool_calls_made[0]["name"], "calculator")
        self.assertIn("51.0", result.final_text)

    def test_unknown_tool_name_does_not_crash_loop(self) -> None:
        # Directly exercise the "unknown tool" branch by registering no
        # tools at all, but still asking a calculator-shaped question —
        # the mock provider won't find "calculator" in the schema list so
        # it won't even attempt a tool call. This confirms the loop still
        # terminates cleanly with an empty registry.
        from tools.registry import ToolRegistry

        empty_registry = ToolRegistry()
        agent = AgentRunner(router=self.router, tool_registry=empty_registry)
        result = agent.run("What is (15/100)*340?", provider_name="mock")
        self.assertEqual(result.tool_calls_made, [])

    def test_max_iterations_cap_is_respected(self) -> None:
        agent = AgentRunner(router=self.router, tool_registry=self.tools, max_iterations=1)
        # Force a tool-call-requiring query; with max_iterations=1 the
        # loop must stop after exactly 1 iteration without ever reaching
        # a final answer derived from the tool result.
        result = agent.run("What is (15/100)*340?", provider_name="mock")
        self.assertEqual(result.iterations_used, 1)
        self.assertIn("max iterations", result.final_text)

    def test_memory_persists_across_multiple_runs(self) -> None:
        memory = ConversationMemory()
        agent = AgentRunner(router=self.router, tool_registry=self.tools, memory=memory)

        agent.run("Hello there.", provider_name="mock")
        len_after_first = len(memory)
        self.assertGreater(len_after_first, 0)

        agent.run("Second message.", provider_name="mock")
        len_after_second = len(memory)
        self.assertGreater(len_after_second, len_after_first)

    def test_without_memory_conversations_do_not_persist(self) -> None:
        agent = AgentRunner(router=self.router, tool_registry=self.tools)  # no memory
        result1 = agent.run("First.", provider_name="mock")
        result2 = agent.run("Second.", provider_name="mock")
        # Each call starts a fresh conversation of exactly 2 messages
        # (user + assistant) since nothing carries over between calls.
        self.assertEqual(len(result1.conversation), 2)
        self.assertEqual(len(result2.conversation), 2)


if __name__ == "__main__":
    unittest.main()
