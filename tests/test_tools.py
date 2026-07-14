"""
tests/test_tools.py

Tests for ToolDefinition, ToolRegistry, and the calculator tool
(pure-Python, no network — weather/web_search need external APIs so
they're exercised only indirectly via the agent loop tests).
"""

from __future__ import annotations

import unittest

from tools.base_tool import ToolDefinition
from tools.calculator import calculator_tool
from tools.registry import ToolRegistry, build_default_registry


class TestCalculatorTool(unittest.TestCase):
    def test_basic_arithmetic(self) -> None:
        result = calculator_tool.execute({"expression": "2 + 2"})
        self.assertEqual(result["result"], 4)

    def test_percentage_style_expression(self) -> None:
        result = calculator_tool.execute({"expression": "(15/100)*340"})
        self.assertEqual(result["result"], 51.0)

    def test_rejects_unsafe_expression(self) -> None:
        # __import__('os').system(...) style payloads must not execute —
        # the AST-based evaluator should just fail to parse/evaluate it.
        result = calculator_tool.execute({"expression": "__import__('os').system('echo hi')"})
        self.assertIn("error", result)

    def test_execute_handles_missing_argument_gracefully(self) -> None:
        result = calculator_tool.execute({})
        self.assertIn("error", result)


class TestToolRegistry(unittest.TestCase):
    def setUp(self) -> None:
        self.registry = build_default_registry()

    def test_default_tools_registered(self) -> None:
        self.assertEqual(
            set(self.registry.names()), {"calculator", "weather", "web_search"}
        )

    def test_get_returns_none_for_unknown_tool(self) -> None:
        self.assertIsNone(self.registry.get("does_not_exist"))

    def test_duplicate_registration_raises(self) -> None:
        registry = ToolRegistry()
        registry.register(calculator_tool)
        with self.assertRaises(ValueError):
            registry.register(calculator_tool)

    def test_openai_schema_shape(self) -> None:
        schemas = self.registry.to_openai_schemas()
        names = {s["function"]["name"] for s in schemas}
        self.assertEqual(names, {"calculator", "weather", "web_search"})

    def test_custom_tool_registers_and_executes(self) -> None:
        custom = ToolDefinition(
            name="shout",
            description="Uppercases text.",
            parameters={
                "type": "object",
                "properties": {"text": {"type": "string"}},
                "required": ["text"],
            },
            run=lambda text: text.upper(),
        )
        registry = ToolRegistry()
        registry.register(custom)
        self.assertEqual(registry.get("shout").execute({"text": "hi"}), "HI")


if __name__ == "__main__":
    unittest.main()
