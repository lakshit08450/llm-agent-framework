"""
tools/registry.py

ToolRegistry: central lookup for all available tools, mirroring the same
register/get pattern used by your provider registry (core/registry.py).

AgentRunner and prompt_builder both depend on this to know what tools
exist and how to expose/execute them.
"""

from __future__ import annotations

from typing import Dict, List, Optional

from tools.base_tool import ToolDefinition


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: Dict[str, ToolDefinition] = {}

    def register(self, tool: ToolDefinition) -> None:
        if tool.name in self._tools:
            raise ValueError(f"Tool '{tool.name}' is already registered.")
        self._tools[tool.name] = tool

    def get(self, name: str) -> Optional[ToolDefinition]:
        return self._tools.get(name)

    def has(self, name: str) -> bool:
        return name in self._tools

    def all_tools(self) -> List[ToolDefinition]:
        return list(self._tools.values())

    def names(self) -> List[str]:
        return list(self._tools.keys())

    # ---- Bulk schema exports, used by prompt_builder ----

    def to_openai_schemas(self) -> List[dict]:
        return [t.to_openai_schema() for t in self._tools.values()]

    def to_anthropic_schemas(self) -> List[dict]:
        return [t.to_anthropic_schema() for t in self._tools.values()]

    def to_gemini_schemas(self) -> List[dict]:
        return [t.to_gemini_schema() for t in self._tools.values()]

    def to_text_block(self) -> str:
        """Fallback tool listing for non-tool-calling providers (Ollama)."""
        return "\n".join(t.to_text_description() for t in self._tools.values())


def build_default_registry() -> ToolRegistry:
    """
    Convenience factory: builds a ToolRegistry pre-loaded with the
    built-in tools (calculator, weather, web_search).

    Import is done lazily inside the function to avoid circular imports
    (each tool module imports ToolDefinition from base_tool, not from
    this file).
    """
    from tools.calculator import calculator_tool
    from tools.weather import weather_tool
    from tools.web_search import web_search_tool

    registry = ToolRegistry()
    registry.register(calculator_tool)
    registry.register(weather_tool)
    registry.register(web_search_tool)
    return registry
