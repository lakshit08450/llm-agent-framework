"""
tools/base_tool.py

Defines ToolDefinition: a provider-independent description of a callable tool.

Every concrete tool (calculator, weather, web_search, ...) is just an
instance of ToolDefinition with a `run` function attached. Providers never
see this object directly — they see one of its `to_*_schema()` exports.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict


@dataclass
class ToolDefinition:
    """
    A single tool the agent can call.

    Attributes:
        name: Unique tool identifier. Must match what the LLM is told to
              call and what ToolRegistry looks it up by.
        description: Natural-language description shown to the LLM so it
              knows when to use this tool.
        parameters: JSON Schema (draft-07 style) describing the arguments.
              Example:
                {
                    "type": "object",
                    "properties": {
                        "expression": {"type": "string", "description": "..."}
                    },
                    "required": ["expression"]
                }
        run: The actual Python callable executed when the LLM requests
              this tool. Must accept the parsed arguments as **kwargs and
              return a JSON-serializable result (str, dict, number, etc).
    """

    name: str
    description: str
    parameters: Dict[str, Any]
    run: Callable[..., Any]

    def execute(self, arguments: Dict[str, Any]) -> Any:
        """
        Execute the tool safely, normalizing exceptions into a structured
        error payload rather than letting them propagate and kill the
        agent loop.
        """
        try:
            return self.run(**arguments)
        except TypeError as e:
            # Usually means the LLM passed malformed/missing arguments.
            return {"error": f"Invalid arguments for tool '{self.name}': {e}"}
        except Exception as e:
            return {"error": f"Tool '{self.name}' failed: {e}"}

    # ---- Provider-facing schema exports ----

    def to_openai_schema(self) -> Dict[str, Any]:
        """
        OpenAI-style function schema. Reused as-is by any OpenAI-compatible
        provider (OpenAI, Groq, OpenRouter, Mistral's OpenAI-compat mode).
        """
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }

    def to_anthropic_schema(self) -> Dict[str, Any]:
        """Anthropic Messages API tool schema."""
        return {
            "name": self.name,
            "description": self.description,
            "input_schema": self.parameters,
        }

    def to_gemini_schema(self) -> Dict[str, Any]:
        """Gemini function-calling declaration."""
        return {
            "name": self.name,
            "description": self.description,
            "parameters": self.parameters,
        }

    def to_text_description(self) -> str:
        """
        Fallback for providers with no native tool-calling (e.g. Ollama
        models that don't support function-calling). Used by
        agent/prompt_builder.py to build a system-prompt instruction.
        """
        return (
            f"- {self.name}: {self.description}\n"
            f"  Arguments (JSON schema): {self.parameters}"
        )
