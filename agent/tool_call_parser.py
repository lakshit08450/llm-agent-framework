"""
agent/tool_call_parser.py

Two jobs:
    1. normalize(): confirm/clean a GenericResponse.tool_calls list into
       strictly the common shape:
           [{"name": "...", "arguments": {...}}, ...]
       Most native providers already produce this correctly in their
       adapter, so this is mostly a defensive pass.
    2. parse_from_text(): fallback extraction for providers with no native
       tool-calling (Ollama), where the model was instructed via
       prompt_builder to emit a JSON block matching the common tool-call
       format inside its plain-text response.
"""

from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Optional


def normalize(tool_calls: Optional[List[Dict[str, Any]]]) -> List[Dict[str, Any]]:
    if not tool_calls:
        return []

    normalized = []
    for call in tool_calls:
        name = call.get("name")
        arguments = call.get("arguments", {})

        if not name:
            continue  # malformed, skip rather than crash the loop

        # Arguments sometimes arrive as a JSON string (common with OpenAI-
        # style APIs) rather than a dict — parse defensively.
        if isinstance(arguments, str):
            try:
                arguments = json.loads(arguments)
            except json.JSONDecodeError:
                arguments = {}

        entry = {"name": name, "arguments": arguments}
        # Preserve provider-issued call id if present (OpenAI/Anthropic
        # both hand back an id that the tool RESULT message must echo
        # back exactly). If absent, agent_runner assigns a synthetic one.
        if call.get("id"):
            entry["id"] = call["id"]

        normalized.append(entry)

    return normalized


_JSON_BLOCK_RE = re.compile(r"\{.*\"tool_calls\"\s*:\s*\[.*?\]\s*\}", re.DOTALL)


def parse_from_text(text: str) -> List[Dict[str, Any]]:
    """
    Looks for a JSON object matching {"tool_calls": [...]} embedded
    anywhere in a plain-text LLM response (used for fallback/no-native-
    tool-calling providers like Ollama). Returns [] if nothing valid found
    — that's treated as "final answer, no tool call".
    """
    match = _JSON_BLOCK_RE.search(text)
    if not match:
        return []

    try:
        payload = json.loads(match.group())
        return normalize(payload.get("tool_calls"))
    except json.JSONDecodeError:
        return []


def strip_tool_call_json(text: str) -> str:
    """
    Removes an embedded tool-call JSON block from text, so if a fallback
    model emits both prose and a JSON block, we don't show raw JSON to
    the end user in the rare case it's needed for display.
    """
    return _JSON_BLOCK_RE.sub("", text).strip()
