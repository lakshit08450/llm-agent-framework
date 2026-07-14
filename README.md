# LLM Agent Framework

Agent framework built on top of the existing Router/Provider architecture.
The Router is unchanged — all agent-loop logic lives in a new layer above it.

## Architecture

```
User
  |
  v
ConversationMemory (optional) --- seeds/persists conversation across .run() calls
  |
  v
AgentRunner  ---------------------- logs: provider, response_time, tool_calls, usage
  |                                 raises: AuthenticationError / RateLimitError /
  |                                         UnknownProviderError / ToolExecutionError
  v
Router                              <- UNCHANGED
  |
  v
Provider Registry                   <- unchanged pattern, 7 real providers + mock
  |
  v
Provider Adapter  ------------------ complete()          -> GenericResponse
  |                                  stream_complete()   -> Iterator[StreamChunk]
  v                                     (native for OpenAI/Anthropic/mock,
LLM API                                  fallback-to-complete() for the rest)
  |
  v
GenericResponse (text, tool_calls, usage)
  |
  v
AgentRunner: tool_calls? --no--> return final answer (+ persist to memory)
      |yes
      v
ToolRegistry executes -> tool result appended -> loop back to Router
```

**New modules added on top of the existing architecture** (nothing above was
rewritten — `router.py` is untouched):

| Module | Purpose |
|---|---|
| `memory/conversation_memory.py` | Optional session-scoped message history |
| `core/streaming.py` | `StreamChunk` + fallback generator |
| `core/exceptions.py` | Common exception hierarchy across all providers |
| `core/logger.py` | Centralized logger factory |
| `tests/` | Unit tests for router, tools, and the agent loop |

## Folder structure

```
llm_framework/
├── core/
│   ├── request.py         GenericRequest (+tools, +messages)
│   ├── response.py         GenericResponse (+tool_calls, +usage)
│   ├── base_provider.py    BaseProvider (+stream_complete, +supports_streaming)
│   ├── registry.py         ProviderRegistry (raises UnknownProviderError)
│   ├── router.py           Router (UNCHANGED)
│   ├── keystore.py         KeyStore (raises AuthenticationError, .env auto-load)
│   ├── streaming.py         NEW — StreamChunk + fallback generator
│   ├── exceptions.py        NEW — common exception hierarchy
│   └── logger.py            NEW — centralized logger factory
├── providers/
│   ├── openai_provider.py       native tool calling + native streaming + usage
│   ├── anthropic_provider.py    native tool calling + native streaming + usage
│   ├── gemini_provider.py       native tool calling (fallback streaming)
│   ├── groq_provider.py         OpenAI-compatible (fallback streaming)
│   ├── mistral_provider.py      OpenAI-compatible (fallback streaming)
│   ├── openrouter_provider.py   OpenAI-compatible (fallback streaming)
│   ├── ollama_provider.py       fallback tool parsing (fallback streaming)
│   └── mock_provider.py         no API needed — native streaming for testing
├── tools/
│   ├── base_tool.py        ToolDefinition abstraction
│   ├── registry.py         ToolRegistry
│   ├── calculator.py       safe AST-based arithmetic
│   ├── weather.py          Open-Meteo (no key required)
│   └── web_search.py       DuckDuckGo instant answers (no key required)
├── agent/
│   ├── tool_call_parser.py normalizes tool_calls across providers + text fallback
│   ├── prompt_builder.py   attaches tool schemas (native) or system-prompt (fallback)
│   └── agent_runner.py     the agent loop + memory integration + logging
├── memory/
│   └── conversation_memory.py   NEW — session-scoped message history
├── tests/                        NEW — unit tests (stdlib unittest, no extra deps)
│   ├── test_router.py
│   ├── test_tools.py
│   └── test_agent_runner.py
└── examples/
    └── run_agent.py         end-to-end demo (uses mock provider, no keys needed)
```

## Common tool-call format

Every provider adapter normalizes into:

```json
{
    "tool_calls": [
        {"id": "call_1_0", "name": "calculator", "arguments": {"expression": "2+2"}}
    ]
}
```

`id` is used to correlate tool results back to the correct call for
providers that require it (OpenAI, Anthropic). Providers/parsers that
don't naturally produce one (Ollama, Gemini) get a synthetic id assigned
by `AgentRunner`.

## Quick start (no API keys needed)

```bash
pip install -r requirements.txt   # only needed for real providers
export PYTHONPATH=.
python3 examples/run_agent.py
```

This runs the full loop against `mock_provider`, which simulates a
tool-calling LLM so you can see the loop work without any keys.

## Setting up API keys (.env)

```bash
cp .env.example .env
# then fill in whichever keys you actually need, e.g.:
# OPENAI_API_KEY=sk-...
```

`KeyStore` auto-loads `.env` on import (via `python-dotenv`), so keys are
available as soon as you import anything from `core` — no manual
`export` needed. `.env` is git-ignored so you won't accidentally commit
secrets.

## Using a real provider

```python
from agent.agent_runner import AgentRunner
from core.registry import build_default_registry
from core.router import Router
from tools.registry import build_default_registry as build_default_tools
from core.keystore import KeyStore

KeyStore.set("OPENAI_API_KEY", "sk-...")   # or export as an env var instead

router = Router(build_default_registry())
agent = AgentRunner(router=router, tool_registry=build_default_tools())

result = agent.run("What's 15% of 340?", provider_name="openai")
print(result.final_text)
```

Swap `provider_name` for `"anthropic"`, `"gemini"`, `"groq"`, `"mistral"`,
`"openrouter"`, or `"ollama"` — same call, same loop, same tools.

## Conversation memory (multi-turn chat)

```python
from memory.conversation_memory import ConversationMemory

memory = ConversationMemory()
agent = AgentRunner(router=router, tool_registry=tool_registry, memory=memory)

agent.run("My favorite number is 7.", provider_name="openai")
agent.run("What number did I just mention?", provider_name="openai")  # remembers turn 1
```

Omit `memory` entirely and behavior is unchanged from before — each
`.run()` call starts a fresh, throwaway conversation.

## Streaming

```python
provider = router._registry.get("openai")
request = GenericRequest(prompt="Tell me a story", messages=[{"role": "user", "content": "Tell me a story"}])

for chunk in provider.stream_complete(request):
    print(chunk.delta, end="", flush=True)
```

`OpenAIProvider`, `AnthropicProvider`, and `MockProvider` stream natively.
Every other provider (Gemini, Groq, Mistral, OpenRouter, Ollama) still
works with the exact same call — they fall back to yielding the full
response as one chunk until they get native streaming added the same way.
Check `provider.supports_streaming()` if you need to know which mode
you're getting.

## Exception handling

```python
from core.exceptions import AuthenticationError, RateLimitError, UnknownProviderError

try:
    result = agent.run("Hello", provider_name="openai")
except AuthenticationError:
    print("Check your OPENAI_API_KEY in .env")
except RateLimitError:
    print("Slow down or wait before retrying")
except UnknownProviderError:
    print("That provider name isn't registered")
```

All framework exceptions inherit from `LLMFrameworkError`, so
`except LLMFrameworkError:` catches anything the framework raises
regardless of which provider triggered it.

## Logging

```bash
export LLM_FRAMEWORK_LOG_LEVEL=INFO   # or DEBUG, WARNING, etc.
python3 examples/run_agent.py
```

`AgentRunner` logs the provider used, response time per LLM call, every
tool call (name, arguments, duration, error), and token usage when the
provider reports it (currently OpenAI and Anthropic).

## Running tests

```bash
export PYTHONPATH=.
python3 -m unittest discover -s tests -v
```

All tests run against `mock_provider` — no API keys or network access
required. Covers: routing + unknown-provider errors, calculator
correctness + unsafe-expression rejection, tool registry behavior, and
the full agent loop (tool round-trip, max-iteration cap, memory
persistence across calls).

## Adding a new tool

```python
from tools.base_tool import ToolDefinition

my_tool = ToolDefinition(
    name="my_tool",
    description="What it does, so the LLM knows when to call it.",
    parameters={
        "type": "object",
        "properties": {"arg1": {"type": "string"}},
        "required": ["arg1"],
    },
    run=lambda arg1: {"result": arg1.upper()},
)
```

Register it: `tool_registry.register(my_tool)` — every provider picks it
up automatically since schema conversion happens generically.

## Notes / known limitations

- `core/base_provider.py`, `registry.py`, `router.py`, `keystore.py` are
  written as reasonable defaults since the original files weren't
  available when this was built — if your real versions differ, port
  over `supports_tool_calling()` / `stream_complete()` on `BaseProvider`
  and the `tools`/`messages` fields on `GenericRequest` / `tool_calls`/
  `usage` on `GenericResponse`, and everything else works unchanged.
- `weather.py` (Open-Meteo) and `web_search.py` (DuckDuckGo) are
  no-API-key defaults, good for getting started; swap in a keyed
  provider via `KeyStore` for production-quality results.
- `AgentRunner.max_iterations` defaults to 5 — raise it for tasks that
  legitimately need more tool round-trips.
- Streaming + tool-calling aren't combined yet: if `request.tools` is
  set, `stream_complete()` on OpenAI/Anthropic falls back to a single
  non-streaming call rather than trying to stitch together streamed
  tool-call deltas. Plain-text streaming (no tools) is fully native.
- `ToolDefinition.execute()` still catches exceptions and returns a
  structured error dict by default (so one bad tool call doesn't kill
  the agent loop) rather than raising `ToolExecutionError` — that
  exception type is available for callers who want stricter fail-fast
  behavior, or for tools that intentionally raise.
- `ConversationMemory` is in-memory only (a Python list) — swap it for a
  Redis/SQLite-backed subclass later without touching `AgentRunner`,
  since it only depends on `add()` / `add_message()` / `get_messages()`.
