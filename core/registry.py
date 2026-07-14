"""
core/registry.py

ASSUMED DEFAULT — replace with your actual provider registry if it
differs. Same factory pattern as tools/registry.py: name -> instance.
"""

from __future__ import annotations

from typing import Callable, Dict

from core.base_provider import BaseProvider
from core.exceptions import UnknownProviderError


class ProviderRegistry:
    def __init__(self) -> None:
        self._factories: Dict[str, Callable[[], BaseProvider]] = {}

    def register(self, name: str, factory: Callable[[], BaseProvider]) -> None:
        self._factories[name] = factory

    def get(self, name: str) -> BaseProvider:
        if name not in self._factories:
            raise UnknownProviderError(
                f"Unknown provider '{name}'. Registered: {list(self._factories)}"
            )
        return self._factories[name]()

    def names(self):
        return list(self._factories.keys())


def build_default_registry() -> ProviderRegistry:
    """
    Lazy imports to avoid pulling in every provider's SDK dependency
    unless it's actually registered/used.
    """
    registry = ProviderRegistry()

    def _register_if_available(name, module_path, class_name):
        try:
            module = __import__(module_path, fromlist=[class_name])
            provider_class = getattr(module, class_name)
            registry.register(name, provider_class)
        except Exception:
            # Provider SDK not installed / not yet implemented — skip silently.
            pass

    _register_if_available("openai", "providers.openai_provider", "OpenAIProvider")
    _register_if_available("anthropic", "providers.anthropic_provider", "AnthropicProvider")
    _register_if_available("gemini", "providers.gemini_provider", "GeminiProvider")
    _register_if_available("groq", "providers.groq_provider", "GroqProvider")
    _register_if_available("mistral", "providers.mistral_provider", "MistralProvider")
    _register_if_available("openrouter", "providers.openrouter_provider", "OpenRouterProvider")
    _register_if_available("ollama", "providers.ollama_provider", "OllamaProvider")
    _register_if_available("mock", "providers.mock_provider", "MockProvider")

    return registry
