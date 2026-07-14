"""
core/router.py

ASSUMED DEFAULT — replace with your actual Router if it differs.

Router responsibility stays exactly as in your original architecture:
takes a provider name + GenericRequest, resolves the provider via the
registry, and returns a GenericResponse. It has NO awareness of tools,
agent loops, or multi-turn state — that all lives above it in AgentRunner.
"""

from __future__ import annotations

from core.registry import ProviderRegistry
from core.request import GenericRequest
from core.response import GenericResponse


class Router:
    def __init__(self, registry: ProviderRegistry) -> None:
        self._registry = registry

    def route(self, provider_name: str, request: GenericRequest) -> GenericResponse:
        provider = self._registry.get(provider_name)
        return provider.complete(request)
