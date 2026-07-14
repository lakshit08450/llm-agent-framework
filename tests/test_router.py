"""
tests/test_router.py

Tests for Router + ProviderRegistry. Uses mock_provider so no API keys
or network access are needed.
"""

from __future__ import annotations

import unittest

from core.exceptions import UnknownProviderError
from core.registry import build_default_registry
from core.request import GenericRequest
from core.router import Router


class TestRouter(unittest.TestCase):
    def setUp(self) -> None:
        self.registry = build_default_registry()
        self.router = Router(self.registry)

    def test_routes_to_mock_provider(self) -> None:
        request = GenericRequest(prompt="hello", messages=[{"role": "user", "content": "hello"}])
        response = self.router.route("mock", request)
        self.assertIn("hello", response.text)
        self.assertEqual(response.provider, "mock")

    def test_unknown_provider_raises(self) -> None:
        request = GenericRequest(prompt="hello")
        with self.assertRaises(UnknownProviderError):
            self.router.route("definitely_not_a_real_provider", request)

    def test_registry_lists_expected_providers(self) -> None:
        names = self.registry.names()
        for expected in [
            "openai",
            "anthropic",
            "gemini",
            "groq",
            "mistral",
            "openrouter",
            "ollama",
            "mock",
        ]:
            self.assertIn(expected, names)


if __name__ == "__main__":
    unittest.main()
