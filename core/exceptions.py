"""
core/exceptions.py

Custom exception hierarchy so callers can catch framework-level errors
without needing to know which provider SDK raised what. Provider
adapters translate their SDK-specific exceptions into these via
`translate_provider_exception()` below.
"""

from __future__ import annotations

from typing import Optional


class LLMFrameworkError(Exception):
    """Base class for all framework-raised exceptions."""

    def __init__(self, message: str, provider: Optional[str] = None) -> None:
        self.provider = provider
        super().__init__(f"[{provider}] {message}" if provider else message)


class AuthenticationError(LLMFrameworkError):
    """Missing or invalid API key/credentials."""


class RateLimitError(LLMFrameworkError):
    """Provider rejected the request due to rate limiting/quota."""


class UnknownProviderError(LLMFrameworkError):
    """Requested a provider name that isn't registered."""


class ToolExecutionError(LLMFrameworkError):
    """A tool raised an unrecoverable error during execution.

    Note: ToolDefinition.execute() catches exceptions and returns a
    structured error dict by default (so one bad tool call doesn't kill
    the whole agent loop). This exception type exists for callers who
    want to opt into stricter fail-fast behavior, or for tools that
    intentionally raise instead of returning an error dict.
    """


def translate_provider_exception(exc: Exception, provider: str) -> LLMFrameworkError:
    """
    Best-effort mapping from a provider SDK's native exception into one
    of our common exception types, based on class name / HTTP status
    (avoids importing every SDK's exception classes just to do isinstance
    checks — SDKs may or may not be installed).
    """
    exc_name = type(exc).__name__
    status_code = getattr(exc, "status_code", None)

    if "Authentication" in exc_name or "PermissionDenied" in exc_name or status_code == 401:
        return AuthenticationError(str(exc), provider=provider)

    if "RateLimit" in exc_name or status_code == 429:
        return RateLimitError(str(exc), provider=provider)

    return LLMFrameworkError(str(exc), provider=provider)
