"""
core/keystore.py

ASSUMED DEFAULT — replace with your actual KeyStore if it differs.

Simple env-var backed API key store. Providers call KeyStore.get(name)
to fetch their API key rather than reading os.environ directly, so key
resolution logic (env var, .env file, secrets manager, etc.) stays in
one place.

Auto-loads a .env file (if python-dotenv is installed and a .env file
exists) the first time this module is imported, so keys in .env become
available via os.environ without the user having to `export` them
manually every session.
"""

from __future__ import annotations

import os
from typing import Optional

try:
    from dotenv import load_dotenv  # pip install python-dotenv

    load_dotenv()  # looks for a .env file in cwd (or parent dirs) and loads it
except ImportError:
    # python-dotenv not installed — .env won't auto-load, but explicit
    # `export VAR=...` or KeyStore.set(...) still work fine.
    pass


class KeyStore:
    _overrides: dict[str, str] = {}

    @classmethod
    def get(cls, key_name: str) -> Optional[str]:
        if key_name in cls._overrides:
            return cls._overrides[key_name]
        return os.environ.get(key_name)

    @classmethod
    def set(cls, key_name: str, value: str) -> None:
        """Useful for tests/demos without touching real env vars."""
        cls._overrides[key_name] = value

    @classmethod
    def require(cls, key_name: str) -> str:
        value = cls.get(key_name)
        if not value:
            from core.exceptions import AuthenticationError

            raise AuthenticationError(f"Missing required API key: {key_name}")
        return value
