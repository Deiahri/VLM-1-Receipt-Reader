"""
env.py — typed, validated access to environment variables.

Loads variables from the project's .env file (if present) plus the process
environment, then exposes them through a single `env` object. Every variable
is required: referencing one that isn't set raises RuntimeError at access
time, so a missing key fails loudly where it's used instead of silently
becoming None deep inside an API call.

    from env import env
    client = Anthropic(api_key=env.ANTHROPIC_API_KEY)

To add a new variable, give it an entry in .env / .env.example and a property
on _Env below — that's the single source of truth for what the app expects.
"""

import os
from pathlib import Path

from dotenv import load_dotenv

# Load the .env sitting next to this file, regardless of the working directory.
# Existing shell variables take precedence (override=False is the default), so
# an exported ANTHROPIC_API_KEY still wins over the file.
load_dotenv(Path(__file__).resolve().parent / ".env")


def _require(name: str) -> str:
    value = os.environ.get(name)
    if not value:
        raise RuntimeError(
            f"Missing required environment variable {name!r}. "
            f"Set it in your .env file (see .env.example) or export it in your shell."
        )
    return value


class _Env:
    """Lazily-validated environment variables — access a field to read it;
    an unset variable raises RuntimeError at that point."""

    @property
    def ANTHROPIC_API_KEY(self) -> str:
        return _require("ANTHROPIC_API_KEY")


env = _Env()
