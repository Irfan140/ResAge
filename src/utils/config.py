"""Centralized environment / settings loading.

Load order (first found wins for each variable):
  1. Actual process environment
  2. `.env` (local, gitignored)
  3. `.env.development` (local dev defaults, gitignored)

Copy `.env.example` to one of the above to get started.
"""

import os
from pathlib import Path
from dotenv import load_dotenv

_BASE_DIR = Path(__file__).resolve().parent.parent.parent

# Load local files if present. `override=False` (default) keeps real env vars winning.
load_dotenv(_BASE_DIR / ".env", override=False)
load_dotenv(_BASE_DIR / ".env.development", override=False)


def _get_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, str(default)))
    except (TypeError, ValueError):
        return default


def _get_float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, str(default)))
    except (TypeError, ValueError):
        return default


OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY", "")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o")
MODEL_TEMPERATURE = _get_float("MODEL_TEMPERATURE", 0.0)
TAVILY_MAX_RESULTS = _get_int("TAVILY_MAX_RESULTS", 3)
MAX_NUM_TURNS = _get_int("MAX_NUM_TURNS", 2)
MAX_ANALYSTS = _get_int("MAX_ANALYSTS", 3)

# Custom types persisted in graph checkpoints must be registered with the
# checkpoint serializer, otherwise LangGraph warns on every load (and will
# block deserialization entirely in a future version).
_MSGPACK_ALLOWLIST = [("src.utils.objects", "Analyst")]


def checkpoint_serializer():
    from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer

    return JsonPlusSerializer(allowed_msgpack_modules=_MSGPACK_ALLOWLIST)


def make_checkpointer():
    """Build an in-memory checkpointer with our state types registered."""
    from langgraph.checkpoint.memory import InMemorySaver

    return InMemorySaver(serde=checkpoint_serializer())


def require_api_keys(*, web_search: bool = True) -> None:
    """Raise a helpful error if required keys are missing."""
    missing = [
        name
        for name, value in (
            ("OPENAI_API_KEY", OPENAI_API_KEY),
            ("TAVILY_API_KEY", TAVILY_API_KEY),
        )
        if (web_search or name == "OPENAI_API_KEY") and not value.strip()
    ]
    if missing:
        raise RuntimeError(
            f"Missing required environment variable(s): {', '.join(missing)}. "
            "Copy `.env.example` to `.env` (or `.env.development`) and fill in your keys."
        )
