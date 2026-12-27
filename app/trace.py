"""Step-by-step events for the "How it works" panel.

Ingest, search and the agent accept an optional `emit` callable and report what they
did as small JSON-ready dicts. Nothing is reported when no callable is given.
"""

import time
from collections.abc import Callable

Emit = Callable[[dict], None]

PREVIEW_CHARS = 160


def preview(text: str) -> str:
    return text if len(text) <= PREVIEW_CHARS else text[:PREVIEW_CHARS].rstrip() + "…"


def elapsed_ms(start: float) -> float:
    """Milliseconds since `start` (a time.perf_counter() value), to one decimal."""
    return round((time.perf_counter() - start) * 1000, 1)
