"""Persistent state memory: save/load conversation and session state."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from app.config import STATE_MEMORY_DIR


def _memory_path(session_id: str) -> Path:
    STATE_MEMORY_DIR.mkdir(parents=True, exist_ok=True)
    safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in session_id)
    return STATE_MEMORY_DIR / f"{safe}.json"


def save_state(session_id: str, state: dict[str, Any]) -> None:
    """Persist state dict to disk."""
    path = _memory_path(session_id)
    with open(path, "w") as f:
        json.dump(state, f, indent=2)


def load_state(session_id: str) -> dict[str, Any]:
    """Load state dict from disk. Returns empty dict if missing."""
    path = _memory_path(session_id)
    if not path.exists():
        return {}
    try:
        with open(path) as f:
            return json.load(f)
    except (json.JSONDecodeError, OSError):
        return {}
