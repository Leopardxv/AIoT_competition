"""Small, atomic BCI context handoff shared by the dashboard and voice agent."""

from __future__ import annotations

import json
import os
import tempfile
import time
from pathlib import Path
from typing import Any


STATE_PATH = Path(os.environ.get("ELF_BCI_STATE_PATH", f"/run/user/{os.getuid()}/elf-bci-state.json"))


def _load() -> dict[str, Any]:
    try:
        with STATE_PATH.open("r", encoding="utf-8") as handle:
            value = json.load(handle)
        return value if isinstance(value, dict) else {}
    except (OSError, ValueError):
        return {}


def update_context(*, attention: float | None = None, emotion: tuple[float, float, float] | None = None,
                   signal_valid: bool | None = None) -> None:
    """Publish only the latest values; no history and no growing in-memory queue."""
    state = _load()
    now = time.time()
    if attention is not None:
        state["attention"] = max(0.0, min(1.0, float(attention)))
        state["attention_at"] = now
    if emotion is not None:
        negative, neutral, positive = emotion
        state["emotion"] = {
            "negative": max(0.0, min(1.0, float(negative))),
            "neutral": max(0.0, min(1.0, float(neutral))),
            "positive": max(0.0, min(1.0, float(positive))),
        }
        state["emotion_at"] = now
    if signal_valid is not None:
        state["signal_valid"] = bool(signal_valid)
        state["signal_valid_at"] = now
    state["updated_at"] = now

    try:
        STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(prefix=".elf-bci-", dir=STATE_PATH.parent)
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(state, handle, separators=(",", ":"))
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, STATE_PATH)
    except OSError:
        try:
            os.unlink(tmp_name)
        except (OSError, UnboundLocalError):
            pass


def read_context(max_age: float = 8.0) -> dict[str, Any]:
    """Return fresh values only, so stale EEG data never affects an answer."""
    state = _load()
    now = time.time()
    result: dict[str, Any] = {}
    if now - float(state.get("attention_at", 0.0)) <= max_age:
        result["attention"] = state.get("attention")
        result["attention_at"] = state.get("attention_at")
    if now - float(state.get("emotion_at", 0.0)) <= max_age:
        result["emotion"] = state.get("emotion")
        result["emotion_at"] = state.get("emotion_at")
    if now - float(state.get("signal_valid_at", 0.0)) <= max_age and isinstance(state.get("signal_valid"), bool):
        result["signal_valid"] = state["signal_valid"]
    return result
