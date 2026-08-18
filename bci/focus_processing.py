"""Rate-independent validation and smoothing for OpenBCI Focus packets."""

import math
import time


class FocusProcessor:
    """Keep GUI-derived Focus semantics while rejecting bad transport values."""

    def __init__(self, half_life_seconds: float = 1.5):
        if half_life_seconds <= 0:
            raise ValueError("half_life_seconds must be positive")
        self._half_life_seconds = half_life_seconds
        self._value = None
        self._last_time = None
        self.rejected = 0

    def update(self, raw_value, now: float | None = None):
        """Return a smoothed [0, 1] value, or None for an invalid packet."""
        try:
            value = float(raw_value)
        except (TypeError, ValueError):
            self.rejected += 1
            return None
        if not math.isfinite(value) or not 0.0 <= value <= 1.0:
            self.rejected += 1
            return None

        now = time.monotonic() if now is None else now
        if self._value is None or self._last_time is None:
            self._value = value
        else:
            elapsed = max(0.0, now - self._last_time)
            alpha = 1.0 - math.pow(0.5, elapsed / self._half_life_seconds)
            self._value += alpha * (value - self._value)
        self._last_time = now
        return self._value
