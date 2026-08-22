#!/usr/bin/env python3
"""Adapt live BCI dashboard context to the TuyaLink bridge state file.

Input comes from Projects/bci/context_state.py. Attention is forwarded as its
native 0..1 float. Emotion is selected from the largest of the three model
probabilities, then stabilised so short spikes never flip the cloud state.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import tempfile
import time
from pathlib import Path


LOG = logging.getLogger("bci-to-tuya")
EMOTIONS = ("negative", "neutral", "positive")


def atomic_write(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=".tuya-state-", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(value, handle, ensure_ascii=False, separators=(",", ":"))
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except BaseException:
        try:
            os.unlink(temporary)
        except OSError:
            pass
        raise


class EmotionStabilizer:
    def __init__(self, ema_alpha: float, confirm_seconds: float, min_margin: float):
        self.ema_alpha = ema_alpha
        self.confirm_seconds = confirm_seconds
        self.min_margin = min_margin
        self.scores: dict[str, float] | None = None
        self.stable: str | None = None
        self.candidate: str | None = None
        self.candidate_since = 0.0

    def update(self, raw: dict, now: float) -> str | None:
        values = {name: max(0.0, min(1.0, float(raw[name]))) for name in EMOTIONS}
        total = sum(values.values())
        if total <= 0:
            return self.stable
        values = {name: score / total for name, score in values.items()}

        if self.scores is None:
            self.scores = values
        else:
            self.scores = {
                name: (1.0 - self.ema_alpha) * self.scores[name] + self.ema_alpha * values[name]
                for name in EMOTIONS
            }

        ranked = sorted(self.scores.items(), key=lambda item: item[1], reverse=True)
        winner, winner_score = ranked[0]
        runner_up_score = ranked[1][1]
        if winner_score - runner_up_score < self.min_margin:
            return self.stable

        if self.stable == winner:
            self.candidate = None
            return self.stable
        if self.candidate != winner:
            self.candidate = winner
            self.candidate_since = now
            LOG.info("Emotion candidate %s; waiting %.1fs before switching", winner, self.confirm_seconds)
            return self.stable
        if now - self.candidate_since >= self.confirm_seconds:
            self.stable = winner
            self.candidate = None
            LOG.info("Emotion switched to %s", winner)
        return self.stable


def load_context(path: Path) -> dict:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
        return value if isinstance(value, dict) else {}
    except (OSError, ValueError):
        return {}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default=f"/run/user/{os.getuid()}/elf-bci-state.json")
    parser.add_argument("--output", default=f"/run/user/{os.getuid()}/tuya-eeg-state.json")
    parser.add_argument("--interval", type=float, default=1.0)
    parser.add_argument("--attention-max-age", type=float, default=2.0)
    parser.add_argument("--emotion-confirm-seconds", type=float, default=8.0)
    parser.add_argument("--emotion-ema-alpha", type=float, default=0.25)
    parser.add_argument("--emotion-min-margin", type=float, default=0.05)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    source = Path(args.input)
    target = Path(args.output)
    stabilizer = EmotionStabilizer(
        args.emotion_ema_alpha, args.emotion_confirm_seconds, args.emotion_min_margin
    )
    last_serialized: str | None = None
    while True:
        context = load_context(source)
        state: dict[str, object] = {}
        attention_fresh = (
            isinstance(context.get("attention_at"), (int, float))
            and time.time() - float(context["attention_at"]) <= args.attention_max_age
        )
        if attention_fresh and isinstance(context.get("attention"), (int, float)):
            # Context keeps attention normalized to 0-1; DP101 is now 0-100%.
            state["focus"] = int(round(max(0.0, min(1.0, float(context["attention"])) * 100.0)))
        emotion = context.get("emotion")
        if isinstance(emotion, dict) and all(name in emotion for name in EMOTIONS):
            stable = stabilizer.update(emotion, time.monotonic())
            if stable is not None:
                state["emotion"] = stable
        # This is a pass-through only.  The BCI model remains the authority
        # that decides validity; once it writes a boolean signal_valid into
        # its context state, the lamp forwarder receives that exact value.
        if isinstance(context.get("signal_valid"), bool):
            state["signal_valid"] = context["signal_valid"]

        serialized = json.dumps(state, ensure_ascii=False, sort_keys=True)
        if not state:
            # Never leave a previous user's brain state on disk when the BCI
            # source is absent or stale; otherwise a service restart could
            # replay old focus/emotion to Tuya and the lamp.
            try:
                target.unlink()
            except FileNotFoundError:
                pass
            except OSError as exc:
                LOG.warning("Unable to remove stale bridge state: %s", exc)
            last_serialized = None
        elif serialized != last_serialized:
            atomic_write(target, state)
            last_serialized = serialized
            # Attention can change every second. Keep this at debug level so
            # normal operation does not generate a persistent journal write
            # for every in-memory state update.
            LOG.debug("Updated bridge state: %s", state)
        time.sleep(max(0.05, args.interval))


if __name__ == "__main__":
    main()
