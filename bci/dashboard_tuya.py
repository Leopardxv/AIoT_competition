"""TuyaLink reporting embedded in the BCI desktop dashboard.

The dashboard owns this client: it reports focus at a bounded rate and emits
only a debounced, stable emotion label.  Keeping the cloud client here avoids
depending on separate state-adapter and MQTT systemd services while the GUI is
running.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import logging
import math
import os
import threading
import time
import uuid
from pathlib import Path

import paho.mqtt.client as mqtt

from dashboard_music import MusicPlayer, TRACK_NAMES


LOG = logging.getLogger("dashboard-tuya")
EMOTIONS = ("negative", "neutral", "positive")
MUSIC_VALUES = {"off", "1", "2", "3"}
CONTROL_VALUES = {"on", "off"}
PATH_VALUES = {"1", "2", "3"}


class PathStabilizer:
    """Map sustained attention to a route without threshold flicker."""

    def __init__(self, ema_alpha: float = 0.2, confirm_seconds: float = 8.0):
        self.ema_alpha = ema_alpha
        self.confirm_seconds = confirm_seconds
        self.average: float | None = None
        self.stable: str | None = None
        self.candidate: str | None = None
        self.candidate_since = 0.0

    @staticmethod
    def _route(value: float) -> str:
        # Low / medium / high attention -> route 1 / 2 / 3.
        if value < 0.35:
            return "1"
        if value < 0.70:
            return "2"
        return "3"

    def update(self, value: float, now: float | None = None) -> str | None:
        now = time.monotonic() if now is None else now
        value = max(0.0, min(1.0, float(value)))
        self.average = value if self.average is None else (
            (1.0 - self.ema_alpha) * self.average + self.ema_alpha * value
        )
        candidate = self._route(self.average)
        if candidate == self.stable:
            self.candidate = None
            return self.stable
        if candidate != self.candidate:
            self.candidate = candidate
            self.candidate_since = now
            LOG.info("Path candidate %s (focus %.2f); waiting %.1fs", candidate, self.average, self.confirm_seconds)
            return self.stable
        if now - self.candidate_since >= self.confirm_seconds:
            self.stable = candidate
            self.candidate = None
            LOG.info("Stable route switched to %s", self.stable)
        return self.stable


class EmotionStabilizer:
    """EMA plus a sustained winner requirement for non-flickering emotion."""

    def __init__(self, ema_alpha: float = 0.25, confirm_seconds: float = 8.0,
                 min_margin: float = 0.05):
        self.ema_alpha = ema_alpha
        self.confirm_seconds = confirm_seconds
        self.min_margin = min_margin
        self.scores: dict[str, float] | None = None
        self.stable: str | None = None
        self.candidate: str | None = None
        self.candidate_since = 0.0

    def update(self, values: dict[str, float], now: float | None = None) -> str | None:
        now = time.monotonic() if now is None else now
        normalized = {name: max(0.0, min(1.0, float(values[name]))) for name in EMOTIONS}
        total = sum(normalized.values())
        if total <= 0:
            return self.stable
        normalized = {name: score / total for name, score in normalized.items()}

        if self.scores is None:
            self.scores = normalized
        else:
            self.scores = {
                name: (1.0 - self.ema_alpha) * self.scores[name]
                + self.ema_alpha * normalized[name]
                for name in EMOTIONS
            }

        ranked = sorted(self.scores.items(), key=lambda item: item[1], reverse=True)
        winner, winner_score = ranked[0]
        if winner_score - ranked[1][1] < self.min_margin:
            return self.stable
        if winner == self.stable:
            self.candidate = None
            return self.stable
        if winner != self.candidate:
            self.candidate = winner
            self.candidate_since = now
            LOG.info("Emotion candidate %s; waiting %.1fs", winner, self.confirm_seconds)
            return self.stable
        if now - self.candidate_since >= self.confirm_seconds:
            self.stable = winner
            self.candidate = None
            LOG.info("Stable emotion switched to %s", winner)
        return self.stable


class DashboardTuyaReporter:
    """Minimal TuyaLink MQTT client used directly by ``bci_dashboard.py``."""

    def __init__(self, config_path: str | Path | None = None,
                 command_path: str | Path | None = None,
                 focus_interval: float = 1.0):
        config_path = config_path or os.environ.get(
            "TUYA_EEG_CONFIG", "/home/elf/tuya_eeg/config.json"
        )
        self.config = json.loads(Path(config_path).read_text(encoding="utf-8"))
        self.device_id = self.config["device_id"]
        self.command_path = Path(command_path or os.environ.get(
            "TUYA_EEG_COMMAND", "/home/elf/tuya_eeg/music_command.json"
        ))
        self.focus_interval = focus_interval
        self._last_focus_at = 0.0
        self._last_emotion: str | None = None
        self._last_path: str | None = None
        self._last_control: str | None = None
        self._report_lock = threading.Lock()
        self.stabilizer = EmotionStabilizer()
        self.path_stabilizer = PathStabilizer()
        self.music_player = MusicPlayer()
        self.client = mqtt.Client(
            mqtt.CallbackAPIVersion.VERSION2,
            # TuyaLink authenticates the device identity against this exact
            # client-id convention; use the same proven value as the former
            # standalone bridge instead of inventing a dashboard-specific id.
            client_id=f"tuyalink_{self.device_id}",
            protocol=mqtt.MQTTv311,
        )
        self.client.on_connect = self._on_connect
        self.client.on_disconnect = self._on_disconnect
        self.client.on_message = self._on_message

    def _credentials(self) -> tuple[str, str]:
        timestamp = str(int(time.time()))
        content = (
            f"deviceId={self.device_id},timestamp={timestamp},"
            "secureMode=1,accessType=1"
        )
        password = hmac.new(
            self.config["device_secret"].encode(), content.encode(), hashlib.sha256
        ).hexdigest()
        username = (
            f"{self.device_id}|signMethod=hmacSha256,timestamp={timestamp},"
            "secureMode=1,accessType=1"
        )
        return username, password

    def start(self) -> None:
        username, password = self._credentials()
        self.client.username_pw_set(username, password)
        self.client.tls_set()
        self.client.reconnect_delay_set(min_delay=2, max_delay=30)
        self.client.connect_async(self.config["endpoint"], int(self.config["port"]), 60)
        self.client.loop_start()
        LOG.info("Tuya dashboard client starting for China endpoint")

    def stop(self) -> None:
        self.music_player.stop()
        self.client.loop_stop()
        self.client.disconnect()

    def _on_connect(self, client, userdata, flags, reason_code, properties) -> None:
        if reason_code != 0:
            LOG.error("Tuya connection rejected: %s", reason_code)
            return
        topic = f"tylink/{self.device_id}/thing/property/set"
        client.subscribe(topic, qos=1)
        LOG.info("Tuya dashboard client connected")

    def _on_disconnect(self, client, userdata, disconnect_flags, reason_code, properties) -> None:
        if reason_code:
            LOG.warning("Tuya dashboard client disconnected: %s", reason_code)

    @staticmethod
    def _unwrap_value(value):
        return value.get("value") if isinstance(value, dict) else value

    @staticmethod
    def _validated_command(code: str, value):
        value = DashboardTuyaReporter._unwrap_value(value)
        if code == "focus":
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                return None
            value = float(value)
            if not math.isfinite(value) or not 0.0 <= value <= 100.0:
                return None
            return int(round(value))
        if code == "emotion":
            return str(value) if str(value) in EMOTIONS else None
        if code == "control":
            return str(value) if str(value) in CONTROL_VALUES else None
        if code == "path_set":
            return str(value) if str(value) in PATH_VALUES else None
        if code == "music":
            return str(value) if str(value) in MUSIC_VALUES else None
        return None

    def _on_message(self, client, userdata, message) -> None:
        try:
            payload = json.loads(message.payload.decode("utf-8"))
            data = payload.get("data", {})
            if not isinstance(data, dict):
                LOG.warning("Ignored malformed cloud command: %r", payload)
                return

            applied = {}
            for code, raw_value in data.items():
                value = self._validated_command(code, raw_value)
                if value is None:
                    LOG.warning("Ignored invalid or unsupported cloud command %s=%r", code, raw_value)
                    continue
                if code == "music":
                    self.command_path.parent.mkdir(parents=True, exist_ok=True)
                    self.command_path.write_text(
                        json.dumps({"music": value, "time": int(time.time() * 1000)}, ensure_ascii=False)
                        + "\n", encoding="utf-8"
                    )
                    self.music_player.set_track(value)
                applied[code] = value

            if applied:
                self._report(applied)
                LOG.info("Applied cloud command and reported state: %s", applied)
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            LOG.warning("Unable to process music command: %s", exc)

    def _report(self, values: dict[str, object]) -> bool:
        now = int(time.time() * 1000)
        payload = {
            "msgId": uuid.uuid4().hex,
            "time": now,
            "data": {key: {"value": value, "time": now} for key, value in values.items()},
        }
        with self._report_lock:
            info = self.client.publish(
                f"tylink/{self.device_id}/thing/property/report",
                json.dumps(payload), qos=1,
            )
        if info.rc != mqtt.MQTT_ERR_SUCCESS:
            LOG.warning("Tuya report deferred (%s): %s", info.rc, values)
            return False
        LOG.info("Tuya reported: %s", values)
        return True

    def report_focus(self, value: float) -> None:
        now = time.monotonic()
        if now - self._last_focus_at < self.focus_interval:
            return
        if self._report({"focus": int(round(max(0.0, min(1.0, float(value)) * 100)))}):
            self._last_focus_at = now

    def update_path_from_focus(self, value: float) -> str | None:
        stable = self.path_stabilizer.update(value)
        if stable is not None and stable != self._last_path:
            if self._report({"path_set": stable}):
                self._last_path = stable
        return stable

    def report_control(self, control: str) -> bool:
        if control not in CONTROL_VALUES:
            raise ValueError(f"invalid control value: {control}")
        if control == self._last_control:
            return True
        if self._report({"control": control}):
            self._last_control = control
            return True
        return False

    def update_emotion(self, negative: float, neutral: float, positive: float) -> str | None:
        stable = self.stabilizer.update({
            "negative": negative, "neutral": neutral, "positive": positive,
        })
        if stable is not None and stable != self._last_emotion:
            if self._report({"emotion": stable}):
                self._last_emotion = stable
        return stable
