"""Forward validated BCI state to a second Tuya device through Cloud API.

This module runs on the RK3588 beside the existing TuyaLink bridge.  It does
not touch EEG collection or inference.  It is deliberately disabled unless
all required environment variables are present.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import logging
import math
import os
import time
import uuid
from dataclasses import dataclass
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


LOG = logging.getLogger("tuya-lamp-forwarder")
EMOTIONS = {"positive", "neutral", "negative"}


@dataclass(frozen=True)
class ForwarderConfig:
    access_id: str
    access_secret: str
    lamp_device_id: str
    endpoint: str
    raw_state_code: str
    min_interval: float
    heartbeat_interval: float

    @classmethod
    def from_environment(cls) -> "ForwarderConfig | None":
        access_id = os.environ.get("TUYA_CLOUD_ACCESS_ID", "").strip()
        access_secret = os.environ.get("TUYA_CLOUD_ACCESS_SECRET", "").strip()
        lamp_device_id = os.environ.get("TUYA_LAMP_DEVICE_ID", "").strip()
        if not all((access_id, access_secret, lamp_device_id)):
            return None
        endpoint = os.environ.get("TUYA_CLOUD_ENDPOINT", "https://openapi.tuyacn.com").rstrip("/")
        if not endpoint.startswith("https://"):
            raise ValueError("TUYA_CLOUD_ENDPOINT must use https://")
        return cls(
            access_id=access_id,
            access_secret=access_secret,
            lamp_device_id=lamp_device_id,
            endpoint=endpoint,
            raw_state_code=os.environ.get("TUYA_LAMP_RAW_STATE_CODE", "control_data").strip(),
            min_interval=max(1.0, float(os.environ.get("TUYA_LAMP_MIN_INTERVAL_SECONDS", "1"))),
            heartbeat_interval=max(5.0, float(os.environ.get("TUYA_LAMP_HEARTBEAT_SECONDS", "5"))),
        )


class TuyaLampForwarder:
    """Token-caching, signed Cloud API sender with retry and rate limiting."""

    def __init__(self, config: ForwarderConfig):
        self.config = config
        self._token = ""
        self._token_expires_at = 0.0
        self._last_payload: str | None = None
        self._last_sent_at = 0.0

    @classmethod
    def from_environment(cls) -> "TuyaLampForwarder | None":
        config = ForwarderConfig.from_environment()
        return cls(config) if config else None

    @staticmethod
    def _body_bytes(value: dict[str, Any]) -> bytes:
        return json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode("utf-8")

    @staticmethod
    def _sha256(value: bytes) -> str:
        return hashlib.sha256(value).hexdigest()

    def _signature(self, method: str, path: str, body: bytes, access_token: str = "") -> tuple[str, str, str]:
        timestamp = str(int(time.time() * 1000))
        nonce = uuid.uuid4().hex
        string_to_sign = f"{method}\n{self._sha256(body)}\n\n{path}"
        sign_source = f"{self.config.access_id}{access_token}{timestamp}{nonce}{string_to_sign}"
        sign = hmac.new(
            self.config.access_secret.encode("utf-8"),
            sign_source.encode("utf-8"),
            hashlib.sha256,
        ).hexdigest().upper()
        return sign, timestamp, nonce

    def _request(self, method: str, path: str, body: dict[str, Any] | None, access_token: str = "") -> dict[str, Any]:
        raw_body = self._body_bytes(body) if body is not None else b""
        sign, timestamp, nonce = self._signature(method, path, raw_body, access_token)
        headers = {
            "client_id": self.config.access_id,
            "sign": sign,
            "sign_method": "HMAC-SHA256",
            "t": timestamp,
            "nonce": nonce,
            "lang": "zh",
        }
        if access_token:
            headers["access_token"] = access_token
        if body is not None:
            headers["Content-Type"] = "application/json"
        request = Request(
            f"{self.config.endpoint}{path}",
            data=raw_body if body is not None else None,
            headers=headers,
            method=method,
        )
        try:
            with urlopen(request, timeout=8) as response:
                parsed = json.loads(response.read().decode("utf-8"))
        except HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:400]
            raise RuntimeError(f"Tuya API HTTP {exc.code}: {detail}") from exc
        except (URLError, OSError, json.JSONDecodeError) as exc:
            raise RuntimeError(f"Tuya API request failed: {exc}") from exc
        if not parsed.get("success"):
            raise RuntimeError(f"Tuya API rejected request: {parsed}")
        return parsed

    def _access_token(self) -> str:
        if self._token and time.monotonic() < self._token_expires_at:
            return self._token
        result = self._request("GET", "/v1.0/token?grant_type=1", None).get("result", {})
        token = result.get("access_token")
        expires_in = float(result.get("expire_time", 0))
        if not isinstance(token, str) or not token or expires_in <= 0:
            raise RuntimeError("Tuya token response was incomplete")
        self._token = token
        self._token_expires_at = time.monotonic() + max(1.0, expires_in - 60.0)
        return token

    def _commands(self, state: dict[str, Any]) -> list[dict[str, Any]]:
        """Adapt BCI state to the lamp protocol; never forward raw BCI DPs."""
        focus = state.get("focus")
        if isinstance(focus, bool) or not isinstance(focus, (int, float)):
            raise ValueError("focus must be a numeric percentage between 0 and 100")
        focus = float(focus)
        if not math.isfinite(focus) or not 0.0 <= focus <= 100.0:
            raise ValueError("focus must be a finite percentage between 0 and 100")
        emotion = state.get("emotion")
        if str(emotion) not in EMOTIONS:
            raise ValueError("emotion must be positive, neutral, or negative")
        signal_valid = state.get("signal_valid")
        if not isinstance(signal_valid, bool):
            raise ValueError("signal_valid must be boolean")
        if not self.config.raw_state_code:
            raise ValueError("TUYA_LAMP_RAW_STATE_CODE must name the lamp control_data DP")
        hue = {"positive": 30, "neutral": 120, "negative": 220}[str(emotion)]
        control_data = {
            "h": hue,
            "s": 1000,
            "v": 1000,
            "bright": int(round(focus * 10)),
            "temperature": 1000 if signal_valid else 0,
        }
        return [
            {"code": "switch_led", "value": True},
            {"code": "work_mode", "value": "colour"},
            {"code": self.config.raw_state_code,
             "value": json.dumps(control_data, ensure_ascii=False, separators=(",", ":"))},
        ]
    def forward_if_due(self, state: dict[str, Any]) -> bool:
        """Send changed state immediately, or repeat it as a five-second heartbeat."""
        commands = self._commands(state)
        body = {"commands": commands}
        serialized = json.dumps(body, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        now = time.monotonic()
        changed = serialized != self._last_payload
        due_heartbeat = self._last_payload is not None and now - self._last_sent_at >= self.config.heartbeat_interval
        if not changed and not due_heartbeat:
            return False
        if now - self._last_sent_at < self.config.min_interval:
            return False

        path = f"/v1.0/iot-03/devices/{self.config.lamp_device_id}/commands"
        last_error: Exception | None = None
        for attempt in range(3):
            try:
                token = self._access_token()
                self._request("POST", path, body, token)
                self._last_payload = serialized
                self._last_sent_at = time.monotonic()
                LOG.info("Forwarded BCI state to lamp (%s command(s))", len(commands))
                return True
            except (RuntimeError, ValueError) as exc:
                last_error = exc
                # A stale token is the only cacheable failure; fetch a fresh
                # one before the next bounded retry.
                self._token = ""
                self._token_expires_at = 0.0
                if attempt < 2:
                    time.sleep(0.5 * (2 ** attempt))
        LOG.warning("Lamp forward failed after retries: %s", last_error)
        return False
