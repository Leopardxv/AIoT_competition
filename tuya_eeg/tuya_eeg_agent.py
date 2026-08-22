#!/usr/bin/env python3
"""TuyaLink bridge for the RK3588 EEG terminal.

The EEG application writes the current model output to state.json. This bridge
reports any change to Tuya Cloud and writes cloud-issued music commands to
music_command.json for the EEG application to consume.
"""

from __future__ import annotations

import argparse
import hashlib
import hmac
import json
import logging
import math
import signal
import threading
import time
import uuid
from pathlib import Path

import paho.mqtt.client as mqtt


LOG = logging.getLogger("tuya-eeg")
# `signal_valid` is intentionally not a DP on the brain-wave product at the
# moment.  It is nevertheless retained from the model state for the optional
# lamp forwarding path below.  This lets the model add it later without
# changing the acquisition bridge again.
STATE_FIELDS = {"focus", "emotion", "control", "path_set"}
BRIDGE_STATE_FIELDS = STATE_FIELDS | {"signal_valid"}
REPORTABLE_FIELDS = STATE_FIELDS | {"music"}
EMOTION_VALUES = {"positive", "neutral", "negative"}
CONTROL_VALUES = {"on", "off"}
PATH_VALUES = {"1", "2", "3"}
MUSIC_VALUES = {"off", "1", "2", "3"}
# Written atomically by the voice assistant after it recognises an explicit
# “开灯/关灯” command.  The dashboard consumes this while it is open; this
# bridge consumes it while the dashboard is closed.
VOICE_CONTROL_PATH = Path("/run/user/1000/elf-light-control.json")


class TuyaEegBridge:
    def __init__(self, config_path: Path, state_path: Path, command_path: Path):
        self.config = json.loads(config_path.read_text(encoding="utf-8"))
        self.state_path = state_path
        self.command_path = command_path
        self.device_id = self.config["device_id"]
        self._last_state = None
        self._last_confirmed_state: dict | None = None
        self._last_voice_control_time = 0
        self._running = True
        self._report_lock = threading.Lock()
        self.client = mqtt.Client(
            mqtt.CallbackAPIVersion.VERSION2,
            client_id=f"tuyalink_{self.device_id}",
            protocol=mqtt.MQTTv311,
        )
        self.client.on_connect = self._on_connect
        self.client.on_message = self._on_message
        self.client.on_disconnect = self._on_disconnect
        # This is optional: missing cloud credentials must never stop the
        # original TuyaLink EEG reporting path from starting.
        try:
            from tuya_lamp_forwarder import TuyaLampForwarder

            self.lamp_forwarder = TuyaLampForwarder.from_environment()
            if self.lamp_forwarder:
                LOG.info("Lamp cloud forwarding is enabled")
            else:
                LOG.info("Lamp cloud forwarding is disabled (no cloud environment configuration)")
        except (ImportError, ValueError) as exc:
            self.lamp_forwarder = None
            LOG.warning("Lamp cloud forwarding is disabled: %s", exc)
        self._lamp_lock = threading.Lock()
        self._lamp_event = threading.Event()
        self._lamp_stop = threading.Event()
        self._lamp_pending: dict | None = None
        self._last_lamp_enqueue = 0.0
        self._lamp_thread = None
        if self.lamp_forwarder:
            # Cloud OpenAPI retries can take several seconds.  They must never
            # occupy the MQTT/state-report loop or delay DP101 Focus uploads.
            self._lamp_thread = threading.Thread(
                target=self._lamp_worker, name="tuya-lamp-forwarder", daemon=True
            )
            self._lamp_thread.start()

    def _queue_lamp_state(self, state: dict, *, force: bool = False) -> None:
        now = time.monotonic()
        if not force and now - self._last_lamp_enqueue < 1.0:
            return
        with self._lamp_lock:
            # Only retain the newest state; never build an unbounded retry
            # backlog when the lamp API or Internet is unavailable.
            self._lamp_pending = dict(state)
            self._last_lamp_enqueue = now
        self._lamp_event.set()

    def _lamp_worker(self) -> None:
        while not self._lamp_stop.is_set():
            self._lamp_event.wait(timeout=1.0)
            self._lamp_event.clear()
            with self._lamp_lock:
                state = self._lamp_pending
                self._lamp_pending = None
            if state is None:
                continue
            try:
                self.lamp_forwarder.forward_if_due(state)
            except Exception as exc:
                # Lamp failures are isolated here; brain-device MQTT reporting
                # continues at its normal 0.2 s cadence.
                LOG.warning("Lamp forward failed independently: %s", exc)

    def _credentials(self) -> tuple[str, str]:
        timestamp = str(int(time.time()))
        content = (
            f"deviceId={self.device_id},timestamp={timestamp},"
            "secureMode=1,accessType=1"
        )
        password = hmac.new(
            self.config["device_secret"].encode(),
            content.encode(),
            hashlib.sha256,
        ).hexdigest()
        username = (
            f"{self.device_id}|signMethod=hmacSha256,timestamp={timestamp},"
            "secureMode=1,accessType=1"
        )
        return username, password

    def _on_connect(self, client, userdata, flags, reason_code, properties):
        if reason_code != 0:
            LOG.error("MQTT connection rejected: %s", reason_code)
            return
        topic = f"tylink/{self.device_id}/thing/property/set"
        client.subscribe(topic, qos=1)
        LOG.info("Connected to China TuyaLink endpoint; subscribed to %s", topic)

    def _on_disconnect(self, client, userdata, disconnect_flags, reason_code, properties):
        if self._running and reason_code != 0:
            LOG.warning("MQTT disconnected: %s", reason_code)

    @staticmethod
    def _unwrap_value(value):
        """Accept both Tuya's direct and ``{value: ...}`` command shapes."""
        return value.get("value") if isinstance(value, dict) else value

    @staticmethod
    def _validated_command(code: str, value):
        value = TuyaEegBridge._unwrap_value(value)
        if code == "focus":
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                return None
            value = float(value)
            if not math.isfinite(value) or not 0.0 <= value <= 100.0:
                return None
            # DP101 is configured as an integer percentage (0-100).
            return int(round(value))
        if code == "emotion":
            return str(value) if str(value) in EMOTION_VALUES else None
        if code == "control":
            return str(value) if str(value) in CONTROL_VALUES else None
        if code == "path_set":
            return str(value) if str(value) in PATH_VALUES else None
        if code == "music":
            return str(value) if str(value) in MUSIC_VALUES else None
        return None

    def _on_message(self, client, userdata, message):
        """Apply every writable DP and report the accepted value back to cloud.

        A TuyaLink ``property/set`` message is only a desired value.  The
        device must report the applied state for the platform's property view
        to change, which is especially important now that these DPs are rw.
        """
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
                applied[code] = value

            if not applied:
                return
            # MQTT callbacks run on the network-loop thread.  Waiting for a
            # QoS acknowledgement here would prevent that same thread from
            # processing the acknowledgement, so this response is queued
            # asynchronously.  The normal BCI -> lamp data path below does
            # wait for acknowledgement before forwarding.
            self.report(applied, wait_for_ack=False)
            LOG.info("Applied cloud command and reported state: %s", applied)
        except (UnicodeDecodeError, json.JSONDecodeError, OSError, RuntimeError) as exc:
            LOG.exception("Unable to handle cloud command: %s", exc)

    def report(self, values: dict, *, wait_for_ack: bool = True) -> None:
        invalid = set(values) - REPORTABLE_FIELDS
        if invalid:
            raise ValueError(f"Unsupported upstream fields: {sorted(invalid)}")
        now = int(time.time() * 1000)
        payload = {
            "msgId": uuid.uuid4().hex,
            "time": now,
            "data": {key: {"value": value, "time": now} for key, value in values.items()},
        }
        topic = f"tylink/{self.device_id}/thing/property/report"
        with self._report_lock:
            info = self.client.publish(topic, json.dumps(payload), qos=1)
        if info.rc != mqtt.MQTT_ERR_SUCCESS:
            raise RuntimeError(f"Property report failed with MQTT code {info.rc}")
        if wait_for_ack:
            # Do not trigger the second-device Cloud API call until the first
            # device's QoS 1 report has been accepted by the TuyaLink broker.
            info.wait_for_publish(timeout=5)
            if not info.is_published():
                raise RuntimeError("Property report was not acknowledged by MQTT broker")
        LOG.info("Reported: %s", values)

    def _read_state(self) -> dict | None:
        try:
            raw = self.state_path.read_text(encoding="utf-8")
            parsed = json.loads(raw)
            if not isinstance(parsed, dict):
                raise ValueError("state.json must contain an object")
            state = {key: parsed[key] for key in BRIDGE_STATE_FIELDS if key in parsed}
            focus = state.get("focus")
            if isinstance(focus, (int, float)) and not isinstance(focus, bool):
                # DP101 is an integer percentage, not the old 0-1 float.
                state["focus"] = int(round(max(0.0, min(100.0, float(focus)))))
            return state
        except FileNotFoundError:
            return None
        except (OSError, json.JSONDecodeError, ValueError) as exc:
            LOG.warning("Invalid state file: %s", exc)
            return None

    def _consume_voice_control(self) -> None:
        """Report a fresh recognised voice on/off command as DP103.

        This is intentionally independent of brain-wave state and music.  A
        short freshness window prevents a stale command file from changing a
        lamp merely because this background service was restarted.
        """
        try:
            command = json.loads(VOICE_CONTROL_PATH.read_text(encoding="utf-8"))
            if not isinstance(command, dict):
                return
            command_time = int(command.get("time", 0))
            control = command.get("control")
            now = int(time.time() * 1000)
            if (command_time <= self._last_voice_control_time or
                    command_time < now - 60_000 or command_time > now + 10_000 or
                    control not in CONTROL_VALUES):
                return
            self.report({"control": control})
            self._last_voice_control_time = command_time
            LOG.info("Voice control reported as DP103: %s", control)
        except FileNotFoundError:
            return
        except (OSError, ValueError, TypeError, json.JSONDecodeError, RuntimeError) as exc:
            LOG.warning("Unable to consume voice control: %s", exc)

    def run(self) -> None:
        username, password = self._credentials()
        self.client.username_pw_set(username, password)
        self.client.tls_set()
        self.client.reconnect_delay_set(min_delay=2, max_delay=30)
        self.client.connect_async(self.config["endpoint"], int(self.config["port"]), 60)
        self.client.loop_start()
        while self._running:
            self._consume_voice_control()
            state = self._read_state()
            serialized = json.dumps(state, ensure_ascii=False, sort_keys=True) if state else None
            if serialized and serialized != self._last_state:
                try:
                    report_state = {key: state[key] for key in STATE_FIELDS if key in state}
                    if not report_state:
                        # signal_valid is retained for lamp safety but is not a
                        # DP on the EEG product. It is valid for a state update
                        # to contain no reportable EEG field temporarily.
                        self._last_state = serialized
                        time.sleep(0.1)
                        continue
                    if not self.client.is_connected():
                        time.sleep(0.1)
                        continue
                    # Ordering is deliberate: own EEG-device report first,
                    # then make the Cloud API call addressed to the lamp.
                    # QoS 1 still guarantees broker delivery, but waiting for
                    # each PUBACK here serialized focus updates and added up to
                    # a second of latency. Queue changed percentages promptly;
                    # Paho's network loop processes acknowledgements in order.
                    self.report(report_state, wait_for_ack=False)
                    self._last_state = serialized
                    complete_lamp_state = (
                        isinstance(state.get("focus"), (int, float))
                        and not isinstance(state.get("focus"), bool)
                        and state.get("emotion") in EMOTION_VALUES
                        and isinstance(state.get("signal_valid"), bool)
                    )
                    if complete_lamp_state:
                        self._last_confirmed_state = state
                    if self.lamp_forwarder and complete_lamp_state:
                        self._queue_lamp_state(state, force=True)
                except (RuntimeError, ValueError) as exc:
                    LOG.warning("Report deferred: %s", exc)
            elif self.lamp_forwarder and self._last_confirmed_state:
                # A stable state is still delivered every five seconds by the
                # forwarder's heartbeat; it itself enforces a 1 Hz ceiling.
                self._queue_lamp_state(self._last_confirmed_state)
            # DP101 is integer percent. Poll faster than the 0.2 s estimator so
            # every representable focus change is queued without a 1 s delay.
            time.sleep(0.1)
        self.client.loop_stop()
        self.client.disconnect()
        self._lamp_stop.set()
        self._lamp_event.set()
        if self._lamp_thread:
            self._lamp_thread.join(timeout=2.0)

    def stop(self, *_):
        self._running = False


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.json")
    parser.add_argument("--state", default="state.json")
    parser.add_argument("--command", default="music_command.json")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    bridge = TuyaEegBridge(Path(args.config), Path(args.state), Path(args.command))
    signal.signal(signal.SIGINT, bridge.stop)
    signal.signal(signal.SIGTERM, bridge.stop)
    bridge.run()


if __name__ == "__main__":
    main()
