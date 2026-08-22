#!/usr/bin/env python3
"""Offline contract test: no Tuya credentials or network access required."""

from tuya_lamp_forwarder import ForwarderConfig, TuyaLampForwarder


config = ForwarderConfig(
    access_id="test-id",
    access_secret="test-secret",
    lamp_device_id="lamp-device",
    endpoint="https://openapi.tuyacn.com",
    focus_code="focus",
    emotion_code="emotion",
    signal_valid_code="signal_valid",
    raw_state_code="",
    min_interval=1.0,
    heartbeat_interval=5.0,
)
forwarder = TuyaLampForwarder(config)
requests = []
forwarder._access_token = lambda: "test-token"  # type: ignore[method-assign]
forwarder._request = lambda method, path, body, access_token="": requests.append(  # type: ignore[method-assign]
    (method, path, body, access_token)
) or {"success": True}

assert forwarder.forward_if_due({"focus": 0.704, "emotion": "positive", "signal_valid": True})
assert requests == [
    (
        "POST",
        "/v1.0/iot-03/devices/lamp-device/commands",
        {"commands": [
            {"code": "focus", "value": 0.7},
            {"code": "emotion", "value": "positive"},
            {"code": "signal_valid", "value": True},
        ]},
        "test-token",
    )
]
assert not forwarder.forward_if_due({"focus": 0.704, "emotion": "positive", "signal_valid": True})

raw_config = ForwarderConfig(
    access_id="test-id", access_secret="test-secret", lamp_device_id="lamp-device",
    endpoint="https://openapi.tuyacn.com", focus_code="focus", emotion_code="emotion",
    signal_valid_code="signal_valid", raw_state_code="control_data",
    min_interval=1.0, heartbeat_interval=5.0,
)
assert TuyaLampForwarder(raw_config)._commands({
    "focus": 0.704, "emotion": "positive", "signal_valid": True,
}) == [{"code": "control_data", "value":
       '{"focus":0.7,"emotion":"positive","signal_valid":true}'}]
print("LAMP_FORWARDER_TEST_OK")
