#!/usr/bin/env python3
"""Read the configured lamp's supported DP functions without printing secrets."""

import os
import sys
from pathlib import Path


ENV_PATH = Path("/home/elf/tuya_eeg/lamp_cloud.env")
MODULE_DIR = "/home/elf/tuya_eeg"

for line in ENV_PATH.read_text(encoding="utf-8").splitlines():
    line = line.strip()
    if line and not line.startswith("#") and "=" in line:
        key, value = line.split("=", 1)
        os.environ[key.strip()] = value.strip()

sys.path.insert(0, MODULE_DIR)
from tuya_lamp_forwarder import TuyaLampForwarder  # noqa: E402


forwarder = TuyaLampForwarder.from_environment()
if forwarder is None:
    raise SystemExit("Cloud configuration missing")
token = forwarder._access_token()
result = forwarder._request(
    "GET",
    f"/v1.0/iot-03/devices/{forwarder.config.lamp_device_id}/functions",
    None,
    token,
)
print(result["result"])
