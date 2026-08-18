#!/usr/bin/env python3
"""Network/API smoke test that never prints the configured API key."""

import os
from pathlib import Path

for line in Path("/home/elf/Projects/voice_assistant/deepseek.env").read_text(encoding="utf-8").splitlines():
    if line.strip() and not line.lstrip().startswith("#") and "=" in line:
        key, value = line.split("=", 1)
        os.environ[key.strip()] = value.strip()

from voice_assistant.voice_agent import DeepSeekClient

answer = DeepSeekClient().ask("只回答：DeepSeek 连通成功。")
assert answer
print("DEEPSEEK_SMOKE_TEST_OK")
