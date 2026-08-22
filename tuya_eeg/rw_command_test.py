"""Board-side, no-cloud test for TuyaLink rw command handling."""

import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, "/home/elf/tuya_eeg")
from tuya_eeg_agent import TuyaEegBridge


class Message:
    def __init__(self, data):
        self.payload = json.dumps({"data": data}).encode("utf-8")


with tempfile.TemporaryDirectory() as directory:
    root = Path(directory)
    bridge = TuyaEegBridge(
        Path("/home/elf/tuya_eeg/config.json"),
        root / "state.json",
        root / "music_command.json",
    )
    reported = []
    bridge.report = lambda values, **kwargs: reported.append(values)

    bridge._on_message(None, None, Message({
        "focus": {"value": 0.704},
        "emotion": "positive",
        "control": "on",
        "path_set": "3",
        "music": "2",
    }))

    assert reported == [{
        "focus": 0.7,
        "emotion": "positive",
        "control": "on",
        "path_set": "3",
        "music": "2",
    }]
    assert json.loads((root / "music_command.json").read_text(encoding="utf-8"))["music"] == "2"

print("RW_COMMAND_TEST_OK")
