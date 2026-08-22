#!/usr/bin/env python3
"""Play a local cue for the TuyaLink ``music`` downlink command.

The TuyaLink bridge writes ``music_command.json`` after it has accepted a
cloud command.  This small, headless companion watches that file so music
also works when the graphical EEG dashboard is not open.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import subprocess
import threading
import time
from pathlib import Path


LOG = logging.getLogger("tuya-music")
TRACK_NAMES = {"1": "舒缓钢琴", "2": "专注节拍", "3": "活力旋律"}
TRACK_FILES = {
    "1": Path("/home/elf/tuya_eeg/music/music_1.wav"),
    "2": Path("/home/elf/tuya_eeg/music/music_2.wav"),
    "3": Path("/home/elf/tuya_eeg/music/music_3.wav"),
}
VALID_VALUES = {"off", *TRACK_NAMES}


class MusicPlayer:
    """Play one user-provided local track at a time."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._process: subprocess.Popen[bytes] | None = None
        self._current = "off"

    def set_track(self, value: str) -> None:
        if value not in VALID_VALUES:
            raise ValueError(f"unsupported music value: {value!r}")
        self.stop()
        if value == "off":
            LOG.info("Music stopped by Tuya command")
            return
        with self._lock:
            self._current = value
        threading.Thread(target=self._play, args=(value,), daemon=True).start()

    def stop(self) -> None:
        with self._lock:
            process, self._process = self._process, None
            self._current = "off"
        if process is not None and process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                process.kill()

    def _play(self, style: str) -> None:
        path = TRACK_FILES[style]
        process: subprocess.Popen[bytes] | None = None
        try:
            if not path.is_file():
                LOG.error("Music file is missing for music=%s: %s", style, path)
                return
            LOG.info("Playing %s (music=%s)", TRACK_NAMES[style], style)
            process = subprocess.Popen(
                ["/usr/bin/aplay", "-q", "-D", "pulse", str(path)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
            )
            with self._lock:
                if self._current != style:
                    process.terminate()
                    return
                self._process = process
            _, stderr = process.communicate()
            if process.returncode:
                LOG.warning("aplay exited with %s: %s", process.returncode,
                            stderr.decode("utf-8", "replace").strip())
            else:
                LOG.info("Finished %s", TRACK_NAMES[style])
        except OSError as exc:
            LOG.exception("Unable to start aplay: %s", exc)
        finally:
            with self._lock:
                if self._process is process:
                    self._process = None
                    self._current = "off"


def dashboard_is_running() -> bool:
    """The dashboard already has its own player; avoid duplicate audio."""
    this_pid = str(os.getpid())
    for proc in Path("/proc").iterdir():
        if not proc.name.isdigit() or proc.name == this_pid:
            continue
        try:
            command = (proc / "cmdline").read_bytes().decode("utf-8", "ignore")
        except OSError:
            continue
        if "bci_dashboard.py" in command:
            return True
    return False


def run(command_path: Path) -> None:
    player = MusicPlayer()
    # Tuya may re-deliver the same desired DP value.  A new write timestamp is
    # not a request to restart the song; only a different music value changes
    # playback.  This prevents a cloud automation loop from replaying a track
    # from its beginning every few seconds.
    last_value: object = object()
    LOG.info("Watching %s for Tuya music commands", command_path)
    while True:
        try:
            data = json.loads(command_path.read_text(encoding="utf-8"))
            value = data.get("music") if isinstance(data, dict) else None
            if value != last_value:
                last_value = value
                if not isinstance(value, str) or value not in VALID_VALUES:
                    LOG.warning("Ignored invalid music command: %r", data)
                elif dashboard_is_running():
                    LOG.info("Dashboard owns music playback; command observed: %s", value)
                else:
                    player.set_track(value)
        except FileNotFoundError:
            pass
        except (OSError, json.JSONDecodeError, ValueError) as exc:
            LOG.warning("Cannot read music command: %s", exc)
        time.sleep(0.2)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--command", default="/home/elf/tuya_eeg/music_command.json")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    run(Path(args.command))


if __name__ == "__main__":
    main()
