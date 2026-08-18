"""Local playback for the dashboard's Tuya ``music`` DP.

The dashboard and the headless bridge deliberately use the same files and
semantics, so opening the dashboard does not revert to generated test tones.
"""

from __future__ import annotations

import logging
import subprocess
import threading
from pathlib import Path


LOG = logging.getLogger("dashboard-music")
TRACK_NAMES = {
    "1": "Uptown Funk",
    "2": "晴天",
    "3": "Beauty And A Beat",
}
TRACK_FILES = {
    "1": Path("/home/elf/tuya_eeg/music/music_1.wav"),
    "2": Path("/home/elf/tuya_eeg/music/music_2.wav"),
    "3": Path("/home/elf/tuya_eeg/music/music_3.wav"),
}


class MusicPlayer:
    """One-at-a-time player; repeated cloud values do not restart playback."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._process: subprocess.Popen[bytes] | None = None
        self.current = "off"

    def set_track(self, value: str) -> None:
        if value == "off":
            self.stop()
            return
        if value not in TRACK_FILES:
            LOG.warning("Ignoring unsupported music value: %s", value)
            return
        with self._lock:
            if self.current == value and self._process is not None and self._process.poll() is None:
                return
        self.stop()
        with self._lock:
            self.current = value
        threading.Thread(target=self._play_file, args=(value,), daemon=True).start()

    def stop(self) -> None:
        with self._lock:
            process, self._process = self._process, None
            self.current = "off"
        if process is not None and process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                process.kill()

    def _play_file(self, style: str) -> None:
        path = TRACK_FILES[style]
        process: subprocess.Popen[bytes] | None = None
        try:
            if not path.is_file():
                LOG.error("Music file is missing: %s", path)
                return
            LOG.info("Playing %s (music=%s)", TRACK_NAMES[style], style)
            process = subprocess.Popen(
                ["aplay", "-q", "-D", "pulse", str(path)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
            )
            with self._lock:
                if self.current != style:
                    process.terminate()
                    return
                self._process = process
            _, stderr = process.communicate()
            if process.returncode:
                LOG.warning("aplay exited with %s: %s", process.returncode,
                            stderr.decode("utf-8", "replace").strip())
        except (OSError, subprocess.SubprocessError) as exc:
            LOG.warning("Unable to play %s: %s", path, exc)
        finally:
            with self._lock:
                if self._process is process:
                    self._process = None
                    self.current = "off"
