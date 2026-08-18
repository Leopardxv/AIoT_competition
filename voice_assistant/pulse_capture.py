"""Low-latency PulseAudio capture from a real microphone source."""
import os
import select
import subprocess
import time

import numpy as np


class PulseInput:
    """Read mono PCM frames from an explicitly selected PulseAudio source.

    ``VOICE_PULSE_SOURCE=auto`` (the default) prefers a Bluetooth microphone
    when one is truly connected, then falls back to the board's physical input.
    It deliberately never selects a ``.monitor`` source: that is speaker
    loopback and makes wake-word recognition hear its own playback instead of
    the user.
    """

    def __init__(self, sample_rate: int, block_frames: int):
        self._sample_rate = sample_rate
        self._block_frames = block_frames
        self._process = None
        self._pending = bytearray()
        self._source = None
        self._empty_reads = 0

    @staticmethod
    def _select_source(env: dict[str, str]) -> str | None:
        requested = env.get("VOICE_PULSE_SOURCE", "auto").strip()
        if requested and requested.lower() not in {"auto", "default"}:
            return requested
        try:
            result = subprocess.run(
                ["pactl", "list", "short", "sources"],
                capture_output=True, text=True, timeout=1.0, env=env,
            )
        except (OSError, subprocess.SubprocessError):
            return None
        sources = []
        for line in result.stdout.splitlines():
            fields = line.split("\t")
            if len(fields) >= 2 and not fields[1].endswith(".monitor"):
                sources.append(fields[1])
        for source in sources:
            if source.startswith(("bluez_source.", "bluez_input.")):
                return source
        return sources[0] if sources else None

    def start(self):
        env = os.environ.copy()
        env.setdefault("PULSE_SERVER", f"unix:/run/user/{os.getuid()}/pulse/native")
        command = [
                "parec", "--raw", "--format=s16le",
                f"--rate={self._sample_rate}", "--channels=1",
                "--latency-msec=40",
            ]
        source = self._select_source(env)
        if source:
            command.append(f"--device={source}")
        self._process = subprocess.Popen(
            command,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            bufsize=0,
            env=env,
        )
        time.sleep(0.05)
        if self._process.poll() is not None:
            error = self._process.stderr.read().decode("utf-8", "replace").strip()
            raise RuntimeError(error or "parec could not open the PulseAudio source")
        self._source = source
        self._empty_reads = 0

    def read(self, timeout: float):
        if not self._process or not self._process.stdout:
            raise RuntimeError("PulseAudio capture is not running")

        wanted = self._block_frames * np.dtype(np.int16).itemsize
        deadline = time.monotonic() + timeout
        fd = self._process.stdout.fileno()
        while len(self._pending) < wanted:
            # Do not poll the preferred route here. During normal Bluetooth
            # HFP profile negotiation PulseAudio can briefly report a fallback
            # source, and the old three-second poll restarted a healthy KWS
            # capture right while the wake phrase was being spoken. A genuinely
            # disconnected source already stops producing data and is recovered
            # by the existing empty-read/supervisor path below.
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                self._empty_reads += 1
                if self._empty_reads >= 15:
                    raise RuntimeError("PulseAudio source produced no audio")
                return None
            ready, _, _ = select.select([fd], [], [], remaining)
            if not ready:
                self._empty_reads += 1
                if self._empty_reads >= 15:
                    raise RuntimeError("PulseAudio source produced no audio")
                return None
            data = os.read(fd, wanted - len(self._pending))
            if not data:
                error = self._process.stderr.read().decode("utf-8", "replace").strip()
                raise RuntimeError(error or "PulseAudio capture stopped")
            self._pending.extend(data)

        raw = bytes(self._pending[:wanted])
        del self._pending[:wanted]
        self._empty_reads = 0
        return np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0

    def close(self):
        process = self._process
        self._process = None
        self._source = None
        if not process:
            return
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=1.0)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=1.0)
