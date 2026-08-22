#!/usr/bin/env python3
"""
Voice Agent — Main orchestrator for the "精灵精灵" voice assistant.

Pipeline:
  KWS ("精灵精灵") → Play "我在" → ASR (record command) → LLM → TTS → Play response

Usage:
    conda activate eeg
    cd ~/Projects
    PYTHONPATH="$HOME/Projects:$PYTHONPATH" python3 -m voice_assistant.voice_agent
"""
import os
import base64
import re
import signal
import sys
import time
import threading
import codecs
import queue
import json
import subprocess
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
import numpy as np

sys.stdout.reconfigure(line_buffering=True)

_PARENT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PARENT not in sys.path:
    sys.path.insert(0, _PARENT)

from voice_assistant.kws_engine import WakeWordEngine
from voice_assistant.asr_engine import ASREngine
from voice_assistant.tts_engine import TTSEngine
from voice_assistant.knowledge import KnowledgeBase
from bci.context_state import read_context
from voice_assistant.focus_alert import FocusAlertMonitor

# None means stream every complete sentence.  The former 100-character cap
# silently dropped the tail of otherwise valid long answers.
MAX_VOICE_RESPONSE_CHARS = None
_LIGHT_CONTROL_PATH = "/run/user/1000/elf-light-control.json"
_VIRTUAL_WAKE_PATH = "/run/user/1000/elf-voice-wake.json"
_TEXT_CHAT_REQUEST_PATH = "/run/user/1000/elf-text-chat-request.json"
_TEXT_CHAT_RESPONSE_PATH = "/run/user/1000/elf-text-chat-response.json"
# ELF2 40Pin physical pin 35 is labelled GPIO.25 on the board diagram.
# On RK3588 this is GPIO3_A3, which maps to Linux legacy GPIO line 99
# (GPIO3 base 96 + A3 offset 3).  The external pull-up holds it high;
# pressing the button shorts the line to GND and produces a stable low.
_PHYSICAL_WAKE_GPIO = int(os.environ.get("VOICE_GPIO_WAKE_LINE", "99"))
_PHYSICAL_WAKE_DEBOUNCE_MS = max(
    20, int(os.environ.get("VOICE_GPIO_WAKE_DEBOUNCE_MS", "60"))
)


class DeepSeekClient:
    """Small DeepSeek chat client with bounded local-model fallback."""

    def __init__(self):
        self.api_key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
        self.endpoint = os.environ.get(
            "DEEPSEEK_API_ENDPOINT", "https://api.deepseek.com/chat/completions"
        ).strip()
        self.model = os.environ.get("DEEPSEEK_MODEL", "deepseek-v4-flash").strip()
        self.timeout = max(2.0, float(os.environ.get("DEEPSEEK_TIMEOUT_SECONDS", "8")))

    @property
    def enabled(self) -> bool:
        return bool(self.api_key and self.endpoint.startswith("https://"))

    def ask_stream(self, prompt: str, on_chunk) -> str:
        """Return a DeepSeek answer while forwarding text deltas to TTS."""
        if not self.enabled:
            raise RuntimeError("DeepSeek is not configured")
        body = json.dumps({
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": 256,
            # Voice turns benefit most from time-to-first-sentence.  The
            # response is still the same Chat Completion API, just delivered
            # as SSE deltas so TTS can start before the full answer is ready.
            "stream": True,
            "thinking": {"type": "disabled"},
        }, ensure_ascii=False).encode("utf-8")
        request = Request(
            self.endpoint,
            data=body,
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
                "Accept": "application/json",
            },
            method="POST",
        )
        parts: list[str] = []
        try:
            with urlopen(request, timeout=self.timeout) as response:
                for raw_line in response:
                    line = raw_line.decode("utf-8", "replace").strip()
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        break
                    payload = json.loads(data)
                    choices = payload.get("choices", [])
                    if not choices:
                        continue
                    content = choices[0].get("delta", {}).get("content")
                    if isinstance(content, str) and content:
                        parts.append(content)
                        on_chunk(content.encode("utf-8"))
        except HTTPError as exc:
            raise RuntimeError(f"DeepSeek HTTP {exc.code}") from exc
        except (URLError, OSError, ValueError) as exc:
            raise RuntimeError(f"DeepSeek unavailable: {exc}") from exc
        answer = "".join(parts).strip()
        if not answer:
            raise RuntimeError("DeepSeek returned an empty response")
        return answer


class QwenRealtimeSpeech:
    """Online Qwen-Audio text-in/audio-out turn with local fallback."""

    def __init__(self):
        self.config = self._load_config()
        self.api_key = self.config.get("QWEN_AUDIO_REALTIME_API_KEY", "")
        self.model = self.config.get("QWEN_AUDIO_REALTIME_MODEL", "qwen-audio-3.0-realtime-flash")
        self.voice = self.config.get("QWEN_AUDIO_REALTIME_VOICE", "longanqian")
        self.enabled = self.config.get("QWEN_AUDIO_REALTIME_ENABLED", "0").lower() in {"1", "true", "yes"}
        self.timeout = max(5.0, float(self.config.get("QWEN_AUDIO_REALTIME_TIMEOUT_SECONDS", "20")))
        workspace = self.config.get("QWEN_AUDIO_REALTIME_WORKSPACE_ID", "").strip()
        if workspace:
            self.endpoint = f"wss://{workspace}.cn-beijing.maas.aliyuncs.com/api-ws/v1/realtime?model={self.model}"
        else:
            self.endpoint = f"wss://dashscope.aliyuncs.com/api-ws/v1/realtime?model={self.model}"

    @staticmethod
    def _load_config() -> dict[str, str]:
        path = Path(os.environ.get(
            "QWEN_AUDIO_REALTIME_ENV_FILE",
            "/home/elf/Projects/voice_assistant/qwen_audio_realtime.env",
        ))
        config: dict[str, str] = {}
        try:
            for line in path.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if line and not line.startswith("#") and "=" in line:
                    key, value = line.split("=", 1)
                    config[key.strip()] = value.strip()
        except OSError:
            pass
        return config

    def ask_text(self, prompt: str, play_audio: bool = True) -> str:
        if not self.enabled or not self.api_key:
            raise RuntimeError("Qwen Realtime is not configured")
        try:
            from websockets.sync.client import connect
        except ImportError as exc:
            raise RuntimeError("websockets package is unavailable") from exc

        player = None
        parts: list[str] = []
        audio_seen = False
        try:
            with connect(
                self.endpoint,
                additional_headers={"Authorization": f"Bearer {self.api_key}"},
                open_timeout=8,
            ) as ws:
                ws.recv(timeout=self.timeout)  # session.created
                ws.send(json.dumps({
                    "type": "session.update",
                    "session": {
                        "modalities": ["audio", "text"],
                        "voice": self.voice,
                        "turn_detection": None,
                        "max_history_turns": 8,
                    },
                }, ensure_ascii=False))
                ws.send(json.dumps({
                    "type": "conversation.item.create",
                    "item": {
                        "type": "message",
                        "role": "user",
                        "content": [{"type": "input_text", "text": prompt}],
                    },
                }, ensure_ascii=False))
                ws.send(json.dumps({"type": "response.create", "response": {"modalities": ["audio", "text"]}}))

                while True:
                    event = json.loads(ws.recv(timeout=self.timeout))
                    event_type = event.get("type")
                    if event_type == "error":
                        raise RuntimeError(event.get("error", {}).get("message", "Qwen server error"))
                    if event_type in {"response.audio_transcript.delta", "response.output_text.delta"}:
                        text = event.get("delta", "")
                        if isinstance(text, str):
                            parts.append(text)
                    elif event_type == "response.audio.delta":
                        audio = base64.b64decode(event.get("delta", ""))
                        if audio:
                            if play_audio and player is None:
                                player = subprocess.Popen(
                                    ["pacat", "--playback", "--raw", "--format=s16le",
                                     "--channels=1", "--rate=24000", "--latency-msec=60"],
                                    stdin=subprocess.PIPE,
                                    stdout=subprocess.DEVNULL,
                                    stderr=subprocess.DEVNULL,
                                )
                            if play_audio and player is not None:
                                player.stdin.write(audio)
                                player.stdin.flush()
                            audio_seen = True
                    elif event_type == "response.done":
                        break
            if player is not None:
                player.stdin.close()
                player.wait(timeout=5)
            answer = "".join(parts).strip()
            if not audio_seen or not answer:
                raise RuntimeError("Qwen returned no complete audio response")
            return answer
        except Exception as exc:
            if player is not None and player.poll() is None:
                player.kill()
            if isinstance(exc, RuntimeError):
                raise
            raise RuntimeError(f"Qwen Realtime unavailable: {exc}") from exc


class AlreadyPlayedSpeech:
    """Marker used when the online provider already played its audio."""

    def wait(self):
        return None


def is_repeated_wake_only(text: str) -> bool:
    """Whether post-wake ASR heard only another pronunciation of the wake word."""
    normalized = re.sub(r"[\s，。！？,.!?]+", "", text or "")
    aliases = (
        "\u6d82\u9e26", "\u56fe\u9e26", "\u6d82\u5440", "\u56fe\u5440",
        "\u6d82\u96c5", "\u56fe\u96c5", "\u5154\u7259", "\u864e\u7259",
        "\u4e4c\u9e26", "\u8865\u7259", "\u9014\u96c5", "\u9014\u5440",
    )
    return normalized in aliases or any(normalized == alias * 2 for alias in aliases)


def extract_light_control(text: str) -> str | None:
    """Return a light intent only for explicit Chinese on/off wording.

    Keeping this command grammar deliberately narrow prevents an ordinary
    question containing a lone character such as ``开`` or ``关`` from changing
    the lamp state.
    """
    normalized = re.sub(r"\s+", "", text or "")
    # ASR may include the wake phrase in the command utterance. Strip it so
    # "涂鸦涂鸦开启/关闭" follows the same fast control path as "开启/关闭".
    normalized = re.sub(r"(?:精灵|涂鸦|图鸦|涂呀|图呀|涂雅|图雅|兔呀|涂牙){1,2}", "", normalized)
    off_phrases = ("关灯", "关闭灯", "把灯关", "把灯关闭", "熄灯", "灯灭")
    on_phrases = ("开灯", "打开灯", "把灯开", "把灯打开", "亮灯", "让灯亮")
    # Standalone wake-word commands are deliberately accepted as well.  Do
    # not match a lone “开/关” inside a normal spoken question.
    if normalized in ("关闭", "关掉"):
        return "off"
    # Zipformer commonly transcribes the command “开启” as the homophone
    # “开始”; in this explicit short-command position both mean switch on.
    if normalized in ("开启", "打开", "开始"):
        return "on"
    if any(phrase in normalized for phrase in off_phrases):
        return "off"
    if any(phrase in normalized for phrase in on_phrases):
        return "on"
    return None


def explicit_light_control(text: str) -> str | None:
    """Recognise only short, unambiguous light commands before any LLM call."""
    normalized = re.sub(r"\s+", "", text or "")
    for wake in (
        "涂鸦涂鸦", "图鸦图鸦", "涂呀涂呀", "图呀图呀",
        "精灵精灵", "经历经历", "机灵机灵",
    ):
        normalized = normalized.replace(wake, "")
    if not normalized or len(normalized) > 12:
        return None
    if normalized in {"关闭", "关掉", "关灯", "把灯关掉", "把灯关闭", "熄灯"}:
        return "off"
    if normalized in {"开启", "打开", "开灯", "把灯打开", "把灯开启", "亮灯"}:
        return "on"
    return None


def publish_light_control(control: str) -> None:
    """Atomically hand a recognised voice command to the BCI dashboard."""
    if control not in ("on", "off"):
        return
    payload = {"control": control, "time": int(time.time() * 1000)}
    directory = os.path.dirname(_LIGHT_CONTROL_PATH)
    os.makedirs(directory, exist_ok=True)
    temporary = f"{_LIGHT_CONTROL_PATH}.{os.getpid()}.tmp"
    with open(temporary, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False)
        handle.write("\n")
    os.replace(temporary, _LIGHT_CONTROL_PATH)
    print(f"[Agent] Voice light intent sent to dashboard: {control}")


class SentenceSpeechStream:
    """Speak only complete model sentences while later tokens are generated."""

    def __init__(self, agent):
        self._agent = agent
        self._decoder = codecs.getincrementaldecoder("utf-8")("replace")
        self._text_queue = queue.Queue()
        self._audio_queue = queue.Queue()
        self._buffer = ""
        self._spoken_chars = 0
        self._queued = False
        self._synth_thread = threading.Thread(target=self._synthesize, daemon=True)
        self._play_thread = threading.Thread(target=self._play, daemon=True)
        self._synth_thread.start()
        self._play_thread.start()

    def on_chunk(self, chunk: bytes):
        self._append(self._decoder.decode(chunk))

    def finish(self) -> bool:
        self._append(self._decoder.decode(b"", final=True), flush=True)
        self._text_queue.put(None)
        return self._queued

    def wait(self):
        self._synth_thread.join()
        self._play_thread.join()

    def _append(self, text: str, flush: bool = False):
        self._buffer += text
        endings = "".join(chr(code) for code in (0x3002, 0xFF01, 0xFF1F, 0xFF1B))
        pauses = "".join(chr(code) for code in (0xFF0C, 0x3001, 0xFF1A))
        while self._buffer:
            sentence_positions = [self._buffer.find(mark) for mark in endings]
            sentence_positions = [position for position in sentence_positions if position >= 0]
            # A long clause ending at a comma is safe to synthesize early.
            # Include it even when a later full stop is already buffered.
            pause_positions = [self._buffer.find(mark) for mark in pauses]
            pause_positions = [position for position in pause_positions if position >= 11]
            positions = sentence_positions + pause_positions
            if not positions:
                break
            end = min(positions) + 1
            self._enqueue(self._buffer[:end])
            self._buffer = self._buffer[end:]
        if flush and self._buffer:
            self._enqueue(self._buffer)
            self._buffer = ""

    def _enqueue(self, text: str):
        text = self._agent._prepare_voice_text(text)
        if MAX_VOICE_RESPONSE_CHARS is not None:
            remaining = MAX_VOICE_RESPONSE_CHARS - self._spoken_chars
            if remaining <= 0:
                return
            if len(text) > remaining:
                text = self._agent._prepare_voice_text(text[:remaining])
        if text:
            self._spoken_chars += len(text)
            self._queued = True
            self._text_queue.put(text)

    def _synthesize(self):
        """Prepare later sentences while the playback thread is speaking."""
        try:
            while True:
                text = self._text_queue.get()
                if text is None:
                    return
                started = time.monotonic()
                audio = self._agent.tts.get_cached_audio(text)
                if audio is None:
                    audio = self._agent.tts.synthesize(text)
                print(f"[TTS] stream synth: {time.monotonic() - started:.2f}s")
                if audio is not None and audio.size:
                    self._audio_queue.put(audio)
        finally:
            self._audio_queue.put(None)

    def _play(self):
        """Keep one output stream open so sentence boundaries have no reset gap."""
        import subprocess

        process = None
        audio_started = None
        total_duration = 0.0
        try:
            while True:
                audio = self._audio_queue.get()
                if audio is None:
                    break
                if process is None:
                    process = subprocess.Popen(
                        [
                            "pacat", "--playback", "--raw", "--format=s16le",
                            "--channels=1", f"--rate={self._agent.tts.sample_rate}",
                            "--latency-msec=60",
                        ],
                        stdin=subprocess.PIPE,
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                    )
                    preroll = self._agent._hfp_preroll_pcm()
                    if preroll.size:
                        process.stdin.write(preroll.tobytes())
                        total_duration += len(preroll) / self._agent.tts.sample_rate
                    audio_started = time.monotonic()

                pcm = self._agent._to_playback_pcm(audio)
                process.stdin.write(pcm.tobytes())
                process.stdin.flush()
                total_duration += len(pcm) / self._agent.tts.sample_rate

            if process:
                tail = self._agent._hfp_tail_pcm()
                if tail.size:
                    process.stdin.write(tail.tobytes())
                    total_duration += len(tail) / self._agent.tts.sample_rate
                process.stdin.close()
                elapsed = time.monotonic() - (audio_started or time.monotonic())
                process.wait(timeout=max(0.5, total_duration - elapsed + 0.75))
        except subprocess.TimeoutExpired:
            process.terminate()
            try:
                process.wait(timeout=0.5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=0.5)
        except (BrokenPipeError, OSError, subprocess.SubprocessError):
            if process and process.poll() is None:
                process.kill()


class VoiceAgent:
    """
    Voice-controlled AI assistant.

    States: WAITING → WOKE → RECORDING → THINKING → SPEAKING → WAITING
    """

    def __init__(self):
        self.kws = WakeWordEngine()
        self.asr = ASREngine()
        self.tts = TTSEngine()
        self.llm = None
        self.deepseek = DeepSeekClient()
        self.qwen = QwenRealtimeSpeech()
        self.kb = KnowledgeBase()

        self._wake_lock = threading.Lock()
        self._busy = threading.Event()
        self._pending_wake = threading.Event()
        self._stop_event = threading.Event()
        self._shutting_down = threading.Event()
        self._interaction_thread = None
        self._music_lock = threading.Lock()
        self._music_requested = False
        self._last_emotion_at = 0.0
        self._negative_emotion_streak = 0
        self._last_music_at = 0.0
        self.focus_alert = FocusAlertMonitor(self)
        self._virtual_wake_seen = 0
        self._text_chat_seen = 0
        self._llm_lock = threading.Lock()
        self._gpio_wake_stop = threading.Event()

    # ----------------------------------------------------------------
    #  Lifecycle
    # ----------------------------------------------------------------
    def start(self):
        """Load all models and begin listening for wake word."""
        print("=" * 55)
        print("精灵精灵 — Voice Agent Boot")
        print("=" * 55)

        # The retired ROS/mining sensor receiver is intentionally not started:
        # this voice assistant now serves the BCI focus workflow only.
        threading.Thread(target=self._monitor_bci_emotion, daemon=True).start()
        self.focus_alert.start()
        threading.Thread(
            target=self._monitor_virtual_wake,
            name="dashboard-wake",
            daemon=True,
        ).start()
        threading.Thread(
            target=self._monitor_physical_wake,
            name="gpio-wake",
            daemon=True,
        ).start()
        threading.Thread(
            target=self._monitor_text_chat,
            name="text-chat",
            daemon=True,
        ).start()

        print("\n[1/4] Dedicated acoustic wake-word model...")
        started = time.monotonic()
        self.kws.load()
        print(f"[Agent] KWS load: {time.monotonic() - started:.2f}s")

        print("[2/4] ASR (Zipformer)...")
        started = time.monotonic()
        self.asr.load()
        print(f"[Agent] ASR load: {time.monotonic() - started:.2f}s")
        print("[3/4] TTS (VITS-Melo)...")
        started = time.monotonic()
        self.tts.load()
        print(f"[Agent] TTS load: {time.monotonic() - started:.2f}s")
        print("[4/4] LLM (NPU)...")
        started = time.monotonic()
        self._load_llm()
        print(f"[Agent] LLM load: {time.monotonic() - started:.2f}s")

        print("\n" + "=" * 55)
        print("Agent ready. Say '涂鸦' to wake me up!")
        print("=" * 55 + "\n")

        self.kws.start(on_wake=self._on_wake)

    @staticmethod
    def _start_sensor_receiver():
        """Start ROS2 sensor receiver (runs in background thread)."""
        try:
            import rclpy
            from xiaoche_communication.sensor_receiver import SensorReceiver, get_sensor_state
            rclpy.init(args=[])
            node = SensorReceiver(state=get_sensor_state())
            print("[Sensor] Listening for gas/pointcloud from A733...")
            rclpy.spin(node)
        except Exception as e:
            print(f"[Sensor] Not available: {e}")

    def stop(self):
        """Stop all engines and release resources."""
        if self._shutting_down.is_set():
            return
        self._shutting_down.set()
        print("[Agent] Shutting down...")
        self._busy.set()
        self.kws.stop()
        if (self._interaction_thread and self._interaction_thread.is_alive() and
                self._interaction_thread is not threading.current_thread()):
            self._interaction_thread.join(timeout=20.0)
        if self.llm:
            self.llm.cleanup()
            self.llm = None
        self._stop_event.set()
        self._gpio_wake_stop.set()
        self.focus_alert.stop()
        print("[Agent] Goodbye.")

    def request_stop(self):
        """Ask the main loop to stop from a signal handler."""
        self._stop_event.set()

    def _monitor_virtual_wake(self):
        """Watch for the dashboard button without touching microphone KWS."""
        try:
            self._virtual_wake_seen = os.stat(_VIRTUAL_WAKE_PATH).st_mtime_ns
        except OSError:
            self._virtual_wake_seen = 0
        while not self._stop_event.is_set() and not self._shutting_down.is_set():
            try:
                stamp = os.stat(_VIRTUAL_WAKE_PATH).st_mtime_ns
                if stamp > self._virtual_wake_seen:
                    self._virtual_wake_seen = stamp
                    with open(_VIRTUAL_WAKE_PATH, 'r', encoding='utf-8') as handle:
                        event = json.load(handle)
                    if event.get('source') == 'dashboard_button':
                        print('[Agent] Dashboard virtual wake detected')
                        self._on_wake()
            except FileNotFoundError:
                pass
            except (OSError, ValueError, TypeError, json.JSONDecodeError) as exc:
                print(f'[Agent] Virtual wake event ignored: {exc}')
            time.sleep(0.10)

    def _write_text_chat_response(self, response: dict):
        temporary = _TEXT_CHAT_RESPONSE_PATH + ".tmp"
        try:
            with open(temporary, "w", encoding="utf-8") as handle:
                json.dump(response, handle, ensure_ascii=False)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, _TEXT_CHAT_RESPONSE_PATH)
        except OSError as exc:
            print(f"[TextChat] response write failed: {exc}")

    def _monitor_text_chat(self):
        """Serve dashboard text requests without entering the wake state."""
        try:
            self._text_chat_seen = os.stat(_TEXT_CHAT_REQUEST_PATH).st_mtime_ns
        except OSError:
            self._text_chat_seen = 0
        while not self._stop_event.is_set() and not self._shutting_down.is_set():
            try:
                stamp = os.stat(_TEXT_CHAT_REQUEST_PATH).st_mtime_ns
                if stamp > self._text_chat_seen:
                    self._text_chat_seen = stamp
                    with open(_TEXT_CHAT_REQUEST_PATH, "r", encoding="utf-8") as handle:
                        request = json.load(handle)
                    request_id = str(request.get("request_id", ""))
                    question = str(request.get("question", "")).strip()
                    if not request_id or not question:
                        continue
                    print(f"[TextChat] request {request_id[:8]}")
                    try:
                        # Serialize model calls with voice turns, but do not
                        # set _busy and do not call _on_wake: text mode is an
                        # independent interaction path.
                        with self._llm_lock:
                            answer, _ = self._ask_llm(question, play_audio=False)
                        self._write_text_chat_response({
                            "request_id": request_id,
                            "ok": bool(answer),
                            "answer": answer or "",
                        })
                    except Exception as exc:
                        print(f"[TextChat] request failed: {exc}")
                        self._write_text_chat_response({
                            "request_id": request_id,
                            "ok": False,
                            "error": str(exc),
                        })
            except FileNotFoundError:
                pass
            except (OSError, ValueError, TypeError, json.JSONDecodeError) as exc:
                print(f"[TextChat] request ignored: {exc}")
            time.sleep(0.10)

    @staticmethod
    def _gpio_path(name: str) -> str:
        return f"/sys/class/gpio/gpio{_PHYSICAL_WAKE_GPIO}/{name}"

    def _prepare_physical_wake_gpio(self):
        """Export GPIO3_A3 and configure it as an input.

        The board uses an external pull-up resistor, so the legacy sysfs
        interface only needs to select input mode.  Export/configuration is
        done through the board's existing passwordless sudo rule; no GPIO
        output operation is ever performed.
        """
        gpio_dir = f"/sys/class/gpio/gpio{_PHYSICAL_WAKE_GPIO}"
        command = (
            f"if [ ! -d {gpio_dir} ]; then "
            f"echo {_PHYSICAL_WAKE_GPIO} > /sys/class/gpio/export; fi; "
            f"echo in > {gpio_dir}/direction"
        )
        result = subprocess.run(
            ["sudo", "-n", "sh", "-c", command],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
            timeout=3,
        )
        if result.returncode != 0:
            raise RuntimeError(result.stderr.strip() or "GPIO setup failed")
        return gpio_dir

    def _monitor_physical_wake(self):
        """Poll the active-low physical button with stable-state debounce."""
        try:
            gpio_dir = self._prepare_physical_wake_gpio()
            value_path = os.path.join(gpio_dir, "value")
            print(
                f"[GPIO] Physical wake ready: GPIO3_A3/linux gpio{_PHYSICAL_WAKE_GPIO}, "
                f"active-low, debounce={_PHYSICAL_WAKE_DEBOUNCE_MS}ms"
            )
        except Exception as exc:
            print(f"[GPIO] Physical wake disabled: {exc}")
            return

        debounce = _PHYSICAL_WAKE_DEBOUNCE_MS / 1000.0
        stable = None
        candidate = None
        candidate_since = 0.0
        pressed_latched = False
        while (
            not self._gpio_wake_stop.is_set()
            and not self._stop_event.is_set()
            and not self._shutting_down.is_set()
        ):
            try:
                with open(value_path, "r", encoding="ascii") as handle:
                    level = handle.read(1) == "1"
            except (OSError, ValueError) as exc:
                print(f"[GPIO] Read failed, retrying: {exc}")
                time.sleep(0.5)
                continue

            now = time.monotonic()
            if level != candidate:
                candidate = level
                candidate_since = now
            elif stable != candidate and now - candidate_since >= debounce:
                stable = candidate
                if stable is False and not pressed_latched:
                    pressed_latched = True
                    print("[GPIO] Physical button pressed → wake")
                    self._on_wake()
                elif stable is True:
                    pressed_latched = False
                    print("[GPIO] Physical button released")
            time.sleep(0.01)

    # ----------------------------------------------------------------
    #  Wake callback (called from KWS audio thread — must be fast)
    # ----------------------------------------------------------------
    def _on_wake(self):
        """Handle wake word detection."""
        with self._wake_lock:
            if self._busy.is_set():
                # A proactive focus reminder owns the speaker for several
                # seconds.  Previously a correctly detected wake during that
                # interval was silently discarded. Preserve one wake briefly
                # and begin the interaction as soon as playback releases.
                if not self._pending_wake.is_set():
                    self._pending_wake.set()
                    print("[Agent] Wake detected while busy; queued briefly")
                    threading.Thread(
                        target=self._deliver_pending_wake,
                        name="pending-wake",
                        daemon=True,
                    ).start()
                return
            self._busy.set()
        self._interaction_thread = threading.Thread(
            target=self._handle_interaction,
            daemon=True,
        )
        self._interaction_thread.start()

    def _deliver_pending_wake(self):
        deadline = time.monotonic() + 10.0
        while (time.monotonic() < deadline and
               not self._shutting_down.is_set() and
               not self._stop_event.is_set()):
            if not self._busy.is_set():
                self._pending_wake.clear()
                print("[Agent] Delivering queued wake")
                self._on_wake()
                return
            time.sleep(0.1)
        self._pending_wake.clear()
        print("[Agent] Queued wake expired")

    # ----------------------------------------------------------------
    #  Interaction flow
    # ----------------------------------------------------------------
    def _handle_interaction(self):
        """Full interaction: wake → play "我在" → ASR → LLM → TTS → restart KWS."""
        interaction_started = time.monotonic()
        # Keep the KWS capture open while the confirmation is played. Closing
        # and reopening an HFP source drops the first words of the command.
        # _busy suppresses any duplicate wake callbacks during this interval.

        try:
            # 1. Play pre-generated "我在"
            print("[Agent] Wake! Playing 'wo zai'...")
            self._play_wozai()

            # 2. ASR recording
            started = time.monotonic()
            # VAD still ends ordinary commands promptly; this only prevents
            # long natural questions from being cut at eight seconds.
            question = self.asr.listen_and_transcribe(timeout=25.0)
            print(f"[Agent] ASR stage: {time.monotonic() - started:.2f}s")

            if not question:
                self._speak("我没有听清，请再说一遍")
                return

            # During reliability tests users often repeat the wake word. Once
            # the first one has already woken the agent, do not send a second
            # ASR rendering such as "虎牙" to the LLM as if it were a question.
            if is_repeated_wake_only(question):
                print(f"[Agent] Repeated wake alias after wake: {question!r}; listening again")
                self._speak("\u6211\u5728\uff0c\u8bf7\u8bf4")
                question = self.asr.listen_and_transcribe(timeout=25.0)
                if not question or is_repeated_wake_only(question):
                    print("[Agent] No command after repeated wake alias")
                    return

            print(f"[Agent] User: {question}")

            # ASR is the AI-side understanding step.  A recognised explicit
            # command is sent to the dashboard, which owns the Tuya MQTT link.
            light_control = explicit_light_control(question)
            if light_control:
                publish_light_control(light_control)
                # A command must not wait for a cloud LLM round trip.  The
                # Tuya bridge reports DP103 independently in the background.
                self._speak("已开启" if light_control == "on" else "已关闭")
                return

            # LLM inference (with knowledge base)
            started = time.monotonic()
            with self._llm_lock:
                answer, streamed_speech = self._ask_llm(question)
            print(f"[Agent] LLM stage: {time.monotonic() - started:.2f}s")
            if not answer:
                self._speak("我想不出答案")
                return

            print(f"[Agent] LLM: {answer}")

            # 5. TTS + Play
            if streamed_speech:
                streamed_speech.wait()
            else:
                self._speak(answer)

            # A voice conversation never starts music.  Playback is controlled
            # solely by the explicit Tuya DP105 music command.

        except Exception as e:
            print(f"[Agent] Error: {e}")
            import traceback
            traceback.print_exc()
        finally:
            print(f"[Agent] Interaction total: {time.monotonic() - interaction_started:.2f}s")
            if not self._shutting_down.is_set() and not self._stop_event.is_set():
                # The active KWS stream marks itself detected after a wake.
                # Recreate it after the reply so the next wake can fire, while
                # keeping it alive throughout ASR to avoid HFP cold-start loss.
                self.kws.stop()
                self.kws.start(on_wake=self._on_wake)
            self._busy.clear()

    # ----------------------------------------------------------------
    #  Sub-components
    # ----------------------------------------------------------------
    def _load_llm(self):
        try:
            from dispatch.skills.chat import ChatSkill
            # This object is the strictly local fallback for Qwen Realtime.
            # Do not let ChatSkill silently choose DeepSeek or another cloud
            # provider here: an offline fallback must work without a network.
            self.llm = ChatSkill(use_npu=False, allow_cloud=False)
            if not self.llm.load():
                raise RuntimeError("CPU fallback model could not be loaded")
        except Exception as e:
            print(f"[Agent] LLM not available: {e}")
            self.llm = None

    def _ask_llm(self, question: str, play_audio: bool = True):
        bci_info = self._get_bci_prompt_context()
        vision_info = self._get_vision_context(question) if self._is_visual_question(question) else ""

        # 检索相关知识库内容
        matches = self.kb.search(question, top_k=2)
        if matches and not vision_info and not self.qwen.enabled:
            title, content = matches[0]
            steps = [
                re.sub(r"^\d+\.\s*", "", line.strip())
                for line in content.splitlines()
                if re.match(r"^\d+\.", line.strip())
            ]
            if steps:
                print(f"[Agent] KB direct answer: {title}")
                return self._prepare_voice_text(f"{title}：{steps[0]}"), None

        # Attach only tiny, fresh state snapshots. No request history is kept.
        sensor_info = ""
        try:
            from xiaoche_communication.sensor_receiver import get_sensor_state
            state = get_sensor_state()
            gas = state.get_gas_summary()
            obs = state.get_obstacle_summary()
            if gas != "无气体数据" or obs != "未检测到障碍物":
                sensor_info = f"【当前环境传感器数据】\n气体: {gas}\n障碍物: {obs}\n"
        except Exception:
            pass

        voice_instruction = (
            "请直接用自然口语回答，不要使用Markdown或列表。回答应简洁但完整；"
            "内容较长时用完整短句分段表达，不能在句子中间戛然而止。"
            "必须照顾当前脑电注意力：注意力低于30%时只给最重要的结论和一个下一步，"
            "句子要短，并可温和建议先休息；30%到70%时控制在三句话内；"
            "只有注意力较高时才展开解释，不能批评用户或武断下结论。"
            "涉及矿山事故或急救时优先遵循参考知识；不确定时要求立即报警并等待专业救援，"
            "禁止建议拔出贯穿身体的异物或执行其他高风险操作。"
            "语音转写可能有误；若问题含义不清，先简短确认用户想问什么，不要按猜测作答。"
            "没有提供实时天气、位置或传感器数据时，明确说明无法获取该数据，绝不编造结论。"
        )

        # Current project policy: focus-assistant only.  This replacement is
        # intentionally kept here so stale prompt text from the old mining
        # prototype cannot leak into either Qwen or the local fallback.
        voice_instruction = (
            "你是脑电专注辅助助手。请用自然、简短的中文回答，不使用 Markdown。"
            "回答要参考当前注意力状态：低于 50% 时只给最重要的结论，"
            "可以先说明‘检测到您注意力低，我将简洁直白地回答’；"
            "50% 到 70% 时控制在三句话内；较高时再展开解释。"
            "注意力较高时，可以先说明‘检测到您注意力高，我就给您详细讲讲’。"
            "当用户提问与注意力相关时，不受上述注意力要求和字数限制，"
            "可以全面、具体地讲解，并根据当前注意力给出建议："
            "清理环境和手机干扰、拆分任务并采用 25 分钟专注、"
            "一次只做一件事、保证睡眠并少糖、出现杂念时回到手头任务。"
            "不要提及矿山、毒气、事故、急救、车辆或任何未被用户询问的旧项目内容。"
            "不确定时如实说明，不编造天气、位置或传感器数据。"
        )
        # Voice interaction no longer depends on the retired ROS/mining
        # receiver. Keep BCI context only, and run vision only when asked.
        context_parts = [part for part in (bci_info, vision_info) if part]
        if context_parts:
            context = "\n\n".join(context_parts)
            prompt = (
                f"请参考以下信息回答问题，回答要专业、简洁、实用：\n\n"
                f"{context}\n\n"
                f"用户问题：{question}\n{voice_instruction}"
            )
        else:
            prompt = f"{question}\n{voice_instruction}"

        if matches and not vision_info:
            # Inject complete matched knowledge into both the online Qwen and
            # offline NPU prompts. The direct shortcut above is only retained
            # when Qwen is disabled, so online answers see the full procedure.
            prompt = self.kb.inject_prompt(question, prompt)
            print(f"[Agent] Knowledge injected into model prompt: {len(matches)} topic(s)")

        # Online path: Qwen returns both text and 24 kHz PCM, so it owns the
        # response playback. Any network/API failure falls through to the
        # preloaded local NPU model and local TTS without changing the turn.
        if self.qwen.enabled:
            try:
                answer = self.qwen.ask_text(prompt, play_audio=play_audio)
                print("[Agent] Qwen Realtime response used")
                return self._prepare_voice_text(answer), AlreadyPlayedSpeech() if play_audio else None
            except RuntimeError as exc:
                print(f"[Agent] Qwen unavailable; using local CPU model: {exc}")

        if not self.llm or not self.llm.is_ready():
            return "语言模型未就绪", None

        speaker = SentenceSpeechStream(self) if play_audio else None
        try:
            answer = self.llm.execute(
                prompt,
                max_tokens=256,
                on_chunk=speaker.on_chunk if speaker else None,
            )
        except Exception:
            if speaker:
                speaker._text_queue.put(None)
                speaker.wait()
            raise
        streamed = speaker.finish() if speaker else False
        return self._prepare_voice_text(answer), speaker if streamed else None

    @staticmethod
    def _is_visual_question(question: str) -> bool:
        visual_phrases = (
            "摄像头", "相机", "画面", "图像", "镜头", "看一下前面", "看看前面",
            "前面有什么", "周围有什么", "眼前有什么", "这是什么东西",
        )
        return any(phrase in question for phrase in visual_phrases)

    @staticmethod
    def _get_bci_prompt_context() -> str:
        state = read_context()
        parts = []
        attention = state.get("attention")
        if isinstance(attention, (int, float)):
            label = "专注" if attention >= 0.7 else ("分心" if attention < 0.3 else "一般")
            percent = round(max(0.0, min(1.0, float(attention))) * 100)
            parts.append(f"注意力{percent}%（{label}）")
        emotion = state.get("emotion")
        if isinstance(emotion, dict):
            values = {name: float(emotion.get(name, 0.0)) for name in ("negative", "neutral", "positive")}
            name = max(values, key=values.get)
            labels = {"negative": "偏消极", "neutral": "中性", "positive": "偏积极"}
            parts.append(f"情绪{labels[name]}（{values[name]:.2f}）")
        if not parts:
            return ""
        return "【实时脑电状态】" + "，".join(parts) + "。仅据此调整语气与关怀程度，不把它当作事实判断。"

    def _monitor_bci_emotion(self) -> None:
        """Track fresh EEG emotion updates without adding work to a voice turn."""
        while not self._stop_event.wait(1.0):
            state = read_context()
            emotion_at = state.get("emotion_at")
            emotion = state.get("emotion")
            if not isinstance(emotion_at, (int, float)) or emotion_at <= self._last_emotion_at:
                continue
            self._last_emotion_at = emotion_at
            if not isinstance(emotion, dict):
                continue
            negative = float(emotion.get("negative", 0.0))
            positive = float(emotion.get("positive", 0.0))
            if negative >= 0.65 and negative > positive:
                self._negative_emotion_streak += 1
            else:
                self._negative_emotion_streak = 0
            if self._negative_emotion_streak >= 3 and time.monotonic() - self._last_music_at >= 600:
                with self._music_lock:
                    self._music_requested = True
                self._negative_emotion_streak = 0
                self._last_music_at = time.monotonic()
                print("[Agent] Sustained negative EEG emotion: music requested")

    def _consume_music_request(self) -> bool:
        with self._music_lock:
            requested = self._music_requested
            self._music_requested = False
            return requested

    @staticmethod
    def _get_vision_context(question: str) -> str:
        """Run YOLO in a disposable child process, never in the normal voice path."""
        command = [sys.executable, "-m", "voice_assistant.vision_probe"]
        try:
            result = subprocess.run(command, capture_output=True, text=True, timeout=8, check=False)
            lines = [line for line in result.stdout.splitlines() if line.strip().startswith("{")]
            data = json.loads(lines[-1]) if lines else {}
        except (OSError, subprocess.TimeoutExpired, json.JSONDecodeError) as exc:
            print(f"[Vision] unavailable: {exc}")
            return "【视觉】摄像头或视觉识别暂不可用，请如实说明无法看到画面。"
        if not data.get("ok"):
            print(f"[Vision] failed: {data.get('error', 'unknown error')}")
            return "【视觉】摄像头或视觉识别暂不可用，请如实说明无法看到画面。"
        objects = data.get("objects", [])
        if not objects:
            return "【视觉 YOLO】当前画面未识别到可确认的物体。"
        summary = "，".join(f"{item['label']} {item['confidence']:.0%}" for item in objects)
        return f"【视觉 YOLO 当前画面】{summary}。请结合用户问题回答，不能编造画面中未检测到的内容。"

    @staticmethod
    def _prepare_voice_text(text: str) -> str:
        """Normalize model output for short, clean speech synthesis."""
        text = re.sub(r"[`*_#>]", "", text or "")
        text = re.sub(r"\s*\n+\s*", "，", text)
        text = re.sub(r"\s+", " ", text).strip(" ，")
        if MAX_VOICE_RESPONSE_CHARS is None or len(text) <= MAX_VOICE_RESPONSE_CHARS:
            return text

        shortened = text[:MAX_VOICE_RESPONSE_CHARS]
        cut = max(shortened.rfind(mark) for mark in "。！？；")
        if cut >= MAX_VOICE_RESPONSE_CHARS // 2:
            return shortened[:cut + 1]
        return shortened.rstrip("，,；;：:") + "。"

    def _speak(self, text: str):
        """Synthesize and play TTS audio."""
        print(f"[TTS] '{text}'")
        cached_audio = self.tts.get_cached_audio(text)
        if cached_audio is not None:
            self._play_audio(cached_audio)
            return

        segments = self._split_tts_segments(text)
        if len(segments) > 1:
            self._play_audio_streaming(segments)
            return

        started = time.monotonic()
        audio = self.tts.synthesize(text)
        print(f"[TTS] synth: {time.monotonic() - started:.2f}s")
        self._play_audio(audio)

    @staticmethod
    def _split_tts_segments(text: str) -> list[str]:
        """Split only at natural speech pauses; text is never omitted."""
        punctuation = "".join(
            chr(code) for code in (0xFF0C, 0x3002, 0xFF01, 0xFF1F, 0xFF1B, 0xFF1A)
        )
        segments = re.findall(f"[^{punctuation}]+[{punctuation}]?", text)
        return segments if len(segments) > 1 else [text]

    @staticmethod
    def _uses_hfp_output() -> bool:
        """HFP needs a short silent warm-up or it drops the first syllables."""
        import subprocess

        try:
            result = subprocess.run(
                ["pactl", "get-default-sink"],
                capture_output=True,
                text=True,
                timeout=0.25,
            )
        except (OSError, subprocess.SubprocessError):
            return False
        sink = result.stdout.strip()
        return sink.startswith("bluez_sink.") and ".handsfree_" in sink

    @staticmethod
    def _to_playback_pcm(audio: np.ndarray) -> np.ndarray:
        """Normalize quiet TTS output before converting it to signed PCM."""
        audio_out = np.clip(audio.astype(np.float32).ravel(), -1.0, 1.0)
        peak = float(np.abs(audio_out).max()) if audio_out.size else 0.0
        if 0 < peak < 0.3:
            audio_out = audio_out * (0.95 / peak)
        return (np.clip(audio_out, -1.0, 1.0) * 32767).astype(np.int16)

    @staticmethod
    def _has_active_capture() -> bool:
        """The wake-word capture keeps the HFP transport warm between replies."""
        import subprocess

        try:
            result = subprocess.run(
                ["pactl", "list", "short", "source-outputs"],
                capture_output=True,
                text=True,
                timeout=0.25,
            )
        except (OSError, subprocess.SubprocessError):
            return False
        return bool(result.stdout.strip())

    def _hfp_preroll_pcm(self) -> np.ndarray:
        if not self._uses_hfp_output():
            return np.array([], dtype=np.int16)
        seconds = 0.18 if self._has_active_capture() else 0.55
        return np.zeros(int(self.tts.sample_rate * seconds), dtype=np.int16)

    def _hfp_tail_pcm(self) -> np.ndarray:
        """Keep HFP open briefly so the final syllable is not clipped."""
        if not self._uses_hfp_output():
            return np.array([], dtype=np.int16)
        return np.zeros(int(self.tts.sample_rate * 0.18), dtype=np.int16)

    def _play_audio_streaming(self, segments: list[str]):
        """Generate the next sentence while ALSA plays the current one."""
        import subprocess

        synth_started = time.monotonic()
        audio = self.tts.synthesize(segments[0])
        print(f"[TTS] first segment synth: {time.monotonic() - synth_started:.2f}s")
        if audio is None or audio.size == 0:
            return

        process = None
        audio_started = None
        total_duration = 0.0
        try:
            process = subprocess.Popen(
                [
                    "pacat", "--playback", "--raw", "--format=s16le",
                    "--channels=1", f"--rate={self.tts.sample_rate}",
                    "--latency-msec=60",
                ],
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            preroll = self._hfp_preroll_pcm()
            if preroll.size:
                audio_started = time.monotonic()
                process.stdin.write(preroll.tobytes())
                process.stdin.flush()
                total_duration += len(preroll) / self.tts.sample_rate
            for index, segment in enumerate(segments):
                if audio is not None and audio.size:
                    audio_i16 = self._to_playback_pcm(audio)
                    if audio_started is None:
                        audio_started = time.monotonic()
                    process.stdin.write(audio_i16.tobytes())
                    process.stdin.flush()
                    total_duration += len(audio_i16) / self.tts.sample_rate

                if index + 1 < len(segments):
                    synth_started = time.monotonic()
                    audio = self.tts.synthesize(segments[index + 1])
                    print(
                        f"[TTS] segment {index + 2} synth: "
                        f"{time.monotonic() - synth_started:.2f}s"
                    )

            tail = self._hfp_tail_pcm()
            if tail.size:
                process.stdin.write(tail.tobytes())
                total_duration += len(tail) / self.tts.sample_rate
            process.stdin.close()
            elapsed = time.monotonic() - (audio_started or time.monotonic())
            process.wait(timeout=max(0.5, total_duration - elapsed + 0.75))
        except subprocess.TimeoutExpired:
            process.terminate()
            try:
                process.wait(timeout=0.5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=0.5)
        except (BrokenPipeError, OSError, subprocess.SubprocessError):
            if process and process.poll() is None:
                process.kill()

    def _play_wozai(self):
        """Play pre-generated '我在' audio."""
        audio = self.tts.wozai_audio
        self._play_audio(audio)

    def _play_audio(self, audio: np.ndarray):
        """Stream raw PCM to ALSA without a temporary WAV file."""
        if audio is None or audio.size == 0:
            return
        import subprocess
        audio_i16 = self._to_playback_pcm(audio)
        preroll = self._hfp_preroll_pcm()
        tail = self._hfp_tail_pcm()
        payload = preroll.tobytes() + audio_i16.tobytes() + tail.tobytes()
        duration = (len(preroll) + len(audio_i16) + len(tail)) / self.tts.sample_rate
        process = None
        try:
            process = subprocess.Popen(
                [
                    "pacat", "--playback", "--raw", "--format=s16le",
                    "--channels=1", f"--rate={self.tts.sample_rate}",
                    "--latency-msec=60",
                ],
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            process.communicate(
                input=payload,
                timeout=duration + 0.5,
            )
        except subprocess.TimeoutExpired:
            process.terminate()
            try:
                process.wait(timeout=0.5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=0.5)
        except (OSError, subprocess.SubprocessError):
            if process and process.poll() is None:
                process.kill()

    # ----------------------------------------------------------------
    #  Interactive mode
    # ----------------------------------------------------------------
    def run_forever(self):
        """Blocking main loop. Press Ctrl+C to stop."""
        self.start()
        try:
            self._stop_event.wait()
        except KeyboardInterrupt:
            print("\n[Agent] Interrupted by user.")
        finally:
            self.stop()


def main():
    agent = VoiceAgent()
    signal.signal(signal.SIGTERM, lambda signum, frame: agent.request_stop())
    signal.signal(signal.SIGINT, lambda signum, frame: agent.request_stop())
    agent.run_forever()


if __name__ == "__main__":
    main()
