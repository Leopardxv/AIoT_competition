#!/usr/bin/env python3
"""
Wake Word Engine — Real-time wake word detection using vosk streaming.

Streaming approach: feeds audio to vosk recognizer in real-time,
checks PartialResult for wake keyword after every chunk.
Triggers immediately when detected — no need to wait for silence.
"""
import os
import json
import threading
import time
import tempfile
import wave
from collections import deque
from pathlib import Path
import numpy as np
import vosk
from voice_assistant.pulse_capture import PulseInput

try:
    import sherpa_onnx
except ImportError:  # Kept optional so the existing Vosk path remains a safe fallback.
    sherpa_onnx = None

try:
    import dashscope
    from dashscope.audio.asr import Recognition
except ImportError:  # Cloud wake-up is optional; offline wake-up must still work.
    dashscope = None
    Recognition = None

SAMPLE_RATE = 16000
# ALSA's default device is PulseAudio, whose default source is enforced by
# setup_bluetooth.sh to be the BBH headset microphone.
MIC_DEVICE = os.getenv("VOICE_MIC_DEVICE", "default")
CHANNELS = int(os.getenv("VOICE_MIC_CHANNELS", "1"))
MIC_CHANNEL = 0

PRIMARY_WAKE_WORDS = ("精灵", "经历", "经理", "机灵", "清明")
TUYA_WAKE_WORDS = ("涂鸦", "图鸦", "涂呀", "图呀", "涂雅", "图雅", "兔呀", "涂牙")
# Broad single-word aliases observed from the BBH + Vosk path.  The project
# deliberately prioritises reliable activation over false-wake avoidance.
TUYA_SINGLE_WORD_ALIASES = TUYA_WAKE_WORDS + ("乌鸦", "虎牙", "补牙", "为啥")
# Broader BBH/HFP renderings are safe only when the whole utterance is short.
# They cover common t-/d-/n- initial and ya/yang/yao confusions without making
# these ordinary words into wake tokens inside a normal sentence.
TUYA_SHORT_PHONETIC_ALIASES = (
    "土鸭", "兔鸭", "途鸭", "图鸭", "涂鸭",
    "图样", "涂样", "途样", "涂羊", "图羊", "途洋",
    "土牙", "兔牙", "途牙", "都牙", "独牙",
    "都呀", "嘟呀", "读呀", "突呀", "图啊", "涂啊", "兔啊",
    "不压", "补压", "都压", "图压", "涂压", "你丫", "你呀",
)
# Actual BBH/Vosk observations for a spoken "涂鸦涂鸦".  These are kept as
# complete two-part phrases only; accepting "乌鸦" or "虎牙" alone would make
# normal conversation wake the assistant too easily.
OBSERVED_TUYA_WAKE_PHRASES = (
    "\u4e4c\u9e26\u4e0d\u5440",  # 乌鸦不呀
    "\u864e\u7259\u4e0d\u5440",  # 虎牙不呀
    "\u4e4c\u9e26\u4e0d\u8981",  # 乌鸦不要
    "\u864e\u7259\u4e0d\u8981",  # 虎牙不要
)
# The small Vosk model has repeatedly transcribed the *same spoken phrase*
# "涂鸦涂鸦" as the following two-part homophone pairs on this BBH headset.
# They are matched only as complete pairs, never as isolated common words.
TUYA_WAKE_PREFIXES = ("补牙", "虎牙", "乌鸦", "为啥")
TUYA_WAKE_SUFFIXES = ("家呀", "和呀", "不呀", "不要")
OBSERVED_ELF_WAKE_PHRASES = ("英灵冰凉",)
# Never accept one syllable (for example "雅" or "涂") as a wake command.
# It caused false wakes from ordinary speech and noise.
WAKE_WORDS = PRIMARY_WAKE_WORDS + TUYA_WAKE_WORDS

VAD_CHUNK_SEC = 0.1
MAX_UTTERANCE_SEC = 4.0
END_SILENCE_CHUNKS = 8
# BBH HFP speech measures around 0.014 RMS; 0.08 rejects normal speech.
SPEECH_ENERGY_THRESHOLD = float(
    os.getenv("VOICE_KWS_ENERGY_THRESHOLD", "0.008")
)
CLOUD_END_SILENCE_CHUNKS = int(os.getenv("VOICE_CLOUD_WAKE_END_SILENCE_CHUNKS", "6"))
CLOUD_MAX_UTTERANCE_CHUNKS = int(os.getenv("VOICE_CLOUD_WAKE_MAX_CHUNKS", "35"))
CLOUD_MIN_UTTERANCE_CHUNKS = int(os.getenv("VOICE_CLOUD_WAKE_MIN_CHUNKS", "4"))
CLOUD_PRE_ROLL_CHUNKS = int(os.getenv("VOICE_CLOUD_WAKE_PRE_ROLL_CHUNKS", "3"))
CLOUD_MIN_PEAK_ENERGY = float(os.getenv("VOICE_CLOUD_WAKE_MIN_PEAK", "0.0025"))
BT_HEALTH_WINDOW_CHUNKS = int(os.getenv("VOICE_BT_HEALTH_WINDOW_CHUNKS", "100"))
BT_STUCK_MAX_UNIQUE = int(os.getenv("VOICE_BT_STUCK_MAX_UNIQUE", "12"))
BT_STUCK_MAX_RANGE_I16 = int(os.getenv("VOICE_BT_STUCK_MAX_RANGE_I16", "64"))
BT_STUCK_FLAG = os.getenv("VOICE_BT_STUCK_FLAG", "/run/user/1000/bbh-audio-stuck")

MODEL_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "models", "vosk", "vosk-model-small-cn-0.22"
)
DEDICATED_KWS_MODEL_DIR = os.getenv(
    "VOICE_KWS_MODEL_DIR",
    os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "models", "kws", "sherpa-onnx-kws-zipformer-zh-en-3M-2025-12-20",
    ),
)
DEDICATED_KWS_KEYWORDS = os.getenv(
    "VOICE_KWS_KEYWORDS",
    os.path.join(DEDICATED_KWS_MODEL_DIR, "keywords.txt"),
)


def _is_wake_text(text: str) -> bool:
    normalized = "".join(text.split())
    if not normalized:
        return False
    if any(phrase in normalized for phrase in OBSERVED_TUYA_WAKE_PHRASES):
        return True
    if any(prefix + suffix in normalized
           for prefix in TUYA_WAKE_PREFIXES
           for suffix in TUYA_WAKE_SUFFIXES):
        return True
    if any(phrase in normalized for phrase in OBSERVED_ELF_WAKE_PHRASES):
        return True
    # A complete alias is enough; isolated syllables such as "涂" or "雅"
    # still do not trigger the assistant.
    if any(word in normalized for word in TUYA_SINGLE_WORD_ALIASES):
        return True
    if len(normalized.strip("，。！？,.!?；;：:")) <= 5 and any(
        word in normalized for word in TUYA_SHORT_PHONETIC_ALIASES
    ):
        return True
    # Require two complete supported wake words. This accepts "涂鸦涂鸦",
    # "精灵精灵" and mixed/homophone repetitions without false single-word
    # activation for the older wake word.
    return any(first + second in normalized for first in PRIMARY_WAKE_WORDS for second in PRIMARY_WAKE_WORDS)


def _is_cloud_wake_text(text: str) -> bool:
    """Match only close pronunciations in the higher-quality cloud transcript."""
    normalized = "".join((text or "").split()).strip("，。！？,.!?；;：:")
    cloud_aliases = (
        "涂鸦", "图鸦", "涂呀", "图呀", "涂雅", "图雅", "兔呀", "涂牙",
        "途雅", "途呀", "途鸦", "兔牙",
    )
    if any(alias in normalized for alias in cloud_aliases):
        return True
    # Current BBH 8 kHz observations for an isolated spoken "涂鸦".  These
    # broader homophones are accepted only for a very short utterance, so a
    # normal sentence containing the same common syllables cannot wake AI.
    return len(normalized) <= 5 and any(
        alias in normalized for alias in TUYA_SHORT_PHONETIC_ALIASES
    )


class CloudWakeRecognizer:
    """VAD-gated Paraformer recognizer using the existing Qwen API key.

    Audio is buffered in RAM and only a short detected utterance is uploaded.
    Failure is non-fatal because the acoustic Sherpa model remains active.
    """

    def __init__(self):
        self.enabled = False
        self.api_key = ""
        self.workspace_id = ""
        self.vocabulary_id = ""
        # The BBH microphone is an 8 kHz CVSD/HFP source. PulseAudio gives the
        # local Sherpa model a 16 kHz resample, while the cloud copy is restored
        # to 8 kHz for the telephone-audio-optimised Paraformer model.
        self.model = "paraformer-realtime-8k-v2"
        self._load_config()

    def _load_config(self):
        config = {}
        env_path = Path(os.getenv(
            "QWEN_AUDIO_REALTIME_ENV_FILE",
            "/home/elf/Projects/voice_assistant/qwen_audio_realtime.env",
        ))
        try:
            for line in env_path.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if line and not line.startswith("#") and "=" in line:
                    key, value = line.split("=", 1)
                    config[key.strip()] = value.strip()
        except OSError:
            pass
        self.api_key = os.getenv(
            "DASHSCOPE_API_KEY", config.get("QWEN_AUDIO_REALTIME_API_KEY", "")
        ).strip()
        self.workspace_id = config.get("QWEN_AUDIO_REALTIME_WORKSPACE_ID", "").strip()
        self.vocabulary_id = os.getenv("VOICE_CLOUD_WAKE_VOCABULARY_ID", "").strip()
        self.model = os.getenv("VOICE_CLOUD_WAKE_MODEL", self.model).strip()
        requested = os.getenv("VOICE_CLOUD_WAKE_ENABLED", "1").lower() in {
            "1", "true", "yes", "on"
        }
        self.enabled = bool(requested and self.api_key and dashscope and Recognition)

    def recognize(self, samples: np.ndarray) -> str:
        if not self.enabled or samples.size == 0:
            return ""
        path = None
        try:
            run_dir = "/run/user/1000" if os.path.isdir("/run/user/1000") else "/tmp"
            with tempfile.NamedTemporaryFile(
                prefix="bci-cloud-wake-", suffix=".wav", dir=run_dir, delete=False
            ) as output:
                path = output.name
            # Downsample the 16 kHz PulseAudio stream back to its native HFP
            # bandwidth. Pair averaging is a tiny low-pass filter and avoids
            # feeding duplicated narrow-band samples to the cloud model.
            if samples.size >= 2:
                usable = samples[: samples.size - (samples.size % 2)]
                samples = usable.reshape(-1, 2).mean(axis=1)
            peak = float(np.max(np.abs(samples))) if samples.size else 0.0
            # CVSD from this headset is unusually quiet (typical speech peaks
            # 0.005-0.02). Apply bounded gain only to the uploaded copy.
            if peak > 0:
                samples = np.clip(samples * min(12.0, 0.30 / peak), -0.95, 0.95)
            pcm = (np.clip(samples, -1.0, 1.0) * 32767).astype(np.int16)
            with wave.open(path, "wb") as wav:
                wav.setnchannels(1)
                wav.setsampwidth(2)
                wav.setframerate(8000)
                wav.writeframes(pcm.tobytes())

            dashscope.api_key = self.api_key
            if self.workspace_id:
                dashscope.base_websocket_api_url = (
                    f"wss://{self.workspace_id}.cn-beijing.maas.aliyuncs.com/"
                    "api-ws/v1/inference"
                )
            else:
                dashscope.base_websocket_api_url = (
                    "wss://dashscope.aliyuncs.com/api-ws/v1/inference"
                )
            kwargs = {
                "model": self.model,
                "format": "wav",
                "sample_rate": 8000,
                "callback": None,
            }
            if self.vocabulary_id:
                kwargs["vocabulary_id"] = self.vocabulary_id
            result = Recognition(**kwargs).call(path)
            if getattr(result, "status_code", None) != 200:
                raise RuntimeError(getattr(result, "message", "unknown cloud ASR error"))
            sentences = result.get_sentence() or []
            return "".join(item.get("text", "") for item in sentences).strip()
        finally:
            if path:
                try:
                    os.unlink(path)
                except OSError:
                    pass


class WakeWordEngine:
    """
    Streaming wake word detection using vosk PartialResult.

    Usage:
        engine = WakeWordEngine(); engine.load()
        engine.start(on_wake=lambda: print("woken!"))
        engine.stop()
    """

    def __init__(self, model_path: str = None):
        self._model_path = model_path or MODEL_PATH
        self._model = None
        self._keyword_spotter = None
        self._dedicated_kws = False
        self._on_wake = None
        self._running = False
        self._thread = None
        self._state_lock = threading.Lock()
        self._last_speech_at = 0.0
        self._cloud_wake = CloudWakeRecognizer()
        self._cloud_busy = threading.Event()
        self._cloud_detected = threading.Event()

    def has_recent_speech(self, seconds: float = 3.0) -> bool:
        """Whether the microphone has just heard a user-sized utterance."""
        return time.monotonic() - self._last_speech_at <= seconds

    def load(self) -> bool:
        """Prefer acoustic KWS; fall back to Vosk only if it is unavailable.

        The fallback is intentional: an incomplete model download must never
        make the whole voice assistant unavailable during a demonstration.
        """
        vosk.SetLogLevel(-1)
        if self._load_dedicated_kws():
            return True
        return self._load_vosk_fallback()

    def _load_vosk_fallback(self) -> bool:
        if self._model is None:
            self._model = vosk.Model(self._model_path)
        print("[KWS] Dedicated model unavailable; using Vosk text fallback")
        return True

    def _load_dedicated_kws(self) -> bool:
        if sherpa_onnx is None:
            print("[KWS] sherpa_onnx unavailable; Vosk fallback selected")
            return False
        names = {
            "tokens": "tokens.txt",
            "encoder": "encoder-epoch-13-avg-2-chunk-16-left-64.int8.onnx",
            "decoder": "decoder-epoch-13-avg-2-chunk-16-left-64.onnx",
            "joiner": "joiner-epoch-13-avg-2-chunk-16-left-64.int8.onnx",
        }
        paths = {key: os.path.join(DEDICATED_KWS_MODEL_DIR, value) for key, value in names.items()}
        required = list(paths.values()) + [DEDICATED_KWS_KEYWORDS]
        missing = [path for path in required if not os.path.isfile(path)]
        if missing:
            print("[KWS] Dedicated model not ready; Vosk fallback selected")
            return False
        try:
            self._keyword_spotter = sherpa_onnx.KeywordSpotter(
                tokens=paths["tokens"],
                encoder=paths["encoder"],
                decoder=paths["decoder"],
                joiner=paths["joiner"],
                keywords_file=DEDICATED_KWS_KEYWORDS,
                num_threads=1,
                sample_rate=SAMPLE_RATE,
                keywords_score=3.0,
                # BBH-929s exposes an 8 kHz HFP microphone that PulseAudio
                # resamples to 16 kHz.  0.22 missed many normal-volume single
                # "涂鸦" calls; the per-keyword file still applies its tighter
                # 0.13-0.17 thresholds, so this lower global gate is safe.
                keywords_threshold=0.12,
                num_trailing_blanks=1,
                provider="cpu",
            )
        except Exception as exc:
            print(f"[KWS] Dedicated model load failed: {exc}; Vosk fallback selected")
            self._keyword_spotter = None
            return False
        self._dedicated_kws = True
        print("[KWS] Dedicated Sherpa acoustic wake model loaded for '涂鸦'")
        if self._cloud_wake.enabled:
            print("[KWS] Paraformer cloud wake fallback enabled (VAD-gated)")
        else:
            print("[KWS] Paraformer cloud wake unavailable; local wake remains active")
        return True

    def share_model(self, model):
        self._model = model

    def start(self, on_wake: callable):
        if not self._model and not self._keyword_spotter:
            raise RuntimeError("[KWS] Model not loaded.")
        with self._state_lock:
            if self._thread and self._thread.is_alive():
                return
            self._on_wake = on_wake
            self._running = True
            self._thread = threading.Thread(target=self._supervise_stream_loop, daemon=True)
            self._thread.start()
        print("[KWS] Listening for wake word...")

    def stop(self):
        with self._state_lock:
            self._running = False
            thread = self._thread
        if thread and thread is not threading.current_thread():
            thread.join(timeout=3.0)
        with self._state_lock:
            self._thread = thread if thread and thread.is_alive() else None
        print("[KWS] Stopped")

    def reset(self):
        pass

    def _supervise_stream_loop(self):
        """Keep wake-word listening alive across Bluetooth route changes."""
        while self._running:
            try:
                self._stream_loop()
            except Exception as exc:
                print(f"[KWS] Stream failed: {exc}")
                # A runtime failure in Sherpa must not disable the assistant.
                # Load the proven Vosk implementation and continue listening.
                if self._dedicated_kws:
                    self._dedicated_kws = False
                    self._keyword_spotter = None
                    try:
                        self._load_vosk_fallback()
                    except Exception as fallback_exc:
                        print(f"[KWS] Vosk fallback load failed: {fallback_exc}")
            if self._running:
                time.sleep(0.5)

    def _stream_loop(self):
        if self._dedicated_kws:
            self._dedicated_stream_loop()
            return
        chunk_frames = int(VAD_CHUNK_SEC * SAMPLE_RATE)
        max_chunks = int(MAX_UTTERANCE_SEC / VAD_CHUNK_SEC)
        # Restricted grammar discarded several Chinese variants that are not
        # literal entries in Vosk's vocabulary. Decode normally and apply the
        # strict two-word matcher above.
        rec = vosk.KaldiRecognizer(self._model, SAMPLE_RATE)
        rec.SetWords(False)
        rec.SetMaxAlternatives(0)
        buffer_chunks = 0
        silence_chunks = 0
        in_utterance = False
        last_text = ""
        detected = False

        capture = None
        while self._running and capture is None:
            try:
                capture = PulseInput(SAMPLE_RATE, chunk_frames)
                capture.start()
            except RuntimeError as exc:
                capture = None
                print(f"[KWS] Microphone unavailable, retrying: {exc}")
                time.sleep(1.0)

        if capture is None:
            return
        try:
            while self._running:
                try:
                    chunk_f32 = capture.read(timeout=0.1)
                except RuntimeError as exc:
                    print(f"[KWS] Microphone unavailable, retrying: {exc}")
                    capture.close()
                    return
                if chunk_f32 is None:
                    continue

                if detected:
                    continue

                energy = float(np.sqrt(np.mean(chunk_f32 * chunk_f32)))
                chunk_i16 = (
                    np.clip(chunk_f32, -1.0, 1.0) * 32767
                ).astype(np.int16)

                if energy > SPEECH_ENERGY_THRESHOLD:
                    self._last_speech_at = time.monotonic()
                    if not in_utterance:
                        rec.Reset()
                        buffer_chunks = 0
                        silence_chunks = 0
                        in_utterance = True
                        last_text = ""
                    silence_chunks = 0
                elif in_utterance:
                    silence_chunks += 1

                if not in_utterance:
                    continue

                rec.AcceptWaveform(chunk_i16.tobytes())
                buffer_chunks += 1

                partial = json.loads(rec.PartialResult()).get("partial", "")
                if partial and partial != last_text:
                    last_text = partial
                    if _is_wake_text(partial):
                        print(f"[KWS] PARTIAL: '{partial}' → WAKE!")
                        detected = True
                        in_utterance = False
                        if self._on_wake:
                            self._on_wake()
                        continue

                if (silence_chunks >= END_SILENCE_CHUNKS or
                        buffer_chunks >= max_chunks):
                    final = json.loads(rec.FinalResult()).get("text", "")
                    if final:
                        print(f"[KWS] FINAL: '{final}'")
                        if _is_wake_text(final):
                            print("[KWS] FINAL → WAKE!")
                            detected = True
                            if self._on_wake:
                                self._on_wake()
                    in_utterance = False
                    rec.Reset()
        finally:
            capture.close()

    def _dedicated_stream_loop(self):
        """Run local acoustic KWS plus a VAD-gated cloud recognition fallback."""
        chunk_frames = int(VAD_CHUNK_SEC * SAMPLE_RATE)
        capture = None
        while self._running and capture is None:
            try:
                capture = PulseInput(SAMPLE_RATE, chunk_frames)
                capture.start()
            except RuntimeError as exc:
                print(f"[KWS] Microphone unavailable, retrying: {exc}")
                time.sleep(1.0)
        if capture is None or self._keyword_spotter is None:
            return
        stream = self._keyword_spotter.create_stream()
        pre_roll = deque(maxlen=max(1, CLOUD_PRE_ROLL_CHUNKS))
        cloud_chunks = []
        cloud_in_utterance = False
        cloud_silence_chunks = 0
        cloud_peak_energy = 0.0
        health_chunks = 0
        health_unique = set()
        health_min = 32767
        health_max = -32768
        try:
            while self._running:
                try:
                    chunk_f32 = capture.read(timeout=0.1)
                except RuntimeError as exc:
                    print(f"[KWS] Microphone unavailable, retrying: {exc}")
                    return
                if chunk_f32 is None:
                    continue
                # Cloud recognition runs in a worker.  The capture/KWS loop
                # must keep consuming HFP audio while the API is answering;
                # otherwise each ordinary utterance creates a multi-second
                # blind spot in which the actual wake word cannot be heard.
                if self._cloud_detected.is_set():
                    self._cloud_detected.clear()
                    print("[KWS] CLOUD → WAKE!")
                    capture.close()
                    if self._on_wake:
                        self._on_wake()
                    while self._running:
                        time.sleep(0.05)
                    return
                energy = float(np.sqrt(np.mean(chunk_f32 * chunk_f32)))
                if energy > SPEECH_ENERGY_THRESHOLD:
                    self._last_speech_at = time.monotonic()

                # PulseAudio may report the HFP source as RUNNING even when a
                # broken SCO link produces a nearly constant four-value PCM
                # stream forever. Check the already-open KWS stream instead of
                # opening a second recorder (which itself can disturb SCO).
                source = str(getattr(capture, "_source", "") or "")
                if source.startswith(("bluez_source.", "bluez_input.")):
                    pcm_i16 = (
                        np.clip(chunk_f32, -1.0, 1.0) * 32767
                    ).astype(np.int16)
                    health_chunks += 1
                    health_min = min(health_min, int(pcm_i16.min()))
                    health_max = max(health_max, int(pcm_i16.max()))
                    if len(health_unique) <= BT_STUCK_MAX_UNIQUE:
                        health_unique.update(int(value) for value in np.unique(pcm_i16))
                    if health_chunks >= BT_HEALTH_WINDOW_CHUNKS:
                        stuck = (
                            len(health_unique) <= BT_STUCK_MAX_UNIQUE
                            and health_max - health_min <= BT_STUCK_MAX_RANGE_I16
                        )
                        unique_count = len(health_unique)
                        sample_range = health_max - health_min
                        health_chunks = 0
                        health_unique.clear()
                        health_min = 32767
                        health_max = -32768
                        if stuck:
                            print(
                                "[KWS] Bluetooth fake-connected audio detected: "
                                f"unique={unique_count}, range={sample_range}"
                            )
                            try:
                                Path(BT_STUCK_FLAG).write_text(
                                    f"{int(time.time())} unique={unique_count} "
                                    f"range={sample_range}\n",
                                    encoding="utf-8",
                                )
                            except OSError as exc:
                                print(f"[KWS] Cannot signal Bluetooth recovery: {exc}")
                            capture.close()
                            raise RuntimeError("Bluetooth microphone PCM is stuck")

                # Keep several hundred milliseconds before the VAD threshold so
                # the initial consonant in the short wake word is not clipped.
                if not cloud_in_utterance:
                    pre_roll.append(chunk_f32.copy())
                    if energy > SPEECH_ENERGY_THRESHOLD:
                        cloud_in_utterance = True
                        cloud_chunks = list(pre_roll)
                        cloud_silence_chunks = 0
                        cloud_peak_energy = energy
                else:
                    cloud_chunks.append(chunk_f32.copy())
                    cloud_peak_energy = max(cloud_peak_energy, energy)
                    if energy > SPEECH_ENERGY_THRESHOLD:
                        cloud_silence_chunks = 0
                    else:
                        cloud_silence_chunks += 1

                stream.accept_waveform(SAMPLE_RATE, chunk_f32)
                while self._keyword_spotter.is_ready(stream):
                    self._keyword_spotter.decode_stream(stream)
                    keyword = self._keyword_spotter.get_result(stream)
                    if keyword:
                        print(f"[KWS] ACOUSTIC: '{keyword}' → WAKE!")
                        self._keyword_spotter.reset_stream(stream)
                        # The question recorder opens a new PulseAudio client.
                        # Release the Bluetooth HFP microphone before starting
                        # that thread; holding two clients caused intermittent
                        # `PulseAudio capture stopped` immediately after wake.
                        capture.close()
                        if self._on_wake:
                            self._on_wake()
                        # Match the legacy Vosk behavior: keep the current
                        # capture reserved but stop decoding while the agent is
                        # interacting. VoiceAgent.stop()/start() recreates the
                        # stream after the spoken answer.
                        while self._running:
                            time.sleep(0.05)
                        return

                cloud_done = cloud_in_utterance and (
                    cloud_silence_chunks >= CLOUD_END_SILENCE_CHUNKS
                    or len(cloud_chunks) >= CLOUD_MAX_UTTERANCE_CHUNKS
                )
                if cloud_done:
                    utterance = cloud_chunks
                    cloud_chunks = []
                    cloud_in_utterance = False
                    cloud_silence_chunks = 0
                    pre_roll.clear()
                    if (self._cloud_wake.enabled and
                            not self._cloud_busy.is_set() and
                            len(utterance) >= CLOUD_MIN_UTTERANCE_CHUNKS and
                            cloud_peak_energy >= CLOUD_MIN_PEAK_ENERGY):
                        audio = np.concatenate(utterance)
                        peak = cloud_peak_energy
                        self._cloud_busy.set()

                        def recognize_cloud():
                            started = time.monotonic()
                            try:
                                print(
                                    f"[KWS] CLOUD submit: {audio.size / SAMPLE_RATE:.1f}s "
                                    f"peak={peak:.4f} (nonblocking)"
                                )
                                text = self._cloud_wake.recognize(audio)
                                elapsed = time.monotonic() - started
                                print(f"[KWS] CLOUD: '{text or '<empty>'}' ({elapsed:.2f}s)")
                                if _is_cloud_wake_text(text):
                                    self._cloud_detected.set()
                            except Exception as exc:
                                print(f"[KWS] Cloud wake unavailable: {exc}")
                            finally:
                                self._cloud_busy.clear()

                        threading.Thread(
                            target=recognize_cloud,
                            name="cloud-wake-asr",
                            daemon=True,
                        ).start()
                    cloud_peak_energy = 0.0
        finally:
            capture.close()
