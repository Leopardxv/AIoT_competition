"""Low-focus reminder and lightweight report uploader for the RK3588 voice agent."""
from __future__ import annotations

import json
import os
import threading
import time
from urllib.request import Request, urlopen

from bci.context_state import read_context


class FocusAlertMonitor:
    REMINDER_TEXT = "检测到您多次走神，建议出去走一走，放松一下再继续工作。"
    LOW_ATTENTION_THRESHOLD = 0.35
    RECOVERY_ATTENTION_THRESHOLD = 0.45
    REPEATED_DROP_WINDOW_SECONDS = 120.0
    REMINDER_COOLDOWN_SECONDS = 90.0

    def __init__(self, agent):
        self.agent = agent
        self.stop_event = threading.Event()
        self.thread = None
        self.last_report = 0.0
        self.low_since = None
        self.low_events = []
        self.was_low_focus = False
        self.last_attention = None
        self.last_reminder = 0.0
        self.server_url = os.environ.get("ELF_REPORT_SERVER_URL", "http://127.0.0.1:18090").rstrip("/")
        self.person = os.environ.get("ELF_REPORT_PERSON", "当前人员")
        self.board_id = os.environ.get("ELF_REPORT_BOARD_ID", "elf2-board")
        self.location = os.environ.get("ELF_WEATHER_LOCATION", "Shanghai")

    def start(self):
        self.thread = threading.Thread(target=self._run, name="focus-alert", daemon=True)
        self.thread.start()

    def stop(self):
        self.stop_event.set()
        if self.thread and self.thread.is_alive():
            self.thread.join(timeout=2)

    def _run(self):
        while not self.stop_event.wait(1.0):
            state = read_context(max_age=12.0)
            attention = state.get("attention")
            if not isinstance(attention, (int, float)):
                continue
            attention = max(0.0, min(1.0, float(attention)))
            now = time.monotonic()
            if now - self.last_report >= 5.0:
                self.last_report = now
                self._upload(attention, state)
            # Active regulation is deliberately limited to two separate drops
            # below 35% within two minutes.  A later recovery above 45% is
            # required before a new drop can be counted; otherwise ordinary
            # 0.34/0.35 jitter would start a long spoken reminder and make a
            # concurrent wake word appear to fail.
            if attention < self.LOW_ATTENTION_THRESHOLD and not self.was_low_focus:
                self.low_events.append(now)
                self.was_low_focus = True
                print(f"[Focus] low-attention drop #{len(self.low_events)}: {attention:.2f}")
            elif attention >= self.RECOVERY_ATTENTION_THRESHOLD:
                self.was_low_focus = False
            self.low_events = [
                stamp for stamp in self.low_events
                if now - stamp <= self.REPEATED_DROP_WINDOW_SECONDS
            ]
            repeated = len(self.low_events) >= 2
            if repeated and now - self.last_reminder >= self.REMINDER_COOLDOWN_SECONDS:
                if self._remind():
                    self.last_reminder = now
                    self.low_events.clear()

    def _upload(self, attention, state):
        emotion = state.get("emotion")
        emotion_name = None
        if isinstance(emotion, dict):
            emotion_name = max(("negative", "neutral", "positive"), key=lambda key: float(emotion.get(key, 0.0)))
        payload = {"board_id": self.board_id, "person": self.person, "ts": time.time(), "attention": attention}
        if emotion_name:
            payload["emotion"] = emotion_name
        try:
            payload["signal_valid"] = bool(state.get("signalValid", True))
            request = Request(self.server_url + "/api/reports", data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"}, method="POST")
            with urlopen(request, timeout=2):
                pass
        except Exception as exc:
            # Reporting is best effort and never blocks EEG or speech.
            if int(time.time()) % 30 == 0:
                print(f"[Report] upload unavailable: {exc}")

    def _remind(self):
        # Do not interrupt an active user conversation or a cloud response.
        if self.agent._busy.is_set():
            return False
        # Let an incoming wake phrase take priority over a proactive reminder.
        # KWS updates this timestamp from real microphone activity; a reminder
        # will be retried on the next monitor cycle after the user is quiet.
        if self.agent.kws.has_recent_speech(4.0):
            return False
        with self.agent._wake_lock:
            if self.agent._busy.is_set():
                return False
            if self.agent.kws.has_recent_speech(4.0):
                return False
            self.agent._busy.set()
        try:
            self.agent._speak(self.REMINDER_TEXT)
            print("[Focus] Sustained low attention reminder spoken")
            return True
        except Exception as exc:
            print(f"[Focus] reminder failed: {exc}")
            return False
        finally:
            self.agent._busy.clear()
