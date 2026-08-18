#!/usr/bin/env python3
"""Lightweight, GUI-compatible OpenBCI Focus publisher.

This replaces the OpenBCI GUI Focus widget only.  It deliberately uses the
same BrainFlow feature extractor and default ML classifier as W_Focus.pde.
The emotion pipeline is separate and is not touched by this program.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import signal
import socket
import sys
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
from scipy.signal import butter, detrend, filtfilt, iirnotch, sosfilt, sosfilt_zi, sosfiltfilt, tf2sos
from brainflow.board_shim import BoardIds, BoardShim, BrainFlowInputParams
from brainflow.data_filter import DataFilter, FilterTypes, NoiseTypes
from brainflow.exit_codes import BrainFlowError
from brainflow.ml_model import BrainFlowClassifiers, BrainFlowMetrics, BrainFlowModelParams, MLModel
from context_state import update_context


# Focus is deliberately restricted to the four frontal electrodes requested
# by the project: physical GUI channels 1..4 (BrainFlow local indexes 0..3).
WIRED_GUI_CHANNELS = (1, 2, 3, 4)
DEFAULT_CHANNELS = tuple(channel - 1 for channel in WIRED_GUI_CHANNELS)
ALL_EEG_CHANNELS = tuple(range(16))
DEFAULT_WINDOW_SECONDS = 10.0  # OpenBCI GUI Focus widget default
MAX_EEG_PACKET_SAMPLES = 16
HEALTH_REPORT_SECONDS = 15.0
# Treat an OpenBCI stream with no new packets for this long as disconnected.
# BrainFlow can keep a session "prepared" after an FTDI reconnection while
# get_board_data() returns an empty array forever, so this needs an explicit
# watchdog rather than relying only on BrainFlow exceptions.
DEFAULT_STREAM_TIMEOUT_SECONDS = 2.5
DEFAULT_RECONNECT_DELAY_SECONDS = 1.0
# OpenBCI GUI defaults from FilterSettings.pde.  Its 20-second display buffer
# includes two extra seconds for filter transients.
GUI_BANDPASS_START_HZ = 3.0
GUI_BANDPASS_STOP_HZ = 40.0
GUI_FILTER_ORDER = 4
ANALYSIS_NOTCH_HZ = 25.0
ANALYSIS_NOTCH_Q = 20.0
MIN_GOOD_CHANNELS = 3
MIN_FILTERED_RMS_UV = 0.5
# Headset motion routinely reaches 100-300 uV after CAR and filtering.  The
# old 120 uV gate discarded otherwise usable windows and looked like a receive
# dropout.  500 uV still rejects severe motion/contact bursts while allowing
# the classifier to keep tracking through normal head movement.
MAX_ROBUST_SIGMA_UV = 500.0
DEFAULT_FOCUS_GAMMA = 3.0
DEFAULT_FOCUS_HALF_LIFE_SECONDS = 1.2


def parse_channels(text: str) -> tuple[int, ...]:
    try:
        channels = tuple(int(value.strip()) for value in text.split(",") if value.strip())
    except ValueError as exc:
        raise argparse.ArgumentTypeError("channels must be comma-separated integers") from exc
    if not channels or len(set(channels)) != len(channels) or any(channel < 0 or channel >= 16 for channel in channels):
        raise argparse.ArgumentTypeError("channels must be unique local EEG indexes in 0..15")
    return channels


def metric_from_name(name: str) -> int:
    # W_Focus defaults to RESTFULNESS.  MINDFULNESS is exposed for the GUI's
    # other Focus metric, without changing the feature extraction path.
    return {
        "relaxation": BrainFlowMetrics.RESTFULNESS.value,
        "attention": BrainFlowMetrics.MINDFULNESS.value,
    }[name]


@dataclass(frozen=True)
class FocusConfig:
    board_id: int = BoardIds.CYTON_DAISY_BOARD.value
    channels: tuple[int, ...] = DEFAULT_CHANNELS
    window_seconds: float = DEFAULT_WINDOW_SECONDS
    metric: str = "attention"
    focus_gamma: float = DEFAULT_FOCUS_GAMMA


class FocusEstimator:
    """Four-channel, quality-gated Mindfulness estimator.

    The previous path fed a highly coherent 25 Hz common-mode artefact into
    ``1 - RESTFULNESS``.  That is not attention and it saturated near one.
    This path performs an EEG reference and explicit filtering first, then
    calls BrainFlow's actual MINDFULNESS model without a second hidden filter.
    """

    def __init__(self, config: FocusConfig):
        self.config = config
        self.sample_rate = BoardShim.get_sampling_rate(config.board_id)
        self.eeg_rows = tuple(BoardShim.get_eeg_channels(config.board_id))
        self.window_samples = round(config.window_seconds * self.sample_rate)
        if len(self.eeg_rows) != 16:
            raise ValueError(f"expected 16 Daisy EEG channels, got {len(self.eeg_rows)}")
        if self.window_samples < self.sample_rate:
            raise ValueError("window must be at least one second")

        params = BrainFlowModelParams(
            metric_from_name(config.metric), BrainFlowClassifiers.DEFAULT_CLASSIFIER.value
        )
        self.model = MLModel(params)
        self.model.prepare()
        self._analysis_sos = butter(
            4, [3.0, 40.0], btype="bandpass", fs=self.sample_rate, output="sos"
        )
        self._notch_b, self._notch_a = iirnotch(
            ANALYSIS_NOTCH_HZ, ANALYSIS_NOTCH_Q, self.sample_rate
        )
        self.last_raw_score = 0.0
        self.last_good_channels: tuple[int, ...] = ()
        self.last_rms: tuple[float, ...] = ()

    def close(self) -> None:
        self.model.release()

    def predict_eeg(self, eeg_data: np.ndarray) -> float:
        """Predict from a full 16 x N EEG matrix, as returned by BrainFlow."""
        # BrainFlow's Python binding requires a row-major matrix.  Board data
        # already is contiguous; replay/comparator matrices may be transposed.
        data = np.ascontiguousarray(eeg_data, dtype=np.float64)
        if data.ndim != 2 or data.shape[0] != 16:
            raise ValueError(f"expected EEG shape (16, N), got {data.shape}")
        if data.shape[1] < self.window_samples:
            raise ValueError(f"need {self.window_samples} samples, got {data.shape[1]}")

        selected = np.ascontiguousarray(
            data[list(self.config.channels), -self.window_samples :], dtype=np.float64
        )
        # Linear detrending removes electrode drift; common-average reference
        # suppresses the measured 25.15 Hz component shared coherently by all
        # four frontal leads. A narrow notch removes its small residual.
        selected = detrend(selected, axis=1, type="linear")
        selected -= np.mean(selected, axis=0, keepdims=True)
        selected = sosfiltfilt(self._analysis_sos, selected, axis=1)
        selected = filtfilt(self._notch_b, self._notch_a, selected, axis=1)

        channel_median = np.median(selected, axis=1, keepdims=True)
        robust_sigma = 1.4826 * np.median(
            np.abs(selected - channel_median), axis=1
        )
        good = np.flatnonzero(
            (robust_sigma >= MIN_FILTERED_RMS_UV)
            & (robust_sigma <= MAX_ROBUST_SIGMA_UV)
        )
        # Eye blinks and cable movement are isolated transients, not reasons to
        # discard an otherwise usable six-second spectral window. Winsorise at
        # six robust standard deviations before feature extraction.
        clip_limit = np.maximum(6.0 * robust_sigma, 3.0)[:, None]
        selected = np.clip(
            selected, channel_median - clip_limit, channel_median + clip_limit
        )
        rms = np.sqrt(np.mean(selected * selected, axis=1))
        self.last_rms = tuple(float(value) for value in rms)
        self.last_good_channels = tuple(int(self.config.channels[index]) for index in good)
        if len(good) < MIN_GOOD_CHANNELS:
            raise ValueError(
                f"EEG quality invalid: good={self.last_good_channels}, "
                f"robust_sigma={[round(value, 1) for value in robust_sigma]}"
            )

        window = np.ascontiguousarray(selected[good], dtype=np.float64)
        features, _ = DataFilter.get_avg_band_powers(
            window, list(range(len(good))), self.sample_rate, False
        )
        self.last_raw_score = max(0.0, min(1.0, float(self.model.predict(features)[0])))
        # The stock classifier is strongly top-heavy on this four-channel
        # montage. Gamma calibration preserves ordering while restoring usable
        # range (for example 0.85 -> 0.61 rather than an apparent near-100%).
        return self.last_raw_score ** self.config.focus_gamma

    def predict_board_data(self, board_data: np.ndarray) -> float:
        data = np.asarray(board_data, dtype=np.float64)
        if data.ndim != 2 or data.shape[0] <= max(self.eeg_rows):
            raise ValueError(f"invalid board data shape {data.shape}")
        return self.predict_eeg(data[list(self.eeg_rows), :])


def resolve_serial_ports(serial_port: str) -> list[str]:
    """Return currently present OpenBCI candidate serial ports.

    The FTDI device can come back as ttyUSB1, ttyUSB2, etc. after a cable or
    power hiccup; never cache a ttyUSB number across reconnections.
    """
    if serial_port != "auto":
        return [serial_port] if Path(serial_port).exists() else []
    candidates: list[str] = []
    # OpenBCI's USB adapters enumerate as USB/ACM serial devices.  The RK3588
    # built-in ttyS ports are not OpenBCI devices; probing them forever causes
    # BOARD_NOT_READY loops and hides the real "headset disconnected" state.
    for pattern in ("/dev/ttyUSB*", "/dev/ttyACM*"):
        candidates.extend(str(path) for path in sorted(Path("/dev").glob(Path(pattern).name)))
    # Prefer a port that appeared most recently.  This is normally the board
    # that has just re-enumerated after a disconnect.
    return sorted(candidates, key=lambda candidate: Path(candidate).stat().st_mtime, reverse=True)


class StreamStalledError(RuntimeError):
    """Raised when a prepared BrainFlow session has stopped delivering EEG."""


def publish(sock: socket.socket, target: tuple[str, int], score: float) -> None:
    packet = json.dumps({"type": "focus", "data": score}, separators=(",", ":")).encode("utf-8") + b"\r\n"
    sock.sendto(packet, target)


def publish_eeg(sock: socket.socket, target: tuple[str, int] | None, eeg: np.ndarray, data_type: str) -> None:
    """Keep the dashboard's existing 16-channel TimeSeries input alive."""
    if target is None or eeg.shape[1] == 0:
        return
    packet = json.dumps(
        {"type": data_type, "data": eeg.tolist()}, separators=(",", ":")
    ).encode("utf-8") + b"\r\n"
    sock.sendto(packet, target)


class GuiDisplayFilter:
    """Continuous streaming filter for the dashboard waveform."""

    def __init__(self, sample_rate: int):
        self.sample_rate = sample_rate
        band = butter(
            GUI_FILTER_ORDER,
            [GUI_BANDPASS_START_HZ, GUI_BANDPASS_STOP_HZ],
            btype="bandpass", fs=sample_rate, output="sos",
        )
        b25, a25 = iirnotch(ANALYSIS_NOTCH_HZ, ANALYSIS_NOTCH_Q, sample_rate)
        b50, a50 = iirnotch(50.0, 30.0, sample_rate)
        self.sos = np.vstack((band, tf2sos(b25, a25), tf2sos(b50, a50)))
        self.zi: list[np.ndarray | None] = [None] * 16

    def apply(self, eeg: np.ndarray) -> np.ndarray:
        filtered = np.ascontiguousarray(eeg, dtype=np.float64).copy()
        if filtered.ndim != 2 or filtered.shape[0] != 16:
            raise ValueError(f"expected EEG shape (16, N), got {filtered.shape}")
        for channel in range(filtered.shape[0]):
            values = filtered[channel]
            if self.zi[channel] is None:
                self.zi[channel] = sosfilt_zi(self.sos) * values[0]
            filtered[channel], self.zi[channel] = sosfilt(
                self.sos, values, zi=self.zi[channel]
            )
        return filtered


class NativeFocusService:
    def __init__(
        self,
        config: FocusConfig,
        serial_port: str,
        target: tuple[str, int],
        eeg_target: tuple[str, int] | None,
        eeg_mode: str,
        invert_focus: bool,
        interval: float,
        focus_interval: float,
        focus_half_life: float,
        stream_timeout: float,
        reconnect_delay: float,
    ):
        self.config = config
        self.serial_port = serial_port
        self.target = target
        self.eeg_target = eeg_target
        self.eeg_mode = eeg_mode
        self.invert_focus = invert_focus
        self.interval = interval
        self.focus_interval = focus_interval
        self.focus_half_life = focus_half_life
        self.stream_timeout = stream_timeout
        self.reconnect_delay = reconnect_delay
        self.running = True
        self._last_quality_warning = 0.0
        self._signal_valid: bool | None = None

    def stop(self, *_unused: object) -> None:
        self.running = False

    def run(self) -> None:
        estimator = FocusEstimator(self.config)
        display_filter = GuiDisplayFilter(estimator.sample_rate)
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            while self.running:
                ports = resolve_serial_ports(self.serial_port)
                if not ports:
                    logging.warning("OpenBCI serial port not found; retrying in 3s")
                    time.sleep(self.reconnect_delay)
                    continue

                # Try every present USB/ACM serial device.  This avoids
                # pinning the service to a stale ttyUSB number after a USB
                # reconnect, and also works if another adapter is attached.
                connected = False
                for port in ports:
                    if not self.running:
                        break
                    params = BrainFlowInputParams()
                    params.serial_port = port
                    board = BoardShim(self.config.board_id, params)
                    try:
                        logging.info("connecting to Cyton Daisy on %s", port)
                        board.prepare_session()
                        # Three windows are enough for processing headroom and use
                        # about 1 MB, rather than the GUI's large Java data buffer.
                        board.start_stream(max(estimator.window_samples * 3, 1024))
                        logging.info("streaming: %ss window, channels=%s, metric=%s, display=%s, invert_focus=%s", self.config.window_seconds, self.config.channels, self.config.metric, self.eeg_mode, self.invert_focus)
                        eeg_window: deque[np.ndarray] = deque(maxlen=estimator.window_samples)
                        eeg_packets = 0
                        focus_packets = 0
                        last_focus = 0.0
                        smoothed_focus: float | None = None
                        last_report = time.monotonic()
                        last_eeg_at = time.monotonic()
                        connected = True
                        while self.running:
                            started = time.monotonic()
                            if not Path(port).exists():
                                raise StreamStalledError(f"serial device disappeared: {port}")
                            # get_board_data consumes only newly arrived samples.
                            # Forwarding those samples preserves the dashboard's
                            # waveform/emotion path while our small deque retains
                            # exactly the latest GUI-sized Focus window.
                            board_data = board.get_board_data()
                            if board_data.shape[1]:
                                last_eeg_at = started
                                eeg = np.ascontiguousarray(board_data[list(estimator.eeg_rows), :], dtype=np.float64)
                                if self.eeg_mode == "filtered":
                                    outgoing = display_filter.apply(eeg)
                                    data_type = "timeSeriesFilt"
                                else:
                                    outgoing = eeg
                                    data_type = "timeSeriesRaw"
                                # Dashboard UDP packets are capped at 16 KiB; split
                                # a delayed batch so no samples are silently lost.
                                for start in range(0, outgoing.shape[1], MAX_EEG_PACKET_SAMPLES):
                                    publish_eeg(sock, self.eeg_target, outgoing[:, start : start + MAX_EEG_PACKET_SAMPLES], data_type)
                                    eeg_packets += 1
                                eeg_window.extend(eeg[:, index] for index in range(eeg.shape[1]))
                                # Never publish a score calculated from a frozen
                                # EEG deque.  A score is valid only after a new
                                # serial batch has arrived.
                                if len(eeg_window) >= estimator.window_samples and started - last_focus >= self.focus_interval:
                                    try:
                                        score = estimator.predict_eeg(np.asarray(eeg_window, dtype=np.float64).T)
                                    except ValueError as exc:
                                        if self._signal_valid is not False:
                                            update_context(signal_valid=False)
                                            self._signal_valid = False
                                        if started - self._last_quality_warning >= 5.0:
                                            logging.warning("focus withheld: %s", exc)
                                            self._last_quality_warning = started
                                    else:
                                        score = 1.0 - score if self.invert_focus else score
                                        # The classifier is evaluated every 200 ms so real
                                        # changes reach the cloud promptly, but overlapping
                                        # six-second FFT windows can otherwise cause large
                                        # frame-to-frame jumps.  A time-based EMA smooths
                                        # only the score, never the EEG acquisition stream.
                                        if smoothed_focus is None:
                                            smoothed_focus = score
                                        else:
                                            elapsed = max(1e-3, started - last_focus)
                                            alpha = 1.0 - math.exp(-math.log(2.0) * elapsed / self.focus_half_life)
                                            smoothed_focus += alpha * (score - smoothed_focus)
                                        publish(sock, self.target, smoothed_focus)
                                        update_context(attention=smoothed_focus, signal_valid=True)
                                        self._signal_valid = True
                                        focus_packets += 1
                                    last_focus = started
                            else:
                                logging.debug("waiting for EEG window: %s/%s", len(eeg_window), estimator.window_samples)
                            if started - last_eeg_at >= self.stream_timeout:
                                raise StreamStalledError(
                                    f"no new EEG packet for {started - last_eeg_at:.1f}s on {port}"
                                )
                            if time.monotonic() - last_report >= HEALTH_REPORT_SECONDS:
                                logging.info(
                                    "published focus=%d raw_eeg=%d window=%d/%d raw_score=%.3f good=%s rms=%s",
                                    focus_packets, eeg_packets, len(eeg_window), estimator.window_samples,
                                    estimator.last_raw_score, estimator.last_good_channels,
                                    [round(value, 1) for value in estimator.last_rms],
                                )
                                last_report = time.monotonic()
                            time.sleep(max(0.0, self.interval - (time.monotonic() - started)))
                    except (BrainFlowError, StreamStalledError, OSError) as exc:
                        logging.warning("OpenBCI session on %s failed: %s", port, exc)
                    finally:
                        try:
                            if board.is_prepared():
                                board.stop_stream()
                                board.release_session()
                        except BrainFlowError:
                            pass
                    # A streaming session only ends because it failed or the
                    # process is stopping, so rescan ports immediately.
                    if connected:
                        break
                if self.running:
                    logging.info("rescanning OpenBCI serial ports in %.1fs", self.reconnect_delay)
                    time.sleep(self.reconnect_delay)
        finally:
            sock.close()
            estimator.close()


def replay(path: Path, config: FocusConfig) -> float:
    estimator = FocusEstimator(config)
    try:
        # BrainFlow recordings may end with a partially flushed metadata row.
        # Focus only needs timestamp + the 16 EEG rows, so ignore later rows.
        data = np.loadtxt(path, delimiter="\t", usecols=range(max(estimator.eeg_rows) + 1)).T
        score = estimator.predict_board_data(data)
    finally:
        estimator.close()
    print(f"focus={score:.8f} samples={data.shape[1]} window={config.window_seconds}s channels={config.channels} metric={config.metric}")
    return score


def parse_args(argv: Iterable[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Lightweight OpenBCI GUI-compatible Focus publisher")
    parser.add_argument("--serial", default="auto", help="OpenBCI serial port, or auto (default)")
    parser.add_argument("--host", default="127.0.0.1", help="UDP Focus receiver host")
    parser.add_argument("--port", type=int, default=12345, help="UDP Focus receiver port")
    parser.add_argument("--eeg-host", default="127.0.0.1", help="UDP TimeSeriesRaw receiver host")
    parser.add_argument("--eeg-port", type=int, default=12346, help="UDP TimeSeriesRaw receiver port; set 0 to disable")
    parser.add_argument("--eeg-mode", choices=("filtered", "raw"), default="filtered", help="dashboard waveform mode; filtered matches GUI defaults")
    parser.add_argument("--invert-focus", action="store_true", help="publish 1 - GUI Focus so 1 means focused")
    parser.add_argument("--interval", type=float, default=0.05, help="EEG sampling and waveform publish interval in seconds")
    parser.add_argument("--focus-interval", type=float, default=0.2, help="Focus publish interval in seconds")
    parser.add_argument("--focus-half-life", type=float, default=DEFAULT_FOCUS_HALF_LIFE_SECONDS, help="seconds for Focus EMA half-life; acquisition remains unsmoothed")
    parser.add_argument("--stream-timeout", type=float, default=DEFAULT_STREAM_TIMEOUT_SECONDS, help="seconds without new EEG before reconnecting")
    parser.add_argument("--reconnect-delay", type=float, default=DEFAULT_RECONNECT_DELAY_SECONDS, help="seconds to wait before rescanning serial ports")
    parser.add_argument("--window", type=float, default=DEFAULT_WINDOW_SECONDS, help="analysis window in seconds")
    parser.add_argument("--focus-gamma", type=float, default=DEFAULT_FOCUS_GAMMA, help="monotonic calibration exponent")
    parser.add_argument("--channels", type=parse_channels, default=DEFAULT_CHANNELS, help="zero-based Daisy EEG indexes; default maps physical channels 1,2,3,4")
    parser.add_argument("--metric", choices=("relaxation", "attention"), default="relaxation", help="same Focus metric names as GUI")
    parser.add_argument("--replay", type=Path, help="score the latest window of a BrainFlow TSV recording and exit")
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args(argv)
    if args.interval <= 0 or args.focus_interval <= 0 or args.focus_half_life <= 0 or args.window <= 0 or args.focus_gamma <= 0 or args.stream_timeout <= 0 or args.reconnect_delay <= 0 or not 0 < args.port < 65536 or not 0 <= args.eeg_port < 65536:
        parser.error("intervals, window, timeouts and focus port must be positive; EEG port may be 0 to disable")
    return args


def main(argv: Iterable[str] | None = None) -> int:
    args = parse_args(sys.argv[1:] if argv is None else argv)
    logging.basicConfig(level=logging.DEBUG if args.debug else logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    # BrainFlow emits one warning per malformed serial frame. Our stream
    # watchdog and reconnect messages remain visible through Python logging,
    # while suppressing a warning flood that previously caused heavy SD-card
    # journal writes during a noisy USB interval.
    BoardShim.disable_board_logger()
    config = FocusConfig(channels=args.channels, window_seconds=args.window, metric=args.metric, focus_gamma=args.focus_gamma)
    if args.replay:
        replay(args.replay, config)
        return 0
    eeg_target = None if args.eeg_port == 0 else (args.eeg_host, args.eeg_port)
    service = NativeFocusService(
        config, args.serial, (args.host, args.port), eeg_target, args.eeg_mode,
        args.invert_focus, args.interval, args.focus_interval, args.focus_half_life, args.stream_timeout,
        args.reconnect_delay,
    )
    signal.signal(signal.SIGTERM, service.stop)
    signal.signal(signal.SIGINT, service.stop)
    service.run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
