#!/usr/bin/env python3
"""Measure parity between the OpenBCI GUI Focus widget and native_focus.py.

Run this while the GUI sends Focus to --focus-port and *raw* TimeSeries to
--eeg-port.  It never opens the board serial port, so it is safe to use with
the GUI.  Raw samples are necessary because the GUI Focus widget applies its
own BrainFlow preprocessing immediately before feature extraction.
"""

from __future__ import annotations

import argparse
import json
import select
import socket
import sys
import time
from collections import deque
from typing import Iterable

import numpy as np

from native_focus import DEFAULT_CHANNELS, DEFAULT_WINDOW_SECONDS, FocusConfig, FocusEstimator, parse_channels


def open_socket(port: int) -> socket.socket:
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind(("0.0.0.0", port))
    sock.setblocking(False)
    return sock


def decode_packet(data: bytes) -> dict | None:
    try:
        # A GUI UDP packet normally contains one CRLF-delimited JSON record.
        return json.loads(data.rstrip(b"\r\n").decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return None


def parse_args(argv: Iterable[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare GUI Focus with the native BrainFlow implementation")
    parser.add_argument("--focus-port", type=int, default=12347, help="GUI Focus UDP port")
    parser.add_argument("--eeg-port", type=int, default=12346, help="GUI TimeSeriesRaw UDP port")
    parser.add_argument("--window", type=float, default=DEFAULT_WINDOW_SECONDS)
    parser.add_argument("--channels", type=parse_channels, default=DEFAULT_CHANNELS)
    parser.add_argument("--metric", choices=("relaxation", "attention"), default="relaxation")
    return parser.parse_args(argv)


def main(argv: Iterable[str] | None = None) -> int:
    args = parse_args(sys.argv[1:] if argv is None else argv)
    config = FocusConfig(channels=args.channels, window_seconds=args.window, metric=args.metric)
    estimator = FocusEstimator(config)
    samples: deque[np.ndarray] = deque(maxlen=estimator.window_samples + 250)
    focus_socket = open_socket(args.focus_port)
    eeg_socket = open_socket(args.eeg_port)
    count = 0
    total_abs_error = 0.0
    max_abs_error = 0.0
    print("Waiting for GUI packets. Set Networking: Focus -> UDP %d, TimeSeriesRaw -> UDP %d." % (args.focus_port, args.eeg_port))
    try:
        while True:
            readable, _, _ = select.select((focus_socket, eeg_socket), (), (), 1.0)
            for sock in readable:
                packet = decode_packet(sock.recv(65535))
                if not packet:
                    continue
                if sock is eeg_socket:
                    if packet.get("type") != "timeSeriesRaw":
                        continue
                    try:
                        eeg = np.asarray(packet["data"], dtype=np.float64)
                    except (KeyError, TypeError, ValueError):
                        continue
                    if eeg.ndim != 2 or eeg.shape[0] != 16:
                        continue
                    samples.extend(eeg[:, index] for index in range(eeg.shape[1]))
                    continue

                if packet.get("type") != "focus" or len(samples) < estimator.window_samples:
                    continue
                try:
                    gui_score = float(packet["data"])
                    native_score = estimator.predict_eeg(np.asarray(samples, dtype=np.float64).T)
                except (KeyError, TypeError, ValueError):
                    continue
                error = abs(gui_score - native_score)
                count += 1
                total_abs_error += error
                max_abs_error = max(max_abs_error, error)
                print(
                    f"#{count:04d} gui={gui_score:.6f} native={native_score:.6f} "
                    f"abs_error={error:.6f} mean_abs_error={total_abs_error / count:.6f} max={max_abs_error:.6f}"
                )
    except KeyboardInterrupt:
        return 0
    finally:
        focus_socket.close()
        eeg_socket.close()
        estimator.close()


if __name__ == "__main__":
    raise SystemExit(main())
