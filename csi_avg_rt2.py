#!/usr/bin/env python3
"""
Real-time WiFi CSI amplitude & SANITIZED phase plotter for ESP32.

Reads CSI_DATA lines, parses subcarrier pairs into amplitude and phase,
applies phase unwrapping and linear phase sanitization to remove hardware
timing errors (STO/CFO), and plots the cleaned amplitude/phase.
"""

import argparse
import csv
import io
import threading
import time

import argparse
import csv
import io
import threading

import matplotlib.animation as animation
import matplotlib.pyplot as plt
import numpy as np
import serial


def parse_csi_line(line: str):
    """Parse one CSI_DATA CSV line -> (amplitude array, phase array) or None."""
    if not line.startswith("CSI_DATA"):
        return None
    try:
        fields = next(csv.reader(io.StringIO(line)))
        raw = fields[-1].strip().strip("[]")
        if not raw:
            return None
        values = [int(x) for x in raw.split(",") if x.strip() != ""]
    except (StopIteration, ValueError, IndexError):
        return None

    if len(values) < 4:
        return None

    values = np.array(values, dtype=np.float64)
    if len(values) % 2 != 0:
        values = values[:-1]
    imag = values[0::2]
    real = values[1::2]

    amplitude = np.sqrt(imag**2 + real**2)
    phase = np.arctan2(imag, real)
    return amplitude, phase


def sanitize_phase(phase: np.ndarray) -> np.ndarray:
    """
    Sanitizes raw phase by unwrapping and stripping out Carrier Frequency
    Offset (CFO) and Sampling Timing Offset (STO) via linear fitting.
    """
    # 1. Unwrap phase discontinuities across subcarriers
    unwrapped = np.unwrap(phase)

    n = len(unwrapped)
    x = np.arange(n, dtype=np.float64)

    # Ignore null/zero subcarriers during fitting so zero-amplitude points
    # don't distort the linear trend estimation.
    # (Using indices where phase is non-zero/valid)
    valid_mask = np.abs(unwrapped) > 1e-5

    if np.sum(valid_mask) < 2:
        return unwrapped  # Fallback if too few valid points

    # 2. Fit line y = a*x + b on valid subcarriers
    a, b = np.polyfit(x[valid_mask], unwrapped[valid_mask], 1)

    # 3. Subtract linear slope (STO) and constant offset (CFO)
    sanitized = unwrapped - (a * x + b)

    return sanitized


class SerialReader(threading.Thread):
    def __init__(self, port, baud, debug=False):
        super().__init__(daemon=True)
        self.ser = serial.Serial(port, baud, timeout=1)
        self.ser.reset_input_buffer()
        self.buffer = []
        self.lock = threading.Lock()
        self.running = True
        self.debug = debug

    def run(self):
        while self.running:
            try:
                raw_line = self.ser.readline().decode("utf-8", errors="ignore").strip()
            except serial.SerialException:
                break
            if not raw_line:
                continue
            parsed = parse_csi_line(raw_line)
            if parsed is not None:
                with self.lock:
                    self.buffer.append(parsed)

    def get_and_clear_buffer(self):
        with self.lock:
            frames, self.buffer = self.buffer, []
        return frames

    def stop(self):
        self.running = False
        self.ser.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", default="/dev/ttyUSB0", help="Serial port")
    ap.add_argument("--baud", type=int, default=115200, help="Baud rate")
    ap.add_argument("--window", type=float, default=2.0, help="Window time in seconds")
    ap.add_argument("--debug", action="store_true", help="Debug mode")
    args = ap.parse_args()

    reader = SerialReader(args.port, args.baud, debug=args.debug)
    reader.start()

    fig, (ax_amp, ax_phase) = plt.subplots(2, 1, figsize=(9, 7))
    fig.suptitle(f"Live CSI (avg over {args.window:.1f}s) — {args.port} @ {args.baud} baud")

    (line_amp,) = ax_amp.plot([], [], color="tab:blue", marker="o", markersize=3)
    ax_amp.set_ylabel("Amplitude")
    ax_amp.set_xlabel("Subcarrier index")
    ax_amp.set_title("CSI Amplitude (window average)")
    ax_amp.grid(True, alpha=0.3)

    (line_phase,) = ax_phase.plot([], [], color="tab:orange", marker="o", markersize=3)
    ax_phase.set_ylabel("Sanitized Phase (rad)")
    ax_phase.set_xlabel("Subcarrier index")
    ax_phase.set_title("CSI Phase (Sanitized & Window Averaged)")
    ax_phase.grid(True, alpha=0.3)

    fig.tight_layout(rect=[0, 0, 1, 0.94])

    def update(_frame):
        frames = reader.get_and_clear_buffer()
        if not frames:
            return line_amp, line_phase

        lengths = [len(a) for a, _ in frames]
        target_len = max(set(lengths), key=lengths.count)

        # Filter valid frames
        valid_frames = [(a, p) for a, p in frames if len(a) == target_len]

        amps = np.stack([a for a, p in valid_frames])

        # Apply phase sanitization to EACH packet individually before averaging
        sanitized_phases = np.stack([sanitize_phase(p) for a, p in valid_frames])

        # Standard mean works cleanly once phase is sanitized
        avg_amplitude = np.mean(amps, axis=0)
        avg_phase = np.mean(sanitized_phases, axis=0)

        n = target_len
        x = np.arange(n)

        line_amp.set_data(x, avg_amplitude)
        ax_amp.set_xlim(0, n - 1)
        ax_amp.set_ylim(0, max(avg_amplitude.max() * 1.1, 1))

        line_phase.set_data(x, avg_phase)
        ax_phase.set_xlim(0, n - 1)

        # Dynamic phase y-limits around the centered mean phase
        p_min, p_max = avg_phase.min(), avg_phase.max()
        ax_phase.set_ylim(p_min - 0.5, p_max + 0.5)

        return line_amp, line_phase

    ani = animation.FuncAnimation(
        fig, update, interval=int(args.window * 1000), blit=False, cache_frame_data=False
    )

    try:
        plt.show()
    finally:
        reader.stop()


if __name__ == "__main__":
    main()