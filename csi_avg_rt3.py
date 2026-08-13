# unwarpping:
# unwrapped_phase = np.unwrap(avg_phase)

# def detrend_phase(phase):
#     """Remove linear phase trend from an unwrapped CSI phase vector."""
#     x = np.arange(len(phase))

#     slope, intercept = np.polyfit(x, phase, 1)

#     fitted_line = slope * x + intercept

#     return phase - fitted_line

# unwrapped_phase = np.unwrap(avg_phase)

# calibrated_phase = detrend_phase(unwrapped_phase)

#!/usr/bin/env python3
"""
Real-time WiFi CSI amplitude & phase plotter for ESP32 (esp-csi csi_recv output).

Reads CSI_DATA lines directly from the receiver's serial port (bypasses
idf.py monitor), parses the trailing bracketed int8 array, converts each
(imaginary, real) subcarrier pair into amplitude and phase, and every
--window seconds plots the average amplitude/phase across all packets
received in that window (phase is averaged circularly to handle +-pi
wraparound correctly). Nothing is stored to disk -- each window's buffer
is discarded once averaged and plotted.

Usage:
    python3 csi_realtime_plot.py --port /dev/ttyUSB0 --baud 115200 --window 2

Requires:
    pip install pyserial numpy matplotlib
"""

import argparse
import csv
import io
import threading
import time

import numpy as np
import serial
import matplotlib.pyplot as plt
import matplotlib.animation as animation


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
    # esp-csi packs each subcarrier as (imaginary, real) pairs
    if len(values) % 2 != 0:
        values = values[:-1]
    imag = values[0::2]
    real = values[1::2]

    amplitude = np.sqrt(imag**2 + real**2)
    phase = np.arctan2(imag, real)
    return amplitude, phase


def circular_mean(phases_stack, axis=0):
    """Average phase angles correctly across the +-pi wraparound by
    averaging their sine/cosine components instead of the raw radians."""
    sin_mean = np.mean(np.sin(phases_stack), axis=axis)
    cos_mean = np.mean(np.cos(phases_stack), axis=axis)
    return np.arctan2(sin_mean, cos_mean)

def detrend_phase(phase):
    """Remove linear phase trend from an unwrapped CSI phase vector."""
    x = np.arange(len(phase))

    slope, intercept = np.polyfit(x, phase, 1)

    fitted_line = slope * x + intercept

    return phase - fitted_line


class SerialReader(threading.Thread):
    """Background thread: continuously reads serial lines and keeps only
    the most recently parsed (amplitude, phase) frame."""

    def __init__(self, port, baud, debug=False):
        super().__init__(daemon=True)
        self.ser = serial.Serial(port, baud, timeout=1)

        # Deliberately NOT touching dtr/rts: on most ESP32 dev boards those
        # lines are wired to EN/IO0 through an auto-program circuit whose
        # polarity varies by board. A wrong-direction pulse can strand the
        # chip in the ROM bootloader instead of running normally. We just
        # read whatever the chip is already outputting, same as `cat` would.
        self.ser.reset_input_buffer()  # discard any stale bytes buffered before we opened
        self.buffer = []  # list of (amplitude, phase) frames since last collection
        self.lock = threading.Lock()
        self.running = True
        self.debug = debug
        self.total_lines = 0
        self.matched_lines = 0

    def run(self):
        while self.running:
            try:
                raw_line = self.ser.readline().decode("utf-8", errors="ignore").strip()
            except serial.SerialException:
                break
            if not raw_line:
                continue
            self.total_lines += 1
            parsed = parse_csi_line(raw_line)
            if parsed is not None:
                self.matched_lines += 1
                with self.lock:
                    self.buffer.append(parsed)
            if self.debug:
                tag = "CSI OK" if parsed is not None else "skip  "
                print(f"[{tag}] ({self.matched_lines}/{self.total_lines}) {raw_line[:120]}")

    def get_and_clear_buffer(self):
        """Return all frames collected since the last call, then reset the buffer."""
        with self.lock:
            frames, self.buffer = self.buffer, []
        return frames

    def stop(self):
        self.running = False
        self.ser.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", default="/dev/ttyUSB0", help="Serial port of the CSI receiver")
    ap.add_argument("--baud", type=int, default=115200, help="Baud rate")
    ap.add_argument("--window", type=float, default=2.0, help="Seconds per averaged plot update")
    ap.add_argument("--debug", action="store_true", help="Print every raw serial line + parse status")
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


    ax_phase.legend()


    ax_phase.set_ylabel("Phase (rad)")
    ax_phase.set_xlabel("Subcarrier index")
    ax_phase.set_title("CSI Phase (window average)")
    ax_phase.set_ylim(-np.pi - 0.5, np.pi + 0.5)
    ax_phase.grid(True, alpha=0.3)

    fig.tight_layout(rect=[0, 0, 1, 0.94])

    def update(_frame):
        frames = reader.get_and_clear_buffer()
        if not frames:
            return line_amp, line_phase

        # Keep only frames whose subcarrier count matches the most common
        # length in this window, in case a corrupted line slipped through
        # with a different size.
        lengths = [len(a) for a, _ in frames]
        target_len = max(set(lengths), key=lengths.count)
        amps = np.stack([a for a, p in frames if len(a) == target_len])
        phases = np.stack([p for a, p in frames if len(p) == target_len])

        avg_amplitude = np.mean(amps, axis=0)
        avg_phase = circular_mean(phases, axis=0)
        unwrapped_phase = np.unwrap(avg_phase)

        calibrated_phase = detrend_phase(unwrapped_phase)

        n = target_len
        x = np.arange(n)
        fig.suptitle(
            f"Live CSI (avg of {len(amps)} packets over {args.window:.1f}s) — {args.port} @ {args.baud} baud"
        )

        line_amp.set_data(x, avg_amplitude)
        ax_amp.set_xlim(0, n - 1)
        ax_amp.set_ylim(0, max(avg_amplitude.max() * 1.1, 1))

        # line_phase.set_data(x, avg_phase)


        line_phase.set_data(x, calibrated_phase)
        ax_phase.set_xlim(0, n - 1)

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