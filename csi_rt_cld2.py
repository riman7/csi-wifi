#!/usr/bin/env python3
"""
Real-time WiFi CSI amplitude & phase plotter for ESP32 (esp-csi csi_recv output).

Reads CSI_DATA lines directly from the receiver's serial port (bypasses
idf.py monitor), parses the trailing bracketed int8 array, converts each
(imaginary, real) subcarrier pair into amplitude and phase, and every
--window seconds plots the averaged/calibrated amplitude & phase across
all packets received in that window. Nothing is stored to disk.

KEY BUG THIS VERSION FIXES
---------------------------
Each CSI packet has its own *independent* linear phase-vs-subcarrier slope,
caused by sampling time offset / packet detection delay, which is random
from packet to packet (re-synced every packet). The old pipeline averaged
raw phase across packets FIRST and only unwrapped+detrended the resulting
average. That's backwards: averaging several lines with different random
slopes produces garbage, which is exactly the "jumps for no reason" you
were seeing. The fix: unwrap + detrend EACH packet individually, THEN
average the calibrated packets together.

WHAT'S NEW
----------
1. Per-packet phase calibration (unwrap + linear detrend) before averaging.
2. MAD-based outlier packet rejection within each window (drops glitched
   packets before they corrupt the average).
3. Circular (phasor-based) exponential smoothing across windows, to kill
   residual frame-to-frame jitter without much added lag.
4. Edge-subcarrier trimming (the first/last few subcarriers are usually
   the noisiest, filter roll-off).
5. Baseline / delta mode: press 'b' with nothing between the two ESP32s
   to capture a baseline. Press 'd' to toggle showing raw vs. the
   deviation from that baseline. This is the actually-useful signal for
   "flat when empty, changes when someone walks through" -- presence
   detection works far better as a *differential* signal than absolute.
6. Press 'r' to clear/reset the baseline.

Usage:
    python3 csi_realtime_plot.py --port /dev/ttyUSB0 --baud 115200 --window 0.5

Requires:
    pip install pyserial numpy matplotlib
"""

import argparse
import csv
import io
import threading
from collections import deque

import numpy as np
import serial
import matplotlib.pyplot as plt
import matplotlib.animation as animation


# --------------------------------------------------------------------------
# Parsing
# --------------------------------------------------------------------------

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


# --------------------------------------------------------------------------
# Calibration helpers
# --------------------------------------------------------------------------

def detrend_phase(phase):
    """Remove linear phase trend (slope + intercept) from an unwrapped
    CSI phase vector. This removes the per-packet sampling-time-offset /
    packet-detection-delay artifact."""
    x = np.arange(len(phase))
    slope, intercept = np.polyfit(x, phase, 1)
    fitted_line = slope * x + intercept
    return phase - fitted_line


def calibrate_packet_phase(phase):
    """Per-packet calibration: unwrap across subcarriers, then remove the
    linear trend. Must be done BEFORE averaging across packets -- each
    packet's slope is independent random noise, not signal."""
    unwrapped = np.unwrap(phase)
    return detrend_phase(unwrapped)


def circular_mean(phases_stack, axis=0):
    """Average phase angles correctly across the +-pi wraparound by
    averaging their sine/cosine components instead of the raw radians."""
    sin_mean = np.mean(np.sin(phases_stack), axis=axis)
    cos_mean = np.mean(np.cos(phases_stack), axis=axis)
    return np.arctan2(sin_mean, cos_mean)


def reject_outlier_packets(calibrated_stack, thresh=3.5):
    """Drop packets whose calibrated phase vector deviates abnormally from
    the rest of the window (robust MAD-based z-score on each packet's mean
    absolute deviation from the elementwise median). Prevents a handful of
    glitched/corrupted packets from dragging the window average around."""
    n_packets = calibrated_stack.shape[0]
    if n_packets < 5:
        return calibrated_stack  # not enough data to judge outliers safely

    median_vec = np.median(calibrated_stack, axis=0)
    deviations = np.mean(np.abs(calibrated_stack - median_vec), axis=1)
    med_dev = np.median(deviations)
    mad = np.median(np.abs(deviations - med_dev)) + 1e-9
    robust_z = 0.6745 * (deviations - med_dev) / mad
    keep = np.abs(robust_z) < thresh

    if keep.sum() == 0:
        return calibrated_stack  # thresholding wiped everything out, bail
    return calibrated_stack[keep]


class CircularEMA:
    """Exponential moving average for phase that respects +-pi wraparound,
    implemented as a complex phasor running average. Smooths residual
    frame-to-frame jitter across windows without needing to know an
    absolute reference."""

    def __init__(self, alpha):
        self.alpha = alpha
        self.state = None

    def update(self, phase_vec):
        current = np.exp(1j * phase_vec)
        if self.state is None:
            self.state = current
        else:
            self.state = self.alpha * current + (1 - self.alpha) * self.state
        return np.angle(self.state)

    def reset(self):
        self.state = None


class EMA:
    """Plain exponential moving average, used for amplitude."""

    def __init__(self, alpha):
        self.alpha = alpha
        self.state = None

    def update(self, vec):
        if self.state is None:
            self.state = vec.copy()
        else:
            self.state = self.alpha * vec + (1 - self.alpha) * self.state
        return self.state

    def reset(self):
        self.state = None


# --------------------------------------------------------------------------
# Serial reader
# --------------------------------------------------------------------------

class SerialReader(threading.Thread):
    """Background thread: continuously reads serial lines and buffers all
    parsed (amplitude, phase) frames since the last collection."""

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


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", default="/dev/ttyUSB0", help="Serial port of the CSI receiver")
    ap.add_argument("--baud", type=int, default=115200, help="Baud rate")
    ap.add_argument("--window", type=float, default=0.5, help="Seconds per averaged plot update")
    ap.add_argument("--trim-edges", type=int, default=2,
                     help="Drop this many subcarriers from each end (noisy filter roll-off)")
    ap.add_argument("--outlier-thresh", type=float, default=3.5,
                     help="Robust z-score threshold for rejecting glitched packets in a window")
    ap.add_argument("--ema-alpha", type=float, default=0.3,
                     help="Smoothing factor across windows (0-1, lower = smoother/slower)")
    ap.add_argument("--activity-window", type=int, default=8,
                     help="How many recent windows to compute rolling std / circular variance over "
                          "(the actual motion-detection signal for phase)")
    ap.add_argument("--trend-length", type=int, default=200,
                     help="How many past activity samples to show in the scrolling activity plot")
    ap.add_argument("--debug", action="store_true", help="Print every raw serial line + parse status")
    args = ap.parse_args()

    reader = SerialReader(args.port, args.baud, debug=args.debug)
    reader.start()

    amp_ema = EMA(args.ema_alpha)
    phase_ema = CircularEMA(args.ema_alpha)

    # Baseline state, captured on demand with 'b'
    state = {
        "baseline_amp": None,
        "baseline_phase": None,
        "delta_mode": False,
    }

    fig, (ax_amp, ax_phase, ax_activity) = plt.subplots(3, 1, figsize=(9, 10))
    fig.suptitle(f"Live CSI — {args.port} @ {args.baud} baud  "
                 f"[b: set baseline | d: toggle delta | r: reset baseline]")

    (line_amp,) = ax_amp.plot([], [], color="tab:blue", marker="o", markersize=3)
    ax_amp.set_ylabel("Amplitude")
    ax_amp.set_xlabel("Subcarrier index")
    ax_amp.set_title("CSI Amplitude (smoothed)")
    ax_amp.grid(True, alpha=0.3)

    (line_phase,) = ax_phase.plot([], [], color="tab:orange", marker="o", markersize=3)
    ax_phase.set_ylabel("Phase (rad)")
    ax_phase.set_xlabel("Subcarrier index")
    ax_phase.set_title("CSI Phase (calibrated + smoothed)")
    ax_phase.grid(True, alpha=0.3)

    # Activity / motion-detection panel: this is the one to actually watch for
    # presence, especially on the phase side. A static slope-based phase shift
    # is subtle and easily buried in noise on single-antenna CSI, but a moving
    # body decorrelates phase from window to window, which shows up clearly as
    # a rise in short-term variance even when the average value barely moves.
    (line_amp_act,) = ax_activity.plot([], [], color="tab:blue", label="Amplitude activity (std)")
    ax_activity.set_ylabel("Amplitude std", color="tab:blue")
    ax_activity.tick_params(axis="y", labelcolor="tab:blue")
    ax_activity.set_xlabel("Time (samples)")
    ax_activity.set_title(f"Motion activity (rolling {args.activity_window}-window std / circular variance)")
    ax_activity.grid(True, alpha=0.3)

    ax_activity2 = ax_activity.twinx()
    (line_phase_act,) = ax_activity2.plot([], [], color="tab:red", label="Phase activity (circ. var.)")
    ax_activity2.set_ylabel("Phase circular variance", color="tab:red")
    ax_activity2.tick_params(axis="y", labelcolor="tab:red")

    fig.tight_layout(rect=[0, 0, 1, 0.96])

    amp_hist = deque(maxlen=args.activity_window)
    phase_hist = deque(maxlen=args.activity_window)
    amp_trend = deque(maxlen=args.trend_length)
    phase_trend = deque(maxlen=args.trend_length)

    # Keep the latest smoothed values around so a 'b' keypress can grab them
    latest = {"amp": None, "phase": None}

    def on_key(event):
        if event.key == "b":
            if latest["amp"] is not None:
                state["baseline_amp"] = latest["amp"].copy()
                state["baseline_phase"] = latest["phase"].copy()
                state["delta_mode"] = True
                print("[baseline] captured. Now showing delta from baseline.")
        elif event.key == "d":
            if state["baseline_amp"] is not None:
                state["delta_mode"] = not state["delta_mode"]
                print(f"[baseline] delta mode {'ON' if state['delta_mode'] else 'OFF'}")
        elif event.key == "r":
            state["baseline_amp"] = None
            state["baseline_phase"] = None
            state["delta_mode"] = False
            print("[baseline] cleared.")

    fig.canvas.mpl_connect("key_press_event", on_key)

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
        raw_phases = np.stack([p for a, p in frames if len(p) == target_len])

        # --- Per-packet phase calibration BEFORE averaging (the actual fix) ---
        calibrated = np.stack([calibrate_packet_phase(p) for p in raw_phases])

        # --- Drop glitched packets before they pollute the window average ---
        calibrated = reject_outlier_packets(calibrated, thresh=args.outlier_thresh)

        avg_amplitude = np.mean(amps, axis=0)
        avg_phase = circular_mean(calibrated, axis=0)

        # --- Smooth across windows (reduces residual frame-to-frame jitter) ---
        smoothed_amplitude = amp_ema.update(avg_amplitude)
        smoothed_phase = phase_ema.update(avg_phase)

        # --- Trim noisy edge subcarriers ---
        te = args.trim_edges
        if te > 0 and target_len - 2 * te > 1:
            sl = slice(te, target_len - te)
        else:
            sl = slice(0, target_len)

        plot_amp = smoothed_amplitude[sl]
        plot_phase = smoothed_phase[sl]
        x = np.arange(target_len)[sl]

        latest["amp"] = smoothed_amplitude
        latest["phase"] = smoothed_phase

        mode_str = "RAW"
        if state["delta_mode"] and state["baseline_amp"] is not None:
            plot_amp = plot_amp - state["baseline_amp"][sl]
            # circular difference for phase, wrapped back into [-pi, pi]
            plot_phase = np.angle(np.exp(1j * (plot_phase - state["baseline_phase"][sl])))
            mode_str = "DELTA from baseline"

        fig.suptitle(
            f"Live CSI (n={len(calibrated)} pkts/win) — {args.port} @ {args.baud} baud — {mode_str}  "
            f"[b: set baseline | d: toggle delta | r: reset baseline]"
        )

        line_amp.set_data(x, plot_amp)
        ax_amp.set_xlim(x.min(), x.max())
        pad = max(abs(plot_amp).max() * 0.2, 0.5)
        if state["delta_mode"] and state["baseline_amp"] is not None:
            ax_amp.set_ylim(-pad - abs(plot_amp).max(), pad + abs(plot_amp).max())
        else:
            ax_amp.set_ylim(0, max(plot_amp.max() * 1.1, 1))

        line_phase.set_data(x, plot_phase)
        ax_phase.set_xlim(x.min(), x.max())
        if state["delta_mode"] and state["baseline_amp"] is not None:
            ax_phase.set_ylim(-np.pi - 0.5, np.pi + 0.5)
        else:
            ax_phase.set_ylim(-np.pi - 0.5, np.pi + 0.5)

        # --- Rolling activity / motion index (the actual presence signal) ---
        # Uses the calibrated, smoothed, non-baseline-subtracted values so this
        # reflects genuine channel decorrelation regardless of delta mode.
        amp_hist.append(smoothed_amplitude[sl])
        phase_hist.append(smoothed_phase[sl])

        if len(amp_hist) >= 3:
            amp_stack = np.stack(amp_hist)
            amp_activity = float(np.mean(np.std(amp_stack, axis=0)))

            phase_stack = np.stack(phase_hist)
            resultant_length = np.abs(np.mean(np.exp(1j * phase_stack), axis=0))
            phase_activity = float(np.mean(1.0 - resultant_length))  # 0 = stable, ->1 = decorrelated

            amp_trend.append(amp_activity)
            phase_trend.append(phase_activity)

            xt = np.arange(len(amp_trend))
            line_amp_act.set_data(xt, list(amp_trend))
            ax_activity.set_xlim(0, args.trend_length)
            ax_activity.set_ylim(0, max(max(amp_trend) * 1.2, 1e-6))

            xt2 = np.arange(len(phase_trend))
            line_phase_act.set_data(xt2, list(phase_trend))
            ax_activity2.set_ylim(0, max(max(phase_trend) * 1.2, 1e-6))

        return line_amp, line_phase, line_amp_act, line_phase_act

    ani = animation.FuncAnimation(
        fig, update, interval=int(args.window * 1000), blit=False, cache_frame_data=False
    )

    try:
        plt.show()
    finally:
        reader.stop()


if __name__ == "__main__":
    main()