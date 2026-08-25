#!/usr/bin/env python3
"""
Real-time WiFi CSI amplitude & phase "god view" plotter for ESP32 (esp-csi
csi_recv output).

Reads CSI_DATA lines directly from the receiver's serial port (bypasses
idf.py monitor), parses the trailing bracketed int8 array, and shows EVERY
stage of the processing pipeline simultaneously so you can see exactly what
each step changes:

    STAGE 1  single        - the single most recent raw packet, completely
                              unfiltered: no averaging, no unwrap, no
                              detrend, no smoothing.
    STAGE 2  raw_avg       - plain mean (amplitude) / circular mean (phase)
                              across every packet received in the window.
                              Still uncalibrated, still unsmoothed.
    STAGE 3  calibrated    - phase only: each packet's phase is unwrapped
                              and linearly detrended INDIVIDUALLY (removing
                              the random per-packet sampling-offset slope),
                              THEN averaged. This is the fix for the
                              "jumps for no reason" bug: averaging raw
                              phase first (stage 2) mixes independent
                              random slopes together, which is wrong.
                              Amplitude has no analogous calibration step.
    STAGE 4  outlier_rej   - packets whose calibrated phase deviates
                              abnormally from the rest of the window (a
                              robust MAD-based z-score) are dropped before
                              averaging, for both amplitude and phase.
    STAGE 5  final         - the outlier-rejected values are smoothed with
                              an exponential moving average across windows
                              (circular for phase) to kill residual
                              frame-to-frame jitter. This is the "fully
                              filtered" output.

CONTROLS
--------
- Checkboxes (top right) toggle which pipeline stages are drawn, on every
  panel at once (amplitude, phase, I/Q plane, and the per-subcarrier
  time-series panels).
- Slider (bottom) picks which subcarrier the two per-subcarrier
  time-series panels track.
- 'b' key: capture current FINAL amplitude/phase as a baseline.
- 'd' key: toggle delta-from-baseline mode (applies to the FINAL stage
  only, on the amplitude/phase-vs-subcarrier panels).
- 'r' key: clear the baseline.

Nothing is stored to disk.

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
from matplotlib.widgets import Slider, CheckButtons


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
# Calibration / statistics helpers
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


def compute_outlier_keep_mask(calibrated_stack, thresh=3.5):
    """Robust MAD-based z-score on each packet's mean absolute deviation
    from the elementwise median calibrated-phase vector. Returns a boolean
    keep-mask (True = keep) rather than the filtered array, so the same
    mask can be reused to filter the amplitude stack too."""
    n_packets = calibrated_stack.shape[0]
    if n_packets < 5:
        return np.ones(n_packets, dtype=bool)  # not enough data to judge outliers safely

    median_vec = np.median(calibrated_stack, axis=0)
    deviations = np.mean(np.abs(calibrated_stack - median_vec), axis=1)
    med_dev = np.median(deviations)
    mad = np.median(np.abs(deviations - med_dev)) + 1e-9
    robust_z = 0.6745 * (deviations - med_dev) / mad
    keep = np.abs(robust_z) < thresh

    if keep.sum() == 0:
        return np.ones(n_packets, dtype=bool)  # thresholding wiped everything out, bail
    return keep


class CircularEMA:
    """Exponential moving average for phase that respects +-pi wraparound,
    implemented as a complex phasor running average."""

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
# Pipeline stage bookkeeping
# --------------------------------------------------------------------------

# Stages that exist for AMPLITUDE (amplitude has no calibration step).
AMP_STAGE_ORDER = ["single", "raw_avg", "outlier_rej", "final"]
# Stages that exist for PHASE (full pipeline).
PHASE_STAGE_ORDER = ["single", "raw_avg", "calibrated", "outlier_rej", "final"]
# Every stage that appears anywhere (drives the checkbox list, in pipeline order).
ALL_STAGES = ["single", "raw_avg", "calibrated", "outlier_rej", "final"]

STAGE_STYLE = {
    "single":      dict(color="0.55",       ls=":",  lw=1.1, marker=".", ms=3,
                         label="1. single raw packet (unfiltered)"),
    "raw_avg":     dict(color="0.30",       ls="--", lw=1.2, marker=".", ms=3,
                         label="2. raw window avg"),
    "calibrated":  dict(color="tab:purple", ls="-.", lw=1.3, marker=".", ms=3,
                         label="3. calibrated (unwrap+detrend)"),
    "outlier_rej": dict(color="tab:green",  ls="-",  lw=1.1, marker=".", ms=3, alpha=0.85,
                         label="4. outlier-rejected"),
}
FINAL_STYLE = {
    "amp":   dict(color="tab:blue",   ls="-", lw=2.4, marker="o", ms=4,
                   label="5. final (EMA smoothed)"),
    "phase": dict(color="tab:orange", ls="-", lw=2.4, marker="o", ms=4,
                   label="5. final (EMA smoothed)"),
}


def compute_stages(amps, raw_phases_wrapped, outlier_thresh):
    """Given this window's raw (amplitude, phase) packet stacks, compute
    every intermediate pipeline stage. Returns a dict keyed by stage name,
    each value a dict with 'amp' and/or 'phase' full-length vectors, plus
    diagnostic counts."""
    n_packets = amps.shape[0]

    # --- Stage 1: single most recent packet, completely unfiltered ---
    single_amp = amps[-1]
    single_phase = raw_phases_wrapped[-1]

    # --- Stage 2: raw window average, uncalibrated, unsmoothed ---
    raw_avg_amp = np.mean(amps, axis=0)
    raw_avg_phase = circular_mean(raw_phases_wrapped, axis=0)

    # --- Stage 3: per-packet phase calibration BEFORE averaging ---
    calibrated_stack = np.stack([calibrate_packet_phase(p) for p in raw_phases_wrapped])
    calibrated_phase = circular_mean(calibrated_stack, axis=0)
    # amplitude has no calibration analog -- carry the raw average forward
    calibrated_amp = raw_avg_amp

    # --- Stage 4: drop glitched packets (based on calibrated phase), then average ---
    keep_mask = compute_outlier_keep_mask(calibrated_stack, thresh=outlier_thresh)
    outlier_amp = np.mean(amps[keep_mask], axis=0)
    outlier_phase = circular_mean(calibrated_stack[keep_mask], axis=0)

    stages = {
        "single":      {"amp": single_amp,   "phase": single_phase},
        "raw_avg":     {"amp": raw_avg_amp,  "phase": raw_avg_phase},
        "calibrated":  {"amp": calibrated_amp, "phase": calibrated_phase},
        "outlier_rej": {"amp": outlier_amp,  "phase": outlier_phase},
    }
    diagnostics = {
        "n_packets": n_packets,
        "n_kept": int(keep_mask.sum()),
        "n_dropped": int(n_packets - keep_mask.sum()),
    }
    return stages, diagnostics


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", default="/dev/ttyUSB0", help="Serial port of the CSI receiver")
    ap.add_argument("--baud", type=int, default=115200, help="Baud rate")
    ap.add_argument("--window", type=float, default=0.5, help="Seconds per averaged plot update")
    ap.add_argument("--trim-edges", type=int, default=2,
                     help="Drop this many subcarriers from each end (noisy filter roll-off) "
                          "on the vs-subcarrier-index panels only")
    ap.add_argument("--outlier-thresh", type=float, default=3.5,
                     help="Robust z-score threshold for rejecting glitched packets in a window")
    ap.add_argument("--ema-alpha", type=float, default=0.3,
                     help="Smoothing factor across windows (0-1, lower = smoother/slower)")
    ap.add_argument("--activity-window", type=int, default=8,
                     help="How many recent windows to compute rolling std / circular variance over")
    ap.add_argument("--trend-length", type=int, default=200,
                     help="How many past samples to keep for the activity and "
                          "per-subcarrier time-history panels")
    ap.add_argument("--debug", action="store_true", help="Print every raw serial line + parse status")
    args = ap.parse_args()

    reader = SerialReader(args.port, args.baud, debug=args.debug)
    reader.start()

    amp_ema = EMA(args.ema_alpha)
    phase_ema = CircularEMA(args.ema_alpha)

    state = {"baseline_amp": None, "baseline_phase": None, "delta_mode": False}
    stage_visible = {name: True for name in ALL_STAGES}

    # Rolling per-subcarrier history: one deque of full-length vectors per stage.
    history = {
        "amp": {name: deque(maxlen=args.trend_length) for name in AMP_STAGE_ORDER},
        "phase": {name: deque(maxlen=args.trend_length) for name in PHASE_STAGE_ORDER},
        "target_len": None,
        "selected_sc": 0,
    }

    def ensure_history(target_len):
        if history["target_len"] != target_len:
            history["target_len"] = target_len
            for name in AMP_STAGE_ORDER:
                history["amp"][name] = deque(maxlen=args.trend_length)
            for name in PHASE_STAGE_ORDER:
                history["phase"][name] = deque(maxlen=args.trend_length)
            history["selected_sc"] = min(history["selected_sc"], target_len - 1)

    # ---------------------------------------------------------------
    # Figure layout ("god view"):
    #   row0: Amplitude vs subcarrier (all stages) | Phase vs subcarrier (all stages)
    #   row1: I/Q plane (all stages)                | Motion activity
    #   row2: Subcarrier amplitude-over-time         | Subcarrier phase-over-time
    #   row3: Stage checkboxes                       | Live stats / control readout
    #   row4: Subcarrier-index slider (full width)
    # ---------------------------------------------------------------
    fig = plt.figure(figsize=(15, 16))
    gs = fig.add_gridspec(5, 2, height_ratios=[3, 3, 3, 1.1, 0.35], hspace=0.65, wspace=0.28)

    ax_amp = fig.add_subplot(gs[0, 0])
    ax_phase = fig.add_subplot(gs[0, 1])
    ax_iq = fig.add_subplot(gs[1, 0])
    ax_activity = fig.add_subplot(gs[1, 1])
    ax_sc_amp = fig.add_subplot(gs[2, 0])
    ax_sc_phase = fig.add_subplot(gs[2, 1])
    ax_check = fig.add_subplot(gs[3, 0])
    ax_stats = fig.add_subplot(gs[3, 1])
    ax_slider = fig.add_subplot(gs[4, :])

    fig.suptitle(f"CSI God View — {args.port} @ {args.baud} baud  "
                 f"[b: set baseline | d: toggle delta | r: reset baseline]", fontsize=12)

    # --- Amplitude vs subcarrier index: one line per amp-applicable stage ---
    amp_lines = {}
    for name in AMP_STAGE_ORDER[:-1]:
        style = STAGE_STYLE[name]
        (ln,) = ax_amp.plot([], [], **style)
        amp_lines[name] = ln
    (ln,) = ax_amp.plot([], [], **FINAL_STYLE["amp"])
    amp_lines["final"] = ln
    ax_amp.set_ylabel("Amplitude")
    ax_amp.set_xlabel("Subcarrier index")
    ax_amp.set_title("Amplitude — all pipeline stages")
    ax_amp.grid(True, alpha=0.3)
    ax_amp.legend(loc="upper right", fontsize=7)

    # --- Phase vs subcarrier index: one line per phase stage ---
    phase_lines = {}
    for name in PHASE_STAGE_ORDER[:-1]:
        style = STAGE_STYLE[name]
        (ln,) = ax_phase.plot([], [], **style)
        phase_lines[name] = ln
    (ln,) = ax_phase.plot([], [], **FINAL_STYLE["phase"])
    phase_lines["final"] = ln
    ax_phase.set_ylabel("Phase (rad)")
    ax_phase.set_xlabel("Subcarrier index")
    ax_phase.set_title("Phase — all pipeline stages")
    ax_phase.grid(True, alpha=0.3)
    ax_phase.legend(loc="upper right", fontsize=7)

    # --- I/Q plane: each stage's complex value (amp*e^{i phase}), all subcarriers ---
    iq_markers = {"single": "x", "raw_avg": "+", "calibrated": "^", "outlier_rej": "s", "final": "o"}
    iq_scatters = {}
    for name in ALL_STAGES:
        style = STAGE_STYLE.get(name, FINAL_STYLE["amp"])
        sc = ax_iq.scatter([], [], s=16, c=[], cmap="viridis",
                            marker=iq_markers[name], label=STAGE_STYLE.get(name, FINAL_STYLE["amp"])["label"])
        iq_scatters[name] = sc
    ax_iq.axhline(0, color="0.85", lw=0.8)
    ax_iq.axvline(0, color="0.85", lw=0.8)
    ax_iq.set_xlabel("Real (I)")
    ax_iq.set_ylabel("Imaginary (Q)")
    ax_iq.set_title("I/Q plane, all subcarriers (color = subcarrier index)")
    ax_iq.grid(True, alpha=0.3)
    ax_iq.set_aspect("equal", adjustable="datalim")
    ax_iq.legend(loc="upper right", fontsize=6, ncol=2)

    # --- Activity / motion-detection panel (based on the FINAL stage) ---
    (line_amp_act,) = ax_activity.plot([], [], color="tab:blue", label="Amplitude activity (std)")
    ax_activity.set_ylabel("Amplitude std", color="tab:blue")
    ax_activity.tick_params(axis="y", labelcolor="tab:blue")
    ax_activity.set_xlabel("Time (samples)")
    ax_activity.set_title(f"Motion activity (rolling {args.activity_window}-window std / circ. var, final stage)")
    ax_activity.grid(True, alpha=0.3)
    ax_activity2 = ax_activity.twinx()
    (line_phase_act,) = ax_activity2.plot([], [], color="tab:red", label="Phase activity (circ. var.)")
    ax_activity2.set_ylabel("Phase circular variance", color="tab:red")
    ax_activity2.tick_params(axis="y", labelcolor="tab:red")

    # --- Per-subcarrier time series: amplitude (all stages) ---
    sc_amp_lines = {}
    for name in AMP_STAGE_ORDER[:-1]:
        style = STAGE_STYLE[name]
        (ln,) = ax_sc_amp.plot([], [], **style)
        sc_amp_lines[name] = ln
    (ln,) = ax_sc_amp.plot([], [], **FINAL_STYLE["amp"])
    sc_amp_lines["final"] = ln
    ax_sc_amp.set_ylabel("Amplitude")
    ax_sc_amp.set_xlabel("Time (samples)")
    ax_sc_amp.set_title("Subcarrier 0 — amplitude over time, all stages")
    ax_sc_amp.grid(True, alpha=0.3)

    # --- Per-subcarrier time series: phase (all stages) ---
    sc_phase_lines = {}
    for name in PHASE_STAGE_ORDER[:-1]:
        style = STAGE_STYLE[name]
        (ln,) = ax_sc_phase.plot([], [], **style)
        sc_phase_lines[name] = ln
    (ln,) = ax_sc_phase.plot([], [], **FINAL_STYLE["phase"])
    sc_phase_lines["final"] = ln
    ax_sc_phase.set_ylabel("Phase (rad)")
    ax_sc_phase.set_xlabel("Time (samples)")
    ax_sc_phase.set_title("Subcarrier 0 — phase over time, all stages")
    ax_sc_phase.set_ylim(-np.pi - 0.5, np.pi + 0.5)
    ax_sc_phase.grid(True, alpha=0.3)

    # --- Stage checkboxes: toggle visibility everywhere at once ---
    check_labels = [STAGE_STYLE.get(n, FINAL_STYLE["amp"])["label"] for n in ALL_STAGES]
    checks = CheckButtons(ax_check, check_labels, [True] * len(ALL_STAGES))
    ax_check.set_title("Toggle pipeline stages", fontsize=9)

    all_line_dicts = [amp_lines, phase_lines, sc_amp_lines, sc_phase_lines]

    def on_check_clicked(label):
        idx = check_labels.index(label)
        name = ALL_STAGES[idx]
        stage_visible[name] = not stage_visible[name]
        for d in all_line_dicts:
            if name in d:
                d[name].set_visible(stage_visible[name])
        if name in iq_scatters:
            iq_scatters[name].set_visible(stage_visible[name])
        fig.canvas.draw_idle()

    checks.on_clicked(on_check_clicked)

    # --- Stats / control readout ---
    ax_stats.axis("off")
    stats_text = ax_stats.text(0.02, 0.95, "", va="top", ha="left", fontsize=9, family="monospace")

    # --- Subcarrier index slider ---
    sc_slider = Slider(ax_slider, "Subcarrier #", 0, 1, valinit=0, valstep=1)
    slider_ready = {"done": False}

    def on_slider_change(val):
        history["selected_sc"] = int(val)
        ax_sc_amp.set_title(f"Subcarrier {int(val)} — amplitude over time, all stages")
        ax_sc_phase.set_title(f"Subcarrier {int(val)} — phase over time, all stages")

    sc_slider.on_changed(on_slider_change)

    amp_hist = deque(maxlen=args.activity_window)
    phase_hist = deque(maxlen=args.activity_window)
    amp_trend = deque(maxlen=args.trend_length)
    phase_trend = deque(maxlen=args.trend_length)

    latest_final = {"amp": None, "phase": None}

    def on_key(event):
        if event.key == "b":
            if latest_final["amp"] is not None:
                state["baseline_amp"] = latest_final["amp"].copy()
                state["baseline_phase"] = latest_final["phase"].copy()
                state["delta_mode"] = True
                print("[baseline] captured. Now showing delta from baseline (final stage).")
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
            return tuple(amp_lines.values()) + tuple(phase_lines.values())

        lengths = [len(a) for a, _ in frames]
        target_len = max(set(lengths), key=lengths.count)
        amps = np.stack([a for a, p in frames if len(a) == target_len])
        raw_phases_wrapped = np.stack([p for a, p in frames if len(p) == target_len])

        ensure_history(target_len)
        if not slider_ready["done"]:
            sc_slider.valmax = max(target_len - 1, 0)
            sc_slider.ax.set_xlim(0, sc_slider.valmax)
            slider_ready["done"] = True

        stages, diag = compute_stages(amps, raw_phases_wrapped, args.outlier_thresh)

        # --- Stage 5: EMA smoothing of the outlier-rejected values ---
        final_amp = amp_ema.update(stages["outlier_rej"]["amp"])
        final_phase = phase_ema.update(stages["outlier_rej"]["phase"])
        stages_full = dict(stages)
        stages_full["final"] = {"amp": final_amp, "phase": final_phase}
        latest_final["amp"] = final_amp
        latest_final["phase"] = final_phase

        # --- record full-length vectors into per-subcarrier history ---
        for name in AMP_STAGE_ORDER:
            history["amp"][name].append(stages_full[name]["amp"])
        for name in PHASE_STAGE_ORDER:
            history["phase"][name].append(stages_full[name]["phase"])

        # --- trim noisy edge subcarriers (display only, vs-subcarrier panels) ---
        te = args.trim_edges
        if te > 0 and target_len - 2 * te > 1:
            sl = slice(te, target_len - te)
        else:
            sl = slice(0, target_len)
        x = np.arange(target_len)[sl]

        mode_str = "RAW"
        baseline_active = state["delta_mode"] and state["baseline_amp"] is not None

        # --- update amplitude-vs-subcarrier panel ---
        all_amp_vals = []
        for name in AMP_STAGE_ORDER:
            y = stages_full[name]["amp"][sl]
            if name == "final" and baseline_active:
                y = y - state["baseline_amp"][sl]
                mode_str = "DELTA from baseline (final stage)"
            amp_lines[name].set_data(x, y)
            all_amp_vals.append(y)
        ax_amp.set_xlim(x.min(), x.max())
        all_amp_vals = np.concatenate(all_amp_vals)
        if baseline_active:
            pad = max(np.abs(all_amp_vals).max() * 1.2, 0.5)
            ax_amp.set_ylim(-pad, pad)
        else:
            ax_amp.set_ylim(0, max(all_amp_vals.max() * 1.1, 1))

        # --- update phase-vs-subcarrier panel ---
        for name in PHASE_STAGE_ORDER:
            y = stages_full[name]["phase"][sl]
            if name == "final" and baseline_active:
                y = np.angle(np.exp(1j * (y - state["baseline_phase"][sl])))
            phase_lines[name].set_data(x, y)
        ax_phase.set_xlim(x.min(), x.max())
        ax_phase.set_ylim(-np.pi - 0.5, np.pi + 0.5)

        fig.suptitle(
            f"CSI God View (n={diag['n_packets']} pkts/win, {diag['n_kept']} kept) — "
            f"{args.port} @ {args.baud} baud — {mode_str}  "
            f"[b: set baseline | d: toggle delta | r: reset baseline]", fontsize=12
        )

        # --- I/Q plane: full-length (untrimmed) complex value per stage ---
        sc_idx_full = np.arange(target_len)
        all_iq_vals = []
        for name in ALL_STAGES:
            amp_v = stages_full[name]["amp"]
            phase_v = stages_full[name]["phase"]
            complex_v = amp_v * np.exp(1j * phase_v)
            iq_scatters[name].set_offsets(np.column_stack([complex_v.real, complex_v.imag]))
            iq_scatters[name].set_array(sc_idx_full)
            iq_scatters[name].set_clim(0, max(target_len - 1, 1))
            if stage_visible[name]:
                all_iq_vals.append(complex_v)
        if all_iq_vals:
            all_iq = np.concatenate(all_iq_vals)
            lim = max(np.abs(all_iq.real).max(), np.abs(all_iq.imag).max(), 1.0) * 1.15
            ax_iq.set_xlim(-lim, lim)
            ax_iq.set_ylim(-lim, lim)

        # --- rolling activity / motion index, based on the FINAL stage ---
        amp_hist.append(final_amp[sl])
        phase_hist.append(final_phase[sl])
        if len(amp_hist) >= 3:
            amp_stack = np.stack(amp_hist)
            amp_activity = float(np.mean(np.std(amp_stack, axis=0)))
            phase_stack = np.stack(phase_hist)
            resultant_length = np.abs(np.mean(np.exp(1j * phase_stack), axis=0))
            phase_activity = float(np.mean(1.0 - resultant_length))
            amp_trend.append(amp_activity)
            phase_trend.append(phase_activity)

            xt = np.arange(len(amp_trend))
            line_amp_act.set_data(xt, list(amp_trend))
            ax_activity.set_xlim(0, args.trend_length)
            ax_activity.set_ylim(0, max(max(amp_trend) * 1.2, 1e-6))

            xt2 = np.arange(len(phase_trend))
            line_phase_act.set_data(xt2, list(phase_trend))
            ax_activity2.set_ylim(0, max(max(phase_trend) * 1.2, 1e-6))

        # --- selected-subcarrier time series, all stages ---
        sc_i = min(history["selected_sc"], target_len - 1)
        if len(history["amp"]["final"]) >= 2:
            xt3 = np.arange(len(history["amp"]["final"]))
            amp_all_vals = []
            for name in AMP_STAGE_ORDER:
                series = [v[sc_i] for v in history["amp"][name]]
                sc_amp_lines[name].set_data(np.arange(len(series)), series)
                amp_all_vals.extend(series)
            ax_sc_amp.set_xlim(0, args.trend_length)
            amp_all_vals = np.array(amp_all_vals)
            ax_sc_amp.set_ylim(max(amp_all_vals.min() - 0.5, 0), amp_all_vals.max() + 0.5)

            for name in PHASE_STAGE_ORDER:
                series = [v[sc_i] for v in history["phase"][name]]
                sc_phase_lines[name].set_data(np.arange(len(series)), series)
            ax_sc_phase.set_xlim(0, args.trend_length)

        # --- stats / control readout ---
        stats_text.set_text(
            f"port           : {args.port} @ {args.baud}\n"
            f"window         : {args.window:.3f} s\n"
            f"packets/window : {diag['n_packets']}\n"
            f"kept/dropped   : {diag['n_kept']} / {diag['n_dropped']}\n"
            f"subcarriers    : {target_len} (trim {args.trim_edges}/side)\n"
            f"outlier thresh : {args.outlier_thresh}\n"
            f"ema alpha      : {args.ema_alpha}\n"
            f"selected sc    : {sc_i}\n"
            f"mode           : {mode_str}\n"
        )

        return (tuple(amp_lines.values()) + tuple(phase_lines.values())
                + tuple(iq_scatters.values()) + (line_amp_act, line_phase_act)
                + tuple(sc_amp_lines.values()) + tuple(sc_phase_lines.values()))

    ani = animation.FuncAnimation(
        fig, update, interval=int(args.window * 1000), blit=False, cache_frame_data=False
    )

    try:
        plt.show()
    finally:
        reader.stop()


if __name__ == "__main__":
    main()