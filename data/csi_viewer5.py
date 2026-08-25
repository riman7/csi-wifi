"""
Wi-Fi CSI Viewer — multi-file overlay + live streaming + selectable preprocessing
----------------------------------------------------------------------------------
Streamlit app to visualize amplitude and phase vs. subcarrier index
for Wi-Fi Channel State Information (CSI) captured from ESP32 devices.

Run with:
    streamlit run csi_viewer.py

Expected CSV columns (extra columns are ignored):
    host_epoch, t_rel, esp_local_timestamp_us, seq, mac, rssi, noise_floor,
    rate, mcs, bandwidth, channel, secondary_channel, sig_len,
    num_subcarriers, amplitude_json, phase_json

`amplitude_json` and `phase_json` hold JSON/Python-literal array strings,
one value per subcarrier.

TWO VIEW MODES (pick from the sidebar)
---------------------------------------
- "Static files (load CSV)" — the original mode. Select MULTIPLE
  *_csi.csv files at once (directory multiselect or multi-file upload).
  Each file gets its own color so you can compare datasets on the same
  axes.
- "Live (serial / replay)" — NEW. Streams packets in real time either
  straight off a serial port (e.g. the ESP32's USB-UART, via pyserial)
  or by replaying an existing *_csi.csv file at a controllable rate (handy
  for testing/demoing the live view without hardware attached). The plot
  auto-refreshes on an interval using st.fragment(run_every=...), so the
  rest of the app doesn't have to keep re-running.

Both modes share the same preprocessing pipeline:
    1. Trim edge subcarriers      (drop N noisy subcarriers from each end)
    2. Phase unwrap               (per packet, across subcarriers)
    3. Phase detrend              (remove per-packet linear slope, the
                                    sampling-time-offset artifact — should
                                    normally follow unwrap, but can be
                                    toggled independently)
    4. Outlier packet rejection   (MAD-based robust z-score on each
                                    packet's phase deviation from the
                                    window median; drops glitched packets)
    5. Smoothing across packets   (EMA in sequence order — plain EMA for
                                    amplitude, circular/phasor EMA for
                                    phase so +-pi wraparound doesn't break it)
    6. Baseline / delta mode      (subtract the mean of the first K
                                    packets from every packet — amplitude
                                    is a plain difference, phase is a
                                    circular difference wrapped to [-pi, pi])

On top of that pipeline, there's an optional, separate Butterworth
band-pass filter (default 0.1-9 Hz) applied to amplitude across packets
(time) per subcarrier — useful for isolating periodic motion (breathing,
heartbeat, movement) from the raw amplitude. It's rendered as its own
chart and never modifies the two plots above it.
"""

import ast
import csv
import glob
import io
import json
import os
import threading
import time
from collections import deque

import numpy as np
import pandas as pd
import plotly.colors as pc
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

st.set_page_config(page_title="Wi-Fi CSI Viewer", layout="wide")

FILE_COLORS = pc.qualitative.Plotly + pc.qualitative.Set3 + pc.qualitative.Dark24

# pyserial is optional — only needed for the "Serial port" live source.
# The "Replay a CSV file" live source works without it.
try:
    import serial
    from serial.tools import list_ports

    HAS_PYSERIAL = True
except ImportError:
    HAS_PYSERIAL = False

# scipy is optional — only needed for the Butterworth bandpass filter plot.
try:
    from scipy.signal import butter, filtfilt

    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False

# st.fragment (partial reruns on a timer) needs a reasonably recent
# Streamlit (>=1.33). Fall back to a no-op decorator + manual refresh
# button on older versions so the app doesn't just crash.
HAS_FRAGMENT = hasattr(st, "fragment")


def fragment_decorator(**kwargs):
    if HAS_FRAGMENT:
        return st.fragment(**kwargs)

    def _identity(fn):
        return fn

    return _identity


# --------------------------------------------------------------------------
# Parsing helpers
# --------------------------------------------------------------------------

def parse_array(value):
    """Robustly parse a stringified list column (JSON or Python literal)."""
    if isinstance(value, (list, tuple, np.ndarray)):
        return list(value)
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return []
    text = str(value).strip()
    if not text:
        return []
    try:
        return json.loads(text)
    except (json.JSONDecodeError, TypeError):
        pass
    try:
        return ast.literal_eval(text)
    except (ValueError, SyntaxError):
        return []


@st.cache_data(show_spinner=False)
def load_csv(path_or_buffer, cache_key):
    """Load a CSI CSV and pre-parse amplitude/phase columns.

    `cache_key` (filename or file id) is only there so Streamlit's cache
    treats different uploaded files as distinct even if the underlying
    buffer objects look alike.
    """
    df = pd.read_csv(path_or_buffer)

    required = {"amplitude_json", "phase_json"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"CSV is missing required column(s): {', '.join(sorted(missing))}")

    df["amplitude_parsed"] = df["amplitude_json"].apply(parse_array)
    df["phase_parsed"] = df["phase_json"].apply(parse_array)

    if "num_subcarriers" not in df.columns:
        df["num_subcarriers"] = df["amplitude_parsed"].apply(len)

    if "seq" not in df.columns:
        df["seq"] = df.index

    return df


def find_csi_csvs(directory):
    if not directory or not os.path.isdir(directory):
        return []
    pattern = os.path.join(directory, "*_csi.csv")
    return sorted(glob.glob(pattern))


def stack_equal_length(list_of_arrays):
    """Stack a list of 1-D arrays into a 2-D array, keeping only rows that
    match the most common length (protects against a few malformed rows)."""
    arrays = [np.asarray(a, dtype=np.float64) for a in list_of_arrays if len(a) > 0]
    if not arrays:
        return np.empty((0, 0)), []
    lengths = [len(a) for a in arrays]
    target_len = max(set(lengths), key=lengths.count)
    keep_idx = [i for i, a in enumerate(arrays) if len(a) == target_len]
    stack = np.stack([arrays[i] for i in keep_idx])
    return stack, keep_idx


def estimate_sampling_rate(timestamps):
    """Estimate the packet sampling rate (Hz) from a 1-D array of
    (roughly) monotonically increasing timestamps in seconds. Uses the
    median inter-packet interval, which is robust to the occasional
    dropped or reordered packet. Returns None if it can't be estimated."""
    timestamps = np.asarray(timestamps, dtype=np.float64)
    timestamps = timestamps[~np.isnan(timestamps)]
    if len(timestamps) < 2:
        return None
    diffs = np.diff(np.sort(timestamps))
    diffs = diffs[diffs > 0]
    if len(diffs) == 0:
        return None
    median_dt = np.median(diffs)
    if median_dt <= 0:
        return None
    return 1.0 / median_dt


def guess_sampling_rate_from_df(df):
    """Try a handful of known timestamp columns (in order of preference)
    to auto-estimate the packet rate for a static file."""
    if "t_rel" in df.columns:
        fs = estimate_sampling_rate(df["t_rel"])
        if fs:
            return fs
    if "esp_local_timestamp_us" in df.columns:
        fs = estimate_sampling_rate(df["esp_local_timestamp_us"] / 1e6)
        if fs:
            return fs
    if "host_epoch" in df.columns:
        fs = estimate_sampling_rate(df["host_epoch"])
        if fs:
            return fs
    return None


# --------------------------------------------------------------------------
# Live streaming helpers
# --------------------------------------------------------------------------

def parse_csi_serial_line(line):
    """Parse one raw esp-csi 'CSI_DATA' line straight off the receiver's
    serial port into a row dict with amplitude_parsed/phase_parsed.

    This is the same format/parsing as csi_realtime_plot.py: the line is a
    CSV row whose last field is a bracketed, comma-separated array of int8
    values packed as (imaginary, real) pairs per subcarrier. Anything that
    isn't a CSI_DATA line (log noise, boot messages, etc.) returns None.
    """
    line = line.strip()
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
    return {"amplitude_parsed": amplitude.tolist(), "phase_parsed": phase.tolist(), "seq": None}


class CSIBufferedReader(threading.Thread):
    """Background thread: continuously reads CSI_DATA lines off the serial
    port and keeps the most recent `maxlen` parsed frames in a thread-safe
    deque, so the Streamlit live view can show packet-to-packet variation
    rather than just the single latest frame.

    Mirrors the SerialReader in csi_realtime_plot.py — same blocking
    readline() loop in a daemon thread, same "don't touch dtr/rts" caution
    (on most ESP32 dev boards those lines drive the auto-program EN/IO0
    circuit through an auto-reset circuit whose polarity varies by board;
    a wrong-direction pulse can strand the chip in the ROM bootloader), and
    the same optional --debug-style raw line logging.
    """

    def __init__(self, port, baud, maxlen=200, debug=False):
        super().__init__(daemon=True)
        self.ser = serial.Serial(port, baud, timeout=1)
        self.ser.reset_input_buffer()  # discard stale bytes buffered before we opened
        self.buffer = deque(maxlen=maxlen)
        self.debug_log = deque(maxlen=20)
        self.lock = threading.Lock()
        self.running = True
        self.debug = debug
        self.total_lines = 0
        self.matched_lines = 0
        self._seq_counter = 0

    def run(self):
        while self.running:
            try:
                raw_line = self.ser.readline().decode("utf-8", errors="ignore").strip()
            except serial.SerialException:
                break
            if not raw_line:
                continue
            self.total_lines += 1
            parsed = parse_csi_serial_line(raw_line)
            if parsed is not None:
                self.matched_lines += 1
                parsed["seq"] = self._seq_counter
                self._seq_counter += 1
                with self.lock:
                    self.buffer.append(parsed)
            if self.debug:
                tag = "OK  " if parsed is not None else "skip"
                with self.lock:
                    self.debug_log.append(f"[{tag}] {raw_line[:120]}")

    def get_buffer_snapshot(self):
        with self.lock:
            return list(self.buffer)

    def get_debug_log(self):
        with self.lock:
            return list(self.debug_log)

    def set_maxlen(self, maxlen):
        with self.lock:
            if maxlen != self.buffer.maxlen:
                self.buffer = deque(self.buffer, maxlen=maxlen)

    def stop(self):
        self.running = False
        try:
            self.ser.close()
        except Exception:
            pass


def buffer_to_stacks(buffer):
    """Convert the live packet buffer (list of row dicts) into amp/phase
    stacks, the same way the static loader does for a dataframe."""
    if not buffer:
        return np.empty((0, 0)), np.empty((0, 0)), []
    amp_stack, _ = stack_equal_length([r["amplitude_parsed"] for r in buffer])
    phase_stack, _ = stack_equal_length([r["phase_parsed"] for r in buffer])
    min_rows = min(amp_stack.shape[0], phase_stack.shape[0])
    amp_stack = amp_stack[:min_rows]
    phase_stack = phase_stack[:min_rows]
    seq_vals = [r.get("seq") for r in buffer][:min_rows]
    return amp_stack, phase_stack, seq_vals


# --------------------------------------------------------------------------
# Preprocessing steps (each independently toggleable)
# --------------------------------------------------------------------------

def unwrap_phase_rows(phase_stack):
    return np.unwrap(phase_stack, axis=1)


def detrend_phase_rows(phase_stack):
    """Remove each row's linear slope+intercept (per-packet sampling-time
    offset artifact). Operates row-wise, independent of whether unwrap
    was applied first."""
    n_cols = phase_stack.shape[1]
    x = np.arange(n_cols)
    out = np.empty_like(phase_stack)
    for i, row in enumerate(phase_stack):
        slope, intercept = np.polyfit(x, row, 1)
        out[i] = row - (slope * x + intercept)
    return out


def reject_outlier_packets(phase_stack, thresh=3.5):
    """Return a boolean keep-mask using a MAD-based robust z-score on each
    packet's mean absolute deviation from the elementwise median."""
    n_packets = phase_stack.shape[0]
    if n_packets < 5:
        return np.ones(n_packets, dtype=bool)
    median_vec = np.median(phase_stack, axis=0)
    deviations = np.mean(np.abs(phase_stack - median_vec), axis=1)
    med_dev = np.median(deviations)
    mad = np.median(np.abs(deviations - med_dev)) + 1e-9
    robust_z = 0.6745 * (deviations - med_dev) / mad
    keep = np.abs(robust_z) < thresh
    if keep.sum() == 0:
        return np.ones(n_packets, dtype=bool)
    return keep


def ema_smooth_amplitude_rows(amp_stack, alpha):
    """Causal EMA across packets (sequence order), plain arithmetic."""
    out = np.empty_like(amp_stack)
    state = None
    for i, row in enumerate(amp_stack):
        state = row if state is None else alpha * row + (1 - alpha) * state
        out[i] = state
    return out


def circular_ema_smooth_phase_rows(phase_stack, alpha):
    """Causal phasor EMA across packets so +-pi wraparound doesn't break
    the average."""
    out = np.empty_like(phase_stack)
    state = None
    for i, row in enumerate(phase_stack):
        current = np.exp(1j * row)
        state = current if state is None else alpha * current + (1 - alpha) * state
        out[i] = np.angle(state)
    return out


def baseline_delta_amplitude(amp_stack, n_baseline):
    n_baseline = min(n_baseline, amp_stack.shape[0])
    baseline = amp_stack[:n_baseline].mean(axis=0)
    return amp_stack - baseline


def baseline_delta_phase(phase_stack, n_baseline):
    n_baseline = min(n_baseline, phase_stack.shape[0])
    baseline_vec = np.angle(np.mean(np.exp(1j * phase_stack[:n_baseline]), axis=0))
    return np.angle(np.exp(1j * (phase_stack - baseline_vec)))


def trim_edges(stack, n_trim):
    n_cols = stack.shape[1]
    if n_trim <= 0 or n_cols - 2 * n_trim <= 1:
        return stack, np.arange(n_cols)
    sl = slice(n_trim, n_cols - n_trim)
    return stack[:, sl], np.arange(n_cols)[sl]


def apply_pipeline(amp_stack, phase_stack, seq_vals, opts):
    """Apply the enabled preprocessing steps, in a fixed sensible order,
    to one file's (or the live buffer's) packet stacks. Returns
    (amp_stack, phase_stack, seq_vals, x_idx)."""

    if amp_stack.size == 0:
        return amp_stack, phase_stack, seq_vals, np.array([])

    if opts["unwrap"]:
        phase_stack = unwrap_phase_rows(phase_stack)

    if opts["detrend"]:
        phase_stack = detrend_phase_rows(phase_stack)

    if opts["outlier_reject"]:
        keep = reject_outlier_packets(phase_stack, thresh=opts["outlier_thresh"])
        amp_stack = amp_stack[keep]
        phase_stack = phase_stack[keep]
        seq_vals = [s for s, k in zip(seq_vals, keep) if k]

    if opts["smoothing"] and amp_stack.shape[0] > 0:
        amp_stack = ema_smooth_amplitude_rows(amp_stack, opts["ema_alpha"])
        phase_stack = circular_ema_smooth_phase_rows(phase_stack, opts["ema_alpha"])

    if opts["baseline_delta"] and amp_stack.shape[0] > 0:
        amp_stack = baseline_delta_amplitude(amp_stack, opts["n_baseline"])
        phase_stack = baseline_delta_phase(phase_stack, opts["n_baseline"])

    x_idx = np.arange(amp_stack.shape[1]) if amp_stack.size else np.array([])
    if opts["trim_edges"] and amp_stack.size:
        amp_stack, x_idx = trim_edges(amp_stack, opts["trim_n"])
        phase_stack, _ = trim_edges(phase_stack, opts["trim_n"])

    return amp_stack, phase_stack, seq_vals, x_idx


# --------------------------------------------------------------------------
# Butterworth band-pass filter (separate, optional plot — amplitude only)
# --------------------------------------------------------------------------

def bandpass_filter_stack(stack, fs, lowcut=0.1, highcut=9.0, order=4):
    """Zero-phase Butterworth band-pass filter applied along the packet
    (time) axis, independently for every subcarrier column. Typical use:
    isolating breathing/heartbeat/movement-band motion in CSI amplitude.

    Requires fs > 2*highcut (Nyquist) and enough packets for filtfilt's
    internal padding (roughly 3x the filter's effective length). Raises
    ValueError with a human-readable reason instead of letting scipy throw
    an opaque exception, so the caller can surface it in the UI.
    """
    if not HAS_SCIPY:
        raise ValueError("scipy isn't installed — run `pip install scipy`.")

    n_packets = stack.shape[0]
    if fs is None or fs <= 0:
        raise ValueError("Unknown/invalid sampling rate — can't design the filter.")
    nyquist = fs / 2.0
    if highcut >= nyquist:
        raise ValueError(
            f"High cutoff ({highcut:.2f} Hz) must be below the Nyquist frequency "
            f"({nyquist:.2f} Hz for fs={fs:.2f} Hz). Increase the sampling rate or "
            f"lower the cutoff."
        )
    if lowcut <= 0 or lowcut >= highcut:
        raise ValueError("Low cutoff must be > 0 and less than the high cutoff.")

    b, a = butter(order, [lowcut / nyquist, highcut / nyquist], btype="band")

    min_len = 3 * max(len(a), len(b))
    if n_packets <= min_len:
        raise ValueError(
            f"Not enough packets ({n_packets}) for a stable order-{order} filter "
            f"(need more than {min_len}). Lower the filter order, display more "
            f"packets, or widen the buffer."
        )

    return filtfilt(b, a, stack, axis=0)


def combine_subcarriers(stack, mode, subcarrier_idx=0):
    """Collapse a (packets x subcarriers) stack into a single 1-D signal
    across packets — the FFT below needs one time series, not a 2-D grid.
    'mean' averages every subcarrier together each packet (recommended:
    cancels out subcarrier-specific noise). 'single' picks one column.
    `subcarrier_idx` is a *position* in the stack's columns (i.e. after
    any edge-trim), not necessarily the raw physical subcarrier number."""
    if stack.size == 0:
        return np.array([])
    if mode == "single":
        idx = int(np.clip(subcarrier_idx, 0, stack.shape[1] - 1))
        return stack[:, idx]
    return stack.mean(axis=1)


def compute_spectrum(signal_1d, fs):
    """Magnitude spectrum of a real 1-D time-domain signal: de-mean (drop
    DC offset), apply a Hann window (reduces spectral leakage from the
    signal not being perfectly periodic in the window), then rfft.
    Returns (freqs, magnitude) with magnitude scaled so a pure sinusoid of
    amplitude A shows up at height ~A. Returns empty arrays if there's too
    little data or no valid sampling rate to work with."""
    n = len(signal_1d)
    if n < 4 or fs is None or fs <= 0:
        return np.array([]), np.array([])
    x = np.asarray(signal_1d, dtype=np.float64)
    x = x - x.mean()
    window = np.hanning(n)
    coherent_gain = window.mean()
    if coherent_gain <= 0:
        return np.array([]), np.array([])
    spectrum = np.fft.rfft(x * window)
    freqs = np.fft.rfftfreq(n, d=1.0 / fs)
    magnitude = np.abs(spectrum) / (n * coherent_gain) * 2.0
    if len(magnitude) > 0:
        magnitude[0] /= 2.0  # DC bin shouldn't get the x2 correction the AC bins get
    return freqs, magnitude


# --------------------------------------------------------------------------
# Shared sidebar controls (used by both Static and Live modes)
# --------------------------------------------------------------------------

def preprocessing_sidebar():
    st.sidebar.header("Preprocessing (select/deselect any combination)")

    opts = {}
    opts["trim_edges"] = st.sidebar.checkbox("Trim edge subcarriers", value=False)
    opts["trim_n"] = st.sidebar.number_input(
        "  Subcarriers to trim from each end", min_value=0, max_value=32, value=2, step=1,
        disabled=not opts["trim_edges"],
    )

    opts["unwrap"] = st.sidebar.checkbox("Phase unwrap (per packet)", value=False)
    opts["detrend"] = st.sidebar.checkbox("Phase detrend (remove per-packet linear slope)", value=False)

    opts["outlier_reject"] = st.sidebar.checkbox("Reject outlier packets (MAD-based)", value=False)
    opts["outlier_thresh"] = st.sidebar.slider(
        "  Outlier robust z-score threshold", min_value=1.0, max_value=6.0, value=3.5, step=0.5,
        disabled=not opts["outlier_reject"],
    )

    opts["smoothing"] = st.sidebar.checkbox("Smooth across packets (EMA)", value=False)
    opts["ema_alpha"] = st.sidebar.slider(
        "  EMA alpha (higher = less smoothing)", min_value=0.05, max_value=1.0, value=0.3, step=0.05,
        disabled=not opts["smoothing"],
    )

    opts["baseline_delta"] = st.sidebar.checkbox("Baseline / delta mode", value=False)
    opts["n_baseline"] = st.sidebar.number_input(
        "  Packets to average for baseline", min_value=1, max_value=200, value=10, step=1,
        disabled=not opts["baseline_delta"],
    )

    st.sidebar.caption(
        "Order applied: unwrap → detrend → outlier rejection → EMA smoothing → "
        "baseline delta → trim (trim is applied last so the axis always matches "
        "what's actually plotted)."
    )
    return opts


def line_display_controls():
    show_individual_lines = st.sidebar.checkbox(
        "Show individual packet lines", value=True,
        help="Turn off to skip drawing the faint per-packet traces (often hundreds/thousands "
             "of lines) and render only the bold mean line. Much lighter on the browser/CPU — "
             "especially useful in Live mode where this redraws every refresh.",
    )
    line_opacity = st.sidebar.slider(
        "Per-packet line opacity", min_value=0.02, max_value=1.0, value=0.15, step=0.02,
        disabled=not show_individual_lines,
    )
    show_file_mean = st.sidebar.checkbox("Overlay bold mean line", value=True)
    if not show_individual_lines and not show_file_mean:
        st.sidebar.warning("Both line types are off — nothing will be plotted. Enable at least one.")
    return show_individual_lines, line_opacity, show_file_mean


def polar_display_controls():
    """Sidebar controls for the circular (polar) phase plot — amplitude
    (radius) vs. phase (angle), one point per packet × subcarrier. Reuses
    whatever preprocessing is enabled above (unwrap, detrend, outlier
    rejection, smoothing, baseline delta, trim), since it's drawn from the
    same processed stacks as the amplitude/phase-vs-subcarrier plot."""
    st.sidebar.header("3. Circular (polar) phase plot")
    show_polar = st.sidebar.checkbox(
        "Show phase polar plot", value=False,
        help="Plots every (packet × subcarrier) sample at (phase angle, amplitude "
             "radius) on a polar axis — the classic 'phase of raw CSI' constellation "
             "view. Uses the same preprocessing pipeline as the plot(s) above.",
    )
    radial_choice = st.sidebar.radio(
        "  Radial axis units", ["Amplitude (dB)", "Amplitude (linear)"],
        index=0, disabled=not show_polar,
    )
    max_points = st.sidebar.slider(
        "  Max points per series", min_value=200, max_value=10000, value=3000, step=200,
        disabled=not show_polar,
        help="Each packet contributes one point per subcarrier, so this can get large "
             "fast. A series with more points than this is randomly subsampled.",
    )
    marker_opacity = st.sidebar.slider(
        "  Marker opacity", min_value=0.05, max_value=1.0, value=0.5, step=0.05,
        disabled=not show_polar,
    )
    marker_size = st.sidebar.slider(
        "  Marker size", min_value=2, max_value=12, value=4, step=1,
        disabled=not show_polar,
    )
    return {
        "show_polar": show_polar,
        "radial_units": "dB" if radial_choice == "Amplitude (dB)" else "linear",
        "max_points": max_points,
        "marker_opacity": marker_opacity,
        "marker_size": marker_size,
    }


def bandpass_sidebar(default_fs=None, key_prefix=""):
    """Sidebar controls for the separate frequency-spectrum plot (raw vs.
    Butterworth band-pass-filtered amplitude, magnitude against a
    frequency axis in Hz). `default_fs` is an auto-detected sampling rate
    (Hz) if one could be estimated from the data's timestamps (static mode
    only — Live mode has no wall-clock timestamps, so it always needs a
    manual value). `key_prefix` keeps widget keys unique between the
    static and live sections so Streamlit doesn't collide them."""
    st.sidebar.header("4. Frequency spectrum (Butterworth bandpass)")

    if not HAS_SCIPY:
        st.sidebar.error("scipy isn't installed. Run `pip install scipy` to use this feature.")
        return {"enabled": False}

    opts = {}
    opts["enabled"] = st.sidebar.checkbox(
        "Show frequency-domain plot", value=False,
        key=f"{key_prefix}bp_enabled",
        help="Averages (or picks one) subcarrier's amplitude into a single signal across "
             "packets, then FFTs it — both before and after a zero-phase Butterworth "
             "band-pass filter — so you can see periodic motion like breathing or "
             "heartbeat as a peak inside the shaded pass-band. Its own separate chart "
             "with a frequency (Hz) x-axis; doesn't change the plots above.",
    )

    can_auto = default_fs is not None
    opts["use_auto_fs"] = st.sidebar.checkbox(
        f"  Auto-detected sampling rate: {default_fs:.2f} Hz" if can_auto
        else "  Auto-detect sampling rate (unavailable — enter manually below)",
        value=can_auto, disabled=not opts["enabled"] or not can_auto,
        key=f"{key_prefix}bp_use_auto_fs",
    )
    opts["manual_fs"] = st.sidebar.number_input(
        "  Sampling rate (Hz)", min_value=0.5, max_value=2000.0,
        value=float(default_fs) if can_auto else 100.0, step=1.0,
        disabled=not opts["enabled"] or opts["use_auto_fs"],
        key=f"{key_prefix}bp_manual_fs",
    )
    opts["fs"] = default_fs if (opts["use_auto_fs"] and can_auto) else opts["manual_fs"]

    col_lo, col_hi = st.sidebar.columns(2)
    opts["lowcut"] = col_lo.number_input(
        "  Low (Hz)", min_value=0.01, max_value=50.0, value=0.1, step=0.05,
        disabled=not opts["enabled"], format="%.2f", key=f"{key_prefix}bp_lowcut",
    )
    opts["highcut"] = col_hi.number_input(
        "  High (Hz)", min_value=0.1, max_value=200.0, value=9.0, step=0.5,
        disabled=not opts["enabled"], format="%.2f", key=f"{key_prefix}bp_highcut",
    )
    opts["order"] = st.sidebar.slider(
        "  Filter order", min_value=1, max_value=8, value=4, step=1,
        disabled=not opts["enabled"], key=f"{key_prefix}bp_order",
    )

    combine_choice = st.sidebar.radio(
        "  Combine subcarriers by", ["Mean amplitude (recommended)", "Single subcarrier"],
        index=0, disabled=not opts["enabled"], key=f"{key_prefix}bp_combine",
        help="The FFT needs one 1-D signal across packets. Averaging across subcarriers "
             "cancels out subcarrier-specific noise and is the usual choice; a single "
             "subcarrier can help if you already know which one carries the strongest "
             "signal.",
    )
    opts["combine_mode"] = "single" if combine_choice == "Single subcarrier" else "mean"
    opts["subcarrier_idx"] = st.sidebar.number_input(
        "    Subcarrier index (position after any trim, not raw subcarrier #)",
        min_value=0, max_value=255, value=0, step=1,
        disabled=not opts["enabled"] or opts["combine_mode"] != "single",
        key=f"{key_prefix}bp_subcarrier_idx",
    )

    opts["show_raw_overlay"] = st.sidebar.checkbox(
        "  Overlay raw (pre-filter) spectrum", value=True,
        disabled=not opts["enabled"], key=f"{key_prefix}bp_show_raw",
    )
    opts["y_log"] = st.sidebar.checkbox(
        "  Log scale (dB) for magnitude", value=False,
        disabled=not opts["enabled"], key=f"{key_prefix}bp_ylog",
    )
    opts["max_freq_display"] = st.sidebar.slider(
        "  Max frequency to show (Hz)", min_value=1.0, max_value=100.0, value=15.0, step=1.0,
        disabled=not opts["enabled"], key=f"{key_prefix}bp_maxfreq",
    )

    st.sidebar.caption(
        "Signal is de-meaned and Hann-windowed before the FFT. The shaded band on the "
        "chart marks the Butterworth pass-band. Runs on top of whatever pipeline/packet "
        "selection you've set above — its own chart, doesn't alter the plots above it."
    )
    return opts


def build_figure(processed, file_colors, show_individual_lines, line_opacity, show_file_mean, opts):
    """Build the shared amplitude/phase subplot figure from a
    {name: (amp_stack, phase_stack, seq_vals, x_idx)} dict. Used by both
    the static multi-file view and the live streaming view."""

    fig = make_subplots(
        rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.08,
        subplot_titles=("Amplitude vs. Subcarrier Index", "Phase vs. Subcarrier Index"),
    )

    any_plotted = False
    for name, (amp_stack, phase_stack, seq_vals, x_idx) in processed.items():
        if amp_stack.size == 0:
            continue
        any_plotted = True
        color = file_colors[name]
        r, g, b = pc.hex_to_rgb(color) if color.startswith("#") else (31, 119, 180)

        if show_individual_lines:
            for i in range(amp_stack.shape[0]):
                fig.add_trace(
                    go.Scatter(
                        x=x_idx, y=amp_stack[i], mode="lines",
                        line=dict(color=f"rgba({r},{g},{b},{line_opacity})", width=1),
                        legendgroup=name, showlegend=False, hoverinfo="skip",
                    ),
                    row=1, col=1,
                )
                fig.add_trace(
                    go.Scatter(
                        x=x_idx, y=phase_stack[i], mode="lines",
                        line=dict(color=f"rgba({r},{g},{b},{line_opacity})", width=1),
                        legendgroup=name, showlegend=False, hoverinfo="skip",
                    ),
                    row=2, col=1,
                )

        if show_file_mean:
            fig.add_trace(
                go.Scatter(
                    x=x_idx, y=amp_stack.mean(axis=0), mode="lines",
                    line=dict(color=color, width=3), name=f"{name} (mean)", legendgroup=name,
                ),
                row=1, col=1,
            )
            mean_phase = np.angle(np.mean(np.exp(1j * phase_stack), axis=0))
            fig.add_trace(
                go.Scatter(
                    x=x_idx, y=mean_phase, mode="lines",
                    line=dict(color=color, width=3), name=f"{name} (mean)", legendgroup=name,
                    showlegend=False,
                ),
                row=2, col=1,
            )
        elif not show_individual_lines:
            # neither individual lines nor mean line: still give each
            # series one legend entry so the legend isn't empty/misleading
            fig.add_trace(
                go.Scatter(x=[None], y=[None], mode="lines", line=dict(color=color, width=3), name=name),
                row=1, col=1,
            )
        elif show_individual_lines and not show_file_mean:
            # individual lines are on but have showlegend=False; give one legend entry per series
            fig.add_trace(
                go.Scatter(x=[None], y=[None], mode="lines", line=dict(color=color, width=3), name=name),
                row=1, col=1,
            )

    fig.update_xaxes(title_text="Subcarrier Index", row=2, col=1)
    fig.update_yaxes(title_text="Amplitude" + (" (Δ from baseline)" if opts["baseline_delta"] else ""), row=1, col=1)
    fig.update_yaxes(title_text="Phase (rad)" + (" (Δ from baseline)" if opts["baseline_delta"] else ""), row=2, col=1)
    fig.update_layout(height=850, hovermode="closest", template="plotly_white", margin=dict(t=60, b=40),
                       legend=dict(title="Series"))

    return fig, any_plotted


def build_spectrum_figure(spectra, file_colors, bp_opts):
    """Frequency-domain companion plot: magnitude vs. frequency (Hz),
    one 'filtered' trace (bold) and optionally one 'raw' pre-filter
    trace (thin/dotted) per series, with the Butterworth pass-band
    shaded so the effect of the filter is visible directly. `spectra` is
    {name: {"raw": (freqs, mag) or None, "filtered": (freqs, mag) or None}}."""

    fig = go.Figure()
    any_plotted = False

    for name, series in spectra.items():
        color = file_colors[name]

        filt = series.get("filtered")
        if filt is not None and len(filt[0]) > 0:
            any_plotted = True
            freqs, mag = filt
            y = 20 * np.log10(np.maximum(mag, 1e-9)) if bp_opts["y_log"] else mag
            fig.add_trace(go.Scatter(
                x=freqs, y=y, mode="lines",
                line=dict(color=color, width=2.5), name=f"{name} (filtered)",
            ))

        raw = series.get("raw")
        if bp_opts["show_raw_overlay"] and raw is not None and len(raw[0]) > 0:
            any_plotted = True
            freqs, mag = raw
            y = 20 * np.log10(np.maximum(mag, 1e-9)) if bp_opts["y_log"] else mag
            fig.add_trace(go.Scatter(
                x=freqs, y=y, mode="lines",
                line=dict(color=color, width=1, dash="dot"), name=f"{name} (raw)", opacity=0.6,
            ))

    fig.update_xaxes(title_text="Frequency (Hz)", range=[0, bp_opts["max_freq_display"]])
    fig.update_yaxes(title_text="Magnitude (dB)" if bp_opts["y_log"] else "Magnitude")
    fig.update_layout(
        height=450, hovermode="closest", template="plotly_white", margin=dict(t=60, b=40),
        legend=dict(title="Series"),
        title=(
            f"Amplitude spectrum — pass-band {bp_opts['lowcut']:.2f}-{bp_opts['highcut']:.2f} Hz shaded "
            f"(fs={bp_opts['fs']:.2f} Hz, order {bp_opts['order']})"
        ),
        shapes=[dict(
            type="rect", xref="x", yref="paper",
            x0=bp_opts["lowcut"], x1=min(bp_opts["highcut"], bp_opts["max_freq_display"]),
            y0=0, y1=1, fillcolor="LightGreen", opacity=0.15, line_width=0,
        )],
    )
    return fig, any_plotted


# --------------------------------------------------------------------------
# Circular (polar) phase-plot helpers
# --------------------------------------------------------------------------

def amplitude_to_db(amp_stack, eps=1e-6):
    """Convert linear amplitude to dB (20*log10), floored at `eps` so
    zero/negative values (e.g. after baseline-delta subtraction) don't
    produce -inf/NaN."""
    return 20.0 * np.log10(np.maximum(np.abs(amp_stack), eps))


def _subsample_points(r, theta, max_points, rng=None):
    if len(r) <= max_points:
        return r, theta
    rng = rng if rng is not None else np.random.default_rng()
    idx = rng.choice(len(r), size=max_points, replace=False)
    return r[idx], theta[idx]


def build_polar_figure(processed, file_colors, radial_units="dB", marker_opacity=0.5,
                        marker_size=4, max_points_per_series=3000):
    """Polar scatter of every (packet, subcarrier) sample at (phase angle
    in degrees, amplitude radius) — one color per series, matching
    `file_colors` so it lines up with the subcarrier-index plot above.
    This is the classic 'phase of raw CSI' constellation-style view.
    Reuses the already-preprocessed stacks in `processed`, so every toggle
    in the preprocessing pipeline (unwrap, detrend, outlier rejection, EMA
    smoothing, baseline delta, trim edges) applies here too."""

    fig = go.Figure()
    any_plotted = False
    rng = np.random.default_rng()

    for name, (amp_stack, phase_stack, seq_vals, x_idx) in processed.items():
        if amp_stack.size == 0:
            continue
        any_plotted = True
        color = file_colors[name]

        r_vals = amplitude_to_db(amp_stack) if radial_units == "dB" else amp_stack
        theta_vals = np.degrees(phase_stack)

        r_flat, theta_flat = _subsample_points(
            r_vals.flatten(), theta_vals.flatten(), max_points_per_series, rng
        )

        fig.add_trace(go.Scatterpolar(
            r=r_flat, theta=theta_flat, mode="markers",
            marker=dict(color=color, size=marker_size, opacity=marker_opacity),
            name=name,
        ))

    radial_title = "Amplitude (dB)" if radial_units == "dB" else "Amplitude"
    fig.update_layout(
        polar=dict(
            radialaxis=dict(title=radial_title, showline=True),
            angularaxis=dict(direction="counterclockwise", rotation=0, thetaunit="degrees"),
        ),
        height=650, template="plotly_white",
        title="Phase vs. Amplitude (polar) — one point per packet × subcarrier",
        legend=dict(title="Series"),
    )
    return fig, any_plotted


# --------------------------------------------------------------------------
# Live-mode figure: fixed trace slots, updated in place (no flicker)
# --------------------------------------------------------------------------

def get_or_build_live_figure(max_lines, show_individual_lines, show_file_mean):
    """Get the cached live-plot Figure, creating it only if the *shape* of
    the plot (number of trace slots) needs to change.

    The flicker you get from calling build_figure() fresh every refresh is
    caused by the trace count/identity changing each time -- the browser
    has to fully unmount and remount the chart instead of just patching
    its data. Here we pre-allocate a fixed number of individual-packet-line
    slots (max_lines of them) plus two mean-line slots, and every refresh
    just overwrites their x/y arrays in place via fig.data[i].x = ... /
    fig.data[i].y = ... . Same trace count + same trace identity each time
    means Plotly does an in-place data update instead of a full redraw.
    Unused line slots (when the buffer has fewer packets than max_lines)
    are simply set to empty arrays rather than removed.
    """
    layout_key = (max_lines, show_individual_lines, show_file_mean)
    cached = st.session_state.get("csi_live_fig_cache")
    if cached is not None and cached["layout_key"] == layout_key:
        c = cached
        return c["fig"], c["amp_idx"], c["phase_idx"], c["amp_mean_idx"], c["phase_mean_idx"]

    fig = make_subplots(
        rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.08,
        subplot_titles=("Amplitude vs. Subcarrier Index", "Phase vs. Subcarrier Index"),
    )
    color = FILE_COLORS[0]
    r, g, b = pc.hex_to_rgb(color) if color.startswith("#") else (31, 119, 180)

    amp_idx, phase_idx = [], []
    if show_individual_lines:
        for _ in range(max_lines):
            fig.add_trace(go.Scatter(
                x=[], y=[], mode="lines",
                line=dict(color=f"rgba({r},{g},{b},0.15)", width=1),
                showlegend=False, hoverinfo="skip",
            ), row=1, col=1)
            amp_idx.append(len(fig.data) - 1)
            fig.add_trace(go.Scatter(
                x=[], y=[], mode="lines",
                line=dict(color=f"rgba({r},{g},{b},0.15)", width=1),
                showlegend=False, hoverinfo="skip",
            ), row=2, col=1)
            phase_idx.append(len(fig.data) - 1)

    amp_mean_idx = phase_mean_idx = None
    if show_file_mean:
        fig.add_trace(go.Scatter(x=[], y=[], mode="lines", line=dict(color=color, width=3),
                                  name="Live (mean)"), row=1, col=1)
        amp_mean_idx = len(fig.data) - 1
        fig.add_trace(go.Scatter(x=[], y=[], mode="lines", line=dict(color=color, width=3),
                                  name="Live (mean)", showlegend=False), row=2, col=1)
        phase_mean_idx = len(fig.data) - 1

    fig.update_xaxes(title_text="Subcarrier Index", row=2, col=1)
    fig.update_yaxes(title_text="Amplitude", row=1, col=1)
    fig.update_yaxes(title_text="Phase (rad)", row=2, col=1)
    fig.update_layout(
        height=850, hovermode="closest", template="plotly_white", margin=dict(t=60, b=40),
        legend=dict(title="Series"),
        uirevision="csi-live",  # keep the user's zoom/pan across in-place data updates
    )

    st.session_state["csi_live_fig_cache"] = {
        "layout_key": layout_key, "fig": fig,
        "amp_idx": amp_idx, "phase_idx": phase_idx,
        "amp_mean_idx": amp_mean_idx, "phase_mean_idx": phase_mean_idx,
    }
    return fig, amp_idx, phase_idx, amp_mean_idx, phase_mean_idx


def update_live_figure_data(fig, amp_idx, phase_idx, amp_mean_idx, phase_mean_idx,
                             amp_stack, phase_stack, x_idx, opts, line_opacity=0.15):
    """Overwrite the pre-allocated traces' data in place (see
    get_or_build_live_figure) rather than rebuilding the figure."""
    n_rows = amp_stack.shape[0]
    color = FILE_COLORS[0]
    r, g, b = pc.hex_to_rgb(color) if color.startswith("#") else (31, 119, 180)
    line_color = f"rgba({r},{g},{b},{line_opacity})"

    for slot, idx in enumerate(amp_idx):
        if slot < n_rows:
            fig.data[idx].x = x_idx
            fig.data[idx].y = amp_stack[slot]
        else:
            fig.data[idx].x = []
            fig.data[idx].y = []
        fig.data[idx].line.color = line_color  # cheap style-only update, no remount
    for slot, idx in enumerate(phase_idx):
        if slot < n_rows:
            fig.data[idx].x = x_idx
            fig.data[idx].y = phase_stack[slot]
        else:
            fig.data[idx].x = []
            fig.data[idx].y = []
        fig.data[idx].line.color = line_color

    if amp_mean_idx is not None and n_rows > 0:
        fig.data[amp_mean_idx].x = x_idx
        fig.data[amp_mean_idx].y = amp_stack.mean(axis=0)
        mean_phase = np.angle(np.mean(np.exp(1j * phase_stack), axis=0))
        fig.data[phase_mean_idx].x = x_idx
        fig.data[phase_mean_idx].y = mean_phase

    fig.update_yaxes(title_text="Amplitude" + (" (Δ from baseline)" if opts["baseline_delta"] else ""), row=1, col=1)
    fig.update_yaxes(title_text="Phase (rad)" + (" (Δ from baseline)" if opts["baseline_delta"] else ""), row=2, col=1)
    return fig


def get_or_build_live_polar_figure(radial_units):
    """Same in-place-update trick as get_or_build_live_figure: keep one
    fixed Scatterpolar trace and only overwrite its r/theta/marker data on
    each refresh, so the chart patches instead of flickering. Only rebuilt
    when the radial units change (that's the only thing that changes the
    axis title/layout)."""
    layout_key = radial_units
    cached = st.session_state.get("csi_live_polar_fig_cache")
    if cached is not None and cached["layout_key"] == layout_key:
        return cached["fig"]

    color = FILE_COLORS[0]
    fig = go.Figure()
    fig.add_trace(go.Scatterpolar(
        r=[], theta=[], mode="markers",
        marker=dict(color=color, size=4, opacity=0.5),
        name="Live",
    ))
    radial_title = "Amplitude (dB)" if radial_units == "dB" else "Amplitude"
    fig.update_layout(
        polar=dict(
            radialaxis=dict(title=radial_title, showline=True),
            angularaxis=dict(direction="counterclockwise", rotation=0, thetaunit="degrees"),
        ),
        height=650, template="plotly_white",
        title="Phase vs. Amplitude (polar) — live",
        uirevision="csi-live-polar",  # keep zoom/pan across in-place data updates
    )

    st.session_state["csi_live_polar_fig_cache"] = {"layout_key": layout_key, "fig": fig}
    return fig


def update_live_polar_figure_data(fig, amp_stack, phase_stack, radial_units="dB",
                                   marker_opacity=0.5, marker_size=4, max_points=3000):
    r_vals = amplitude_to_db(amp_stack) if radial_units == "dB" else amp_stack
    theta_vals = np.degrees(phase_stack)
    r_flat, theta_flat = _subsample_points(r_vals.flatten(), theta_vals.flatten(), max_points)

    fig.data[0].r = r_flat
    fig.data[0].theta = theta_flat
    fig.data[0].marker.opacity = marker_opacity
    fig.data[0].marker.size = marker_size
    return fig


def get_or_build_live_spectrum_figure():
    """In-place-update fixed-trace figure for the live frequency-spectrum
    plot (two fixed traces: filtered + raw), same pattern as
    get_or_build_live_figure/polar — avoids flicker on every fragment
    refresh. Returns (fig, raw_trace_idx, filtered_trace_idx)."""
    cached = st.session_state.get("csi_live_spectrum_fig_cache")
    if cached is not None:
        return cached["fig"], cached["raw_idx"], cached["filt_idx"]

    color = FILE_COLORS[0]
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=[], y=[], mode="lines",
        line=dict(color=color, width=2.5), name="Live (filtered)",
    ))
    filt_idx = 0
    fig.add_trace(go.Scatter(
        x=[], y=[], mode="lines",
        line=dict(color=color, width=1, dash="dot"), name="Live (raw)", opacity=0.6,
    ))
    raw_idx = 1
    fig.update_xaxes(title_text="Frequency (Hz)")
    fig.update_yaxes(title_text="Magnitude")
    fig.update_layout(
        height=450, hovermode="closest", template="plotly_white", margin=dict(t=60, b=40),
        uirevision="csi-live-spectrum",
    )
    st.session_state["csi_live_spectrum_fig_cache"] = {"fig": fig, "raw_idx": raw_idx, "filt_idx": filt_idx}
    return fig, raw_idx, filt_idx


def update_live_spectrum_figure_data(fig, raw_idx, filt_idx, raw_spec, filt_spec, bp_opts):
    if filt_spec is not None and len(filt_spec[0]) > 0:
        freqs, mag = filt_spec
        y = 20 * np.log10(np.maximum(mag, 1e-9)) if bp_opts["y_log"] else mag
        fig.data[filt_idx].x = freqs
        fig.data[filt_idx].y = y
    else:
        fig.data[filt_idx].x = []
        fig.data[filt_idx].y = []

    if bp_opts["show_raw_overlay"] and raw_spec is not None and len(raw_spec[0]) > 0:
        freqs, mag = raw_spec
        y = 20 * np.log10(np.maximum(mag, 1e-9)) if bp_opts["y_log"] else mag
        fig.data[raw_idx].x = freqs
        fig.data[raw_idx].y = y
    else:
        fig.data[raw_idx].x = []
        fig.data[raw_idx].y = []

    fig.update_xaxes(range=[0, bp_opts["max_freq_display"]])
    fig.update_yaxes(title_text="Magnitude (dB)" if bp_opts["y_log"] else "Magnitude")
    fig.update_layout(
        title=(
            f"Amplitude spectrum — pass-band {bp_opts['lowcut']:.2f}-{bp_opts['highcut']:.2f} Hz shaded "
            f"(fs={bp_opts['fs']:.2f} Hz, order {bp_opts['order']})"
        ),
        shapes=[dict(
            type="rect", xref="x", yref="paper",
            x0=bp_opts["lowcut"], x1=min(bp_opts["highcut"], bp_opts["max_freq_display"]),
            y0=0, y1=1, fillcolor="LightGreen", opacity=0.15, line_width=0,
        )],
    )
    return fig


# --------------------------------------------------------------------------
# Mode selector
# --------------------------------------------------------------------------

st.sidebar.header("View mode")
mode = st.sidebar.radio(
    "How do you want to look at CSI data?",
    ["Static files (load CSV)", "Live (serial / replay)"],
    index=0,
)
st.sidebar.divider()

# ============================================================================
# STATIC MODE — original multi-file overlay behaviour
# ============================================================================
if mode == "Static files (load CSV)":

    st.sidebar.header("1. Select CSI file(s)")

    source_mode = st.sidebar.radio(
        "File source",
        ["Pick from a directory", "Upload files"],
        index=0,
    )

    loaded_files = {}  # name -> dataframe

    if source_mode == "Pick from a directory":
        directory = st.sidebar.text_input("Directory to search", value=os.getcwd())
        csv_files = find_csi_csvs(directory)

        if not csv_files:
            st.sidebar.warning("No '*_csi.csv' files found in that directory.")
        else:
            selected_paths = st.sidebar.multiselect(
                "Select one or more *_csi.csv files",
                csv_files,
                default=csv_files[:1],
                format_func=os.path.basename,
            )
            for path in selected_paths:
                try:
                    loaded_files[os.path.basename(path)] = load_csv(path, path)
                except Exception as exc:
                    st.sidebar.error(f"Failed to load {os.path.basename(path)}: {exc}")

    else:
        uploaded = st.sidebar.file_uploader(
            "Upload one or more *_csi.csv files", type=["csv"], accept_multiple_files=True
        )
        for f in uploaded or []:
            try:
                loaded_files[f.name] = load_csv(f, f.name)
            except Exception as exc:
                st.sidebar.error(f"Failed to load {f.name}: {exc}")

    st.title("📡 Wi-Fi CSI Viewer")
    st.caption("Amplitude & Phase vs. Subcarrier Index — multi-file overlay with selectable preprocessing")

    if not loaded_files:
        st.info("Select or upload one or more `*_csi.csv` files from the sidebar to begin.")
        st.stop()

    st.success(f"Loaded {len(loaded_files)} file(s): " + ", ".join(loaded_files.keys()))

    with st.expander("Preview raw data", expanded=False):
        for name, df in loaded_files.items():
            st.markdown(f"**{name}** — {len(df):,} packets")
            st.dataframe(df.head(5), use_container_width=True)

    st.sidebar.header("2. Display controls")

    filter_mode = st.sidebar.radio("Limit packets by", ["First N packets", "Sequence range"], index=0)

    max_len = max(len(df) for df in loaded_files.values())
    if filter_mode == "First N packets":
        n_display = st.sidebar.slider(
            "Packets per file to display", min_value=1, max_value=max_len,
            value=min(100, max_len),
            help="Applied to each selected file independently. Keeps the plot responsive on large files.",
        )
    else:
        seq_lo = min(int(df["seq"].min()) for df in loaded_files.values())
        seq_hi = max(int(df["seq"].max()) for df in loaded_files.values())
        seq_range = st.sidebar.slider("Sequence number range", min_value=seq_lo, max_value=seq_hi,
                                       value=(seq_lo, min(seq_lo + 100, seq_hi)))

    show_individual_lines, line_opacity, show_file_mean = line_display_controls()

    opts = preprocessing_sidebar()

    polar_opts = polar_display_controls()

    default_fs_guess = None
    for _df in loaded_files.values():
        default_fs_guess = guess_sampling_rate_from_df(_df)
        if default_fs_guess:
            break
    bp_opts = bandpass_sidebar(default_fs_guess, key_prefix="static_")

    # ------------------------------------------------------------------
    # Build per-file processed stacks
    # ------------------------------------------------------------------

    file_colors = {name: FILE_COLORS[i % len(FILE_COLORS)] for i, name in enumerate(loaded_files)}
    processed = {}  # name -> (amp_stack, phase_stack, seq_vals, x_idx)

    for name, df in loaded_files.items():
        if filter_mode == "First N packets":
            sub = df.iloc[:n_display]
        else:
            sub = df[(df["seq"] >= seq_range[0]) & (df["seq"] <= seq_range[1])]

        if len(sub) == 0:
            processed[name] = (np.empty((0, 0)), np.empty((0, 0)), [], np.array([]))
            continue

        amp_stack, _ = stack_equal_length(sub["amplitude_parsed"].tolist())
        phase_stack, _ = stack_equal_length(sub["phase_parsed"].tolist())
        # keep phase rows aligned with the same rows kept for amplitude
        min_rows = min(amp_stack.shape[0], phase_stack.shape[0])
        amp_stack = amp_stack[:min_rows]
        phase_stack = phase_stack[:min_rows]
        seq_vals = sub["seq"].tolist()[:min_rows]

        amp_stack, phase_stack, seq_vals, x_idx = apply_pipeline(amp_stack, phase_stack, seq_vals, opts)
        processed[name] = (amp_stack, phase_stack, seq_vals, x_idx)

    total_display = sum(a.shape[0] for a, _, _, _ in processed.values())
    st.sidebar.markdown(f"**Total packets plotted:** {total_display:,}")
    if show_individual_lines and total_display > 800:
        st.sidebar.warning(
            "Plotting 800+ packets across files may lag the browser. Reduce packets-per-file, "
            "narrow the range, or turn off 'Show individual packet lines'."
        )

    # ------------------------------------------------------------------
    # Plot
    # ------------------------------------------------------------------

    fig, any_plotted = build_figure(processed, file_colors, show_individual_lines, line_opacity, show_file_mean, opts)

    if not any_plotted:
        st.warning("No packets match the current filters/preprocessing for any selected file.")
        st.stop()

    st.plotly_chart(fig, use_container_width=True)

    # ------------------------------------------------------------------
    # Circular (polar) phase plot — optional
    # ------------------------------------------------------------------

    if polar_opts["show_polar"]:
        st.subheader("Phase — polar / circular view")
        polar_fig, any_polar_plotted = build_polar_figure(
            processed, file_colors,
            radial_units=polar_opts["radial_units"],
            marker_opacity=polar_opts["marker_opacity"],
            marker_size=polar_opts["marker_size"],
            max_points_per_series=polar_opts["max_points"],
        )
        if any_polar_plotted:
            st.plotly_chart(polar_fig, use_container_width=True)
        else:
            st.info("No points to show on the polar plot for the current filters/preprocessing.")

    # ------------------------------------------------------------------
    # Frequency spectrum (raw vs. Butterworth band-pass filtered) — optional, separate
    # ------------------------------------------------------------------

    if bp_opts.get("enabled"):
        st.subheader("Amplitude — frequency spectrum (Butterworth bandpass)")
        spectra = {}  # name -> {"raw": (freqs, mag) or None, "filtered": (freqs, mag) or None}
        for name, (amp_stack, phase_stack, seq_vals, x_idx) in processed.items():
            if amp_stack.size == 0:
                spectra[name] = {"raw": None, "filtered": None}
                continue

            signal_1d = combine_subcarriers(amp_stack, bp_opts["combine_mode"], bp_opts["subcarrier_idx"])
            raw_spec = compute_spectrum(signal_1d, bp_opts["fs"]) if bp_opts["show_raw_overlay"] else None

            filt_spec = None
            try:
                filtered_amp = bandpass_filter_stack(
                    amp_stack, bp_opts["fs"], bp_opts["lowcut"], bp_opts["highcut"], bp_opts["order"]
                )
                filt_signal = combine_subcarriers(filtered_amp, bp_opts["combine_mode"], bp_opts["subcarrier_idx"])
                filt_spec = compute_spectrum(filt_signal, bp_opts["fs"])
            except ValueError as exc:
                st.warning(f"{name}: couldn't apply bandpass filter — {exc}")

            spectra[name] = {"raw": raw_spec, "filtered": filt_spec}

        spec_fig, spec_any_plotted = build_spectrum_figure(spectra, file_colors, bp_opts)
        if spec_any_plotted:
            st.plotly_chart(spec_fig, use_container_width=True)
        else:
            st.info("No spectrum to show — see warnings above, or adjust the filter/display settings.")

    # ------------------------------------------------------------------
    # Summary stats per file
    # ------------------------------------------------------------------

    with st.expander("Summary stats for displayed packets"):
        rows = []
        for name, (amp_stack, phase_stack, _, _) in processed.items():
            if amp_stack.size == 0:
                continue
            rows.append({
                "file": name,
                "packets plotted": amp_stack.shape[0],
                "amplitude mean": float(amp_stack.mean()),
                "amplitude std": float(amp_stack.std()),
                "phase mean": float(np.angle(np.mean(np.exp(1j * phase_stack)))),
                "phase circular std": float(np.sqrt(-2 * np.log(np.abs(np.mean(np.exp(1j * phase_stack)))))),
            })
        if rows:
            st.dataframe(pd.DataFrame(rows), use_container_width=True)


# ============================================================================
# LIVE MODE — stream packets from a serial port or replay a file
# ============================================================================
else:
    st.sidebar.header("1. Live source")
    live_source = st.sidebar.radio(
        "Where packets come from",
        ["Serial port", "Replay a CSV file (simulate live)"],
        index=0,
        help="'Serial port' reads raw CSI_DATA lines straight off the ESP32 receiver "
             "(same format as csi_realtime_plot.py). 'Replay' plays back an existing "
             "*_csi.csv file at a controllable rate — useful for testing/demoing the "
             "live view without hardware plugged in.",
    )

    # --- session state for the live buffer & connection objects ---
    st.session_state.setdefault("csi_live_buffer", [])
    st.session_state.setdefault("csi_serial_reader", None)
    st.session_state.setdefault("csi_replay_df", None)
    st.session_state.setdefault("csi_replay_row_idx", 0)
    st.session_state.setdefault("csi_replay_last_tick", None)

    max_buffer = st.sidebar.number_input(
        "Max packets kept in live buffer", min_value=10, max_value=5000, value=200, step=10,
        help="Oldest packets are dropped once the buffer is full — keeps the plot responsive.",
    )
    refresh_interval = st.sidebar.slider(
        "Refresh interval (seconds)", min_value=0.2, max_value=5.0, value=1.0, step=0.2,
    )
    if not HAS_FRAGMENT:
        st.sidebar.warning(
            "Your Streamlit version doesn't support st.fragment(run_every=...). "
            "Upgrade Streamlit (`pip install -U streamlit`) for smooth auto-refresh, "
            "or use the manual 'Refresh now' button below."
        )

    if live_source == "Serial port":
        if not HAS_PYSERIAL:
            st.sidebar.error("pyserial isn't installed. Run `pip install pyserial` to use this source.")
        else:
            available_ports = [p.device for p in list_ports.comports()]
            port_options = available_ports or ["/dev/ttyUSB1"]
            # default to /dev/ttyUSB1 if it's plugged in, matching your usual setup
            default_idx = port_options.index("/dev/ttyUSB1") if "/dev/ttyUSB1" in port_options else 0
            port = st.sidebar.selectbox("Serial port", port_options, index=default_idx)
            baud = st.sidebar.number_input("Baud rate", value=921600, step=115200)
            debug_log_lines = st.sidebar.checkbox(
                "Debug: log raw serial lines", value=False,
                help="Keeps the last 20 raw lines (matched or skipped) for troubleshooting — "
                     "same idea as csi_realtime_plot.py's --debug flag.",
            )

            col_a, col_b = st.sidebar.columns(2)
            reader = st.session_state["csi_serial_reader"]
            connected = reader is not None and reader.is_alive()
            if col_a.button("Connect", disabled=connected, use_container_width=True):
                try:
                    new_reader = CSIBufferedReader(port, int(baud), maxlen=max_buffer, debug=debug_log_lines)
                    new_reader.start()
                    st.session_state["csi_serial_reader"] = new_reader
                    st.session_state["csi_live_buffer"] = []
                except Exception as exc:
                    st.sidebar.error(f"Couldn't open {port}: {exc}")
            if col_b.button("Disconnect", disabled=not connected, use_container_width=True):
                reader.stop()
                st.session_state["csi_serial_reader"] = None

            if connected:
                st.sidebar.success(f"Connected to {port} @ {baud} baud")
                if debug_log_lines:
                    with st.sidebar.expander("Raw serial line log"):
                        for entry in reader.get_debug_log():
                            st.text(entry)

    else:  # Replay a CSV file
        replay_upload = st.sidebar.file_uploader("CSV file to replay", type=["csv"], key="csi_replay_upload")
        replay_rate = st.sidebar.slider("Replay rate (packets/sec)", min_value=1, max_value=200, value=10)

        if replay_upload is not None:
            # (re)load whenever a new file is chosen
            if st.session_state.get("csi_replay_upload_name") != replay_upload.name:
                try:
                    st.session_state["csi_replay_df"] = pd.read_csv(replay_upload)
                    st.session_state["csi_replay_row_idx"] = 0
                    st.session_state["csi_replay_last_tick"] = None
                    st.session_state["csi_replay_upload_name"] = replay_upload.name
                    st.session_state["csi_live_buffer"] = []
                except Exception as exc:
                    st.sidebar.error(f"Couldn't read file: {exc}")

        col_a, col_b = st.sidebar.columns(2)
        if col_a.button("Restart replay", disabled=st.session_state["csi_replay_df"] is None, use_container_width=True):
            st.session_state["csi_replay_row_idx"] = 0
            st.session_state["csi_replay_last_tick"] = None
            st.session_state["csi_live_buffer"] = []
        if col_b.button("Clear buffer", use_container_width=True):
            st.session_state["csi_live_buffer"] = []

        if st.session_state["csi_replay_df"] is not None:
            total_rows = len(st.session_state["csi_replay_df"])
            st.sidebar.caption(
                f"Replaying row {st.session_state['csi_replay_row_idx']:,} / {total_rows:,}"
            )

    if st.sidebar.button("Clear live buffer", use_container_width=True):
        st.session_state["csi_live_buffer"] = []

    st.title("📡 Wi-Fi CSI Viewer — Live")
    st.caption(
        "Streaming packets in real time" +
        (" from the serial port" if live_source == "Serial port" else " from a replayed file") +
        " — same preprocessing pipeline as the static view."
    )

    show_individual_lines, line_opacity, show_file_mean = line_display_controls()
    opts = preprocessing_sidebar()
    polar_opts = polar_display_controls()
    # No wall-clock timestamps in the live buffer, so there's nothing to
    # auto-detect fs from here — always manual entry (default_fs=None).
    bp_opts = bandpass_sidebar(default_fs=None, key_prefix="live_")

    def _pull_new_packets():
        """Sync the display buffer with whatever new packets are available:
        a snapshot of the background reader thread's deque for serial, or
        the next time-sliced chunk of a replayed file."""
        if live_source == "Serial port" and st.session_state["csi_serial_reader"] is not None:
            reader = st.session_state["csi_serial_reader"]
            reader.set_maxlen(max_buffer)
            st.session_state["csi_live_buffer"] = reader.get_buffer_snapshot()
            return  # buffer is already trimmed to max_buffer by the reader's deque

        elif live_source == "Replay a CSV file (simulate live)" and st.session_state["csi_replay_df"] is not None:
            df = st.session_state["csi_replay_df"]
            now = time.time()
            last_tick = st.session_state["csi_replay_last_tick"]
            st.session_state["csi_replay_last_tick"] = now
            n_new = 1 if last_tick is None else max(0, int((now - last_tick) * replay_rate))
            idx = st.session_state["csi_replay_row_idx"]
            chunk = df.iloc[idx: idx + n_new]
            for _, r in chunk.iterrows():
                st.session_state["csi_live_buffer"].append({
                    "amplitude_parsed": parse_array(r.get("amplitude_json")),
                    "phase_parsed": parse_array(r.get("phase_json")),
                    "seq": r.get("seq", idx),
                    "rssi": r.get("rssi", ""),
                })
            st.session_state["csi_replay_row_idx"] = min(idx + n_new, len(df))

        # trim buffer to the configured max size (drop oldest first)
        if len(st.session_state["csi_live_buffer"]) > max_buffer:
            st.session_state["csi_live_buffer"] = st.session_state["csi_live_buffer"][-max_buffer:]

    def _render_live():
        # Everything here is drawn fresh inside the fragment on every
        # refresh -- no pre-created external containers needed (those are
        # only required when a fragment writes into a slot that lives
        # *outside* it; this whole live view is self-contained).
        _pull_new_packets()

        buffer = st.session_state["csi_live_buffer"]
        amp_stack, phase_stack, seq_vals = buffer_to_stacks(buffer)

        if amp_stack.size == 0:
            st.info("Waiting for packets — connect a serial port or start a replay from the sidebar.")
        else:
            amp_stack, phase_stack, seq_vals, x_idx = apply_pipeline(amp_stack, phase_stack, seq_vals, opts)

            if amp_stack.size == 0:
                st.warning("Buffer has packets, but none survive the current preprocessing settings.")
            else:
                fig, amp_idx, phase_idx, amp_mean_idx, phase_mean_idx = get_or_build_live_figure(
                    max_buffer, show_individual_lines, show_file_mean
                )
                update_live_figure_data(
                    fig, amp_idx, phase_idx, amp_mean_idx, phase_mean_idx,
                    amp_stack, phase_stack, x_idx, opts, line_opacity,
                )
                # fixed key + same trace count/identity each call -> Plotly patches
                # the existing chart in place instead of unmounting/remounting it,
                # which is what caused the earlier appear/disappear flicker.
                st.plotly_chart(fig, use_container_width=True, key="csi_live_chart")

                if polar_opts["show_polar"]:
                    polar_fig = get_or_build_live_polar_figure(polar_opts["radial_units"])
                    update_live_polar_figure_data(
                        polar_fig, amp_stack, phase_stack,
                        radial_units=polar_opts["radial_units"],
                        marker_opacity=polar_opts["marker_opacity"],
                        marker_size=polar_opts["marker_size"],
                        max_points=polar_opts["max_points"],
                    )
                    st.plotly_chart(polar_fig, use_container_width=True, key="csi_live_polar_chart")

                if bp_opts.get("enabled"):
                    signal_1d = combine_subcarriers(amp_stack, bp_opts["combine_mode"], bp_opts["subcarrier_idx"])
                    raw_spec = compute_spectrum(signal_1d, bp_opts["fs"]) if bp_opts["show_raw_overlay"] else None
                    try:
                        filtered_amp = bandpass_filter_stack(
                            amp_stack, bp_opts["fs"], bp_opts["lowcut"], bp_opts["highcut"], bp_opts["order"]
                        )
                        filt_signal = combine_subcarriers(filtered_amp, bp_opts["combine_mode"], bp_opts["subcarrier_idx"])
                        filt_spec = compute_spectrum(filt_signal, bp_opts["fs"])
                        spec_fig, raw_idx, filt_idx = get_or_build_live_spectrum_figure()
                        update_live_spectrum_figure_data(spec_fig, raw_idx, filt_idx, raw_spec, filt_spec, bp_opts)
                        st.plotly_chart(spec_fig, use_container_width=True, key="csi_live_spectrum_chart")
                    except ValueError as exc:
                        st.warning(f"Bandpass filter: {exc}")

        reader = st.session_state.get("csi_serial_reader")
        if live_source == "Serial port" and reader is not None:
            parse_errors = reader.total_lines - reader.matched_lines
        else:
            parse_errors = 0

        c1, c2, c3 = st.columns(3)
        c1.metric("Packets in buffer", len(buffer))
        c2.metric("Last seq", buffer[-1].get("seq", "—") if buffer else "—")
        c3.metric("Non-CSI lines skipped", parse_errors)

    # Wrap the render function in a fragment so it re-executes on its own
    # timer without re-running (and re-triggering file loads / widgets) in
    # the rest of the app. Falls back to a single call + manual button on
    # older Streamlit versions that lack st.fragment.
    _render_live_fragment = fragment_decorator(run_every=refresh_interval)(_render_live)
    _render_live_fragment()

    if not HAS_FRAGMENT:
        if st.button("🔄 Refresh now"):
            st.rerun()