#!/usr/bin/env python3
"""
test_distance.py
=================
Live inference for an ESP32 WiFi-CSI bottle-distance classifier.

Pipeline:
    ESP32 (serial, CSI_DATA lines)
      -> parse raw CSI -> complex I/Q -> amplitude / phase
      -> build 774-dim feature vector (must match training exactly)
      -> scaler.transform()
      -> model.predict()
      -> majority vote over 10 predictions, printed once per second

Usage:
    python test_distance.py
    python test_distance.py --port /dev/ttyUSB0 --baud 921600 --baseline no_bottle.csv

This is inference/testing code only. No training code included.
"""

import sys
import os
import re
import ast
import time
import argparse
import csv
from collections import deque, Counter

import numpy as np

try:
    import joblib
except ImportError:
    print("ERROR: 'joblib' is not installed. Install it with: pip install joblib")
    sys.exit(1)

try:
    import serial
except ImportError:
    print("ERROR: 'pyserial' is not installed. Install it with: pip install pyserial")
    sys.exit(1)


# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #

AMP_LEN = 192          # number of amplitude subcarriers
PHASE_LEN = 192         # number of phase subcarriers
RAW_PAIR_COUNT = 192    # number of (I, Q) pairs expected in raw_csi (=> 384 raw ints)
FEATURE_LEN = 774       # total expected feature vector length

MODEL_PATH = "svm_csi_distance_model.pkl"
SCALER_PATH = "csi_scaler.pkl"
BASELINE_CSV_DEFAULT = "no_bottle.csv"

CLASSES = ['5', '10', '15', '20', 'no_bottle']

SAMPLES_TO_COLLECT = 100

# VOTES_PER_DECISION = 10          # collect this many predictions per majority vote
# PRINT_INTERVAL_SEC = 1.0         # print a decision at most once per second

# If your ESP32 firmware stores raw CSI pairs as (real, imaginary) instead of
# (imaginary, real), flip this flag. Espressif's reference CSI examples emit
# (imaginary, real) pairs -- i.e. raw_csi[2*i] = Q (imag), raw_csi[2*i+1] = I (real).
IQ_ORDER_IMAG_FIRST = True


# --------------------------------------------------------------------------- #
# Custom exceptions for clear error handling
# --------------------------------------------------------------------------- #

class MalformedPacketError(Exception):
    pass


class FeatureLengthError(Exception):
    pass


# --------------------------------------------------------------------------- #
# Model / scaler loading
# --------------------------------------------------------------------------- #

def load_model_and_scaler(model_path, scaler_path):
    if not os.path.isfile(model_path):
        print(f"ERROR: Model file not found: {model_path}")
        sys.exit(1)
    if not os.path.isfile(scaler_path):
        print(f"ERROR: Scaler file not found: {scaler_path}")
        sys.exit(1)

    try:
        model = joblib.load(model_path)
    except Exception as e:
        print(f"ERROR: Failed to load model '{model_path}': {e}")
        sys.exit(1)

    try:
        scaler = joblib.load(scaler_path)
    except Exception as e:
        print(f"ERROR: Failed to load scaler '{scaler_path}': {e}")
        sys.exit(1)

    print(f"Loaded model:  {model_path}")
    print(f"Loaded scaler: {scaler_path}")
    return model, scaler


# --------------------------------------------------------------------------- #
# CSI parsing helpers
# --------------------------------------------------------------------------- #

def parse_raw_csi_string(raw_csi_field):
    """
    Parse the bracketed raw_csi list from a CSI_DATA line, e.g.
        "[47,-16,2,...]"
    into a Python list of ints.
    """
    raw_csi_field = raw_csi_field.strip()

    # Extract the first [...] block in case there's surrounding text/quotes.
    match = re.search(r"\[.*\]", raw_csi_field, re.DOTALL)
    if not match:
        raise MalformedPacketError("No bracketed raw_csi array found in line")

    bracket_text = match.group(0)
    try:
        values = ast.literal_eval(bracket_text)
    except (ValueError, SyntaxError) as e:
        raise MalformedPacketError(f"Could not parse raw_csi array: {e}")

    if not isinstance(values, (list, tuple)):
        raise MalformedPacketError("Parsed raw_csi is not a list")

    try:
        values = [int(v) for v in values]
    except (ValueError, TypeError):
        raise MalformedPacketError("raw_csi contains non-integer values")

    return values


def parse_csi_line(line):
    """
    Parse a full CSI_DATA CSV line and return the raw_csi list of ints.

    Expected format (fields before the bracketed array are comma-separated,
    the raw_csi array itself is the last field, optionally quoted):
        CSI_DATA,1936,1a:00:00:00:00:00,-63,11,1,...,"[47,-16,2,...]"
    """
    line = line.strip()
    if not line:
        raise MalformedPacketError("Empty line")

    if not line.startswith("CSI_DATA"):
        raise MalformedPacketError(f"Line does not start with CSI_DATA: {line[:40]!r}")

    raw_values = parse_raw_csi_string(line)

    if len(raw_values) != RAW_PAIR_COUNT * 2:
        raise MalformedPacketError(
            f"Expected {RAW_PAIR_COUNT * 2} raw CSI ints, got {len(raw_values)}"
        )

    return raw_values


def raw_csi_to_amp_phase(raw_values):
    """
    Convert a flat list of RAW_PAIR_COUNT*2 ints into amplitude and phase
    arrays of length RAW_PAIR_COUNT each.
    """
    arr = np.array(raw_values, dtype=np.float64)
    a = arr[0::2]
    b = arr[1::2]

    if IQ_ORDER_IMAG_FIRST:
        imag, real = a, b
    else:
        real, imag = a, b

    complex_csi = real + 1j * imag
    amplitude = np.abs(complex_csi)
    phase = np.angle(complex_csi)  # wrapped phase, radians

    return amplitude, phase


# --------------------------------------------------------------------------- #
# Baseline handling
# --------------------------------------------------------------------------- #

def load_baseline_from_csv(csv_path):
    """
    Load no_bottle.csv and compute the average amplitude / (unwrapped) phase
    baseline from its 'amplitude' and 'phase' columns.
    """
    if not os.path.isfile(csv_path):
        raise FileNotFoundError(csv_path)

    amp_rows = []
    phase_rows = []

    with open(csv_path, "r", newline="") as f:
        reader = csv.DictReader(f)
        if "amplitude" not in reader.fieldnames or "phase" not in reader.fieldnames:
            raise MalformedPacketError(
                f"'{csv_path}' must contain 'amplitude' and 'phase' columns"
            )
        for row in reader:
            try:
                amp_vals = ast.literal_eval(row["amplitude"])
                phase_vals = ast.literal_eval(row["phase"])
            except (ValueError, SyntaxError, KeyError):
                continue
            if len(amp_vals) == AMP_LEN and len(phase_vals) == PHASE_LEN:
                amp_rows.append(amp_vals)
                phase_rows.append(phase_vals)

    if not amp_rows:
        raise MalformedPacketError(f"No valid rows found in '{csv_path}'")

    amp_arr = np.array(amp_rows, dtype=np.float64)
    phase_arr = np.array(phase_rows, dtype=np.float64)

    baseline_amp = amp_arr.mean(axis=0)
    baseline_phase = np.unwrap(phase_arr, axis=1).mean(axis=0)

    print(f"Baseline loaded from '{csv_path}' ({len(amp_rows)} rows).")
    return baseline_amp, baseline_phase


class LiveBaselineCollector:
    """
    Collects the first N live packets (assumed bottle-free) and averages
    them into a baseline, as a fallback when no_bottle.csv is unavailable.
    """

    def __init__(self, n_packets=100):
        self.n_packets = n_packets
        self.amp_buffer = []
        self.phase_buffer = []

    @property
    def done(self):
        return len(self.amp_buffer) >= self.n_packets

    def add(self, amplitude, phase_unwrapped):
        self.amp_buffer.append(amplitude)
        self.phase_buffer.append(phase_unwrapped)

    def compute(self):
        amp_arr = np.array(self.amp_buffer, dtype=np.float64)
        phase_arr = np.array(self.phase_buffer, dtype=np.float64)
        return amp_arr.mean(axis=0), phase_arr.mean(axis=0)


# --------------------------------------------------------------------------- #
# Feature construction (order MUST match training exactly)
# --------------------------------------------------------------------------- #

def build_feature_vector(amplitude, phase_wrapped, baseline_amp, baseline_phase):
    """
    Build the 774-dim feature vector:
        192 raw amplitude
        192 amplitude diff from baseline
        192 unwrapped phase
        192 phase diff from baseline
        6 stats: amp_max, amp_min, amp_mean, amp_std, phase_mean, phase_std
    """
    phase_unwrapped = np.unwrap(phase_wrapped)

    amp_diff = amplitude - baseline_amp
    phase_diff = phase_unwrapped - baseline_phase

    amp_max = amplitude.max()
    amp_min = amplitude.min()
    amp_mean = amplitude.mean()
    amp_std = amplitude.std()
    phase_mean = phase_unwrapped.mean()
    phase_std = phase_unwrapped.std()

    stats = np.array([amp_max, amp_min, amp_mean, amp_std, phase_mean, phase_std],
                      dtype=np.float64)

    feature_vector = np.concatenate([
        amplitude,        # 192
        amp_diff,         # 192
        phase_unwrapped,  # 192
        phase_diff,       # 192
        stats,            # 6
    ])

    if feature_vector.shape[0] != FEATURE_LEN:
        raise FeatureLengthError(
            f"Built feature vector has length {feature_vector.shape[0]}, "
            f"expected {FEATURE_LEN}"
        )

    return feature_vector


# --------------------------------------------------------------------------- #
# Serial connection helper
# --------------------------------------------------------------------------- #

def open_serial(port, baud, timeout=1.0):
    try:
        ser = serial.Serial(port, baud, timeout=timeout)
        print(f"Connected to {port} @ {baud} baud.")
        return ser
    except serial.SerialException as e:
        print(f"ERROR: Could not open serial port '{port}': {e}")
        sys.exit(1)


def read_line_safely(ser):
    """
    Read one line from serial, handling disconnects and decode errors.
    Returns None if no usable line was read.
    """
    try:
        raw = ser.readline()
    except serial.SerialException as e:
        raise ConnectionError(f"Serial connection lost: {e}")

    if not raw:
        return None  # timeout, no data

    try:
        return raw.decode("utf-8", errors="ignore").strip()
    except Exception:
        return None


# --------------------------------------------------------------------------- #
# Main loop
# --------------------------------------------------------------------------- #

def main():
    parser = argparse.ArgumentParser(description="Live ESP32 CSI distance inference")
    parser.add_argument("--port", default="/dev/ttyUSB0", help="Serial port")
    parser.add_argument("--baud", type=int, default=921600, help="Baud rate")
    parser.add_argument("--model", default=MODEL_PATH, help="Path to SVM model .pkl")
    parser.add_argument("--scaler", default=SCALER_PATH, help="Path to scaler .pkl")
    parser.add_argument("--baseline", default=BASELINE_CSV_DEFAULT,
                         help="Path to no_bottle.csv baseline file")
    parser.add_argument("--live-baseline-packets", type=int, default=100,
                         help="If baseline CSV is missing, collect this many live "
                              "packets (no bottle present) to build baseline")
    args = parser.parse_args()

    model, scaler = load_model_and_scaler(args.model, args.scaler)

    # --- Baseline setup -----------------------------------------------------
    baseline_amp = None
    baseline_phase = None
    live_collector = None

    try:
        baseline_amp, baseline_phase = load_baseline_from_csv(args.baseline)
    except FileNotFoundError:
        print(f"Baseline CSV '{args.baseline}' not found. "
              f"Will collect {args.live_baseline_packets} live packets instead "
              f"(make sure there is NO bottle in front of the sensor).")
        live_collector = LiveBaselineCollector(args.live_baseline_packets)
    except MalformedPacketError as e:
        print(f"WARNING: Problem reading baseline CSV ({e}). "
              f"Falling back to live baseline collection.")
        live_collector = LiveBaselineCollector(args.live_baseline_packets)

    # --- Serial setup ---------------------------------------------------
    ser = open_serial(args.port, args.baud)

    predictions = []

    print(f"Collecting {SAMPLES_TO_COLLECT} CSI samples...")

    try:
        while True:
            try:
                line = read_line_safely(ser)
            except ConnectionError as e:
                print(f"ERROR: {e}")
                print("Attempting to reconnect in 2 seconds...")
                try:
                    ser.close()
                except Exception:
                    pass
                time.sleep(2)
                ser = open_serial(args.port, args.baud)
                continue

            if line is None:
                continue  # timeout / no data yet

            if "CSI_DATA" not in line:
                continue  # ignore unrelated serial output

            # --- Parse packet -------------------------------------------
            try:
                raw_values = parse_csi_line(line)
                amplitude, phase_wrapped = raw_csi_to_amp_phase(raw_values)
                print("Live amplitude mean:", amplitude.mean())
                print("Live amplitude std :", amplitude.std())
            except MalformedPacketError as e:
                print(f"WARNING: Skipping malformed packet ({e})")
                continue
            except Exception as e:
                print(f"WARNING: Unexpected parse error, skipping packet ({e})")
                continue

            # --- Live baseline collection phase --------------------------
            if live_collector is not None and not live_collector.done:
                phase_unwrapped = np.unwrap(phase_wrapped)
                live_collector.add(amplitude, phase_unwrapped)
                remaining = live_collector.n_packets - len(live_collector.amp_buffer)
                if remaining > 0:
                    print(f"Collecting baseline... {remaining} packets remaining")
                    continue
                else:
                    baseline_amp, baseline_phase = live_collector.compute()
                    print("Live baseline computed. Starting inference.")
                    live_collector = None
                    continue

            if baseline_amp is None or baseline_phase is None:
                # Should not happen, but guard just in case.
                continue

            # --- Feature extraction + prediction --------------------------
            try:
                features = build_feature_vector(
                    amplitude, phase_wrapped, baseline_amp, baseline_phase
                )
            except FeatureLengthError as e:
                print(f"WARNING: {e}. Skipping packet.")
                continue

            try:
                features_2d = features.reshape(1, -1)
                features_scaled = scaler.transform(features_2d)
                prediction = model.predict(features_scaled)[0]
                scores = model.decision_function(features_scaled)[0]
                print("\nDecision scores:")
                for cls, score in zip(model.classes_, scores):
                    print(f"{cls}: {score:.3f}")
            except Exception as e:
                print(f"WARNING: Prediction failed for this packet ({e})")
                continue

            predictions.append(str(prediction))

            print(
                f"Collected {len(predictions)}/{SAMPLES_TO_COLLECT} "
                f"| Current prediction: {prediction}"
            )


            if len(predictions) >= SAMPLES_TO_COLLECT:

                vote_counts = Counter(predictions)
                final_label, count = vote_counts.most_common(1)[0]

                print("\n==============================")
                print("FINAL RESULT")
                print("==============================")

                print("Prediction distribution:")
                print(vote_counts)

                print(
                    f"\nMost common prediction: {final_label} "
                    f"({count}/{SAMPLES_TO_COLLECT})"
                )

                if final_label == "no_bottle":
                    print("Result: No bottle detected")
                else:
                    print(f"Estimated distance: {final_label} cm")

                print("==============================\n")

                break

    except KeyboardInterrupt:
        print("\nStopping (KeyboardInterrupt).")
    finally:
        try:
            ser.close()
        except Exception:
            pass


if __name__ == "__main__":
    main()