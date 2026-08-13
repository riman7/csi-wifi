#!/usr/bin/env python3
"""
collect_csi.py
================
Standalone CSI (Channel State Information) data collection script for the
ESP32 WiFi CSI object-distance-estimation project.

It connects to an ESP32 (running the esp-csi `csi_recv` example) over serial,
parses lines that start with "CSI_DATA", extracts the raw CSI array, computes
amplitude/phase for every (imag, real) pair, and saves everything to a CSV
file named after the object distance (e.g. dataset/10cm.csv).

Usage
-----
    python3 collect_csi.py --distance 10 --samples 500
    python3 collect_csi.py --distance 0 --samples 300 --port /dev/ttyUSB0 --baud 921600 --output dataset

Author: (your name)
"""

import argparse       # for reading command line arguments
import csv             # for writing the dataset in CSV format
import os               # for creating the output folder
import time              # for timestamps
import math               # for sqrt() and atan2()
import io
import sys

import serial              # pyserial -> pip install pyserial


def parse_arguments():
    """Read and return command line arguments."""
    parser = argparse.ArgumentParser(
        description="Collect ESP32 WiFi CSI data for a fixed object distance."
    )
    parser.add_argument(
        "--distance", type=float, required=True,
        help="Distance of the object from the ESP32 (in cm). Example: --distance 10"
    )
    parser.add_argument(
        "--samples", type=int, default=500,
        help="Number of valid CSI packets to collect (default: 500)"
    )
    parser.add_argument(
        "--port", type=str, default="/dev/ttyUSB0",
        help="Serial port the ESP32 is connected to (default: /dev/ttyUSB0)"
    )
    parser.add_argument(
        "--baud", type=int, default=921600,
        help="Serial baud rate (default: 921600)"
    )
    parser.add_argument(
        "--output", type=str, default="dataset",
        help="Output folder where CSV files will be saved (default: dataset)"
    )
    return parser.parse_args()


def parse_csi_line(line):
    """
    Parse a single line of serial output.

    A valid CSI line looks like:
        CSI_DATA,<...many fields...>,"[imag1,real1,imag2,real2,...]"

    Returns:
        raw_csi_list (list[int])  -> the raw CSI integers, in original order
        amplitude_list (list[float])
        phase_list (list[float])
    or None if the line is not a valid CSI_DATA line.
    """
    line = line.strip()

    # Quickly ignore anything that isn't a CSI data line
    if not line.startswith("CSI_DATA"):
        return None

    # The CSI values are inside the LAST pair of square brackets on the line,
    # e.g.  ...,"[1,2,3,4,5,6]"
    start = line.find("[")
    end = line.rfind("]")
    if start == -1 or end == -1 or end <= start:
        return None  # malformed / incomplete line

    csi_str = line[start + 1:end]  # contents between [ and ]
    if not csi_str:
        return None

    # Split the numbers, ignoring any empty entries caused by stray commas
    try:
        raw_csi = [int(v) for v in csi_str.split(",") if v.strip() != ""]
    except ValueError:
        return None  # a value wasn't a valid integer -> corrupted line

    # CSI values come as (imag, real) pairs -> need an even count
    if len(raw_csi) < 2 or len(raw_csi) % 2 != 0:
        return None

    amplitude_list = []
    phase_list = []
    for i in range(0, len(raw_csi), 2):
        imag = raw_csi[i]
        real = raw_csi[i + 1]
        amplitude = math.sqrt(imag ** 2 + real ** 2)
        phase = math.atan2(imag, real)
        amplitude_list.append(amplitude)
        phase_list.append(phase)

    return raw_csi, amplitude_list, phase_list


def main():
    args = parse_arguments()

    # ---- 1. Prepare the output folder and CSV file ----
    os.makedirs(args.output, exist_ok=True)

    # Format distance nicely, e.g. 10 -> "10cm", 7.5 -> "7.5cm"
    if args.distance == int(args.distance):
        distance_label = f"{int(args.distance)}cm"
    else:
        distance_label = f"{args.distance}cm"

    output_path = os.path.join(args.output, f"{distance_label}.csv")

    # ---- 2. Connect to the ESP32 over serial ----
    print(f"[INFO] Connecting to {args.port} at {args.baud} baud ...")
    try:
        ser = serial.Serial(args.port, args.baud, timeout=1)
    except serial.SerialException as e:
        print(f"[ERROR] Could not open serial port {args.port}: {e}")
        sys.exit(1)

    print(f"[INFO] Connected successfully.")
    print(f"[INFO] Target distance : {args.distance} cm")
    print(f"[INFO] Samples needed  : {args.samples}")
    print(f"[INFO] Output file     : {output_path}")
    print("[INFO] Starting CSI data collection. Press Ctrl+C to stop early.\n")

    # ---- 3. Open CSV file and write header ----
    samples_collected = 0

    try:
        with open(output_path, mode="w", newline="") as csv_file:
            writer = csv.writer(csv_file)
            writer.writerow(["timestamp", "distance_cm", "raw_csi", "amplitude", "phase"])

            # Wrap the serial connection so we can read text lines safely,
            # ignoring any bytes that aren't valid UTF-8 (garbled serial data)
            text_stream = io.TextIOWrapper(ser, encoding="utf-8", errors="ignore")

            while samples_collected < args.samples:
                try:
                    line = text_stream.readline()
                except Exception:
                    continue  # skip unreadable lines and keep going

                if not line:
                    continue  # timeout / no data yet

                parsed = parse_csi_line(line)
                if parsed is None:
                    continue  # not a valid CSI_DATA line -> ignore

                raw_csi, amplitude_list, phase_list = parsed

                timestamp = time.time()

                # Store raw_csi/amplitude/phase as strings so a full packet
                # fits into a single CSV cell (useful for later ML processing)
                writer.writerow([
                    timestamp,
                    args.distance,
                    raw_csi,
                    amplitude_list,
                    phase_list,
                ])
                csv_file.flush()  # save progress immediately, in case of crash

                samples_collected += 1
                print(f"[COLLECTING] distance={args.distance}cm  "
                      f"samples: {samples_collected}/{args.samples}", end="\r")

    except KeyboardInterrupt:
        print("\n[WARN] Collection interrupted by user (Ctrl+C).")

    finally:
        ser.close()

    print()  # move to a new line after the carriage-return progress prints
    print(f"[DONE] Collected {samples_collected}/{args.samples} samples "
          f"for distance {args.distance} cm.")
    print(f"[DONE] Data saved to: {output_path}")


if __name__ == "__main__":
    main()