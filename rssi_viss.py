#!/usr/bin/env python3
"""
Real-time WiFi RSSI terminal printer for ESP32 (esp-csi csi_recv output).

Reads CSI_DATA lines off the serial port and prints the raw rssi value
straight to the terminal -- no plotting, no smoothing/averaging of the
value itself. Every printed number is a genuine reading taken directly
from the board at that instant.

To keep the terminal readable, printing is rate-limited (default 5/sec):
this only decides WHICH incoming readings get printed (a sample), it
never modifies or averages the values -- so what you see is always a
real, unaltered instantaneous RSSI.

Usage:
    python3 rssi_terminal.py --port /dev/ttyUSB0 --baud 115200
    python3 rssi_terminal.py --port /dev/ttyUSB0 --baud 921600 --rate 5

Requires:
    pip install pyserial
"""

import argparse
import csv
import io
import time

import serial

# Observed esp-csi CSI_DATA field order (the printed header line omits the
# leading "CSI_DATA" tag, so every data-row index is header-index + 1):
# CSI_DATA,type,mac,rssi,rate,sig_mode,mcs,bandwidth,smoothing,...
RSSI_FIELD_INDEX_DEFAULT = 3


def detect_rssi_index_from_header(line: str):
    """If `line` is the CSV header esp-csi prints once at startup
    (e.g. 'type,id,mac,rssi,rate,...', no leading CSI_DATA tag), return
    the index 'rssi' will sit at in a data row (+1 for the extra leading
    CSI_DATA tag data rows have that the header doesn't). None if this
    doesn't look like that header."""
    if line.startswith("CSI_DATA"):
        return None
    try:
        fields = next(csv.reader(io.StringIO(line)))
    except StopIteration:
        return None
    lowered = [f.strip().lower() for f in fields]
    if "rssi" not in lowered:
        return None
    return lowered.index("rssi") + 1


def parse_rssi_line(line: str, rssi_index: int):
    """Parse one CSI_DATA CSV line -> rssi (int) or None."""
    if not line.startswith("CSI_DATA"):
        return None
    try:
        fields = next(csv.reader(io.StringIO(line)))
        return int(fields[rssi_index])
    except (StopIteration, ValueError, IndexError):
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", default="/dev/ttyUSB0", help="Serial port of the CSI receiver")
    ap.add_argument("--baud", type=int, default=115200, help="Baud rate")
    ap.add_argument("--rate", type=float, default=5.0,
                     help="Max RSSI values printed per second (sampling, not averaging)")
    ap.add_argument("--rssi-index", type=int, default=None,
                     help=f"CSV field index of the rssi value (default: auto-detect from "
                          f"header, falling back to {RSSI_FIELD_INDEX_DEFAULT})")
    args = ap.parse_args()

    rssi_index = args.rssi_index if args.rssi_index is not None else RSSI_FIELD_INDEX_DEFAULT
    auto_detect = args.rssi_index is None
    min_gap = 1.0 / args.rate if args.rate > 0 else 0.0

    ser = serial.Serial(args.port, args.baud, timeout=1)
    # Deliberately NOT touching dtr/rts -- see rssi_realtime_plot.py for why.
    ser.reset_input_buffer()

    print(f"Reading RSSI from {args.port} @ {args.baud} baud "
          f"(printing up to {args.rate}/sec, real-time values, unaltered)")
    print("Ctrl+C to stop.\n")

    last_print = 0.0
    count = 0
    try:
        while True:
            raw_line = ser.readline().decode("utf-8", errors="ignore").strip()
            if not raw_line:
                continue

            if auto_detect and not raw_line.startswith("CSI_DATA"):
                detected = detect_rssi_index_from_header(raw_line)
                if detected is not None:
                    rssi_index = detected
                continue

            rssi = parse_rssi_line(raw_line, rssi_index)
            if rssi is None:
                continue

            now = time.time()
            if now - last_print >= min_gap:
                count += 1
                ts = time.strftime("%H:%M:%S")
                print(f"[{ts}] #{count:<5d} RSSI: {rssi} dBm")
                last_print = now
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        ser.close()


if __name__ == "__main__":
    main()