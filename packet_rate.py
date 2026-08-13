#!/usr/bin/env python3

"""
ESP32 CSI packet-rate monitor + live amplitude/phase plot.

Reads CSI_DATA lines from ESP32 serial output.

Shows:
    - CSI packets received per second
    - 10-second average CSI packets/sec
    - Total CSI packets received
    - Live CSI amplitude
    - Live CSI phase

Usage:
    python3 csi_rate_plot.py --port /dev/ttyUSB0 --baud 115200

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


# ============================================================
# CSI PARSER
# ============================================================

def parse_csi_line(line: str):
    """
    Parse one CSI_DATA CSV line.

    Returns:
        (amplitude, phase)
    or:
        None
    """

    if not line.startswith("CSI_DATA"):
        return None

    try:
        fields = next(csv.reader(io.StringIO(line)))

        raw = fields[-1].strip().strip("[]")

        if not raw:
            return None

        values = [
            int(x)
            for x in raw.split(",")
            if x.strip() != ""
        ]

    except (StopIteration, ValueError, IndexError):
        return None

    if len(values) < 4:
        return None

    values = np.array(values, dtype=np.float64)

    # Make sure we have complete imaginary/real pairs
    if len(values) % 2 != 0:
        values = values[:-1]

    # ESP32 CSI format:
    # imaginary, real
    imag = values[0::2]
    real = values[1::2]

    amplitude = np.sqrt(
        imag**2 + real**2
    )

    phase = np.arctan2(
        imag,
        real
    )

    return amplitude, phase


# ============================================================
# SERIAL READER
# ============================================================

class SerialReader(threading.Thread):

    def __init__(self, port, baud, debug=False):

        super().__init__(daemon=True)

        self.ser = serial.Serial(
            port,
            baud,
            timeout=1
        )

        # Don't touch DTR/RTS.
        # Just read whatever ESP32 is already outputting.

        self.ser.reset_input_buffer()

        self.latest = None

        self.lock = threading.Lock()

        self.running = True

        self.debug = debug

        # ----------------------------------------------------
        # CSI COUNTERS
        # ----------------------------------------------------

        self.total_lines = 0

        self.matched_lines = 0

        self.csi_count = 0

        self.last_count = 0

        self.packet_rate = 0

        # 10-second measurement
        self.ten_sec_start = time.time()

        self.ten_sec_start_count = 0

        self.ten_sec_average = 0


    # ========================================================
    # SERIAL READING THREAD
    # ========================================================

    def run(self):

        while self.running:

            try:

                raw_line = (
                    self.ser.readline()
                    .decode(
                        "utf-8",
                        errors="ignore"
                    )
                    .strip()
                )

            except serial.SerialException:

                break

            if not raw_line:
                continue

            self.total_lines += 1

            parsed = parse_csi_line(raw_line)

            if parsed is not None:

                self.matched_lines += 1

                # --------------------------------------------
                # THIS IS ONE CSI PACKET
                # --------------------------------------------

                self.csi_count += 1

                with self.lock:
                    self.latest = parsed

            if self.debug:

                tag = (
                    "CSI OK"
                    if parsed is not None
                    else "skip  "
                )

                print(
                    f"[{tag}] "
                    f"({self.matched_lines}/"
                    f"{self.total_lines}) "
                    f"{raw_line[:120]}"
                )


    # ========================================================
    # PACKET RATE MONITOR
    # ========================================================

    def rate_monitor(self):

        while self.running:

            time.sleep(1)

            # -----------------------------------------------
            # CURRENT TOTAL
            # -----------------------------------------------

            current_count = self.csi_count

            # Number of CSI packets received
            # since previous measurement

            packets_this_second = (
                current_count -
                self.last_count
            )

            self.last_count = current_count

            self.packet_rate = packets_this_second


            # -----------------------------------------------
            # 10 SECOND AVERAGE
            # -----------------------------------------------

            elapsed = (
                time.time() -
                self.ten_sec_start
            )

            if elapsed >= 10:

                packets = (
                    current_count -
                    self.ten_sec_start_count
                )

                self.ten_sec_average = (
                    packets / elapsed
                )

                self.ten_sec_start = time.time()

                self.ten_sec_start_count = (
                    current_count
                )


            # -----------------------------------------------
            # TERMINAL OUTPUT
            # -----------------------------------------------

            print(
                "\n"
                "====================================\n"
                "       CSI PACKET RATE\n"
                "====================================\n"
                f"Current rate : "
                f"{packets_this_second} packets/sec\n"
                f"10-sec avg   : "
                f"{self.ten_sec_average:.2f} packets/sec\n"
                f"Total CSI    : "
                f"{current_count}\n"
                f"Serial lines : "
                f"{self.total_lines}\n"
                f"CSI lines   : "
                f"{self.matched_lines}\n"
                "===================================="
            )


    # ========================================================
    # GET LATEST CSI
    # ========================================================

    def get_latest(self):

        with self.lock:

            return self.latest


    # ========================================================
    # STOP
    # ========================================================

    def stop(self):

        self.running = False

        self.ser.close()


# ============================================================
# MAIN
# ============================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--port",
        default="/dev/ttyUSB0",
        help="ESP32 serial port"
    )

    parser.add_argument(
        "--baud",
        type=int,
        default=115200,
        help="Serial baud rate"
    )

    parser.add_argument(
        "--interval",
        type=int,
        default=100,
        help="Plot refresh interval in milliseconds"
    )

    parser.add_argument(
        "--debug",
        action="store_true",
        help="Print every serial line"
    )

    args = parser.parse_args()


    # ========================================================
    # START SERIAL READER
    # ========================================================

    reader = SerialReader(
        args.port,
        args.baud,
        debug=args.debug
    )

    reader.start()


    # ========================================================
    # START RATE MONITOR
    # ========================================================

    rate_thread = threading.Thread(
        target=reader.rate_monitor,
        daemon=True
    )

    rate_thread.start()


    # ========================================================
    # CREATE PLOTS
    # ========================================================

    fig, (
        ax_amp,
        ax_phase
    ) = plt.subplots(
        2,
        1,
        figsize=(9, 7)
    )

    fig.suptitle(
        f"ESP32 CSI — {args.port}"
    )


    # ========================================================
    # AMPLITUDE
    # ========================================================

    (line_amp,) = ax_amp.plot(
        [],
        []
    )

    ax_amp.set_ylabel(
        "Amplitude"
    )

    ax_amp.set_xlabel(
        "Subcarrier index"
    )

    ax_amp.set_title(
        "CSI Amplitude"
    )

    ax_amp.grid(
        True,
        alpha=0.3
    )


    # ========================================================
    # PHASE
    # ========================================================

    (line_phase,) = ax_phase.plot(
        [],
        []
    )

    ax_phase.set_ylabel(
        "Phase (rad)"
    )

    ax_phase.set_xlabel(
        "Subcarrier index"
    )

    ax_phase.set_title(
        "CSI Phase"
    )

    ax_phase.set_ylim(
        -np.pi - 0.5,
        np.pi + 0.5
    )

    ax_phase.grid(
        True,
        alpha=0.3
    )


    fig.tight_layout(
        rect=[
            0,
            0,
            1,
            0.96
        ]
    )


    # ========================================================
    # UPDATE PLOT
    # ========================================================

    def update(_frame):

        data = reader.get_latest()

        if data is None:

            return (
                line_amp,
                line_phase
            )


        amplitude, phase = data

        n = len(amplitude)

        x = np.arange(n)


        # -----------------------------------------------
        # AMPLITUDE
        # -----------------------------------------------

        line_amp.set_data(
            x,
            amplitude
        )

        ax_amp.set_xlim(
            0,
            n - 1
        )

        ax_amp.set_ylim(
            0,
            max(
                amplitude.max() * 1.1,
                1
            )
        )


        # -----------------------------------------------
        # PHASE
        # -----------------------------------------------

        line_phase.set_data(
            x,
            phase
        )

        ax_phase.set_xlim(
            0,
            n - 1
        )


        return (
            line_amp,
            line_phase
        )


    # ========================================================
    # ANIMATION
    # ========================================================

    ani = animation.FuncAnimation(
        fig,
        update,
        interval=args.interval,
        blit=False,
        cache_frame_data=False
    )


    # ========================================================
    # RUN
    # ========================================================

    try:

        plt.show()

    finally:

        reader.stop()


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":

    main()