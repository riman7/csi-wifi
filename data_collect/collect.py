#!/usr/bin/env python3
"""
Synchronized data collection: ESP32 WiFi-CSI  +  phone-camera MediaPipe pose.

Runs two producer threads against ONE shared wall-clock reference (t0) and
writes each stream to its own CSV, as fast as data actually arrives:

    <out-dir>/<session>_csi.csv    - one row per CSI_DATA serial packet
    <out-dir>/<session>_pose.csv   - one row per processed camera frame

Both files carry:
    host_epoch   - time.time() on this machine when the sample arrived
    t_rel        - seconds since the SAME t0 (shared by both threads)

Camera runs at a fixed ~30 fps. CSI arrives at a data-dependent, non-fixed
rate. This script does NOT try to force them onto a common grid at capture
time -- it only guarantees both streams are timestamped from the same
clock, on the same machine, so you can align them correctly afterwards,
e.g. with pandas:

    csi  = pd.read_csv("session_csi.csv").sort_values("host_epoch")
    pose = pd.read_csv("session_pose.csv").sort_values("host_epoch")
    merged = pd.merge_asof(pose, csi, on="host_epoch",
                            direction="nearest", tolerance=0.05,
                            suffixes=("_pose", "_csi"))

Usage:
    python3 sync_collect.py \
        --port /dev/ttyUSB0 --baud 921600 \
        --camera-url https://192.168.1.68:8080/video \
        --model pose_landmarker.task \
        --out-dir ./data --session run1

Requires:
    pip install pyserial numpy opencv-python mediapipe
"""

import argparse
import csv
import io
import json
import os
import threading
import time
from collections import OrderedDict
from datetime import datetime

import numpy as np
import serial

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_tasks
from mediapipe.tasks.python import vision as mp_vision


# ============================================================================
# CSI packet field layout (esp-csi csi_recv CSV header)
# ============================================================================
# CSI_DATA,seq,mac,rssi,rate,sig_mode,mcs,bandwidth,smoothing,not_sounding,
# aggregation,stbc,fec_coding,sgi,noise_floor,ampdu_cnt,channel,
# secondary_channel,local_timestamp,ant,sig_len,rx_state,len,
# first_word_invalid,"[data]"
(IDX_TYPE, IDX_SEQ, IDX_MAC, IDX_RSSI, IDX_RATE, IDX_SIG_MODE, IDX_MCS,
 IDX_BANDWIDTH, IDX_SMOOTHING, IDX_NOT_SOUNDING, IDX_AGGREGATION, IDX_STBC,
 IDX_FEC_CODING, IDX_SGI, IDX_NOISE_FLOOR, IDX_AMPDU_CNT, IDX_CHANNEL,
 IDX_SECONDARY_CHANNEL, IDX_LOCAL_TIMESTAMP, IDX_ANT, IDX_SIG_LEN,
 IDX_RX_STATE, IDX_LEN, IDX_FIRST_WORD_INVALID, IDX_DATA) = range(25)
MIN_CSI_FIELDS = 25

CSI_CSV_HEADER = [
    "host_epoch", "t_rel", "esp_local_timestamp_us",
    "seq", "mac", "rssi", "noise_floor", "rate", "mcs", "bandwidth",
    "channel", "secondary_channel", "sig_len", "num_subcarriers",
    "amplitude_json", "phase_json",
]


def parse_csi_line(line: str):
    """Parse one CSI_DATA CSV line -> dict of metadata + amplitude/phase, or None."""
    if not line.startswith("CSI_DATA"):
        return None
    try:
        fields = next(csv.reader(io.StringIO(line)))
    except StopIteration:
        return None
    if len(fields) < MIN_CSI_FIELDS:
        return None

    raw = fields[IDX_DATA].strip().strip("[]")
    if not raw:
        return None
    try:
        values = [int(x) for x in raw.split(",") if x.strip() != ""]
    except ValueError:
        return None
    if len(values) < 4:
        return None

    values = np.array(values, dtype=np.float64)
    if len(values) % 2 != 0:
        values = values[:-1]
    imag = values[0::2]
    real = values[1::2]
    amplitude = np.sqrt(imag ** 2 + real ** 2)
    phase = np.arctan2(imag, real)

    try:
        meta = {
            "seq": int(fields[IDX_SEQ]),
            "mac": fields[IDX_MAC],
            "rssi": int(fields[IDX_RSSI]),
            "noise_floor": int(fields[IDX_NOISE_FLOOR]),
            "rate": int(fields[IDX_RATE]),
            "mcs": int(fields[IDX_MCS]),
            "bandwidth": int(fields[IDX_BANDWIDTH]),
            "channel": int(fields[IDX_CHANNEL]),
            "secondary_channel": int(fields[IDX_SECONDARY_CHANNEL]),
            "esp_local_timestamp_us": int(fields[IDX_LOCAL_TIMESTAMP]),
            "sig_len": int(fields[IDX_SIG_LEN]),
        }
    except ValueError:
        return None

    meta["amplitude"] = amplitude
    meta["phase"] = phase
    return meta


class CSICollector(threading.Thread):
    """Reads CSI_DATA lines from the serial port and appends one row per
    packet to a CSV, timestamped against the shared t0."""

    def __init__(self, port, baud, csv_path, start_event, t0_holder,
                 stop_event, flush_every=25, debug=False):
        super().__init__(daemon=True)
        self.port = port
        self.baud = baud
        self.csv_path = csv_path
        self.start_event = start_event
        self.t0_holder = t0_holder
        self.stop_event = stop_event
        self.flush_every = flush_every
        self.debug = debug

        self.ser = None
        self.total_lines = 0
        self.matched_lines = 0
        self._rows_since_flush = 0

    def run(self):
        self.ser = serial.Serial(self.port, self.baud, timeout=1)
        # Deliberately not touching DTR/RTS -- see notes in the original
        # standalone CSI plotter: wrong-direction pulses can strand the
        # chip in the ROM bootloader on some boards.
        self.ser.reset_input_buffer()

        f = open(self.csv_path, "w", newline="")
        writer = csv.writer(f)
        writer.writerow(CSI_CSV_HEADER)

        # Wait for the synchronized start signal from main().
        self.start_event.wait()
        t0 = self.t0_holder["t0"]

        try:
            while not self.stop_event.is_set():
                try:
                    raw_line = self.ser.readline().decode("utf-8", errors="ignore").strip()
                except serial.SerialException:
                    break
                if not raw_line:
                    continue
                self.total_lines += 1

                host_epoch = time.time()
                parsed = parse_csi_line(raw_line)
                if parsed is None:
                    if self.debug:
                        print(f"[CSI skip] {raw_line[:100]}")
                    continue
                self.matched_lines += 1

                amp = parsed["amplitude"]
                phase = parsed["phase"]
                row = [
                    f"{host_epoch:.6f}",
                    f"{host_epoch - t0:.6f}",
                    parsed["esp_local_timestamp_us"],
                    parsed["seq"], parsed["mac"], parsed["rssi"],
                    parsed["noise_floor"], parsed["rate"], parsed["mcs"],
                    parsed["bandwidth"], parsed["channel"],
                    parsed["secondary_channel"], parsed["sig_len"],
                    len(amp),
                    json.dumps(np.round(amp, 4).tolist()),
                    json.dumps(np.round(phase, 5).tolist()),
                ]
                writer.writerow(row)
                self._rows_since_flush += 1
                if self._rows_since_flush >= self.flush_every:
                    f.flush()
                    self._rows_since_flush = 0
        finally:
            f.flush()
            f.close()
            try:
                self.ser.close()
            except Exception:
                pass

    def stats(self):
        return self.matched_lines, self.total_lines


# ============================================================================
# Pose side (adapted from the phone-camera MediaPipe pipeline)
# ============================================================================
LM_IDX = {
    "nose": 0,
    "left_shoulder": 11, "right_shoulder": 12,
    "left_elbow": 13, "right_elbow": 14,
    "left_wrist": 15, "right_wrist": 16,
    "left_hip": 23, "right_hip": 24,
    "left_knee": 25, "right_knee": 26,
    "left_ankle": 27, "right_ankle": 28,
}

JOINT_ORDER = [
    "nose", "neck",
    "right_shoulder", "right_elbow", "right_wrist",
    "left_shoulder", "left_elbow", "left_wrist",
    "mid_hip",
    "right_hip", "right_knee", "right_ankle",
    "left_hip", "left_knee", "left_ankle",
]

CONFIDENCE_THRESHOLD = 0.5


def _get_point(landmarks, name, w, h):
    lm = landmarks[LM_IDX[name]]
    conf = getattr(lm, "visibility", 1.0)
    if conf < CONFIDENCE_THRESHOLD:
        return (0.0, 0.0, 0.0, 0.0, 0.0)
    return (lm.x * w, lm.y * h, conf, lm.x, lm.y)


def _get_midpoint(landmarks, a, b, w, h):
    la, lb = landmarks[LM_IDX[a]], landmarks[LM_IDX[b]]
    conf = min(getattr(la, "visibility", 1.0), getattr(lb, "visibility", 1.0))
    if conf < CONFIDENCE_THRESHOLD:
        return (0.0, 0.0, 0.0, 0.0, 0.0)
    xn, yn = (la.x + lb.x) / 2.0, (la.y + lb.y) / 2.0
    return (xn * w, yn * h, conf, xn, yn)


def extract_joints(pose_landmarks_list, w, h):
    result = OrderedDict()
    if not pose_landmarks_list:
        for name in JOINT_ORDER:
            result[name] = (0.0, 0.0, 0.0, 0.0, 0.0)
        return result
    landmarks = pose_landmarks_list[0]
    for name in JOINT_ORDER:
        if name == "neck":
            result[name] = _get_midpoint(landmarks, "left_shoulder", "right_shoulder", w, h)
        elif name == "mid_hip":
            result[name] = _get_midpoint(landmarks, "left_hip", "right_hip", w, h)
        else:
            result[name] = _get_point(landmarks, name, w, h)
    return result


POSE_CSV_HEADER = ["host_epoch", "t_rel", "frame_number", "fps"]
for _name in JOINT_ORDER:
    POSE_CSV_HEADER += [f"{_name}_x", f"{_name}_y", f"{_name}_confidence",
                         f"{_name}_x_norm", f"{_name}_y_norm"]


class LatestFrameReader:
    """Background camera reader that always keeps only the newest frame."""

    def __init__(self, url):
        self.url = url
        self.cap = None
        self._lock = threading.Lock()
        self._frame = None
        self._frame_recv_time = None
        self._frame_number = 0
        self._running = False
        self._thread = None
        self._connected = False

    def start(self):
        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        return self

    def _open(self):
        cap = cv2.VideoCapture(self.url)
        try:
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        except Exception:
            pass
        return cap

    def _loop(self):
        self.cap = self._open()
        while self._running:
            if self.cap is None or not self.cap.isOpened():
                self._connected = False
                time.sleep(1.0)
                self.cap = self._open()
                continue
            ok, frame = self.cap.read()
            if not ok or frame is None:
                self._connected = False
                try:
                    self.cap.release()
                except Exception:
                    pass
                time.sleep(1.0)
                self.cap = self._open()
                continue
            self._connected = True
            recv_time = time.time()
            with self._lock:
                self._frame = frame
                self._frame_recv_time = recv_time
                self._frame_number += 1

    def get_latest(self):
        with self._lock:
            if self._frame is None:
                return None, None, None
            return self._frame.copy(), self._frame_recv_time, self._frame_number

    def is_connected(self):
        return self._connected

    def stop(self):
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        if self.cap is not None:
            try:
                self.cap.release()
            except Exception:
                pass


class PoseCollector(threading.Thread):
    """Pulls frames from the phone stream, runs PoseLandmarker, appends one
    row per processed frame to a CSV, timestamped against the shared t0."""

    def __init__(self, camera_url, model_path, csv_path, start_event,
                 t0_holder, stop_event, display=False, flush_every=10):
        super().__init__(daemon=True)
        self.camera_url = camera_url
        self.model_path = model_path
        self.csv_path = csv_path
        self.start_event = start_event
        self.t0_holder = t0_holder
        self.stop_event = stop_event
        self.display = display
        self.flush_every = flush_every

        self.frame_count = 0
        self.last_fps = 0.0

    def run(self):
        base_options = mp_tasks.BaseOptions(model_asset_path=self.model_path)
        options = mp_vision.PoseLandmarkerOptions(
            base_options=base_options,
            running_mode=mp_vision.RunningMode.VIDEO,
            min_pose_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        landmarker = mp_vision.PoseLandmarker.create_from_options(options)
        reader = LatestFrameReader(self.camera_url).start()

        f = open(self.csv_path, "w", newline="")
        writer = csv.writer(f)
        writer.writerow(POSE_CSV_HEADER)

        self.start_event.wait()
        t0 = self.t0_holder["t0"]

        last_seen = -1
        fps = 0.0
        n_since_fps = 0
        t_last_fps = time.time()
        rows_since_flush = 0

        try:
            while not self.stop_event.is_set():
                frame, recv_time, frame_number = reader.get_latest()
                if frame is None:
                    time.sleep(0.05 if not reader.is_connected() else 0.005)
                    continue
                if frame_number == last_seen:
                    time.sleep(0.002)
                    continue
                last_seen = frame_number

                process_start = time.time()
                h, w = frame.shape[:2]
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB,
                                     data=np.ascontiguousarray(rgb))
                # Monotonically increasing ms timestamp required by VIDEO mode.
                ts_ms = int((process_start - t0) * 1000)
                results = landmarker.detect_for_video(mp_image, ts_ms)
                joints = extract_joints(results.pose_landmarks, w, h)

                n_since_fps += 1
                now = time.time()
                dt = now - t_last_fps
                if dt >= 0.5:
                    inst_fps = n_since_fps / dt
                    fps = inst_fps if fps == 0 else (0.2 * inst_fps + 0.8 * fps)
                    n_since_fps = 0
                    t_last_fps = now
                self.last_fps = fps
                self.frame_count += 1

                row = [f"{recv_time:.6f}", f"{recv_time - t0:.6f}", frame_number, f"{fps:.2f}"]
                for name in JOINT_ORDER:
                    x, y, c, xn, yn = joints[name]
                    row += [f"{x:.2f}", f"{y:.2f}", f"{c:.4f}", f"{xn:.6f}", f"{yn:.6f}"]
                writer.writerow(row)
                rows_since_flush += 1
                if rows_since_flush >= self.flush_every:
                    f.flush()
                    rows_since_flush = 0

                if self.display:
                    disp = frame.copy()
                    for a, b in [
                        ("nose", "neck"), ("neck", "right_shoulder"),
                        ("right_shoulder", "right_elbow"), ("right_elbow", "right_wrist"),
                        ("neck", "left_shoulder"), ("left_shoulder", "left_elbow"),
                        ("left_elbow", "left_wrist"), ("neck", "mid_hip"),
                        ("mid_hip", "right_hip"), ("right_hip", "right_knee"),
                        ("right_knee", "right_ankle"), ("mid_hip", "left_hip"),
                        ("left_hip", "left_knee"), ("left_knee", "left_ankle"),
                    ]:
                        xa, ya, ca, _, _ = joints[a]
                        xb, yb, cb, _, _ = joints[b]
                        if ca > 0 and cb > 0:
                            cv2.line(disp, (int(xa), int(ya)), (int(xb), int(yb)), (0, 255, 0), 2)
                    cv2.putText(disp, f"FPS {fps:.1f}", (10, 25),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
                    cv2.imshow("Pose (collecting)", disp)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        self.stop_event.set()
        finally:
            f.flush()
            f.close()
            reader.stop()
            landmarker.close()
            if self.display:
                cv2.destroyAllWindows()


# ============================================================================
# Main
# ============================================================================
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                  formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", default="/dev/ttyUSB0", help="Serial port of the CSI receiver")
    ap.add_argument("--baud", type=int, default=921600, help="Baud rate")
    ap.add_argument("--camera-url", default="https://192.168.1.68:8080/video", help="Phone MJPEG stream URL")
    ap.add_argument("--model", default="pose_landmarker.task", help="Path to PoseLandmarker .task model")
    ap.add_argument("--out-dir", default="./data", help="Directory to write CSVs into")
    ap.add_argument("--session", default=None, help="Session name (default: timestamp)")
    ap.add_argument("--duration", type=float, default=None, help="Auto-stop after N seconds")
    ap.add_argument("--display", action="store_true", help="Show a live preview window while collecting")
    ap.add_argument("--debug-csi", action="store_true", help="Print skipped/unparsed CSI lines")
    args = ap.parse_args()

    if not os.path.exists(args.model):
        raise SystemExit(
            f"[error] Model file not found: {args.model}\n"
            f"Download once with:\n  curl -L -o {args.model} "
            f"https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
            f"pose_landmarker_full/float16/latest/pose_landmarker_full.task"
        )

    os.makedirs(args.out_dir, exist_ok=True)
    session = args.session or datetime.now().strftime("%Y%m%d_%H%M%S")
    csi_csv = os.path.join(args.out_dir, f"{session}_csi.csv")
    pose_csv = os.path.join(args.out_dir, f"{session}_pose.csv")

    start_event = threading.Event()
    stop_event = threading.Event()
    t0_holder = {"t0": None}

    csi_thread = CSICollector(args.port, args.baud, csi_csv, start_event,
                               t0_holder, stop_event, debug=args.debug_csi)
    pose_thread = PoseCollector(args.camera_url, args.model, pose_csv,
                                 start_event, t0_holder, stop_event,
                                 display=args.display)

    print(f"[setup] CSI  -> {csi_csv}")
    print(f"[setup] Pose -> {pose_csv}")
    print("[setup] Opening serial port and camera stream ...")

    csi_thread.start()
    pose_thread.start()

    # Give both threads a moment to actually open their I/O before we mint
    # the shared t0 and release them -- keeps the "random late start" skew
    # small and roughly equal between the two streams.
    time.sleep(1.0)
    t0_holder["t0"] = time.time()
    start_event.set()
    print(f"[sync] t0 = {t0_holder['t0']:.6f}  (both streams timestamped relative to this)")
    print("[info] Collecting... Ctrl+C to stop.")

    try:
        t_start = time.time()
        while not stop_event.is_set():
            time.sleep(2.0)
            matched, total = csi_thread.stats()
            elapsed = time.time() - t_start
            print(f"[status] t={elapsed:6.1f}s  csi_packets={matched} (of {total} lines)  "
                  f"pose_frames={pose_thread.frame_count}  pose_fps={pose_thread.last_fps:.1f}")
            if args.duration is not None and elapsed >= args.duration:
                break
    except KeyboardInterrupt:
        print("\n[info] Stopping (Ctrl+C).")
    finally:
        stop_event.set()
        csi_thread.join(timeout=3.0)
        pose_thread.join(timeout=3.0)
        print("[info] Shutdown complete.")
        print(f"[done] CSI  rows: {csi_thread.stats()[0]}  -> {csi_csv}")
        print(f"[done] Pose rows: {pose_thread.frame_count}  -> {pose_csv}")


if __name__ == "__main__":
    main()