"""
Real-time human pose estimation from a phone camera stream, using
MediaPipe's Tasks PoseLandmarker on a laptop. Designed as ground-truth/
reference pose data for a WiFi CSI-based pose estimation project (paired
with an ESP32 CSI receiver observing the same person).

------------------------------------------------------------------------
WHY THIS VERSION EXISTS (migration note)
------------------------------------------------------------------------
The old `mp.solutions.pose` API (used in earlier drafts of this script) has
been removed from current MediaPipe releases -- Google deprecated the
legacy "Solutions" API in 2023 and has since finished stripping it out of
the Python package, which is why you were getting:

    AttributeError: module 'mediapipe' has no attribute 'solutions'

This version uses the actively-maintained Tasks API (`PoseLandmarker`)
instead. It's the same underlying BlazePose 33-point landmark topology, so
landmark indices (0=nose, 11/12=shoulders, 13/14=elbows, 15/16=wrists,
23/24=hips, 25/26=knees, 27/28=ankles) are unchanged -- only the API
surface is different.

ONE-TIME SETUP -- you need a .task model file, run this once:

    curl -L -o pose_landmarker.task \
      https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task

(Use pose_landmarker_lite.task instead of _full if you need more FPS on
weaker hardware, or _heavy for max accuracy.)

------------------------------------------------------------------------
JOINTS USED (from MediaPipe's 33-point BlazePose landmark model)
------------------------------------------------------------------------
Landmark indices used directly:
 0  NOSE
11  LEFT_SHOULDER      12  RIGHT_SHOULDER
13  LEFT_ELBOW         14  RIGHT_ELBOW
15  LEFT_WRIST         16  RIGHT_WRIST
23  LEFT_HIP           24  RIGHT_HIP
25  LEFT_KNEE          26  RIGHT_KNEE
27  LEFT_ANKLE         28  RIGHT_ANKLE

MediaPipe has no single "neck" or "mid_hip" landmark (unlike OpenPose's
BODY_25). To keep the same 15-joint output shape as a BODY_25-style dataset,
"neck" and "mid_hip" are DERIVED as the midpoint of the two shoulders / two
hips respectively. Their confidence is the minimum of the two source
landmarks' visibility scores (if either shoulder/hip is unreliable, the
derived point is unreliable too).

Each landmark comes back from PoseLandmarker already NORMALIZED to [0, 1]
in image-relative coordinates (can slightly exceed 0/1 if a joint is just
outside the frame). Pixel coordinates are computed as x_norm * frame_width,
y_norm * frame_height.

PoseLandmarker reports a per-landmark "visibility" score (roughly: how
likely this point is visible/estimated reliably), used here in place of
OpenPose's "confidence". Points below CONFIDENCE_THRESHOLD are zeroed out
rather than reported as unreliable coordinates.

------------------------------------------------------------------------
PIPELINE OVERVIEW
------------------------------------------------------------------------
Phone (IP Webcam app or similar) --MJPEG/HTTP--> OpenCV VideoCapture
        --> background reader thread (always overwrites a single
            "latest frame" slot, never queues)
        --> main loop pulls the latest frame, timestamps it as close to
            "just grabbed from the network" as this pipeline allows
        --> frame wrapped as an mp.Image, handed to PoseLandmarker's
            detect_for_video() with a monotonically increasing timestamp
        --> 15 joints (13 direct + 2 derived) extracted, visibility-gated,
            normalized coordinates read directly from PoseLandmarker
        --> skeleton + FPS/latency overlay drawn and shown with cv2.imshow
        --> optionally appended as one row to a CSV for later ML use

LATENCY NOTE: because the stream is MJPEG-over-HTTP, there is no reliable
hardware/camera-side capture timestamp available to OpenCV -- the phone app
does not embed one in the stream. The "timestamp" recorded here is the
wall-clock time at which the frame was pulled out of the shared buffer on
the laptop, which includes phone encoding time + WiFi transit time +
OpenCV's internal decode time (typically small, but not zero and not
perfectly constant). This is the best true "acquisition time" estimate
available without modifying the phone-side app. The estimated "buffer
latency" printed on screen is time-in-buffer, i.e. how old the frame was
when the reader thread put it there vs. when the main loop picked it up --
it is a lower bound on true end-to-end latency, not an exact value.
"""

import argparse
import csv
import os
import threading
import time
from collections import OrderedDict

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_tasks
from mediapipe.tasks.python import vision as mp_vision

# ============================================================================
# CONFIGURATION
# ============================================================================

# Phone camera MJPEG stream URL (e.g. from the "IP Webcam" Android app).
PHONE_STREAM_URL = "https://192.168.1.68:8080/video"

# Path to the downloaded PoseLandmarker .task model file (see setup note above).
MODEL_PATH = "pose_landmarker.task"

# Minimum visibility score to trust a landmark. Below this, the point (or a
# derived point built from it) is reported as (0, 0, 0) rather than used.
CONFIDENCE_THRESHOLD = 0.5

# ============================================================================
# BlazePose landmark indices for the joints we care about
# (same topology as the old mp.solutions.pose.PoseLandmark enum, just as
# plain ints since that enum is no longer exposed the same way)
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

# Output joint order (kept identical to a BODY_25-style layout so existing
# downstream/ML code expecting this column order doesn't need to change).
JOINT_ORDER = [
    "nose", "neck",
    "right_shoulder", "right_elbow", "right_wrist",
    "left_shoulder", "left_elbow", "left_wrist",
    "mid_hip",
    "right_hip", "right_knee", "right_ankle",
    "left_hip", "left_knee", "left_ankle",
]

# Skeleton connections for drawing, expressed as joint-name pairs.
SKELETON_EDGES = [
    ("nose", "neck"),
    ("neck", "right_shoulder"), ("right_shoulder", "right_elbow"), ("right_elbow", "right_wrist"),
    ("neck", "left_shoulder"), ("left_shoulder", "left_elbow"), ("left_elbow", "left_wrist"),
    ("neck", "mid_hip"),
    ("mid_hip", "right_hip"), ("right_hip", "right_knee"), ("right_knee", "right_ankle"),
    ("mid_hip", "left_hip"), ("left_hip", "left_knee"), ("left_knee", "left_ankle"),
]


# ============================================================================
# Threaded, latest-frame-only camera reader (unchanged from original)
# ============================================================================
class LatestFrameReader:
    """
    Continuously reads frames from a VideoCapture in a background thread and
    keeps only the most recently read frame. The main/processing loop never
    sees a backlog: if it's slower than the camera, old frames are simply
    overwritten and dropped rather than queued.
    """

    def __init__(self, url):
        self.url = url
        self.cap = None
        self._lock = threading.Lock()
        self._frame = None
        self._frame_recv_time = None  # wall-clock time the reader thread got this frame
        self._frame_number = 0
        self._running = False
        self._thread = None
        self._connected = False

    def start(self):
        self._running = True
        self._thread = threading.Thread(target=self._reader_loop, daemon=True)
        self._thread.start()
        return self

    def _open_capture(self):
        cap = cv2.VideoCapture(self.url)
        try:
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        except Exception:
            pass
        return cap

    def _reader_loop(self):
        self.cap = self._open_capture()
        reconnect_delay = 1.0

        while self._running:
            if self.cap is None or not self.cap.isOpened():
                self._connected = False
                print(f"[camera] Not connected to {self.url}, retrying in {reconnect_delay:.0f}s...")
                time.sleep(reconnect_delay)
                self.cap = self._open_capture()
                continue

            ok, frame = self.cap.read()
            if not ok or frame is None:
                self._connected = False
                print("[camera] Frame read failed (stream may have dropped). Reconnecting...")
                try:
                    self.cap.release()
                except Exception:
                    pass
                time.sleep(reconnect_delay)
                self.cap = self._open_capture()
                continue

            self._connected = True
            recv_time = time.time()
            with self._lock:
                self._frame = frame
                self._frame_recv_time = recv_time
                self._frame_number += 1
            # No sleep here: we want to drain the stream as fast as the
            # phone sends frames, so the "latest frame" slot stays fresh.

    def get_latest(self):
        """Returns (frame, recv_time, frame_number) for the most recent frame, or (None, None, None)."""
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


# ============================================================================
# Keypoint extraction helpers
# ============================================================================
def _get_point(landmarks, name, frame_w, frame_h):
    """Returns (x_px, y_px, conf, x_norm, y_norm) for a directly-mapped landmark."""
    lm = landmarks[LM_IDX[name]]
    # visibility should be present on Tasks-API landmarks; fall back to 1.0
    # defensively in case a given model/version omits it.
    conf = getattr(lm, "visibility", 1.0)
    if conf < CONFIDENCE_THRESHOLD:
        return (0.0, 0.0, 0.0, 0.0, 0.0)
    x_norm, y_norm = lm.x, lm.y
    return (x_norm * frame_w, y_norm * frame_h, conf, x_norm, y_norm)


def _get_midpoint(landmarks, name_a, name_b, frame_w, frame_h):
    """Derives a joint (e.g. neck, mid_hip) as the midpoint of two landmarks."""
    lm_a = landmarks[LM_IDX[name_a]]
    lm_b = landmarks[LM_IDX[name_b]]
    conf = min(getattr(lm_a, "visibility", 1.0), getattr(lm_b, "visibility", 1.0))
    if conf < CONFIDENCE_THRESHOLD:
        return (0.0, 0.0, 0.0, 0.0, 0.0)
    x_norm = (lm_a.x + lm_b.x) / 2.0
    y_norm = (lm_a.y + lm_b.y) / 2.0
    return (x_norm * frame_w, y_norm * frame_h, conf, x_norm, y_norm)


def extract_joints(pose_landmarks_list, frame_w, frame_h):
    """
    pose_landmarks_list: result.pose_landmarks from PoseLandmarker -- a list
        of detected people, each a list of 33 NormalizedLandmark objects.
        Empty list if no person was detected this frame.
    Returns an OrderedDict: joint_name -> (x, y, conf, x_norm, y_norm) in
    original frame pixel space, with low-confidence points zeroed out.
    """
    result = OrderedDict()

    if not pose_landmarks_list:
        for name in JOINT_ORDER:
            result[name] = (0.0, 0.0, 0.0, 0.0, 0.0)
        return result

    # Take the first detected person only (matches the old single-person
    # mp.solutions.pose behavior).
    landmarks = pose_landmarks_list[0]

    for name in JOINT_ORDER:
        if name == "neck":
            result[name] = _get_midpoint(landmarks, "left_shoulder", "right_shoulder", frame_w, frame_h)
        elif name == "mid_hip":
            result[name] = _get_midpoint(landmarks, "left_hip", "right_hip", frame_w, frame_h)
        else:
            result[name] = _get_point(landmarks, name, frame_w, frame_h)

    return result


def draw_skeleton(frame, joints, fps, latency_ms, connected):
    for a, b in SKELETON_EDGES:
        xa, ya, ca, _, _ = joints[a]
        xb, yb, cb, _, _ = joints[b]
        if ca > 0 and cb > 0:
            cv2.line(frame, (int(xa), int(ya)), (int(xb), int(yb)), (0, 255, 0), 2)

    for name, (x, y, c, _, _) in joints.items():
        if c > 0:
            cv2.circle(frame, (int(x), int(y)), 4, (0, 0, 255), -1)

    status_color = (0, 255, 0) if connected else (0, 0, 255)
    status_text = "LIVE" if connected else "DISCONNECTED"
    cv2.putText(frame, status_text, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, status_color, 2)
    cv2.putText(frame, f"FPS: {fps:.1f}", (10, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
    if latency_ms is not None:
        cv2.putText(frame, f"Buffer latency: {latency_ms:.0f} ms", (10, 85),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
    return frame


# ============================================================================
# CSV logging
# ============================================================================
def build_csv_header():
    header = ["timestamp", "frame_number", "fps"]
    for name in JOINT_ORDER:
        header += [f"{name}_x", f"{name}_y", f"{name}_confidence",
                   f"{name}_x_norm", f"{name}_y_norm"]
    return header


def build_csv_row(timestamp, frame_number, fps, joints):
    row = [f"{timestamp:.6f}", frame_number, f"{fps:.2f}"]
    for name in JOINT_ORDER:
        x, y, c, xn, yn = joints[name]
        row += [f"{x:.2f}", f"{y:.2f}", f"{c:.4f}", f"{xn:.6f}", f"{yn:.6f}"]
    return row


# ============================================================================
# Main
# ============================================================================
def main():
    parser = argparse.ArgumentParser(description="Phone camera -> MediaPipe PoseLandmarker real-time extraction")
    parser.add_argument("--url", default=PHONE_STREAM_URL, help="Phone MJPEG stream URL")
    parser.add_argument("--model", default=MODEL_PATH, help="Path to the PoseLandmarker .task model file")
    parser.add_argument("--csv", default=None, help="Path to write a CSV of per-frame pose data")
    parser.add_argument("--no-display", action="store_true", help="Don't open a live preview window")
    args = parser.parse_args()

    if not os.path.exists(args.model):
        raise SystemExit(
            f"[error] Model file not found: {args.model}\n"
            f"Download it once with:\n"
            f"  curl -L -o {args.model} "
            f"https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
            f"pose_landmarker_full/float16/latest/pose_landmarker_full.task"
        )

    # VIDEO running mode: synchronous, one result per detect_for_video() call,
    # driven by a monotonically increasing timestamp -- fits this pull-based
    # frame loop much more simply than the async LIVE_STREAM mode would.
    base_options = mp_tasks.BaseOptions(model_asset_path=args.model)
    options = mp_vision.PoseLandmarkerOptions(
        base_options=base_options,
        running_mode=mp_vision.RunningMode.VIDEO,
        min_pose_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    landmarker = mp_vision.PoseLandmarker.create_from_options(options)

    reader = LatestFrameReader(args.url).start()

    csv_file = None
    csv_writer = None
    if args.csv:
        is_new = not os.path.exists(args.csv)
        csv_file = open(args.csv, "a", newline="")
        csv_writer = csv.writer(csv_file)
        if is_new:
            csv_writer.writerow(build_csv_header())
        print(f"[csv] Logging pose data to {args.csv}")

    print(f"[camera] Connecting to phone stream at {args.url} ...")
    print("[info] Press 'q' in the video window (or Ctrl+C in the terminal) to stop.")

    last_frame_number_seen = -1
    fps = 0.0
    fps_smooth_alpha = 0.2
    frame_count = 0
    t_last_fps_calc = time.time()
    t_start = time.time()

    try:
        while True:
            frame, recv_time, frame_number = reader.get_latest()

            if frame is None:
                time.sleep(0.05 if not reader.is_connected() else 0.005)
                continue

            # Skip re-processing the same frame if the reader hasn't produced
            # a new one yet (avoids burning CPU re-running inference on a
            # stale frame while we wait for the network).
            if frame_number == last_frame_number_seen:
                time.sleep(0.002)
                continue
            last_frame_number_seen = frame_number

            process_start = time.time()
            frame_h, frame_w = frame.shape[:2]

            # PoseLandmarker expects an mp.Image in RGB.
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb_frame))

            # Timestamp must be monotonically increasing (ms) for VIDEO mode.
            timestamp_ms = int((process_start - t_start) * 1000)
            results = landmarker.detect_for_video(mp_image, timestamp_ms)

            joints = extract_joints(results.pose_landmarks, frame_w, frame_h)

            now = time.time()
            latency_ms = (process_start - recv_time) * 1000.0  # time frame sat in buffer before processing

            frame_count += 1
            dt = now - t_last_fps_calc
            if dt >= 0.5:
                inst_fps = frame_count / dt
                fps = inst_fps if fps == 0 else (fps_smooth_alpha * inst_fps + (1 - fps_smooth_alpha) * fps)
                frame_count = 0
                t_last_fps_calc = now

            if csv_writer is not None:
                csv_writer.writerow(build_csv_row(recv_time, frame_number, fps, joints))
                csv_file.flush()

            if not args.no_display:
                display_frame = draw_skeleton(frame.copy(), joints, fps, latency_ms, reader.is_connected())
                cv2.imshow("Phone Camera - MediaPipe Pose", display_frame)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break

    except KeyboardInterrupt:
        print("\n[info] Stopping (Ctrl+C received).")
    finally:
        reader.stop()
        landmarker.close()
        if csv_file is not None:
            csv_file.close()
        cv2.destroyAllWindows()
        print("[info] Shutdown complete.")


if __name__ == "__main__":
    main()