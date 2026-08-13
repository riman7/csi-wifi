import cv2
import pandas as pd
import numpy as np

# =========================
# SETTINGS
# =========================

CSV_FILE = "pose_data.csv"
OUTPUT_VIDEO = "pose_simulation.mp4"

WIDTH = 640
HEIGHT = 480
FPS = 25

# =========================
# LOAD CSV
# =========================

df = pd.read_csv(CSV_FILE)

# =========================
# POSE CONNECTIONS
# =========================

connections = [
    ("nose", "neck"),

    # Right arm
    ("neck", "right_shoulder"),
    ("right_shoulder", "right_elbow"),
    ("right_elbow", "right_wrist"),

    # Left arm
    ("neck", "left_shoulder"),
    ("left_shoulder", "left_elbow"),
    ("left_elbow", "left_wrist"),

    # Torso
    ("neck", "mid_hip"),

    # Right leg
    ("mid_hip", "right_hip"),
    ("right_hip", "right_knee"),
    ("right_knee", "right_ankle"),

    # Left leg
    ("mid_hip", "left_hip"),
    ("left_hip", "left_knee"),
    ("left_knee", "left_ankle"),
]

# =========================
# VIDEO WRITER
# =========================

fourcc = cv2.VideoWriter_fourcc(*"mp4v")

video = cv2.VideoWriter(
    OUTPUT_VIDEO,
    fourcc,
    FPS,
    (WIDTH, HEIGHT)
)

# =========================
# HELPER FUNCTION
# =========================

def get_point(row, joint):

    x = row[f"{joint}_x_norm"]
    y = row[f"{joint}_y_norm"]
    confidence = row[f"{joint}_confidence"]

    # Joint wasn't detected
    if confidence <= 0:
        return None

    # Convert normalized coordinates
    px = int(x * WIDTH)
    py = int(y * HEIGHT)

    return (px, py)


# =========================
# GENERATE VIDEO
# =========================

for _, row in df.iterrows():

    # Black background
    frame = np.zeros(
        (HEIGHT, WIDTH, 3),
        dtype=np.uint8
    )

    # -------------------------
    # Draw bones
    # -------------------------

    for joint1, joint2 in connections:

        p1 = get_point(row, joint1)
        p2 = get_point(row, joint2)

        if p1 is None or p2 is None:
            continue

        cv2.line(
            frame,
            p1,
            p2,
            (255, 255, 255),
            3
        )

    # -------------------------
    # Draw joints
    # -------------------------

    joints = set()

    for joint1, joint2 in connections:
        joints.add(joint1)
        joints.add(joint2)

    for joint in joints:

        point = get_point(row, joint)

        if point is None:
            continue

        cv2.circle(
            frame,
            point,
            5,
            (255, 255, 255),
            -1
        )

    # -------------------------
    # Frame number
    # -------------------------

    frame_number = int(row["frame_number"])

    cv2.putText(
        frame,
        f"Frame: {frame_number}",
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2
    )

    # -------------------------
    # Write frame
    # -------------------------

    video.write(frame)


# =========================
# CLEANUP
# =========================

video.release()

print("Video generated!")
print(f"Saved as: {OUTPUT_VIDEO}")