import cv2
import urllib.request
from pathlib import Path

import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision


# ============================================================
# FIGURE 2.4 - RAW 2D POSE LANDMARKS
# Parkinson's Disease Gait Video
# MediaPipe 0.10.35 - Tasks API
# ============================================================


# ------------------------------------------------------------
# PROJECT PATHS
# ------------------------------------------------------------

BASE = Path(r"C:\Users\vicky\Gait_Analysis_Project")

VIDEO = (
    BASE
    / "videos"
    / "parkinson-s-disease-gait-example-ytshorts.savetube.vip.mp4"
)

OUTPUT_DIR = BASE / "output" / "figures" / "chapter-2"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = OUTPUT_DIR / "Fig2_4_Raw_2D_Pose_Landmarks.png"

MODEL_FILE = BASE / "models" / "pose_landmarker_full.task"


# ------------------------------------------------------------
# MEDIA PIPE MODEL
# ------------------------------------------------------------

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "pose_landmarker/pose_landmarker_full/1/"
    "pose_landmarker_full.task"
)


print("=" * 65)
print("FIGURE 2.4 - RAW 2D POSE LANDMARKS")
print("Parkinson's Disease Gait Video")
print("=" * 65)


# ------------------------------------------------------------
# CHECK VIDEO
# ------------------------------------------------------------

if not VIDEO.exists():

    raise FileNotFoundError(
        f"\nVideo not found:\n{VIDEO}"
    )

print(f"\nVideo found:")
print(VIDEO)


# ------------------------------------------------------------
# DOWNLOAD POSE MODEL IF REQUIRED
# ------------------------------------------------------------

MODEL_FILE.parent.mkdir(parents=True, exist_ok=True)

if not MODEL_FILE.exists():

    print("\nPose Landmarker model not found.")
    print("Downloading MediaPipe Pose Landmarker model...")

    urllib.request.urlretrieve(
        MODEL_URL,
        MODEL_FILE
    )

    print("Model downloaded successfully.")

else:

    print("\nPose Landmarker model already exists.")


# ------------------------------------------------------------
# OPEN VIDEO
# ------------------------------------------------------------

cap = cv2.VideoCapture(str(VIDEO))

if not cap.isOpened():

    raise RuntimeError(
        "\nCould not open the Parkinson's gait video."
    )


total_frames = int(
    cap.get(cv2.CAP_PROP_FRAME_COUNT)
)

fps = cap.get(
    cv2.CAP_PROP_FPS
)

duration = (
    total_frames / fps
    if fps > 0
    else 0
)


print(f"\nTotal frames : {total_frames}")
print(f"FPS          : {fps:.2f}")
print(f"Duration     : {duration:.2f} seconds")


# ------------------------------------------------------------
# SELECT REPRESENTATIVE FRAME
# ------------------------------------------------------------

# Start at approximately the middle of the video.
target_frame = total_frames // 2

cap.set(
    cv2.CAP_PROP_POS_FRAMES,
    target_frame
)

success, frame = cap.read()

if not success:

    cap.release()

    raise RuntimeError(
        "Could not read the selected video frame."
    )


frame_number = target_frame

time_seconds = (
    frame_number / fps
    if fps > 0
    else 0
)


print(f"\nSelected frame : {frame_number}")
print(f"Time           : {time_seconds:.2f} seconds")


# ------------------------------------------------------------
# CONVERT FRAME
# ------------------------------------------------------------

rgb_frame = cv2.cvtColor(
    frame,
    cv2.COLOR_BGR2RGB
)

mp_image = mp.Image(
    image_format=mp.ImageFormat.SRGB,
    data=rgb_frame
)


# ------------------------------------------------------------
# CREATE POSE LANDMARKER
# ------------------------------------------------------------

base_options = python.BaseOptions(
    model_asset_path=str(MODEL_FILE)
)

options = vision.PoseLandmarkerOptions(

    base_options=base_options,

    running_mode=vision.RunningMode.IMAGE,

    num_poses=1,

    min_pose_detection_confidence=0.5,

    min_pose_presence_confidence=0.5,

    min_tracking_confidence=0.5
)


# ------------------------------------------------------------
# RUN POSE ESTIMATION
# ------------------------------------------------------------

print("\nRunning MediaPipe Pose Landmarker...")

with vision.PoseLandmarker.create_from_options(
    options
) as landmarker:

    result = landmarker.detect(mp_image)


# ------------------------------------------------------------
# CHECK DETECTION
# ------------------------------------------------------------

if not result.pose_landmarks:

    cap.release()

    raise RuntimeError(
        "\nMediaPipe could not detect a person "
        "in the selected frame.\n\n"
        "We can change the selected frame if necessary."
    )


landmarks = result.pose_landmarks[0]

print(
    f"\nDetected {len(landmarks)} pose landmarks."
)


# ------------------------------------------------------------
# DRAW LANDMARKS
# ------------------------------------------------------------

annotated = frame.copy()

height, width = annotated.shape[:2]


# MediaPipe Pose connections
POSE_CONNECTIONS = [

    (0, 1), (1, 2), (2, 3), (3, 7),
    (0, 4), (4, 5), (5, 6), (6, 8),

    (9, 10),

    (11, 12),

    (11, 13),
    (13, 15),

    (12, 14),
    (14, 16),

    (11, 23),
    (12, 24),

    (23, 24),

    (23, 25),
    (25, 27),

    (24, 26),
    (26, 28),

    (27, 29),
    (29, 31),

    (28, 30),
    (30, 32),

    (15, 17),
    (15, 19),
    (15, 21),

    (16, 18),
    (16, 20),
    (16, 22),

    (27, 29),
    (28, 30)
]


# ------------------------------------------------------------
# DRAW SKELETON CONNECTIONS
# ------------------------------------------------------------

for start_idx, end_idx in POSE_CONNECTIONS:

    start = landmarks[start_idx]

    end = landmarks[end_idx]

    x1 = int(start.x * width)
    y1 = int(start.y * height)

    x2 = int(end.x * width)
    y2 = int(end.y * height)

    cv2.line(
        annotated,
        (x1, y1),
        (x2, y2),
        (255, 0, 0),
        3,
        cv2.LINE_AA
    )


# ------------------------------------------------------------
# DRAW LANDMARK POINTS
# ------------------------------------------------------------

for idx, landmark in enumerate(landmarks):

    x = int(landmark.x * width)

    y = int(landmark.y * height)

    cv2.circle(
        annotated,
        (x, y),
        5,
        (0, 255, 0),
        -1,
        cv2.LINE_AA
    )


# ------------------------------------------------------------
# ADD INFORMATION
# ------------------------------------------------------------

cv2.putText(
    annotated,
    "MediaPipe 2D Pose Landmarks",
    (30, 40),
    cv2.FONT_HERSHEY_SIMPLEX,
    1.0,
    (255, 255, 255),
    2,
    cv2.LINE_AA
)


cv2.putText(
    annotated,
    f"Frame: {frame_number} | Time: {time_seconds:.2f} s",
    (30, 80),
    cv2.FONT_HERSHEY_SIMPLEX,
    0.8,
    (255, 255, 255),
    2,
    cv2.LINE_AA
)


# ------------------------------------------------------------
# SAVE FIGURE
# ------------------------------------------------------------

success = cv2.imwrite(
    str(OUTPUT_FILE),
    annotated
)

cap.release()


if not success:

    raise RuntimeError(
        "Could not save the output figure."
    )


# ------------------------------------------------------------
# COMPLETE
# ------------------------------------------------------------

print("\n" + "=" * 65)
print("SUCCESS")
print("=" * 65)

print("\nRaw 2D pose figure saved to:")

print(OUTPUT_FILE)

print("\nThis figure is intended for:")

print("Section 2.3.1 - Raw 2D Pose Landmarks")

print("=" * 65)