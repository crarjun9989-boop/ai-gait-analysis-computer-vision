import os
import glob
import numpy as np
import pandas as pd

# ==========================================================
# PATHS
# ==========================================================

BASE_DIR = r"C:\Users\vicky\Gait_Analysis_Project"

LANDMARK_DIR = os.path.join(
    BASE_DIR,
    "output",
    "chapter4_results",
    "mediapipe_landmarks"
)

VIDEO_LIST = os.path.join(
    BASE_DIR,
    "output",
    "chapter4_results",
    "gavd_video_list.csv"
)

OUTPUT_DIR = os.path.join(
    BASE_DIR,
    "output",
    "chapter4_results"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)

OUTPUT_DATASET = os.path.join(
    OUTPUT_DIR,
    "chapter4_feature_dataset.csv"
)

# ==========================================================
# LOAD VIDEO INFORMATION
# ==========================================================

video_info = pd.read_csv(VIDEO_LIST)

print("=" * 60)
print("CHAPTER 4 FEATURE EXTRACTION")
print("=" * 60)
print()

csv_files = sorted(
    glob.glob(
        os.path.join(
            LANDMARK_DIR,
            "*_landmarks.csv"
        )
    )
)

print("Landmark files found:", len(csv_files))
print()

# ==========================================================
# ANGLE FUNCTION
# ==========================================================

def calculate_angle(a, b, c):

    a = np.array(a)
    b = np.array(b)
    c = np.array(c)

    ba = a - b
    bc = c - b

    cosine = np.dot(ba, bc) / (
        np.linalg.norm(ba) *
        np.linalg.norm(bc)
    )

    cosine = np.clip(
        cosine,
        -1.0,
        1.0
    )

    angle = np.degrees(
        np.arccos(cosine)
    )

    return angle

# ==========================================================
# CENTRE OF MASS
# ==========================================================

def compute_com(df):

    com_x = (
        df["left_hip_x"] +
        df["right_hip_x"] +
        df["left_shoulder_x"] +
        df["right_shoulder_x"]
    ) / 4

    com_y = (
        df["left_hip_y"] +
        df["right_hip_y"] +
        df["left_shoulder_y"] +
        df["right_shoulder_y"]
    ) / 4

    return com_x, com_y

# ==========================================================
# STEP WIDTH
# ==========================================================

def step_width(df):

    width = np.sqrt(

        (df["left_ankle_x"] -
         df["right_ankle_x"])**2 +

        (df["left_ankle_y"] -
         df["right_ankle_y"])**2

    )

    return width
# ==========================================================
# FEATURE EXTRACTION
# ==========================================================

feature_rows = []

for index, csv_file in enumerate(csv_files):

    print("=" * 60)
    print(f"Video {index + 1} / {len(csv_files)}")
    print(os.path.basename(csv_file))

    try:

        df = pd.read_csv(csv_file)

        if len(df) < 10:
            print("Skipped (too few frames)")
            continue

        # --------------------------------------------
        # Fill missing landmark values
        # --------------------------------------------

        df = df.interpolate(
            limit_direction="both"
        )

        df = df.fillna(method="bfill")
        df = df.fillna(method="ffill")

        # --------------------------------------------
        # Centre of Mass
        # --------------------------------------------

        com_x, com_y = compute_com(df)

        # --------------------------------------------
        # Step Width
        # --------------------------------------------

        width = step_width(df)

        # --------------------------------------------
        # Joint Angles
        # --------------------------------------------

        left_knee = []
        right_knee = []

        left_hip = []
        right_hip = []

        for _, row in df.iterrows():

            lk = calculate_angle(

                [row["left_hip_x"], row["left_hip_y"]],

                [row["left_knee_x"], row["left_knee_y"]],

                [row["left_ankle_x"], row["left_ankle_y"]]

            )

            rk = calculate_angle(

                [row["right_hip_x"], row["right_hip_y"]],

                [row["right_knee_x"], row["right_knee_y"]],

                [row["right_ankle_x"], row["right_ankle_y"]]

            )

            lh = calculate_angle(

                [row["left_shoulder_x"], row["left_shoulder_y"]],

                [row["left_hip_x"], row["left_hip_y"]],

                [row["left_knee_x"], row["left_knee_y"]]

            )

            rh = calculate_angle(

                [row["right_shoulder_x"], row["right_shoulder_y"]],

                [row["right_hip_x"], row["right_hip_y"]],

                [row["right_knee_x"], row["right_knee_y"]]

            )

            left_knee.append(lk)
            right_knee.append(rk)

            left_hip.append(lh)
            right_hip.append(rh)

        left_knee = np.array(left_knee)
        right_knee = np.array(right_knee)

        left_hip = np.array(left_hip)
        right_hip = np.array(right_hip)

        # --------------------------------------------
        # Velocity
        # --------------------------------------------

        left_knee_velocity = np.gradient(left_knee)

        right_knee_velocity = np.gradient(right_knee)

        # --------------------------------------------
        # Acceleration
        # --------------------------------------------

        left_knee_acceleration = np.gradient(
            left_knee_velocity
        )

        right_knee_acceleration = np.gradient(
            right_knee_velocity
        )

        # --------------------------------------------
        # Match video information
        # --------------------------------------------

        video_id = os.path.basename(csv_file)

        video_id = video_id.replace(
            "_landmarks.csv",
            ""
        )

        info = video_info[
            video_info["seq"] == video_id
        ]

        if len(info) == 0:
            gait = "Unknown"
            url = ""
        else:
            gait = info.iloc[0]["gait_pat"]
            url = info.iloc[0]["url"]
                    # --------------------------------------------------
        # SUMMARY FEATURES
        # --------------------------------------------------

        feature_rows.append({

            "video_id": video_id,

            "gait_category": gait,

            "youtube_url": url,

            "frames": len(df),

            "duration_seconds": df["time"].iloc[-1],

            # ---------------- Knee ----------------

            "left_knee_mean": np.mean(left_knee),
            "right_knee_mean": np.mean(right_knee),

            "left_knee_std": np.std(left_knee),
            "right_knee_std": np.std(right_knee),

            "left_knee_max": np.max(left_knee),
            "right_knee_max": np.max(right_knee),

            "left_knee_min": np.min(left_knee),
            "right_knee_min": np.min(right_knee),

            # ---------------- Hip ----------------

            "left_hip_mean": np.mean(left_hip),
            "right_hip_mean": np.mean(right_hip),

            "left_hip_std": np.std(left_hip),
            "right_hip_std": np.std(right_hip),

            # ---------------- Velocity ----------------

            "left_knee_velocity_mean":
                np.mean(np.abs(left_knee_velocity)),

            "right_knee_velocity_mean":
                np.mean(np.abs(right_knee_velocity)),

            # ---------------- Acceleration ----------------

            "left_knee_acceleration_mean":
                np.mean(np.abs(left_knee_acceleration)),

            "right_knee_acceleration_mean":
                np.mean(np.abs(right_knee_acceleration)),

            # ---------------- Step Width ----------------

            "mean_step_width": np.mean(width),
            "std_step_width": np.std(width),

            # ---------------- Centre of Mass ----------------

            "com_x_mean": np.mean(com_x),
            "com_y_mean": np.mean(com_y)

        })

        print("✓ Features extracted")

    except Exception as e:

        print("Error:", e)

        continue


# ==========================================================
# SAVE FINAL DATASET
# ==========================================================

chapter4 = pd.DataFrame(feature_rows)

chapter4.to_csv(
    OUTPUT_DATASET,
    index=False
)

print()
print("=" * 60)
print("CHAPTER 4 FEATURE EXTRACTION COMPLETE")
print("=" * 60)

print()
print("Videos processed :", len(chapter4))
print()

print("Dataset saved:")
print(OUTPUT_DATASET)

print()

print(chapter4.head())

print()
print("DONE")