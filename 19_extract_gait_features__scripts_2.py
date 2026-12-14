# ============================================================
# CHAPTER 4 - GAIT FEATURE EXTRACTION FROM MEDIAPIPE LANDMARKS
# ============================================================

import os
import numpy as np
import pandas as pd


# ============================================================
# PATHS
# ============================================================

BASE_DIR = r"C:\Users\vicky\Gait_Analysis_Project"


LANDMARK_DIR = os.path.join(
    BASE_DIR,
    "output",
    "chapter4_results",
    "mediapipe_landmarks"
)


OUTPUT_DIR = os.path.join(
    BASE_DIR,
    "output",
    "chapter4_results"
)


OUTPUT_FILE = os.path.join(
    OUTPUT_DIR,
    "chapter4_feature_dataset.csv"
)


os.makedirs(
    OUTPUT_DIR,
    exist_ok=True
)



# ============================================================
# LANDMARK UTILITIES
# ============================================================


def distance(x1, y1, x2, y2):

    return np.sqrt(
        (x2-x1)**2 +
        (y2-y1)**2
    )



def velocity(data):

    return np.diff(
        data
    )



def acceleration(data):

    return np.diff(
        np.diff(data)
    )



# ============================================================
# FEATURE EXTRACTION
# ============================================================


def extract_features(df, video_id):


    features = {}


    features["video_id"] = video_id



    # --------------------------------------------------------
    # Frame information
    # --------------------------------------------------------

    features["frames"] = len(df)


    if "time" in df.columns:

        duration = (
            df["time"].iloc[-1]
            -
            df["time"].iloc[0]
        )

    else:

        duration = np.nan



    features["duration_seconds"] = duration



    # --------------------------------------------------------
    # Missing landmark handling
    # pandas 2.x / 3.x compatible
    # --------------------------------------------------------

    df = df.interpolate(
        limit_direction="both"
    )


    df = df.bfill()

    df = df.ffill()
    # ============================================================
# JOINT FEATURE EXTRACTION
# ============================================================


    # --------------------------------------------------------
    # Knee angle features
    # --------------------------------------------------------

    knee_columns = [

        "left_knee_x",
        "left_knee_y",
        "right_knee_x",
        "right_knee_y"

    ]


    if all(col in df.columns for col in knee_columns):


        features["left_knee_mean"] = (
            df["left_knee_y"]
            .mean()
        )


        features["right_knee_mean"] = (
            df["right_knee_y"]
            .mean()
        )


        features["left_knee_std"] = (
            df["left_knee_y"]
            .std()
        )


        features["right_knee_std"] = (
            df["right_knee_y"]
            .std()
        )


        features["left_knee_max"] = (
            df["left_knee_y"]
            .max()
        )


        features["right_knee_max"] = (
            df["right_knee_y"]
            .max()
        )


        features["left_knee_min"] = (
            df["left_knee_y"]
            .min()
        )


        features["right_knee_min"] = (
            df["right_knee_y"]
            .min()
        )



    # --------------------------------------------------------
    # Hip features
    # --------------------------------------------------------


    hip_columns = [

        "left_hip_x",
        "left_hip_y",
        "right_hip_x",
        "right_hip_y"

    ]


    if all(col in df.columns for col in hip_columns):


        features["left_hip_mean"] = (
            df["left_hip_y"]
            .mean()
        )


        features["right_hip_mean"] = (
            df["right_hip_y"]
            .mean()
        )


        features["left_hip_std"] = (
            df["left_hip_y"]
            .std()
        )


        features["right_hip_std"] = (
            df["right_hip_y"]
            .std()
        )



    # --------------------------------------------------------
    # Knee velocity
    # --------------------------------------------------------


    if "left_knee_x" in df.columns:


        left_velocity = velocity(
            df["left_knee_x"].values
        )


        right_velocity = velocity(
            df["right_knee_x"].values
        )


        features["left_knee_velocity_mean"] = (
            np.mean(
                np.abs(left_velocity)
            )
        )


        features["right_knee_velocity_mean"] = (
            np.mean(
                np.abs(right_velocity)
            )
        )



    # --------------------------------------------------------
    # Knee acceleration
    # --------------------------------------------------------


    if "left_knee_x" in df.columns:


        left_acc = acceleration(
            df["left_knee_x"].values
        )


        right_acc = acceleration(
            df["right_knee_x"].values
        )


        features["left_knee_acceleration_mean"] = (
            np.mean(
                np.abs(left_acc)
            )
        )


        features["right_knee_acceleration_mean"] = (
            np.mean(
                np.abs(right_acc)
            )
        )



    # --------------------------------------------------------
    # Step width estimation
    # --------------------------------------------------------


    if (

        "left_ankle_x" in df.columns

        and

        "right_ankle_x" in df.columns

    ):


        step_width = abs(

            df["left_ankle_x"]

            -

            df["right_ankle_x"]

        )


        features["mean_step_width"] = (
            step_width.mean()
        )


        features["std_step_width"] = (
            step_width.std()
        )



    # --------------------------------------------------------
    # Centre of mass estimation
    # --------------------------------------------------------


    com_x = []

    com_y = []



    required = [

        "left_hip_x",
        "right_hip_x",
        "left_hip_y",
        "right_hip_y"

    ]


    if all(c in df.columns for c in required):


        com_x = (

            df["left_hip_x"]

            +

            df["right_hip_x"]

        ) / 2



        com_y = (

            df["left_hip_y"]

            +

            df["right_hip_y"]

        ) / 2



        features["com_x_mean"] = (
            com_x.mean()
        )


        features["com_y_mean"] = (
            com_y.mean()
        )



    return features
# ============================================================
# MAIN PROGRAM
# ============================================================


if __name__ == "__main__":


    print("\n")
    print("="*60)
    print("CHAPTER 4 GAIT FEATURE EXTRACTION")
    print("="*60)



    landmark_files = sorted(
        [
            f for f in os.listdir(LANDMARK_DIR)
            if f.endswith("_landmarks.csv")
        ]
    )


    print(
        "Landmark files found:",
        len(landmark_files)
    )



    all_features = []



    # ========================================================
    # PROCESS EACH VIDEO
    # ========================================================


    for index, file in enumerate(landmark_files):


        print("\n" + "="*60)

        print(
            f"Video {index+1} / {len(landmark_files)}"
        )

        print(file)

        print("="*60)



        try:


            file_path = os.path.join(
                LANDMARK_DIR,
                file
            )



            # Load landmarks

            df = pd.read_csv(
                file_path
            )



            video_id = (
                file
                .replace("_landmarks.csv","")
            )



            features = extract_features(
                df,
                video_id
            )



            all_features.append(
                features
            )


            print(
                "✓ Features extracted"
            )



        except Exception as e:


            print(
                "Error:",
                e
            )



    # ========================================================
    # CREATE FINAL DATASET
    # ========================================================


    print("\nCreating Chapter 4 dataset...")



    feature_df = pd.DataFrame(
        all_features
    )



    feature_df.to_csv(
        OUTPUT_FILE,
        index=False
    )



    print("\n")
    print("="*60)
    print("CHAPTER 4 FEATURE EXTRACTION COMPLETE")
    print("="*60)



    print(
        "Videos processed:",
        len(feature_df)
    )



    print(
        "\nDataset saved:"
    )


    print(
        OUTPUT_FILE
    )



    print("\nPreview:")

    print(
        feature_df.head()
    )



    print("\nDONE")