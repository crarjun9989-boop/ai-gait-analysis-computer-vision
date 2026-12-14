# ============================================================
# GAIT CLASSIFICATION APPLICATION
# Data-Driven Gait Pattern Analysis Using Video
#
# IMPORTANT:
# - Uses MediaPipe Tasks Pose Landmarker API
# - Compatible with newer MediaPipe installations where
#   mp.solutions.pose may not exist
# - Uses the trained K-Means model and scaler from Chapter 4
# - Extracts the same 14 features used during clustering
# - Handles monotonically increasing timestamps
# - Provides a screening-style gait analysis result
# - NOT a medical diagnosis
# ============================================================


import os
import sys
import cv2
import math
import joblib
import numpy as np
import pandas as pd
import tkinter as tk

from tkinter import filedialog
from tkinter import messagebox
from tkinter import ttk

import mediapipe as mp


# ============================================================
# APPLICATION INFORMATION
# ============================================================

PROJECT_TITLE = (
    "Data-Driven Gait Variability and Symmetry Analysis Using Video"
)

WINDOW_TITLE = "Gait Classification and Clinical Screening Support"


# ============================================================
# PROJECT PATHS
# ============================================================

SCRIPT_DIR = os.path.dirname(
    os.path.abspath(__file__)
)

ANALYSIS_DIR = os.path.dirname(
    SCRIPT_DIR
)

PROJECT_ROOT = os.path.abspath(
    os.path.join(
        ANALYSIS_DIR,
        ".."
    )
)

OUTPUT_DIR = os.path.join(
    PROJECT_ROOT,
    "output"
)

CHAPTER4_DIR = os.path.join(
    OUTPUT_DIR,
    "chapter4_results"
)

CLUSTERING_DIR = os.path.join(
    CHAPTER4_DIR,
    "clustering"
)

MODEL_DIR = os.path.join(
    CLUSTERING_DIR,
    "models"
)

CLASSIFICATION_OUTPUT_DIR = os.path.join(
    OUTPUT_DIR,
    "new_video_classification"
)

os.makedirs(
    CLASSIFICATION_OUTPUT_DIR,
    exist_ok=True
)


# ============================================================
# MODEL PATHS
# ============================================================

KMEANS_MODEL_PATH = os.path.join(
    MODEL_DIR,
    "kmeans_model.pkl"
)

SCALER_PATH = os.path.join(
    MODEL_DIR,
    "scaler.pkl"
)


# ============================================================
# FEATURE ORDER
#
# THIS MUST MATCH THE ORDER USED IN CHAPTER 4
# ============================================================

FEATURE_NAMES = [

    "frames",

    "duration_seconds",

    "left_knee_mean",

    "right_knee_mean",

    "left_knee_std",

    "right_knee_std",

    "left_knee_velocity_mean",

    "right_knee_velocity_mean",

    "left_knee_acceleration_mean",

    "right_knee_acceleration_mean",

    "mean_step_width",

    "std_step_width",

    "com_x_mean",

    "com_y_mean"
]


# ============================================================
# GLOBAL VARIABLES
# ============================================================

selected_video_path = None

kmeans_model = None

scaler = None

pose_landmarker = None


# ============================================================
# SEARCH FOR POSE LANDMARKER MODEL
# ============================================================

def find_pose_model():

    possible_paths = [

        os.path.join(
            SCRIPT_DIR,
            "pose_landmarker_full.task"
        ),

        os.path.join(
            SCRIPT_DIR,
            "pose_landmarker_lite.task"
        ),

        os.path.join(
            ANALYSIS_DIR,
            "pose_landmarker_full.task"
        ),

        os.path.join(
            PROJECT_ROOT,
            "models",
            "pose_landmarker_full.task"
        ),

        os.path.join(
            PROJECT_ROOT,
            "models",
            "pose_landmarker_lite.task"
        )
    ]

    for path in possible_paths:

        if os.path.exists(path):

            return path

    for root, dirs, files in os.walk(PROJECT_ROOT):

        for file in files:

            if file.endswith(".task"):

                if "pose_landmarker" in file.lower():

                    return os.path.join(
                        root,
                        file
                    )

    return None


# ============================================================
# LOAD K-MEANS MODEL AND SCALER
# ============================================================

def load_classification_models():

    global kmeans_model
    global scaler

    print("\n" + "=" * 70)
    print("LOADING TRAINED GAIT CLASSIFICATION MODELS")
    print("=" * 70)

    print("\nK-Means Model Path:")
    print(KMEANS_MODEL_PATH)

    print("\nScaler Path:")
    print(SCALER_PATH)

    if not os.path.exists(KMEANS_MODEL_PATH):

        raise FileNotFoundError(
            "\nK-Means model was not found.\n\n"
            f"Expected:\n{KMEANS_MODEL_PATH}\n\n"
            "Please run:\n"
            "24_advanced_clustering_analysis.py"
        )

    if not os.path.exists(SCALER_PATH):

        raise FileNotFoundError(
            "\nScaler was not found.\n\n"
            f"Expected:\n{SCALER_PATH}\n\n"
            "Please run:\n"
            "24_advanced_clustering_analysis.py"
        )

    print("\nLoading K-Means model...")

    kmeans_model = joblib.load(
        KMEANS_MODEL_PATH
    )

    print("K-Means model loaded successfully.")

    print("\nLoading scaler...")

    scaler = joblib.load(
        SCALER_PATH
    )

    print("Scaler loaded successfully.")

    print("\nNumber of clusters:")

    print(
        kmeans_model.n_clusters
    )

    print("\nFeatures expected:")

    if hasattr(
        scaler,
        "feature_names_in_"
    ):

        for i, feature in enumerate(
            scaler.feature_names_in_,
            start=1
        ):

            print(
                f"{i}. {feature}"
            )

    else:

        for i, feature in enumerate(
            FEATURE_NAMES,
            start=1
        ):

            print(
                f"{i}. {feature}"
            )

    print("\nModels loaded successfully.")

    return (
        kmeans_model,
        scaler
    )


# ============================================================
# INITIALISE MEDIAPIPE TASKS POSE LANDMARKER
# ============================================================

def initialise_pose_landmarker():

    global pose_landmarker

    print("\n" + "=" * 70)
    print("INITIALISING POSE LANDMARKER")
    print("=" * 70)

    model_path = find_pose_model()

    if model_path is None:

        raise FileNotFoundError(
            "\nPose Landmarker model was not found.\n\n"
            "Expected a file such as:\n"
            "pose_landmarker_full.task\n\n"
            "Place the model in either:\n"
            f"{SCRIPT_DIR}\n\n"
            "or:\n"
            f"{PROJECT_ROOT}\\models"
        )

    print("\nPose model found:")

    print(model_path)

    BaseOptions = (
        mp.tasks.BaseOptions
    )

    PoseLandmarker = (
        mp.tasks.vision.PoseLandmarker
    )

    PoseLandmarkerOptions = (
        mp.tasks.vision.PoseLandmarkerOptions
    )

    VisionRunningMode = (
        mp.tasks.vision.RunningMode
    )

    options = PoseLandmarkerOptions(

        base_options=BaseOptions(
            model_asset_path=model_path
        ),

        running_mode=VisionRunningMode.VIDEO,

        num_poses=1,

        min_pose_detection_confidence=0.4,

        min_pose_presence_confidence=0.4,

        min_tracking_confidence=0.4
    )

    pose_landmarker = (
        PoseLandmarker.create_from_options(
            options
        )
    )

    print(
        "\nPose Landmarker initialised successfully."
    )

    return pose_landmarker


# ============================================================
# SAFE NUMERIC FUNCTIONS
# ============================================================

def safe_mean(values):

    if values is None:

        return 0.0

    if len(values) == 0:

        return 0.0

    values = np.asarray(
        values,
        dtype=float
    )

    values = values[
        np.isfinite(values)
    ]

    if len(values) == 0:

        return 0.0

    return float(
        np.mean(values)
    )


def safe_std(values):

    if values is None:

        return 0.0

    if len(values) == 0:

        return 0.0

    values = np.asarray(
        values,
        dtype=float
    )

    values = values[
        np.isfinite(values)
    ]

    if len(values) < 2:

        return 0.0

    return float(
        np.std(values)
    )


def safe_difference(values, fps):

    if values is None:

        return np.array([])

    if len(values) < 2:

        return np.array([])

    values = np.asarray(
        values,
        dtype=float
    )

    dt = 1.0 / max(
        fps,
        1.0
    )

    result = np.diff(
        values
    ) / dt

    result = result[
        np.isfinite(result)
    ]

    return result


# ============================================================
# CALCULATE KNEE ANGLE
# ============================================================

def calculate_angle(
    point_a,
    point_b,
    point_c
):

    a = np.array(
        point_a,
        dtype=float
    )

    b = np.array(
        point_b,
        dtype=float
    )

    c = np.array(
        point_c,
        dtype=float
    )

    vector_ba = a - b

    vector_bc = c - b

    denominator = (
        np.linalg.norm(vector_ba)
        *
        np.linalg.norm(vector_bc)
    )

    if denominator < 1e-10:

        return 0.0

    cosine_value = (
        np.dot(
            vector_ba,
            vector_bc
        )
        /
        denominator
    )

    cosine_value = np.clip(
        cosine_value,
        -1.0,
        1.0
    )

    angle = np.degrees(
        np.arccos(
            cosine_value
        )
    )

    return float(
        angle
    )


# ============================================================
# EXTRACT FEATURES FROM VIDEO
# ============================================================

def extract_gait_features(video_path):

    global pose_landmarker

    if pose_landmarker is None:

        raise RuntimeError(
            "Pose Landmarker is not initialised."
        )

    print("\n" + "=" * 70)
    print("EXTRACTING GAIT FEATURES")
    print("=" * 70)

    print("\nVideo:")

    print(video_path)

    capture = cv2.VideoCapture(
        video_path
    )

    if not capture.isOpened():

        raise RuntimeError(
            "Unable to open the selected video."
        )

    total_frames = int(
        capture.get(
            cv2.CAP_PROP_FRAME_COUNT
        )
    )

    fps = float(
        capture.get(
            cv2.CAP_PROP_FPS
        )
    )

    if fps <= 0:

        fps = 30.0

    width = int(
        capture.get(
            cv2.CAP_PROP_FRAME_WIDTH
        )
    )

    height = int(
        capture.get(
            cv2.CAP_PROP_FRAME_HEIGHT
        )
    )

    duration_seconds = (
        total_frames / fps
        if fps > 0
        else 0.0
    )

    print("\nVideo information:")

    print(
        f"Total Frames: {total_frames}"
    )

    print(
        f"FPS: {fps:.2f}"
    )

    print(
        f"Resolution: {width} x {height}"
    )

    print(
        f"Duration: {duration_seconds:.2f} seconds"
    )

    left_knee_angles = []

    right_knee_angles = []

    left_step_width_values = []

    com_x_values = []

    com_y_values = []

    frame_index = 0

    successful_pose_frames = 0

    previous_timestamp_ms = -1

    process_every_n_frames = 1

    while True:

        success, frame = capture.read()

        if not success:

            break

        if (
            frame_index
            %
            process_every_n_frames
            != 0
        ):

            frame_index += 1

            continue

        rgb_frame = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        timestamp_ms = int(
            (frame_index / fps)
            *
            1000
        )

        if timestamp_ms <= previous_timestamp_ms:

            timestamp_ms = (
                previous_timestamp_ms
                +
                1
            )

        previous_timestamp_ms = (
            timestamp_ms
        )

        try:

            mp_image = mp.Image(

                image_format=(
                    mp.ImageFormat.SRGB
                ),

                data=rgb_frame
            )

            detection_result = (
                pose_landmarker.detect_for_video(

                    mp_image,

                    timestamp_ms
                )
            )

        except Exception as error:

            print(
                f"\nFrame {frame_index} skipped:"
            )

            print(error)

            frame_index += 1

            continue

        if (
            detection_result.pose_landmarks
            and
            len(
                detection_result.pose_landmarks
            )
            > 0
        ):

            landmarks = (
                detection_result.pose_landmarks[0]
            )

            successful_pose_frames += 1

            try:

                # MediaPipe landmark indices
                #
                # 23 = LEFT_HIP
                # 25 = LEFT_KNEE
                # 27 = LEFT_ANKLE
                #
                # 24 = RIGHT_HIP
                # 26 = RIGHT_KNEE
                # 28 = RIGHT_ANKLE

                left_hip = (
                    landmarks[23]
                )

                left_knee = (
                    landmarks[25]
                )

                left_ankle = (
                    landmarks[27]
                )

                right_hip = (
                    landmarks[24]
                )

                right_knee = (
                    landmarks[26]
                )

                right_ankle = (
                    landmarks[28]
                )

                left_knee_angle = (
                    calculate_angle(

                        (
                            left_hip.x,
                            left_hip.y
                        ),

                        (
                            left_knee.x,
                            left_knee.y
                        ),

                        (
                            left_ankle.x,
                            left_ankle.y
                        )
                    )
                )

                right_knee_angle = (
                    calculate_angle(

                        (
                            right_hip.x,
                            right_hip.y
                        ),

                        (
                            right_knee.x,
                            right_knee.y
                        ),

                        (
                            right_ankle.x,
                            right_ankle.y
                        )
                    )
                )

                left_knee_angles.append(
                    left_knee_angle
                )

                right_knee_angles.append(
                    right_knee_angle
                )

                step_width = abs(

                    left_ankle.x

                    -

                    right_ankle.x
                )

                left_step_width_values.append(
                    step_width
                )

                body_points = [

                    left_hip,

                    right_hip,

                    left_knee,

                    right_knee,

                    left_ankle,

                    right_ankle
                ]

                com_x = safe_mean(

                    [
                        point.x
                        for point
                        in body_points
                    ]
                )

                com_y = safe_mean(

                    [
                        point.y
                        for point
                        in body_points
                    ]
                )

                com_x_values.append(
                    com_x
                )

                com_y_values.append(
                    com_y
                )

            except Exception as error:

                print(
                    f"\nFeature extraction error "
                    f"at frame {frame_index}:"
                )

                print(error)

        frame_index += 1

    capture.release()

    print("\n" + "=" * 70)
    print("POSE EXTRACTION SUMMARY")
    print("=" * 70)

    print(
        f"Video Frames: {total_frames}"
    )

    print(
        f"Pose Detected Frames: "
        f"{successful_pose_frames}"
    )

    pose_detection_percentage = (

        (
            successful_pose_frames
            /
            max(total_frames, 1)
        )

        *
        100.0
    )

    print(
        f"Pose Detection Rate: "
        f"{pose_detection_percentage:.2f}%"
    )

    if successful_pose_frames < 5:

        raise RuntimeError(

            "Insufficient pose landmarks were detected.\n\n"

            "Please use a video where:\n"

            "- The full body is visible\n"

            "- The person is walking\n"

            "- Lighting is sufficient\n"

            "- The camera is stable\n"

            "- Legs are visible\n"

            "- The video is not heavily blurred"
        )

    # ========================================================
    # VELOCITY
    # ========================================================

    left_knee_velocity = safe_difference(

        left_knee_angles,

        fps
    )

    right_knee_velocity = safe_difference(

        right_knee_angles,

        fps
    )

    # ========================================================
    # ACCELERATION
    # ========================================================

    left_knee_acceleration = safe_difference(

        left_knee_velocity,

        fps
    )

    right_knee_acceleration = safe_difference(

        right_knee_velocity,

        fps
    )

    # ========================================================
    # CREATE FEATURE DICTIONARY
    # ========================================================

    features = {

        "frames": float(
            total_frames
        ),

        "duration_seconds": float(
            duration_seconds
        ),

        "left_knee_mean": safe_mean(
            left_knee_angles
        ),

        "right_knee_mean": safe_mean(
            right_knee_angles
        ),

        "left_knee_std": safe_std(
            left_knee_angles
        ),

        "right_knee_std": safe_std(
            right_knee_angles
        ),

        "left_knee_velocity_mean": safe_mean(
            np.abs(
                left_knee_velocity
            )
        ),

        "right_knee_velocity_mean": safe_mean(
            np.abs(
                right_knee_velocity
            )
        ),

        "left_knee_acceleration_mean": safe_mean(
            np.abs(
                left_knee_acceleration
            )
        ),

        "right_knee_acceleration_mean": safe_mean(
            np.abs(
                right_knee_acceleration
            )
        ),

        "mean_step_width": safe_mean(
            left_step_width_values
        ),

        "std_step_width": safe_std(
            left_step_width_values
        ),

        "com_x_mean": safe_mean(
            com_x_values
        ),

        "com_y_mean": safe_mean(
            com_y_values
        )
    }

    feature_dataframe = pd.DataFrame(

        [features],

        columns=FEATURE_NAMES
    )

    print("\n" + "=" * 70)
    print("EXTRACTED FEATURES")
    print("=" * 70)

    print(
        feature_dataframe.T
    )

    return (

        feature_dataframe,

        pose_detection_percentage,

        successful_pose_frames
    )


# ============================================================
# CALCULATE DISTANCES
# ============================================================

def calculate_cluster_distances(
    scaled_features
):

    global kmeans_model

    centres = (
        kmeans_model.cluster_centers_
    )

    distances = []

    for centre in centres:

        distance = np.linalg.norm(

            scaled_features[0]

            -

            centre
        )

        distances.append(
            float(distance)
        )

    return np.array(
        distances
    )


# ============================================================
# CONFIDENCE CALCULATION
# ============================================================

def calculate_confidence(
    distances
):

    sorted_distances = np.sort(
        distances
    )

    nearest_distance = (
        float(sorted_distances[0])
    )

    if len(sorted_distances) < 2:

        return 50.0, 0.0

    second_distance = (
        float(sorted_distances[1])
    )

    # Separation from nearest competing cluster
    separation = (

        (
            second_distance
            -
            nearest_distance
        )

        /
        max(
            second_distance,
            1e-10
        )

        *
        100.0
    )

    separation = max(
        0.0,
        min(
            100.0,
            separation
        )
    )

    # Convert distance to a bounded score
    distance_score = 100.0 / (

        1.0

        +

        nearest_distance
    )

    # Combined relative confidence
    confidence = (

        0.70
        *
        separation

        +

        0.30
        *
        distance_score
    )

    confidence = max(
        0.0,
        min(
            100.0,
            confidence
        )
    )

    return (

        float(confidence),

        float(separation)
    )


# ============================================================
# CONFIDENCE LEVEL
# ============================================================

def get_confidence_level(
    confidence
):

    if confidence >= 70:

        return "High"

    elif confidence >= 40:

        return "Moderate"

    else:

        return "Low"


# ============================================================
# CLUSTER DESCRIPTION
# ============================================================

def get_cluster_description(
    cluster_id
):

    descriptions = {

        0: (
            "Cluster 0 - Data-driven gait pattern group 0"
        ),

        1: (
            "Cluster 1 - Data-driven gait pattern group 1"
        ),

        2: (
            "Cluster 2 - Data-driven gait pattern group 2"
        ),

        3: (
            "Cluster 3 - Data-driven gait pattern group 3"
        ),

        4: (
            "Cluster 4 - Data-driven gait pattern group 4"
        )
    }

    return descriptions.get(

        int(cluster_id),

        f"Cluster {cluster_id} - "
        "Data-driven gait pattern group"
    )


# ============================================================
# GAIT SCREENING INTERPRETATION
#
# THIS IS NOT A CLINICAL DIAGNOSIS
# ============================================================

def generate_screening_interpretation(
    features
):

    left_mean = float(
        features[
            "left_knee_mean"
        ].iloc[0]
    )

    right_mean = float(
        features[
            "right_knee_mean"
        ].iloc[0]
    )

    left_std = float(
        features[
            "left_knee_std"
        ].iloc[0]
    )

    right_std = float(
        features[
            "right_knee_std"
        ].iloc[0]
    )

    left_velocity = float(
        features[
            "left_knee_velocity_mean"
        ].iloc[0]
    )

    right_velocity = float(
        features[
            "right_knee_velocity_mean"
        ].iloc[0]
    )

    knee_difference = abs(

        left_mean

        -

        right_mean
    )

    variability_difference = abs(

        left_std

        -

        right_std
    )

    velocity_difference = abs(

        left_velocity

        -

        right_velocity
    )

    observations = []

    if knee_difference < 5:

        observations.append(

            "Left and right mean knee movement "
            "appears relatively symmetrical."
        )

    else:

        observations.append(

            "There is a measurable left-right difference "
            "in average knee movement."
        )

    if variability_difference < 5:

        observations.append(

            "Left and right knee movement variability "
            "appears relatively similar."
        )

    else:

        observations.append(

            "There is a measurable difference in movement "
            "variability between the two sides."
        )

    if velocity_difference < 10:

        observations.append(

            "Average knee movement velocity appears "
            "relatively balanced between sides."
        )

    else:

        observations.append(

            "Average knee movement velocity differs "
            "between the left and right sides."
        )

    return observations


# ============================================================
# SAVE RESULTS
# ============================================================

def save_classification_results(

    video_path,

    features,

    scaled_features,

    cluster_id,

    cluster_description,

    distances,

    confidence,

    separation_confidence,

    confidence_level,

    pose_detection_rate,

    successful_pose_frames,

    screening_observations
):

    print("\n" + "=" * 70)
    print("SAVING CLASSIFICATION RESULTS")
    print("=" * 70)

    # ========================================================
    # EXTRACTED FEATURES
    # ========================================================

    extracted_features_path = os.path.join(

        CLASSIFICATION_OUTPUT_DIR,

        "new_video_extracted_features.csv"
    )

    features.to_csv(

        extracted_features_path,

        index=False
    )

    # ========================================================
    # SCALED FEATURES
    # ========================================================

    scaled_dataframe = pd.DataFrame(

        scaled_features,

        columns=FEATURE_NAMES
    )

    scaled_features_path = os.path.join(

        CLASSIFICATION_OUTPUT_DIR,

        "new_video_scaled_features.csv"
    )

    scaled_dataframe.to_csv(

        scaled_features_path,

        index=False
    )

    # ========================================================
    # CLASSIFICATION RESULT
    # ========================================================

    result_data = {

        "video_name": [

            os.path.basename(
                video_path
            )
        ],

        "predicted_cluster": [

            int(cluster_id)
        ],

        "classification": [

            cluster_description
        ],

        "relative_confidence_percent": [

            float(confidence)
        ],

        "separation_confidence_percent": [

            float(
                separation_confidence
            )
        ],

        "confidence_level": [

            confidence_level
        ],

        "pose_detection_rate_percent": [

            float(
                pose_detection_rate
            )
        ],

        "successful_pose_frames": [

            int(
                successful_pose_frames
            )
        ]
    }

    for index, distance in enumerate(
        distances
    ):

        result_data[
            f"distance_to_cluster_{index}"
        ] = [

            float(distance)
        ]

    result_dataframe = pd.DataFrame(
        result_data
    )

    classification_result_path = os.path.join(

        CLASSIFICATION_OUTPUT_DIR,

        "new_video_classification_result.csv"
    )

    result_dataframe.to_csv(

        classification_result_path,

        index=False
    )

    # ========================================================
    # TEXT REPORT
    # ========================================================

    report_path = os.path.join(

        CLASSIFICATION_OUTPUT_DIR,

        "new_video_classification_report.txt"
    )

    with open(

        report_path,

        "w",

        encoding="utf-8"

    ) as report:

        report.write(
            "=" * 70 + "\n"
        )

        report.write(
            "GAIT VIDEO ANALYSIS REPORT\n"
        )

        report.write(
            "=" * 70 + "\n\n"
        )

        report.write(
            f"Project: {PROJECT_TITLE}\n\n"
        )

        report.write(
            f"Video: "
            f"{os.path.basename(video_path)}\n\n"
        )

        report.write(
            f"Predicted Cluster: "
            f"{cluster_id}\n"
        )

        report.write(
            f"Classification: "
            f"{cluster_description}\n"
        )

        report.write(
            f"Relative Confidence: "
            f"{confidence:.2f}%\n"
        )

        report.write(
            f"Separation Confidence: "
            f"{separation_confidence:.2f}%\n"
        )

        report.write(
            f"Confidence Level: "
            f"{confidence_level}\n\n"
        )

        report.write(
            f"Pose Detection Rate: "
            f"{pose_detection_rate:.2f}%\n"
        )

        report.write(
            f"Successful Pose Frames: "
            f"{successful_pose_frames}\n\n"
        )

        report.write(
            "CLUSTER DISTANCES\n"
        )

        report.write(
            "-" * 70 + "\n"
        )

        for index, distance in enumerate(
            distances
        ):

            report.write(

                f"Cluster {index}: "
                f"{distance:.6f}\n"
            )

        report.write(
            "\nSCREENING OBSERVATIONS\n"
        )

        report.write(
            "-" * 70 + "\n"
        )

        for observation in (
            screening_observations
        ):

            report.write(
                f"- {observation}\n"
            )

        report.write(
            "\nIMPORTANT LIMITATION\n"
        )

        report.write(
            "-" * 70 + "\n"
        )

        report.write(

            "This application performs data-driven "
            "video gait analysis and unsupervised "
            "cluster classification. The output is "
            "not a clinical diagnosis and must not "
            "be used as a substitute for assessment "
            "by a qualified healthcare professional.\n"
        )

    return (

        extracted_features_path,

        scaled_features_path,

        classification_result_path,

        report_path
    )


# ============================================================
# MAIN CLASSIFICATION FUNCTION
# ============================================================

def classify_video(
    video_path
):

    global kmeans_model
    global scaler

    if kmeans_model is None:

        raise RuntimeError(
            "K-Means model is not loaded."
        )

    if scaler is None:

        raise RuntimeError(
            "Scaler is not loaded."
        )

    # ========================================================
    # EXTRACT FEATURES
    # ========================================================

    (
        features,

        pose_detection_rate,

        successful_pose_frames

    ) = extract_gait_features(
        video_path
    )

    # ========================================================
    # SCALE FEATURES
    # ========================================================

    scaled_features = scaler.transform(
        features
    )

    # ========================================================
    # PREDICT CLUSTER
    # ========================================================

    predicted_cluster = int(

        kmeans_model.predict(
            scaled_features
        )[0]
    )

    # ========================================================
    # DISTANCES
    # ========================================================

    distances = calculate_cluster_distances(
        scaled_features
    )

    # ========================================================
    # CONFIDENCE
    # ========================================================

    (
        confidence,

        separation_confidence

    ) = calculate_confidence(
        distances
    )

    confidence_level = (
        get_confidence_level(
            confidence
        )
    )

    # ========================================================
    # DESCRIPTION
    # ========================================================

    classification = (
        get_cluster_description(
            predicted_cluster
        )
    )

    # ========================================================
    # SCREENING OBSERVATIONS
    # ========================================================

    screening_observations = (
        generate_screening_interpretation(
            features
        )
    )

    # ========================================================
    # SAVE OUTPUT
    # ========================================================

    saved_paths = (
        save_classification_results(

            video_path,

            features,

            scaled_features,

            predicted_cluster,

            classification,

            distances,

            confidence,

            separation_confidence,

            confidence_level,

            pose_detection_rate,

            successful_pose_frames,

            screening_observations
        )
    )

    return {

        "cluster": predicted_cluster,

        "classification": classification,

        "confidence": confidence,

        "separation_confidence": (
            separation_confidence
        ),

        "confidence_level": confidence_level,

        "distances": distances,

        "features": features,

        "pose_detection_rate": (
            pose_detection_rate
        ),

        "successful_pose_frames": (
            successful_pose_frames
        ),

        "screening_observations": (
            screening_observations
        ),

        "saved_paths": saved_paths
    }


# ============================================================
# GUI APPLICATION
# ============================================================

class GaitClassificationApp:


    def __init__(
        self,
        root
    ):

        self.root = root

        self.root.title(
            WINDOW_TITLE
        )

        self.root.geometry(
            "1000x780"
        )

        self.root.minsize(
            900,
            650
        )

        self.video_path = None

        # ====================================================
        # MAIN TITLE
        # ====================================================

        title_label = tk.Label(

            root,

            text=PROJECT_TITLE,

            font=(
                "Arial",
                18,
                "bold"
            ),

            wraplength=900
        )

        title_label.pack(
            pady=15
        )

        subtitle_label = tk.Label(

            root,

            text=(
                "Upload a walking video to extract gait "
                "features and classify the video using "
                "the trained Chapter 4 K-Means model."
            ),

            font=(
                "Arial",
                10
            ),

            wraplength=900
        )

        subtitle_label.pack(
            pady=5
        )

        # ====================================================
        # BUTTON FRAME
        # ====================================================

        button_frame = tk.Frame(
            root
        )

        button_frame.pack(
            pady=15
        )

        self.select_button = ttk.Button(

            button_frame,

            text="Select Video",

            command=self.select_video
        )

        self.select_button.grid(

            row=0,

            column=0,

            padx=10
        )

        self.analyse_button = ttk.Button(

            button_frame,

            text="Analyse and Classify Video",

            command=self.analyse_video
        )

        self.analyse_button.grid(

            row=0,

            column=1,

            padx=10
        )

        # ====================================================
        # VIDEO PATH
        # ====================================================

        self.video_label = tk.Label(

            root,

            text="No video selected",

            font=(
                "Arial",
                10
            ),

            wraplength=900
        )

        self.video_label.pack(
            pady=10
        )

        # ====================================================
        # PROGRESS BAR
        # ====================================================

        self.progress = ttk.Progressbar(

            root,

            mode="indeterminate",

            length=500
        )

        self.progress.pack(
            pady=10
        )

        # ====================================================
        # RESULT TEXT
        # ====================================================

        result_frame = tk.Frame(
            root
        )

        result_frame.pack(

            fill="both",

            expand=True,

            padx=20,

            pady=10
        )

        scrollbar = tk.Scrollbar(
            result_frame
        )

        scrollbar.pack(

            side="right",

            fill="y"
        )

        self.result_text = tk.Text(

            result_frame,

            wrap="word",

            font=(
                "Consolas",
                10
            ),

            yscrollcommand=(
                scrollbar.set
            )
        )

        self.result_text.pack(

            side="left",

            fill="both",

            expand=True
        )

        scrollbar.config(

            command=(
                self.result_text.yview
            )
        )

        # ====================================================
        # DISCLAIMER
        # ====================================================

        disclaimer = tk.Label(

            root,

            text=(
                "Important: This is a research-based gait "
                "analysis and cluster classification tool. "
                "It does not provide a medical diagnosis."
            ),

            font=(
                "Arial",
                9
            ),

            wraplength=900
        )

        disclaimer.pack(
            pady=10
        )

        # ====================================================
        # STARTUP MESSAGE
        # ====================================================

        self.write_result(

            "Application ready.\n\n"

            "Models loaded from:\n"

            f"{MODEL_DIR}\n\n"

            "Select a walking video and click "
            "'Analyse and Classify Video'."
        )


    # ========================================================
    # WRITE RESULT
    # ========================================================

    def write_result(
        self,
        text
    ):

        self.result_text.delete(
            "1.0",
            tk.END
        )

        self.result_text.insert(
            tk.END,
            text
        )


    # ========================================================
    # SELECT VIDEO
    # ========================================================

    def select_video(
        self
    ):

        file_path = (
            filedialog.askopenfilename(

                title="Select Walking Video",

                filetypes=[

                    (
                        "Video Files",

                        "*.mp4 *.avi *.mov *.mkv *.wmv"
                    ),

                    (
                        "All Files",

                        "*.*"
                    )
                ]
            )
        )

        if not file_path:

            return

        self.video_path = file_path

        self.video_label.config(

            text=(
                "Selected Video:\n"
                +
                file_path
            )
        )

        self.write_result(

            "VIDEO SELECTED\n"
            +
            "=" * 70
            +
            "\n\n"

            +
            f"{file_path}\n\n"

            +
            "Ready for gait analysis."
        )


    # ========================================================
    # ANALYSE VIDEO
    # ========================================================

    def analyse_video(
        self
    ):

        if not self.video_path:

            messagebox.showwarning(

                "No Video Selected",

                "Please select a walking video first."
            )

            return

        try:

            self.progress.start()

            self.root.update()

            self.write_result(

                "PROCESSING VIDEO...\n\n"

                "1. Reading video\n"

                "2. Detecting body pose landmarks\n"

                "3. Calculating knee kinematics\n"

                "4. Calculating movement velocity\n"

                "5. Calculating movement acceleration\n"

                "6. Extracting gait features\n"

                "7. Scaling features\n"

                "8. Predicting K-Means cluster\n"

                "9. Generating screening observations\n"

                "10. Saving results\n\n"

                "Please wait..."
            )

            self.root.update()

            result = classify_video(
                self.video_path
            )

            distances = result[
                "distances"
            ]

            features = result[
                "features"
            ]

            observations = result[
                "screening_observations"
            ]

            output = []

            output.append(
                "=" * 70
            )

            output.append(
                "GAIT CLASSIFICATION RESULT"
            )

            output.append(
                "=" * 70
            )

            output.append(
                ""
            )

            output.append(
                "VIDEO:"
            )

            output.append(

                os.path.basename(
                    self.video_path
                )
            )

            output.append(
                ""
            )

            output.append(
                "DATA-DRIVEN CLASSIFICATION:"
            )

            output.append(
                result[
                    "classification"
                ]
            )

            output.append(
                ""
            )

            output.append(
                "PREDICTED CLUSTER:"
            )

            output.append(
                str(
                    result[
                        "cluster"
                    ]
                )
            )

            output.append(
                ""
            )

            output.append(
                "RELATIVE CONFIDENCE:"
            )

            output.append(

                f"{result['confidence']:.2f}%"
            )

            output.append(
                ""
            )

            output.append(
                "SEPARATION CONFIDENCE:"
            )

            output.append(

                f"{result['separation_confidence']:.2f}%"
            )

            output.append(
                ""
            )

            output.append(
                "CONFIDENCE LEVEL:"
            )

            output.append(
                result[
                    "confidence_level"
                ]
            )

            output.append(
                ""
            )

            output.append(
                "POSE DETECTION RATE:"
            )

            output.append(

                f"{result['pose_detection_rate']:.2f}%"
            )

            output.append(
                ""
            )

            output.append(
                "SUCCESSFUL POSE FRAMES:"
            )

            output.append(

                str(
                    result[
                        "successful_pose_frames"
                    ]
                )
            )

            output.append(
                ""
            )

            output.append(
                "-" * 70
            )

            output.append(
                "GAIT SCREENING OBSERVATIONS"
            )

            output.append(
                "-" * 70
            )

            for observation in observations:

                output.append(
                    f"• {observation}"
                )

            output.append(
                ""
            )

            output.append(
                "-" * 70
            )

            output.append(
                "EXTRACTED GAIT FEATURES"
            )

            output.append(
                "-" * 70
            )

            for feature_name in FEATURE_NAMES:

                value = float(

                    features[
                        feature_name
                    ].iloc[0]
                )

                output.append(

                    f"{feature_name}: "
                    f"{value:.6f}"
                )

            output.append(
                ""
            )

            output.append(
                "-" * 70
            )

            output.append(
                "DISTANCE TO EACH CLUSTER"
            )

            output.append(
                "-" * 70
            )

            for cluster_index, distance in enumerate(
                distances
            ):

                output.append(

                    f"Cluster {cluster_index}: "
                    f"{distance:.6f}"
                )

            output.append(
                ""
            )

            output.append(
                "-" * 70
            )

            output.append(
                "SAVED OUTPUT FILES"
            )

            output.append(
                "-" * 70
            )

            output.append(

                f"Extracted features:\n"
                f"{result['saved_paths'][0]}"
            )

            output.append(
                ""
            )

            output.append(

                f"Scaled features:\n"
                f"{result['saved_paths'][1]}"
            )

            output.append(
                ""
            )

            output.append(

                f"Classification result:\n"
                f"{result['saved_paths'][2]}"
            )

            output.append(
                ""
            )

            output.append(

                f"Analysis report:\n"
                f"{result['saved_paths'][3]}"
            )

            output.append(
                ""
            )

            output.append(
                "=" * 70
            )

            output.append(
                "IMPORTANT"
            )

            output.append(
                "=" * 70
            )

            output.append(
                ""
            )

            output.append(

                "The predicted result is an "
                "unsupervised data-driven cluster."
            )

            output.append(
                ""
            )

            output.append(

                "This application does not identify or "
                "diagnose diseases from a video."
            )

            output.append(
                ""
            )

            output.append(

                "If there are concerns about walking, "
                "pain, weakness, balance, falls, or "
                "neurological symptoms, assessment by "
                "an appropriately qualified healthcare "
                "professional is required."
            )

            self.write_result(

                "\n".join(
                    output
                )
            )

            messagebox.showinfo(

                "Analysis Completed",

                "Gait video analysis completed "
                "successfully.\n\n"

                f"Predicted Cluster: "
                f"{result['cluster']}\n"

                f"Confidence: "
                f"{result['confidence']:.2f}%\n"

                f"Level: "
                f"{result['confidence_level']}"
            )

        except Exception as error:

            error_message = (

                "ANALYSIS ERROR\n"
                +
                "=" * 70
                +
                "\n\n"

                +
                str(error)
            )

            self.write_result(
                error_message
            )

            messagebox.showerror(

                "Analysis Error",

                str(error)
            )

            print(
                "\nERROR:"
            )

            print(error)

        finally:

            self.progress.stop()


# ============================================================
# MAIN PROGRAM
# ============================================================

def main():

    global pose_landmarker

    print("\n" + "=" * 70)
    print(PROJECT_TITLE.upper())
    print("=" * 70)

    print("\nPython executable:")

    print(
        sys.executable
    )

    print("\nScript directory:")

    print(
        SCRIPT_DIR
    )

    print("\nProject root:")

    print(
        PROJECT_ROOT
    )

    try:

        load_classification_models()

        initialise_pose_landmarker()

    except Exception as error:

        print("\nAPPLICATION STARTUP ERROR:\n")

        print(error)

        root = tk.Tk()

        root.withdraw()

        messagebox.showerror(

            "Startup Error",

            str(error)
        )

        root.destroy()

        return

    root = tk.Tk()

    application = GaitClassificationApp(
        root
    )

    root.mainloop()

    if pose_landmarker is not None:

        try:

            pose_landmarker.close()

        except Exception:

            pass


# ============================================================
# RUN APPLICATION
# ============================================================

if __name__ == "__main__":

    main()