# ============================================================
# 25_new_video_gait_classification.py
#
# CLASSIFY A NEW GAIT VIDEO USING:
#   1. MediaPipe Pose
#   2. Same 14 gait features used in Chapter 4
#   3. Saved StandardScaler
#   4. Saved K-Means model
#
# OUTPUT:
#   - Classified cluster
#   - Cluster distances in SCALED feature space
#   - Relative cluster probabilities
#   - Extracted feature CSV
#   - Classification result CSV
#   - Text report
# ============================================================

import os
import sys
import cv2
import joblib
import numpy as np
import pandas as pd

from tkinter import Tk
from tkinter import filedialog

import mediapipe as mp


# ============================================================
# PROJECT PATHS
# ============================================================

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

# scripts is inside analysis_v2
# PROJECT_ROOT should be:
# C:\Users\vicky\Gait_Analysis_Project
PROJECT_ROOT = os.path.abspath(
    os.path.join(SCRIPT_DIR, "..", "..")
)

OUTPUT_DIR = os.path.join(
    PROJECT_ROOT,
    "output"
)

CLUSTERING_DIR = os.path.join(
    OUTPUT_DIR,
    "chapter4_results",
    "clustering"
)

MODEL_DIR = os.path.join(
    CLUSTERING_DIR,
    "models"
)

KMEANS_MODEL_PATH = os.path.join(
    MODEL_DIR,
    "kmeans_model.pkl"
)

SCALER_PATH = os.path.join(
    MODEL_DIR,
    "scaler.pkl"
)

CLASSIFICATION_OUTPUT_DIR = os.path.join(
    OUTPUT_DIR,
    "new_video_classification"
)


# ============================================================
# CREATE OUTPUT DIRECTORY
# ============================================================

os.makedirs(
    CLASSIFICATION_OUTPUT_DIR,
    exist_ok=True
)


# ============================================================
# FEATURE ORDER
#
# THIS MUST MATCH THE ORDER USED IN CHAPTER 4 TRAINING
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
# CLUSTER LABELS
#
# These are descriptive group names only.
# They are NOT medical diagnoses.
# ============================================================

CLUSTER_LABELS = {

    0: "Cluster 0 - Gait pattern group 0",

    1: "Cluster 1 - Gait pattern group 1",

    2: "Cluster 2 - Gait pattern group 2",

    3: "Cluster 3 - Gait pattern group 3",

    4: "Cluster 4 - Gait pattern group 4"
}


# ============================================================
# LOAD TRAINED MODELS
# ============================================================

def load_models():

    print("\nSearching for trained models...")

    print("\nProject Root:")
    print(PROJECT_ROOT)

    print("\nModel Directory:")
    print(MODEL_DIR)

    print("\nK-Means Model Path:")
    print(KMEANS_MODEL_PATH)

    print("\nScaler Path:")
    print(SCALER_PATH)


    # --------------------------------------------------------
    # CHECK K-MEANS MODEL
    # --------------------------------------------------------

    if not os.path.exists(KMEANS_MODEL_PATH):

        print("\nERROR: K-Means model was not found.")

        print("\nExpected path:")
        print(KMEANS_MODEL_PATH)

        raise FileNotFoundError(
            f"K-Means model not found: {KMEANS_MODEL_PATH}"
        )


    # --------------------------------------------------------
    # CHECK SCALER
    # --------------------------------------------------------

    if not os.path.exists(SCALER_PATH):

        print("\nERROR: Scaler was not found.")

        print("\nExpected path:")
        print(SCALER_PATH)

        raise FileNotFoundError(
            f"Scaler not found: {SCALER_PATH}"
        )


    # --------------------------------------------------------
    # LOAD K-MEANS
    # --------------------------------------------------------

    print("\nLoading K-Means model...")

    kmeans_model = joblib.load(
        KMEANS_MODEL_PATH
    )

    print("K-Means model loaded successfully.")


    # --------------------------------------------------------
    # LOAD SCALER
    # --------------------------------------------------------

    print("\nLoading scaler...")

    scaler = joblib.load(
        SCALER_PATH
    )

    print("Scaler loaded successfully.")


    # --------------------------------------------------------
    # VALIDATION
    # --------------------------------------------------------

    print("\nNumber of K-Means clusters:")
    print(kmeans_model.n_clusters)


    print("\nFeature names expected by classifier:")

    for i, feature in enumerate(
        FEATURE_NAMES,
        start=1
    ):

        print(
            f"{i}. {feature}"
        )


    # --------------------------------------------------------
    # CHECK FEATURE COUNT
    # --------------------------------------------------------

    if hasattr(
        scaler,
        "n_features_in_"
    ):

        if scaler.n_features_in_ != len(FEATURE_NAMES):

            raise ValueError(

                "\nFEATURE ERROR:\n"
                f"Scaler expects {scaler.n_features_in_} features "
                f"but the classifier is configured for "
                f"{len(FEATURE_NAMES)} features."
            )


    if hasattr(
        kmeans_model,
        "n_features_in_"
    ):

        if kmeans_model.n_features_in_ != len(FEATURE_NAMES):

            raise ValueError(

                "\nFEATURE ERROR:\n"
                f"K-Means expects "
                f"{kmeans_model.n_features_in_} features "
                f"but the classifier is configured for "
                f"{len(FEATURE_NAMES)} features."
            )


    print("\nModel loading completed successfully.")

    print("=" * 70)


    return kmeans_model, scaler


# ============================================================
# SELECT VIDEO
# ============================================================

def select_video():

    print("\nOpening video selection window...")

    root = Tk()

    root.withdraw()

    root.attributes(
        "-topmost",
        True
    )


    video_path = filedialog.askopenfilename(

        title="Select Gait Video",

        filetypes=[

            (
                "Video Files",
                "*.mp4 *.avi *.mov *.mkv"
            ),

            (
                "All Files",
                "*.*"
            )
        ]
    )


    root.destroy()


    if not video_path:

        print("\nNo video selected.")

        return None


    print("\nSelected Video:")

    print(video_path)


    return video_path


# ============================================================
# CALCULATE KNEE ANGLE
# ============================================================

def calculate_angle(a, b, c):

    a = np.array(a)

    b = np.array(b)

    c = np.array(c)


    ba = a - b

    bc = c - b


    norm_ba = np.linalg.norm(
        ba
    )

    norm_bc = np.linalg.norm(
        bc
    )


    if norm_ba == 0 or norm_bc == 0:

        return np.nan


    cosine_angle = np.dot(
        ba,
        bc
    ) / (
        norm_ba * norm_bc
    )


    cosine_angle = np.clip(
        cosine_angle,
        -1.0,
        1.0
    )


    angle = np.degrees(

        np.arccos(
            cosine_angle
        )
    )


    return float(
        angle
    )


# ============================================================
# PROCESS VIDEO AND EXTRACT FEATURES
# ============================================================

def extract_gait_features(video_path):

    print("\n" + "=" * 70)

    print("EXTRACTING GAIT FEATURES")

    print("=" * 70)


    # --------------------------------------------------------
    # OPEN VIDEO
    # --------------------------------------------------------

    cap = cv2.VideoCapture(
        video_path
    )


    if not cap.isOpened():

        raise RuntimeError(
            f"Unable to open video:\n{video_path}"
        )


    # --------------------------------------------------------
    # VIDEO INFORMATION
    # --------------------------------------------------------

    total_frames = int(
        cap.get(
            cv2.CAP_PROP_FRAME_COUNT
        )
    )


    fps = cap.get(
        cv2.CAP_PROP_FPS
    )


    if fps is None or fps <= 0:

        fps = 30.0


    duration_seconds = (
        total_frames / fps
        if total_frames > 0
        else 0.0
    )


    print("\nVideo Information:")

    print(
        f"Total Frames: {total_frames}"
    )

    print(
        f"FPS: {fps:.2f}"
    )

    print(
        f"Duration: "
        f"{duration_seconds:.2f} seconds"
    )


    # --------------------------------------------------------
    # MEDIAPIPE INITIALISATION
    # --------------------------------------------------------

    mp_pose = mp.solutions.pose


    left_knee_angles = []

    right_knee_angles = []

    step_width_values = []

    com_x_values = []

    com_y_values = []


    valid_pose_frames = 0


    # --------------------------------------------------------
    # CREATE MEDIAPIPE POSE OBJECT
    # --------------------------------------------------------

    with mp_pose.Pose(

        static_image_mode=False,

        model_complexity=1,

        smooth_landmarks=True,

        enable_segmentation=False,

        min_detection_confidence=0.5,

        min_tracking_confidence=0.5

    ) as pose:


        frame_index = 0


        while True:


            success, frame = cap.read()


            if not success:

                break


            frame_index += 1


            rgb_frame = cv2.cvtColor(

                frame,

                cv2.COLOR_BGR2RGB

            )


            results = pose.process(

                rgb_frame

            )


            if not results.pose_landmarks:

                continue


            valid_pose_frames += 1


            landmarks = (

                results.pose_landmarks.landmark

            )


            # ------------------------------------------------
            # LANDMARK INDEXES
            # ------------------------------------------------

            LEFT_HIP = (
                mp_pose.PoseLandmark.LEFT_HIP.value
            )

            LEFT_KNEE = (
                mp_pose.PoseLandmark.LEFT_KNEE.value
            )

            LEFT_ANKLE = (
                mp_pose.PoseLandmark.LEFT_ANKLE.value
            )


            RIGHT_HIP = (
                mp_pose.PoseLandmark.RIGHT_HIP.value
            )

            RIGHT_KNEE = (
                mp_pose.PoseLandmark.RIGHT_KNEE.value
            )

            RIGHT_ANKLE = (
                mp_pose.PoseLandmark.RIGHT_ANKLE.value
            )


            LEFT_HEEL = (
                mp_pose.PoseLandmark.LEFT_HEEL.value
            )

            RIGHT_HEEL = (
                mp_pose.PoseLandmark.RIGHT_HEEL.value
            )


            # ------------------------------------------------
            # LEFT KNEE ANGLE
            # ------------------------------------------------

            left_hip = [

                landmarks[
                    LEFT_HIP
                ].x,

                landmarks[
                    LEFT_HIP
                ].y

            ]


            left_knee = [

                landmarks[
                    LEFT_KNEE
                ].x,

                landmarks[
                    LEFT_KNEE
                ].y

            ]


            left_ankle = [

                landmarks[
                    LEFT_ANKLE
                ].x,

                landmarks[
                    LEFT_ANKLE
                ].y

            ]


            left_angle = calculate_angle(

                left_hip,

                left_knee,

                left_ankle

            )


            if not np.isnan(
                left_angle
            ):

                left_knee_angles.append(
                    left_angle
                )


            # ------------------------------------------------
            # RIGHT KNEE ANGLE
            # ------------------------------------------------

            right_hip = [

                landmarks[
                    RIGHT_HIP
                ].x,

                landmarks[
                    RIGHT_HIP
                ].y

            ]


            right_knee = [

                landmarks[
                    RIGHT_KNEE
                ].x,

                landmarks[
                    RIGHT_KNEE
                ].y

            ]


            right_ankle = [

                landmarks[
                    RIGHT_ANKLE
                ].x,

                landmarks[
                    RIGHT_ANKLE
                ].y

            ]


            right_angle = calculate_angle(

                right_hip,

                right_knee,

                right_ankle

            )


            if not np.isnan(
                right_angle
            ):

                right_knee_angles.append(
                    right_angle
                )


            # ------------------------------------------------
            # STEP WIDTH
            #
            # Horizontal distance between heels.
            # Normalised MediaPipe coordinate.
            # ------------------------------------------------

            left_heel_x = landmarks[
                LEFT_HEEL
            ].x


            right_heel_x = landmarks[
                RIGHT_HEEL
            ].x


            step_width = abs(

                left_heel_x
                -
                right_heel_x

            )


            step_width_values.append(

                step_width

            )


            # ------------------------------------------------
            # CENTRE OF MASS APPROXIMATION
            #
            # Approximation using hips and shoulders.
            # ------------------------------------------------

            LEFT_SHOULDER = (

                mp_pose.PoseLandmark.LEFT_SHOULDER.value

            )


            RIGHT_SHOULDER = (

                mp_pose.PoseLandmark.RIGHT_SHOULDER.value

            )


            torso_points_x = [

                landmarks[
                    LEFT_SHOULDER
                ].x,

                landmarks[
                    RIGHT_SHOULDER
                ].x,

                landmarks[
                    LEFT_HIP
                ].x,

                landmarks[
                    RIGHT_HIP
                ].x

            ]


            torso_points_y = [

                landmarks[
                    LEFT_SHOULDER
                ].y,

                landmarks[
                    RIGHT_SHOULDER
                ].y,

                landmarks[
                    LEFT_HIP
                ].y,

                landmarks[
                    RIGHT_HIP
                ].y

            ]


            com_x = np.mean(

                torso_points_x

            )


            com_y = np.mean(

                torso_points_y

            )


            com_x_values.append(

                com_x

            )


            com_y_values.append(

                com_y

            )


            # ------------------------------------------------
            # PROGRESS
            # ------------------------------------------------

            if frame_index % 100 == 0:

                print(

                    f"Processed "
                    f"{frame_index}/{total_frames} frames"

                )


    # --------------------------------------------------------
    # RELEASE VIDEO
    # --------------------------------------------------------

    cap.release()


    print("\nFeature extraction completed.")


    print(
        f"Valid pose frames: "
        f"{valid_pose_frames}"
    )


    # --------------------------------------------------------
    # CHECK FOR VALID DATA
    # --------------------------------------------------------

    if valid_pose_frames < 5:

        raise RuntimeError(

            "Too few valid human pose detections. "
            "Please select a clearer walking video."
        )


    # ========================================================
    # CONVERT TO NUMPY ARRAYS
    # ========================================================

    left_knee_angles = np.array(

        left_knee_angles,

        dtype=float

    )


    right_knee_angles = np.array(

        right_knee_angles,

        dtype=float

    )


    step_width_values = np.array(

        step_width_values,

        dtype=float

    )


    com_x_values = np.array(

        com_x_values,

        dtype=float

    )


    com_y_values = np.array(

        com_y_values,

        dtype=float

    )


    # ========================================================
    # CALCULATE VELOCITIES
    # ========================================================

    if len(
        left_knee_angles
    ) > 1:

        left_velocity = np.diff(

            left_knee_angles

        ) * fps

    else:

        left_velocity = np.array(
            [0.0]
        )


    if len(
        right_knee_angles
    ) > 1:

        right_velocity = np.diff(

            right_knee_angles

        ) * fps

    else:

        right_velocity = np.array(
            [0.0]
        )


    # ========================================================
    # CALCULATE ACCELERATIONS
    # ========================================================

    if len(
        left_velocity
    ) > 1:

        left_acceleration = np.diff(

            left_velocity

        ) * fps

    else:

        left_acceleration = np.array(
            [0.0]
        )


    if len(
        right_velocity
    ) > 1:

        right_acceleration = np.diff(

            right_velocity

        ) * fps

    else:

        right_acceleration = np.array(
            [0.0]
        )


    # ========================================================
    # CREATE FEATURE DICTIONARY
    # ========================================================

    extracted_features = {

        "frames":

            float(total_frames),


        "duration_seconds":

            float(duration_seconds),


        "left_knee_mean":

            float(
                np.mean(
                    left_knee_angles
                )
            )
            if len(left_knee_angles) > 0
            else 0.0,


        "right_knee_mean":

            float(
                np.mean(
                    right_knee_angles
                )
            )
            if len(right_knee_angles) > 0
            else 0.0,


        "left_knee_std":

            float(
                np.std(
                    left_knee_angles
                )
            )
            if len(left_knee_angles) > 0
            else 0.0,


        "right_knee_std":

            float(
                np.std(
                    right_knee_angles
                )
            )
            if len(right_knee_angles) > 0
            else 0.0,


        "left_knee_velocity_mean":

            float(
                np.mean(
                    left_velocity
                )
            )
            if len(left_velocity) > 0
            else 0.0,


        "right_knee_velocity_mean":

            float(
                np.mean(
                    right_velocity
                )
            )
            if len(right_velocity) > 0
            else 0.0,


        "left_knee_acceleration_mean":

            float(
                np.mean(
                    left_acceleration
                )
            )
            if len(left_acceleration) > 0
            else 0.0,


        "right_knee_acceleration_mean":

            float(
                np.mean(
                    right_acceleration
                )
            )
            if len(right_acceleration) > 0
            else 0.0,


        "mean_step_width":

            float(
                np.mean(
                    step_width_values
                )
            )
            if len(step_width_values) > 0
            else 0.0,


        "std_step_width":

            float(
                np.std(
                    step_width_values
                )
            )
            if len(step_width_values) > 0
            else 0.0,


        "com_x_mean":

            float(
                np.mean(
                    com_x_values
                )
            )
            if len(com_x_values) > 0
            else 0.0,


        "com_y_mean":

            float(
                np.mean(
                    com_y_values
                )
            )
            if len(com_y_values) > 0
            else 0.0
    }


    return extracted_features


# ============================================================
# CLASSIFY VIDEO
# ============================================================

def classify_video(

    extracted_features,

    kmeans_model,

    scaler

):


    print("\n" + "=" * 70)

    print("CLASSIFYING NEW VIDEO")

    print("=" * 70)


    # --------------------------------------------------------
    # CREATE DATAFRAME IN EXACT TRAINING ORDER
    # --------------------------------------------------------

    feature_row = {}


    for feature in FEATURE_NAMES:


        if feature not in extracted_features:


            print(

                f"WARNING: Missing feature: "
                f"{feature}"

            )


            feature_row[
                feature
            ] = 0.0


        else:


            feature_row[
                feature
            ] = extracted_features[
                feature
            ]


    new_video_features = pd.DataFrame(

        [feature_row],

        columns=FEATURE_NAMES

    )


    # --------------------------------------------------------
    # ENSURE NUMERIC VALUES
    # --------------------------------------------------------

    for column in FEATURE_NAMES:


        new_video_features[
            column
        ] = pd.to_numeric(

            new_video_features[
                column
            ],

            errors="coerce"

        )


    # --------------------------------------------------------
    # HANDLE NAN AND INFINITE VALUES
    # --------------------------------------------------------

    new_video_features = new_video_features.replace(

        [np.inf, -np.inf],

        np.nan

    )


    new_video_features = new_video_features.fillna(
        0.0
    )


    # --------------------------------------------------------
    # SHOW RAW FEATURES
    # --------------------------------------------------------

    print("\nExtracted Features:")

    print(

        new_video_features.to_string(

            index=False

        )

    )


    # --------------------------------------------------------
    # SCALE USING THE SAME TRAINING SCALER
    # --------------------------------------------------------

    print(
        "\nScaling features using saved scaler..."
    )


    scaled_new_features = scaler.transform(

        new_video_features[
            FEATURE_NAMES
        ]

    )


    scaled_features_df = pd.DataFrame(

        scaled_new_features,

        columns=FEATURE_NAMES

    )


    print(
        "\nScaled Features:"
    )


    print(

        scaled_features_df.to_string(

            index=False

        )

    )


    # --------------------------------------------------------
    # CHECK FOR EXTREME OUT-OF-DISTRIBUTION VALUES
    # --------------------------------------------------------

    max_abs_z_score = float(

        np.max(

            np.abs(
                scaled_new_features
            )

        )

    )


    print(
        f"\nMaximum absolute scaled feature value: "
        f"{max_abs_z_score:.4f}"
    )


    # --------------------------------------------------------
    # PREDICT CLUSTER
    # --------------------------------------------------------

    predicted_cluster = int(

        kmeans_model.predict(

            scaled_new_features

        )[0]

    )


    # --------------------------------------------------------
    # CALCULATE DISTANCE TO ALL CLUSTER CENTRES
    #
    # IMPORTANT:
    # Cluster centres and new features are BOTH in scaled space.
    # --------------------------------------------------------

    cluster_centers = (

        kmeans_model.cluster_centers_

    )


    distances = np.linalg.norm(

        cluster_centers
        -
        scaled_new_features[0],

        axis=1

    )


    predicted_distance = float(

        distances[
            predicted_cluster
        ]

    )


    # --------------------------------------------------------
    # DISTANCE-BASED PROBABILITIES
    #
    # Use negative distance as a similarity score.
    # A numerically stable softmax is used.
    # --------------------------------------------------------

    negative_distances = (
        -distances
    )


    stable_scores = (

        negative_distances

        -

        np.max(
            negative_distances
        )

    )


    exp_scores = np.exp(

        stable_scores

    )


    probabilities = (

        exp_scores
        /
        np.sum(exp_scores)

    )


    relative_confidence = float(

        probabilities[
            predicted_cluster
        ]
        *
        100

    )


    # --------------------------------------------------------
    # CLUSTER SEPARATION CONFIDENCE
    #
    # Measures how much closer the predicted cluster is
    # compared with the second-closest cluster.
    # --------------------------------------------------------

    sorted_distances = np.sort(
        distances
    )


    nearest_distance = float(

        sorted_distances[0]

    )


    if len(
        sorted_distances
    ) > 1:


        second_nearest_distance = float(

            sorted_distances[1]

        )


    else:


        second_nearest_distance = (

            nearest_distance

        )


    if second_nearest_distance > 0:


        separation_confidence = (

            (
                second_nearest_distance
                -
                nearest_distance
            )
            /
            second_nearest_distance

        ) * 100


    else:


        separation_confidence = 0.0


    separation_confidence = max(

        0.0,

        min(

            100.0,

            separation_confidence

        )

    )


    # --------------------------------------------------------
    # CLASSIFICATION LABEL
    # --------------------------------------------------------

    classification = CLUSTER_LABELS.get(

        predicted_cluster,

        f"Cluster {predicted_cluster} "
        f"- Gait pattern group"

    )


    # --------------------------------------------------------
    # CONFIDENCE LEVEL
    # --------------------------------------------------------

    if relative_confidence >= 70:


        confidence_level = "High"


    elif relative_confidence >= 40:


        confidence_level = "Moderate"


    else:


        confidence_level = "Low"


    # --------------------------------------------------------
    # OUT-OF-DISTRIBUTION WARNING
    #
    # Very large z-scores indicate that the new video may be
    # substantially different from the training data.
    # --------------------------------------------------------

    if max_abs_z_score > 10:


        data_warning = (

            "WARNING: One or more extracted features are "
            "substantially outside the training data range."

        )


    elif max_abs_z_score > 5:


        data_warning = (

            "CAUTION: Some extracted features are outside "
            "the typical training data range."

        )


    else:


        data_warning = (

            "New video features are within a reasonable "
            "range of the training feature space."

        )


    # --------------------------------------------------------
    # PRINT RESULTS
    # --------------------------------------------------------

    print("\n" + "=" * 70)

    print("GAIT CLASSIFICATION RESULT")

    print("=" * 70)


    print("\nPredicted Gait Classification:")

    print(
        classification
    )


    print("\nPredicted Cluster:")

    print(
        predicted_cluster
    )


    print(
        "\nDistance to Predicted "
        "Cluster Centre:"
    )

    print(
        f"{predicted_distance:.6f}"
    )


    print(
        "\nRelative Classification Confidence:"
    )

    print(
        f"{relative_confidence:.2f}%"
    )


    print(
        "\nCluster Separation Confidence:"
    )

    print(
        f"{separation_confidence:.2f}%"
    )


    print(
        "\nConfidence Level:"
    )

    print(
        confidence_level
    )


    print(
        "\nFeature Range Check:"
    )

    print(
        data_warning
    )


    print(
        "\nAll Cluster Distances:"
    )


    for cluster_id, distance in enumerate(
        distances
    ):


        marker = ""


        if cluster_id == predicted_cluster:


            marker = " <-- PREDICTED"


        print(

            f"Cluster {cluster_id}: "
            f"{distance:.6f}"
            f"{marker}"

        )


    print(
        "\nRelative Cluster Probabilities:"
    )


    for cluster_id, probability in enumerate(
        probabilities
    ):


        print(

            f"Cluster {cluster_id}: "
            f"{probability * 100:.2f}%"

        )


    print(
        "\nIMPORTANT:"
    )


    print(

        "This output represents an "
        "unsupervised K-Means gait cluster."

    )


    print(

        "It is not a clinical or medical diagnosis."

    )


    print(
        "=" * 70
    )


    return {

        "features":

            new_video_features,


        "scaled_features":

            scaled_features_df,


        "predicted_cluster":

            predicted_cluster,


        "classification":

            classification,


        "predicted_distance":

            predicted_distance,


        "relative_confidence":

            relative_confidence,


        "separation_confidence":

            separation_confidence,


        "confidence_level":

            confidence_level,


        "max_abs_z_score":

            max_abs_z_score,


        "data_warning":

            data_warning,


        "distances":

            distances,


        "probabilities":

            probabilities
    }


# ============================================================
# SAVE RESULTS
# ============================================================

def save_results(

    video_path,

    extracted_features,

    results

):


    print("\n" + "=" * 70)

    print("SAVING CLASSIFICATION RESULTS")

    print("=" * 70)


    video_name = os.path.basename(
        video_path
    )


    video_id = os.path.splitext(
        video_name
    )[0]


    # --------------------------------------------------------
    # SAVE EXTRACTED FEATURES
    # --------------------------------------------------------

    extracted_features_path = os.path.join(

        CLASSIFICATION_OUTPUT_DIR,

        "new_video_extracted_features.csv"

    )


    results["features"].to_csv(

        extracted_features_path,

        index=False

    )


    print(
        "\nExtracted features saved:"
    )

    print(
        extracted_features_path
    )


    # --------------------------------------------------------
    # SAVE SCALED FEATURES
    # --------------------------------------------------------

    scaled_features_path = os.path.join(

        CLASSIFICATION_OUTPUT_DIR,

        "new_video_scaled_features.csv"

    )


    results["scaled_features"].to_csv(

        scaled_features_path,

        index=False

    )


    print(
        "\nScaled features saved:"
    )

    print(
        scaled_features_path
    )


    # --------------------------------------------------------
    # CREATE RESULT DATAFRAME
    # --------------------------------------------------------

    result_data = {

        "video_name":

            [video_name],


        "video_id":

            [video_id],


        "predicted_cluster":

            [results["predicted_cluster"]],


        "classification":

            [results["classification"]],


        "distance_to_cluster_centre":

            [results["predicted_distance"]],


        "relative_confidence_percent":

            [results["relative_confidence"]],


        "cluster_separation_confidence_percent":

            [results["separation_confidence"]],


        "confidence_level":

            [results["confidence_level"]],


        "maximum_absolute_scaled_value":

            [results["max_abs_z_score"]],


        "feature_range_check":

            [results["data_warning"]]

    }


    # Add distances

    for cluster_id, distance in enumerate(

        results["distances"]

    ):


        result_data[

            f"distance_cluster_{cluster_id}"

        ] = [

            float(distance)

        ]


    # Add probabilities

    for cluster_id, probability in enumerate(

        results["probabilities"]

    ):


        result_data[

            f"probability_cluster_{cluster_id}_percent"

        ] = [

            float(
                probability * 100
            )

        ]


    result_df = pd.DataFrame(
        result_data
    )


    # --------------------------------------------------------
    # SAVE RESULT CSV
    # --------------------------------------------------------

    result_csv_path = os.path.join(

        CLASSIFICATION_OUTPUT_DIR,

        "new_video_classification_result.csv"

    )


    result_df.to_csv(

        result_csv_path,

        index=False

    )


    print(
        "\nClassification result saved:"
    )

    print(
        result_csv_path
    )


    # --------------------------------------------------------
    # SAVE TEXT REPORT
    # --------------------------------------------------------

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

            "=" * 70
            + "\n"

        )


        report.write(

            "NEW VIDEO GAIT CLASSIFICATION REPORT\n"

        )


        report.write(

            "=" * 70
            + "\n\n"

        )


        report.write(

            f"Video Name: "
            f"{video_name}\n\n"

        )


        report.write(

            f"Predicted Cluster: "
            f"{results['predicted_cluster']}\n"

        )


        report.write(

            f"Classification: "
            f"{results['classification']}\n"

        )


        report.write(

            f"Distance to Predicted Cluster Centre: "
            f"{results['predicted_distance']:.6f}\n"

        )


        report.write(

            f"Relative Classification Confidence: "
            f"{results['relative_confidence']:.2f}%\n"

        )


        report.write(

            f"Cluster Separation Confidence: "
            f"{results['separation_confidence']:.2f}%\n"

        )


        report.write(

            f"Confidence Level: "
            f"{results['confidence_level']}\n"

        )


        report.write(

            f"Maximum Absolute Scaled Feature Value: "
            f"{results['max_abs_z_score']:.4f}\n\n"

        )


        report.write(

            "Feature Range Check:\n"

        )


        report.write(

            f"{results['data_warning']}\n\n"

        )


        report.write(

            "Cluster Distances:\n"

        )


        for cluster_id, distance in enumerate(

            results["distances"]

        ):


            report.write(

                f"Cluster {cluster_id}: "
                f"{distance:.6f}\n"

            )


        report.write(

            "\nRelative Cluster Probabilities:\n"

        )


        for cluster_id, probability in enumerate(

            results["probabilities"]

        ):


            report.write(

                f"Cluster {cluster_id}: "
                f"{probability * 100:.2f}%\n"

            )


        report.write(

            "\nIMPORTANT:\n"

        )


        report.write(

            "The classification represents an "
            "unsupervised K-Means cluster assignment.\n"

        )


        report.write(

            "It is not a clinical or medical diagnosis.\n"

        )


    print(
        "\nClassification report saved:"
    )

    print(
        report_path
    )


    return result_csv_path


# ============================================================
# MAIN PROGRAM
# ============================================================

def main():


    print("\n" + "=" * 70)

    print(
        "NEW VIDEO GAIT CLASSIFICATION"
    )

    print(
        "=" * 70
    )


    try:


        # ----------------------------------------------------
        # LOAD MODEL AND SCALER
        # ----------------------------------------------------

        kmeans_model, scaler = load_models()


        # ----------------------------------------------------
        # SELECT VIDEO
        # ----------------------------------------------------

        video_path = select_video()


        if video_path is None:


            print(
                "\nProgram cancelled."
            )


            return


        # ----------------------------------------------------
        # EXTRACT FEATURES
        # ----------------------------------------------------

        extracted_features = extract_gait_features(

            video_path

        )


        # ----------------------------------------------------
        # CLASSIFY VIDEO
        # ----------------------------------------------------

        results = classify_video(

            extracted_features,

            kmeans_model,

            scaler

        )


        # ----------------------------------------------------
        # SAVE RESULTS
        # ----------------------------------------------------

        save_results(

            video_path,

            extracted_features,

            results

        )


        # ----------------------------------------------------
        # FINAL RESULT
        # ----------------------------------------------------

        print("\n" + "=" * 70)

        print(
            "NEW VIDEO GAIT CLASSIFICATION "
            "COMPLETED SUCCESSFULLY"
        )

        print(
            "=" * 70
        )


        print(
            "\nFINAL RESULT:"
        )


        print(

            f"VIDEO: "
            f"{os.path.basename(video_path)}"

        )


        print(

            f"PREDICTED CLUSTER: "
            f"{results['predicted_cluster']}"

        )


        print(

            f"CLASSIFICATION: "
            f"{results['classification']}"

        )


        print(

            f"RELATIVE CONFIDENCE: "
            f"{results['relative_confidence']:.2f}%"

        )


        print(

            f"SEPARATION CONFIDENCE: "
            f"{results['separation_confidence']:.2f}%"

        )


        print(

            f"CONFIDENCE LEVEL: "
            f"{results['confidence_level']}"

        )


        print(

            "\nOutput Folder:"
        )


        print(
            CLASSIFICATION_OUTPUT_DIR
        )


        print(
            "\nProgram finished successfully."
        )


    except Exception as error:


        print("\n" + "=" * 70)

        print("ERROR")

        print("=" * 70)


        print(
            f"\n{error}"
        )


        import traceback


        traceback.print_exc()


        print("\nProgram terminated.")


# ============================================================
# RUN PROGRAM
# ============================================================

if __name__ == "__main__":

    main()