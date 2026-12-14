# ================================================================
# FINAL GAIT ANALYSIS + CLASSIFICATION SYSTEM
# ================================================================
#
# Pipeline:
#
# Video
#   ↓
# MediaPipe Pose
#   ↓
# Gait feature extraction
#   ↓
# Feature vector
#   ↓
# StandardScaler
#   ↓
# PCA
#   ↓
# Random Forest Classifier
#   ↓
# Predicted Gait Class / Condition
#   ↓
# Probability / Confidence
#
# Existing trained models are used.
# No retraining is performed.
#
# ================================================================

import os
import sys
import json
import pickle
import warnings
import traceback

import cv2
import numpy as np
import pandas as pd
import tkinter as tk

from tkinter import filedialog, messagebox
from tkinter import ttk

import mediapipe as mp

warnings.filterwarnings("ignore")


# ================================================================
# PROJECT PATHS
# ================================================================

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)

# Existing classification directory
CLASSIFICATION_DIR = os.path.join(
    PROJECT_ROOT,
    "output",
    "video_classification"
)

MODEL_DIR = os.path.join(
    CLASSIFICATION_DIR,
    "models"
)

RESULT_DIR = os.path.join(
    CLASSIFICATION_DIR,
    "results"
)

FIGURE_DIR = os.path.join(
    CLASSIFICATION_DIR,
    "figures"
)

os.makedirs(CLASSIFICATION_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(RESULT_DIR, exist_ok=True)
os.makedirs(FIGURE_DIR, exist_ok=True)


# ================================================================
# MODEL FILES
# ================================================================

CLASSIFIER_PATH = os.path.join(
    MODEL_DIR,
    "gait_random_forest_classifier.pkl"
)

SCALER_PATH = os.path.join(
    MODEL_DIR,
    "gait_feature_scaler.pkl"
)

PCA_PATH = os.path.join(
    MODEL_DIR,
    "gait_pca.pkl"
)

MODEL_INFO_PATH = os.path.join(
    MODEL_DIR,
    "model_information.json"
)


# ================================================================
# OUTPUT FILES
# ================================================================

PREDICTION_CSV = os.path.join(
    RESULT_DIR,
    "final_video_prediction.csv"
)

FEATURE_CSV = os.path.join(
    CLASSIFICATION_DIR,
    "final_extracted_gait_features.csv"
)

TEXT_RESULT = os.path.join(
    CLASSIFICATION_DIR,
    "final_classification_result.txt"
)

PROCESSED_VIDEO = os.path.join(
    CLASSIFICATION_DIR,
    "final_gait_analysis_output.mp4"
)


# ================================================================
# MEDIAPIPE
# ================================================================

mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils


# ================================================================
# GLOBAL MODEL OBJECTS
# ================================================================

classifier = None
scaler = None
pca = None
model_information = {}


# ================================================================
# LOAD MODEL
# ================================================================

def load_models():

    global classifier
    global scaler
    global pca
    global model_information

    print("\n")
    print("=" * 80)
    print("LOADING TRAINED GAIT CLASSIFICATION MODEL")
    print("=" * 80)

    # ------------------------------------------------------------
    # Check files
    # ------------------------------------------------------------

    required_files = [
        CLASSIFIER_PATH,
        SCALER_PATH,
        PCA_PATH
    ]

    for path in required_files:

        if not os.path.exists(path):

            print("\nERROR: Required model file not found:")
            print(path)

            return False

    # ------------------------------------------------------------
    # Load classifier
    # ------------------------------------------------------------

    try:

        with open(CLASSIFIER_PATH, "rb") as f:
            classifier = pickle.load(f)

        print("[OK] Random Forest classifier loaded")

    except Exception as e:

        print("[ERROR] Could not load classifier")
        print(e)

        return False

    # ------------------------------------------------------------
    # Load scaler
    # ------------------------------------------------------------

    try:

        with open(SCALER_PATH, "rb") as f:
            scaler = pickle.load(f)

        print("[OK] Feature scaler loaded")

    except Exception as e:

        print("[ERROR] Could not load scaler")
        print(e)

        return False

    # ------------------------------------------------------------
    # Load PCA
    # ------------------------------------------------------------

    try:

        with open(PCA_PATH, "rb") as f:
            pca = pickle.load(f)

        print("[OK] PCA model loaded")

    except Exception as e:

        print("[ERROR] Could not load PCA")
        print(e)

        return False

    # ------------------------------------------------------------
    # Load model information
    # ------------------------------------------------------------

    if os.path.exists(MODEL_INFO_PATH):

        try:

            with open(MODEL_INFO_PATH, "r") as f:
                model_information = json.load(f)

            print("[OK] Model information loaded")

        except Exception as e:

            print("[WARNING] Could not read model_information.json")
            print(e)

    else:

        print("[WARNING] model_information.json not found")

    # ------------------------------------------------------------
    # Display model information
    # ------------------------------------------------------------

    print("\n")
    print("-" * 80)
    print("MODEL INFORMATION")
    print("-" * 80)

    try:

        print(
            "Classifier:",
            type(classifier).__name__
        )

    except Exception:
        pass

    try:

        print(
            "Number of trees:",
            classifier.n_estimators
        )

    except Exception:
        pass

    try:

        print(
            "Classes:",
            classifier.classes_
        )

    except Exception:
        print("Classes: unavailable")

    try:

        print(
            "Scaler input features:",
            scaler.n_features_in_
        )

    except Exception:
        pass

    try:

        print(
            "PCA components:",
            pca.n_components_
        )

    except Exception:
        pass

    # ------------------------------------------------------------
    # Display feature names if available
    # ------------------------------------------------------------

    print("\nMODEL FEATURE INFORMATION")

    if hasattr(scaler, "feature_names_in_"):

        print(
            "Features expected by model:"
        )

        for i, feature in enumerate(
            scaler.feature_names_in_,
            start=1
        ):

            print(
                f"  {i:02d}. {feature}"
            )

    elif hasattr(classifier, "feature_names_in_"):

        print(
            "Classifier feature names:"
        )

        for i, feature in enumerate(
            classifier.feature_names_in_,
            start=1
        ):

            print(
                f"  {i:02d}. {feature}"
            )

    return True


# ================================================================
# MEDIAPIPE FEATURE EXTRACTION
# ================================================================

def calculate_angle(a, b, c):

    """
    Calculate angle ABC.
    """

    a = np.array(a)
    b = np.array(b)
    c = np.array(c)

    ba = a - b
    bc = c - b

    norm_ba = np.linalg.norm(ba)
    norm_bc = np.linalg.norm(bc)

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
        np.arccos(cosine_angle)
    )

    return angle


# ================================================================
# EXTRACT FEATURES FROM VIDEO
# ================================================================

def extract_video_features(video_path):

    print("\n")
    print("=" * 80)
    print("VIDEO GAIT FEATURE EXTRACTION")
    print("=" * 80)

    print("\nInput video:")
    print(video_path)

    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():

        raise RuntimeError(
            "Could not open video."
        )

    fps = cap.get(
        cv2.CAP_PROP_FPS
    )

    if fps <= 0:

        fps = 30.0

    width = int(
        cap.get(
            cv2.CAP_PROP_FRAME_WIDTH
        )
    )

    height = int(
        cap.get(
            cv2.CAP_PROP_FRAME_HEIGHT
        )
    )

    total_frames = int(
        cap.get(
            cv2.CAP_PROP_FRAME_COUNT
        )
    )

    print("\nVideo information:")
    print("FPS:", fps)
    print("Width:", width)
    print("Height:", height)
    print("Frames:", total_frames)

    # ------------------------------------------------------------
    # Output video
    # ------------------------------------------------------------

    fourcc = cv2.VideoWriter_fourcc(
        *"mp4v"
    )

    writer = cv2.VideoWriter(
        PROCESSED_VIDEO,
        fourcc,
        fps,
        (width, height)
    )

    # ------------------------------------------------------------
    # Storage
    # ------------------------------------------------------------

    left_knee_angles = []
    right_knee_angles = []

    left_knee_velocity = []
    right_knee_velocity = []

    left_knee_acceleration = []
    right_knee_acceleration = []

    step_widths = []

    com_x_values = []
    com_y_values = []

    previous_left_angle = None
    previous_right_angle = None

    previous_left_velocity = None
    previous_right_velocity = None

    # ------------------------------------------------------------
    # MediaPipe
    # ------------------------------------------------------------

    with mp_pose.Pose(
        static_image_mode=False,
        model_complexity=2,
        smooth_landmarks=True,
        enable_segmentation=False,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    ) as pose:

        frame_number = 0

        while True:

            ret, frame = cap.read()

            if not ret:
                break

            frame_number += 1

            # ----------------------------------------------------
            # RGB
            # ----------------------------------------------------

            rgb = cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2RGB
            )

            results = pose.process(rgb)

            # ----------------------------------------------------
            # If landmarks detected
            # ----------------------------------------------------

            if results.pose_landmarks:

                landmarks = results.pose_landmarks.landmark

                # ------------------------------------------------
                # Landmark indices
                # ------------------------------------------------

                LEFT_HIP = 23
                RIGHT_HIP = 24

                LEFT_KNEE = 25
                RIGHT_KNEE = 26

                LEFT_ANKLE = 27
                RIGHT_ANKLE = 28

                # ------------------------------------------------
                # Coordinates
                # ------------------------------------------------

                lh = [
                    landmarks[LEFT_HIP].x,
                    landmarks[LEFT_HIP].y
                ]

                rh = [
                    landmarks[RIGHT_HIP].x,
                    landmarks[RIGHT_HIP].y
                ]

                lk = [
                    landmarks[LEFT_KNEE].x,
                    landmarks[LEFT_KNEE].y
                ]

                rk = [
                    landmarks[RIGHT_KNEE].x,
                    landmarks[RIGHT_KNEE].y
                ]

                la = [
                    landmarks[LEFT_ANKLE].x,
                    landmarks[LEFT_ANKLE].y
                ]

                ra = [
                    landmarks[RIGHT_ANKLE].x,
                    landmarks[RIGHT_ANKLE].y
                ]

                # ------------------------------------------------
                # Knee angles
                # ------------------------------------------------

                left_angle = calculate_angle(
                    lh,
                    lk,
                    la
                )

                right_angle = calculate_angle(
                    rh,
                    rk,
                    ra
                )

                if not np.isnan(left_angle):

                    left_knee_angles.append(
                        left_angle
                    )

                if not np.isnan(right_angle):

                    right_knee_angles.append(
                        right_angle
                    )

                # ------------------------------------------------
                # Velocity
                # ------------------------------------------------

                if previous_left_angle is not None:

                    lv = abs(
                        left_angle -
                        previous_left_angle
                    ) * fps

                    left_knee_velocity.append(
                        lv
                    )

                if previous_right_angle is not None:

                    rv = abs(
                        right_angle -
                        previous_right_angle
                    ) * fps

                    right_knee_velocity.append(
                        rv
                    )

                previous_left_angle = left_angle
                previous_right_angle = right_angle

                # ------------------------------------------------
                # Acceleration
                # ------------------------------------------------

                if (
                    previous_left_velocity
                    is not None
                    and len(left_knee_velocity) > 0
                ):

                    laa = abs(
                        left_knee_velocity[-1]
                        - previous_left_velocity
                    ) * fps

                    left_knee_acceleration.append(
                        laa
                    )

                if (
                    previous_right_velocity
                    is not None
                    and len(right_knee_velocity) > 0
                ):

                    raa = abs(
                        right_knee_velocity[-1]
                        - previous_right_velocity
                    ) * fps

                    right_knee_acceleration.append(
                        raa
                    )

                if len(left_knee_velocity) > 0:

                    previous_left_velocity = (
                        left_knee_velocity[-1]
                    )

                if len(right_knee_velocity) > 0:

                    previous_right_velocity = (
                        right_knee_velocity[-1]
                    )

                # ------------------------------------------------
                # Step width
                # ------------------------------------------------

                step_width = abs(
                    la[0] - ra[0]
                )

                step_widths.append(
                    step_width
                )

                # ------------------------------------------------
                # Centre of mass approximation
                # ------------------------------------------------

                com_x = (
                    lh[0] +
                    rh[0]
                ) / 2.0

                com_y = (
                    lh[1] +
                    rh[1]
                ) / 2.0

                com_x_values.append(
                    com_x
                )

                com_y_values.append(
                    com_y
                )

                # ------------------------------------------------
                # Draw skeleton
                # ------------------------------------------------

                mp_drawing.draw_landmarks(
                    frame,
                    results.pose_landmarks,
                    mp_pose.POSE_CONNECTIONS
                )

                # ------------------------------------------------
                # Display frame number
                # ------------------------------------------------

                cv2.putText(
                    frame,
                    f"Frame: {frame_number}",
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 255, 0),
                    2
                )

            # ----------------------------------------------------
            # Write video
            # ----------------------------------------------------

            writer.write(frame)

    cap.release()
    writer.release()

    # ============================================================
    # CHECK DATA
    # ============================================================

    if len(left_knee_angles) == 0:

        raise RuntimeError(
            "No pose landmarks were detected."
        )

    # ============================================================
    # SAFE STATISTICS
    # ============================================================

    def safe_mean(values):

        if len(values) == 0:
            return 0.0

        return float(
            np.nanmean(values)
        )

    def safe_std(values):

        if len(values) <= 1:
            return 0.0

        return float(
            np.nanstd(values)
        )

    # ============================================================
    # FINAL FEATURES
    # ============================================================

    features = {

        "left_knee_mean":
            safe_mean(left_knee_angles),

        "right_knee_mean":
            safe_mean(right_knee_angles),

        "left_knee_std":
            safe_std(left_knee_angles),

        "right_knee_std":
            safe_std(right_knee_angles),

        "left_knee_velocity_mean":
            safe_mean(left_knee_velocity),

        "right_knee_velocity_mean":
            safe_mean(right_knee_velocity),

        "left_knee_acceleration_mean":
            safe_mean(left_knee_acceleration),

        "right_knee_acceleration_mean":
            safe_mean(right_knee_acceleration),

        "mean_step_width":
            safe_mean(step_widths),

        "std_step_width":
            safe_std(step_widths),

        "com_x_mean":
            safe_mean(com_x_values),

        "com_y_mean":
            safe_mean(com_y_values)
    }

    # ============================================================
    # DISPLAY FEATURES
    # ============================================================

    print("\n")
    print("=" * 80)
    print("VIDEO GAIT FEATURES")
    print("=" * 80)

    for name, value in features.items():

        print(
            f"{name:<40}: {value:.6f}"
        )

    # ============================================================
    # SAVE FEATURES
    # ============================================================

    feature_df = pd.DataFrame(
        [features]
    )

    feature_df.to_csv(
        FEATURE_CSV,
        index=False
    )

    print("\nFeature file saved:")
    print(FEATURE_CSV)

    print("\nProcessed video saved:")
    print(PROCESSED_VIDEO)

    return features


# ================================================================
# PREPARE FEATURES FOR MODEL
# ================================================================

def prepare_features_for_model(features):

    print("\n")
    print("=" * 80)
    print("PREPARING FEATURES FOR CLASSIFIER")
    print("=" * 80)

    input_df = pd.DataFrame(
        [features]
    )

    # ------------------------------------------------------------
    # Determine expected feature names
    # ------------------------------------------------------------

    expected_features = None

    if hasattr(
        scaler,
        "feature_names_in_"
    ):

        expected_features = list(
            scaler.feature_names_in_
        )

    elif hasattr(
        classifier,
        "feature_names_in_"
    ):

        expected_features = list(
            classifier.feature_names_in_
        )

    # ------------------------------------------------------------
    # If names available
    # ------------------------------------------------------------

    if expected_features is not None:

        print("\nModel expects:")

        for feature in expected_features:

            print(
                "  ",
                feature
            )

        missing = [
            f
            for f in expected_features
            if f not in input_df.columns
        ]

        extra = [
            f
            for f in input_df.columns
            if f not in expected_features
        ]

        # --------------------------------------------------------
        # Missing features
        # --------------------------------------------------------

        if missing:

            print("\n")
            print("=" * 80)
            print("ERROR: FEATURES MISSING")
            print("=" * 80)

            for feature in missing:

                print(
                    "Missing:",
                    feature
                )

            print("\nYour current video extractor produces:")

            for feature in input_df.columns:

                print(
                    "  ",
                    feature
                )

            raise ValueError(
                "\nThe trained model expects "
                f"{len(expected_features)} features, "
                f"but the current video extractor provides "
                f"{len(input_df.columns)} features."
            )

        # --------------------------------------------------------
        # Correct order
        # --------------------------------------------------------

        input_df = input_df[
            expected_features
        ]

        print("\n[OK] Feature names matched")

    else:

        print(
            "\n[WARNING] Model does not expose feature names."
        )

    # ============================================================
    # Replace invalid values
    # ============================================================

    input_df = input_df.replace(
        [np.inf, -np.inf],
        np.nan
    )

    input_df = input_df.fillna(0)

    # ============================================================
    # Convert to numpy
    # ============================================================

    X = input_df.values.astype(
        np.float64
    )

    print(
        "\nFeature matrix shape:",
        X.shape
    )

    return X


# ================================================================
# CLASSIFICATION
# ================================================================

def classify_gait(features):

    print("\n")
    print("=" * 80)
    print("GAIT CLASSIFICATION")
    print("=" * 80)

    X = prepare_features_for_model(
        features
    )

    # ============================================================
    # SCALING
    # ============================================================

    print("\nApplying feature scaling...")

    X_scaled = scaler.transform(
        X
    )

    print(
        "[OK] Scaling complete"
    )

    # ============================================================
    # PCA
    # ============================================================

    if pca is not None:

        print(
            "\nApplying PCA..."
        )

        X_pca = pca.transform(
            X_scaled
        )

        print(
            "[OK] PCA complete"
        )

        print(
            "PCA output shape:",
            X_pca.shape
        )

    else:

        X_pca = X_scaled

    # ============================================================
    # PREDICTION
    # ============================================================

    print(
        "\nRunning Random Forest..."
    )

    prediction = classifier.predict(
        X_pca
    )

    predicted_class = prediction[0]

    print(
        "[OK] Prediction complete"
    )

    # ============================================================
    # PROBABILITIES
    # ============================================================

    probabilities = {}

    if hasattr(
        classifier,
        "predict_proba"
    ):

        proba = classifier.predict_proba(
            X_pca
        )[0]

        classes = classifier.classes_

        for cls, probability in zip(
            classes,
            proba
        ):

            probabilities[
                str(cls)
            ] = float(
                probability * 100.0
            )

        max_probability = float(
            np.max(proba) * 100.0
        )

    else:

        max_probability = 100.0

    # ============================================================
    # RESULT
    # ============================================================

    result = {

        "predicted_class":
            str(predicted_class),

        "confidence":
            max_probability,

        "probabilities":
            probabilities
    }

    return result


# ================================================================
# DISPLAY CLASSIFICATION RESULT
# ================================================================

def display_result(
    features,
    result
):

    print("\n\n")

    print("=" * 80)
    print("FINAL GAIT CLASSIFICATION RESULT")
    print("=" * 80)

    print()

    print(
        "Predicted Class / Condition :",
        result["predicted_class"]
    )

    print(
        "Confidence                  :",
        f"{result['confidence']:.2f}%"
    )

    print("\n")
    print("-" * 80)
    print("CLASS PROBABILITIES")
    print("-" * 80)

    for cls, probability in result[
        "probabilities"
    ].items():

        print(
            f"{cls:<35}: "
            f"{probability:>8.2f}%"
        )

    print("\n")
    print("-" * 80)
    print("GAIT FEATURES")
    print("-" * 80)

    for name, value in features.items():

        print(
            f"{name:<40}: {value:.6f}"
        )

    print("\n")
    print("=" * 80)


# ================================================================
# SAVE RESULT
# ================================================================

def save_result(
    features,
    result,
    video_path
):

    # ============================================================
    # CSV
    # ============================================================

    output = {

        "video":
            os.path.basename(
                video_path
            ),

        "predicted_class":
            result["predicted_class"],

        "confidence":
            result["confidence"]
    }

    # ------------------------------------------------------------
    # Add probabilities
    # ------------------------------------------------------------

    for cls, probability in result[
        "probabilities"
    ].items():

        output[
            f"probability_{cls}"
        ] = probability

    # ------------------------------------------------------------
    # Add features
    # ------------------------------------------------------------

    for name, value in features.items():

        output[
            name
        ] = value

    df = pd.DataFrame(
        [output]
    )

    df.to_csv(
        PREDICTION_CSV,
        index=False
    )

    # ============================================================
    # TXT
    # ============================================================

    with open(
        TEXT_RESULT,
        "w",
        encoding="utf-8"
    ) as f:

        f.write(
            "=" * 80
            + "\n"
        )

        f.write(
            "FINAL GAIT CLASSIFICATION RESULT\n"
        )

        f.write(
            "=" * 80
            + "\n\n"
        )

        f.write(
            "Video:\n"
        )

        f.write(
            str(video_path)
            + "\n\n"
        )

        f.write(
            "Predicted Class / Condition: "
            + result[
                "predicted_class"
            ]
            + "\n"
        )

        f.write(
            "Confidence: "
            + f"{result['confidence']:.2f}%"
            + "\n\n"
        )

        f.write(
            "CLASS PROBABILITIES\n"
        )

        f.write(
            "-" * 80
            + "\n"
        )

        for cls, probability in result[
            "probabilities"
        ].items():

            f.write(
                f"{cls:<35}: "
                f"{probability:.2f}%\n"
            )

        f.write(
            "\nGAIT FEATURES\n"
        )

        f.write(
            "-" * 80
            + "\n"
        )

        for name, value in features.items():

            f.write(
                f"{name:<40}: "
                f"{value:.6f}\n"
            )

    print("\n")
    print("Results saved:")
    print(PREDICTION_CSV)

    print(
        TEXT_RESULT
    )


# ================================================================
# GUI
# ================================================================

class GaitClassificationGUI:

    def __init__(self, root):

        self.root = root

        self.root.title(
            "Gait Analysis and Classification System"
        )

        self.root.geometry(
            "1050x750"
        )

        self.root.minsize(
            900,
            650
        )

        # --------------------------------------------------------
        # Variables
        # --------------------------------------------------------

        self.video_path = tk.StringVar()

        self.prediction_text = tk.StringVar(
            value="No prediction yet"
        )

        self.confidence_text = tk.StringVar(
            value=""
        )

        # --------------------------------------------------------
        # Title
        # --------------------------------------------------------

        title = tk.Label(
            root,
            text="GAIT ANALYSIS AND CLASSIFICATION",
            font=("Arial", 20, "bold")
        )

        title.pack(
            pady=15
        )

        subtitle = tk.Label(
            root,
            text=(
                "MediaPipe Pose + Gait Features + "
                "PCA + Random Forest"
            ),
            font=("Arial", 11)
        )

        subtitle.pack(
            pady=5
        )

        # --------------------------------------------------------
        # Video selection
        # --------------------------------------------------------

        frame1 = tk.Frame(
            root
        )

        frame1.pack(
            fill="x",
            padx=25,
            pady=15
        )

        tk.Label(
            frame1,
            text="Video:",
            font=("Arial", 11, "bold")
        ).pack(
            side="left"
        )

        entry = tk.Entry(
            frame1,
            textvariable=self.video_path,
            font=("Arial", 10)
        )

        entry.pack(
            side="left",
            fill="x",
            expand=True,
            padx=10
        )

        tk.Button(
            frame1,
            text="Browse",
            command=self.browse_video,
            width=12
        ).pack(
            side="right"
        )

        # --------------------------------------------------------
        # Analyze button
        # --------------------------------------------------------

        self.analyze_button = tk.Button(
            root,
            text="ANALYZE VIDEO",
            command=self.analyze,
            font=("Arial", 13, "bold"),
            width=25,
            height=2
        )

        self.analyze_button.pack(
            pady=10
        )

        # --------------------------------------------------------
        # Result frame
        # --------------------------------------------------------

        result_frame = tk.LabelFrame(
            root,
            text="Classification Result",
            font=("Arial", 12, "bold")
        )

        result_frame.pack(
            fill="x",
            padx=25,
            pady=15
        )

        tk.Label(
            result_frame,
            text="Predicted Class / Condition:",
            font=("Arial", 12, "bold")
        ).pack(
            pady=(15, 5)
        )

        self.prediction_label = tk.Label(
            result_frame,
            textvariable=self.prediction_text,
            font=("Arial", 22, "bold")
        )

        self.prediction_label.pack(
            pady=5
        )

        self.confidence_label = tk.Label(
            result_frame,
            textvariable=self.confidence_text,
            font=("Arial", 14)
        )

        self.confidence_label.pack(
            pady=(0, 15)
        )

        # --------------------------------------------------------
        # Probability table
        # --------------------------------------------------------

        probability_frame = tk.LabelFrame(
            root,
            text="Class Probabilities",
            font=("Arial", 12, "bold")
        )

        probability_frame.pack(
            fill="both",
            expand=True,
            padx=25,
            pady=10
        )

        columns = (
            "class",
            "probability"
        )

        self.tree = ttk.Treeview(
            probability_frame,
            columns=columns,
            show="headings"
        )

        self.tree.heading(
            "class",
            text="Class / Condition"
        )

        self.tree.heading(
            "probability",
            text="Probability"
        )

        self.tree.column(
            "class",
            width=400
        )

        self.tree.column(
            "probability",
            width=200
        )

        self.tree.pack(
            fill="both",
            expand=True,
            padx=10,
            pady=10
        )

        # --------------------------------------------------------
        # Status
        # --------------------------------------------------------

        self.status = tk.Label(
            root,
            text="Ready",
            font=("Arial", 10)
        )

        self.status.pack(
            pady=10
        )

    # ============================================================
    # BROWSE
    # ============================================================

    def browse_video(self):

        path = filedialog.askopenfilename(
            title="Select Gait Video",
            filetypes=[
                (
                    "Video files",
                    "*.mp4 *.avi *.mov *.mkv"
                ),
                (
                    "All files",
                    "*.*"
                )
            ]
        )

        if path:

            self.video_path.set(
                path
            )

    # ============================================================
    # ANALYZE
    # ============================================================

    def analyze(self):

        video_path = self.video_path.get().strip()

        if not video_path:

            messagebox.showwarning(
                "No Video",
                "Please select a gait video."
            )

            return

        if not os.path.exists(
            video_path
        ):

            messagebox.showerror(
                "File Error",
                "Selected video does not exist."
            )

            return

        self.analyze_button.config(
            state="disabled"
        )

        self.status.config(
            text="Processing video..."
        )

        self.root.update()

        try:

            # ----------------------------------------------------
            # Extract
            # ----------------------------------------------------

            features = extract_video_features(
                video_path
            )

            # ----------------------------------------------------
            # Classify
            # ----------------------------------------------------

            result = classify_gait(
                features
            )

            # ----------------------------------------------------
            # Display
            # ----------------------------------------------------

            display_result(
                features,
                result
            )

            # ----------------------------------------------------
            # Save
            # ----------------------------------------------------

            save_result(
                features,
                result,
                video_path
            )

            # ----------------------------------------------------
            # GUI result
            # ----------------------------------------------------

            self.prediction_text.set(
                result[
                    "predicted_class"
                ]
            )

            self.confidence_text.set(
                "Confidence: "
                +
                f"{result['confidence']:.2f}%"
            )

            # ----------------------------------------------------
            # Clear table
            # ----------------------------------------------------

            for item in self.tree.get_children():

                self.tree.delete(
                    item
                )

            # ----------------------------------------------------
            # Add probabilities
            # ----------------------------------------------------

            sorted_probabilities = sorted(
                result[
                    "probabilities"
                ].items(),
                key=lambda x: x[1],
                reverse=True
            )

            for cls, probability in (
                sorted_probabilities
            ):

                self.tree.insert(
                    "",
                    "end",
                    values=(
                        cls,
                        f"{probability:.2f}%"
                    )
                )

            self.status.config(
                text=(
                    "Analysis completed successfully. "
                    "Results saved."
                )
            )

            messagebox.showinfo(
                "Analysis Complete",
                (
                    "Gait analysis completed.\n\n"
                    "Predicted Class / Condition:\n"
                    f"{result['predicted_class']}\n\n"
                    "Confidence:\n"
                    f"{result['confidence']:.2f}%"
                )
            )

        except Exception as e:

            print("\n")
            print("=" * 80)
            print("ERROR")
            print("=" * 80)

            traceback.print_exc()

            self.status.config(
                text="Analysis failed."
            )

            messagebox.showerror(
                "Classification Error",
                (
                    "The classification could not be completed.\n\n"
                    + str(e)
                )
            )

        finally:

            self.analyze_button.config(
                state="normal"
            )


# ================================================================
# MAIN
# ================================================================

def main():

    print("\n")
    print("=" * 80)
    print("FINAL GAIT ANALYSIS AND CLASSIFICATION SYSTEM")
    print("=" * 80)

    print(
        "\nProject root:"
    )

    print(
        PROJECT_ROOT
    )

    print(
        "\nClassification directory:"
    )

    print(
        CLASSIFICATION_DIR
    )

    # ------------------------------------------------------------
    # Load models
    # ------------------------------------------------------------

    success = load_models()

    if not success:

        print("\nModel loading failed.")

        input(
            "\nPress ENTER to exit..."
        )

        return

    # ------------------------------------------------------------
    # GUI
    # ------------------------------------------------------------

    root = tk.Tk()

    app = GaitClassificationGUI(
        root
    )

    root.mainloop()


# ================================================================
# RUN
# ================================================================

if __name__ == "__main__":

    main()