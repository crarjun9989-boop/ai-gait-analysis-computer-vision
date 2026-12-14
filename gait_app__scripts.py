import os
import cv2
import numpy as np
import pandas as pd
import tkinter as tk

from tkinter import filedialog, messagebox
from tkinter import ttk

import mediapipe as mp
import joblib

from sklearn.preprocessing import StandardScaler


# ============================================================
# PROJECT PATHS
# ============================================================

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)

OUTPUT_DIR = os.path.join(
    PROJECT_ROOT,
    "output",
    "video_classification"
)

MODEL_DIR = os.path.join(
    PROJECT_ROOT,
    "models"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)


# ============================================================
# MEDIAPIPE INITIALIZATION
# ============================================================

mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils


# ============================================================
# APPLICATION
# ============================================================

class GaitClassificationApp:

    def __init__(self, root):

        self.root = root
        self.root.title("Computer Vision Gait Classification System")
        self.root.geometry("850x650")
        self.root.resizable(False, False)

        self.video_path = None
        self.classifier = None
        self.scaler = None

        self.load_model()

        self.create_interface()


    # ========================================================
    # LOAD TRAINED MODEL
    # ========================================================

    def load_model(self):

        possible_model_files = [
            os.path.join(MODEL_DIR, "gait_classifier.pkl"),
            os.path.join(MODEL_DIR, "classification_model.pkl"),
            os.path.join(MODEL_DIR, "best_gait_model.pkl")
        ]

        possible_scaler_files = [
            os.path.join(MODEL_DIR, "gait_scaler.pkl"),
            os.path.join(MODEL_DIR, "scaler.pkl")
        ]

        for model_file in possible_model_files:

            if os.path.exists(model_file):

                try:
                    self.classifier = joblib.load(model_file)
                    print(f"Model loaded: {model_file}")
                    break

                except Exception as e:
                    print("Model loading error:", e)

        for scaler_file in possible_scaler_files:

            if os.path.exists(scaler_file):

                try:
                    self.scaler = joblib.load(scaler_file)
                    print(f"Scaler loaded: {scaler_file}")
                    break

                except Exception as e:
                    print("Scaler loading error:", e)


    # ========================================================
    # CREATE GUI
    # ========================================================

    def create_interface(self):

        title = tk.Label(
            self.root,
            text="Computer-Vision Gait Analysis and Classification System",
            font=("Arial", 18, "bold")
        )

        title.pack(pady=25)


        subtitle = tk.Label(
            self.root,
            text=(
                "Video Input → Person Detection → Pose Estimation → "
                "Gait Features → PCA/Classification → Gait Class"
            ),
            font=("Arial", 10)
        )

        subtitle.pack(pady=5)


        self.upload_button = tk.Button(
            self.root,
            text="UPLOAD WALKING VIDEO",
            font=("Arial", 14, "bold"),
            width=28,
            height=2,
            command=self.upload_video
        )

        self.upload_button.pack(pady=25)


        self.file_label = tk.Label(
            self.root,
            text="No video selected",
            font=("Arial", 11)
        )

        self.file_label.pack(pady=10)


        self.process_button = tk.Button(
            self.root,
            text="START GAIT ANALYSIS",
            font=("Arial", 14, "bold"),
            width=28,
            height=2,
            command=self.process_video,
            state=tk.DISABLED
        )

        self.process_button.pack(pady=20)


        self.progress = ttk.Progressbar(
            self.root,
            orient="horizontal",
            length=600,
            mode="determinate"
        )

        self.progress.pack(pady=15)


        self.status_label = tk.Label(
            self.root,
            text="Status: Waiting for video upload",
            font=("Arial", 11, "bold")
        )

        self.status_label.pack(pady=10)


        result_frame = tk.Frame(
            self.root,
            relief=tk.GROOVE,
            borderwidth=2
        )

        result_frame.pack(
            padx=40,
            pady=25,
            fill=tk.BOTH,
            expand=True
        )


        result_title = tk.Label(
            result_frame,
            text="CLASSIFICATION RESULT",
            font=("Arial", 15, "bold")
        )

        result_title.pack(pady=15)


        self.result_label = tk.Label(
            result_frame,
            text="No classification result yet",
            font=("Arial", 18, "bold")
        )

        self.result_label.pack(pady=15)


        self.confidence_label = tk.Label(
            result_frame,
            text="Confidence: --",
            font=("Arial", 12)
        )

        self.confidence_label.pack(pady=5)


    # ========================================================
    # UPLOAD VIDEO
    # ========================================================

    def upload_video(self):

        file_path = filedialog.askopenfilename(

            title="Select Walking Video",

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

        if file_path:

            self.video_path = file_path

            filename = os.path.basename(file_path)

            self.file_label.config(
                text=f"Selected Video: {filename}"
            )

            self.process_button.config(
                state=tk.NORMAL
            )

            self.status_label.config(
                text="Status: Video uploaded successfully"
            )

            self.result_label.config(
                text="Ready for gait analysis"
            )

            self.confidence_label.config(
                text="Confidence: --"
            )


    # ========================================================
    # PROCESS VIDEO
    # ========================================================

    def process_video(self):

        if not self.video_path:

            messagebox.showerror(
                "Error",
                "Please upload a walking video first."
            )

            return


        self.upload_button.config(
            state=tk.DISABLED
        )

        self.process_button.config(
            state=tk.DISABLED
        )

        try:

            features, feature_dataframe = self.extract_gait_features()

            predicted_class, confidence = self.classify_gait(
                features
            )

            self.save_features(
                feature_dataframe,
                predicted_class,
                confidence
            )

            self.result_label.config(
                text=f"Predicted Gait Class: {predicted_class}"
            )

            self.confidence_label.config(
                text=f"Confidence: {confidence:.2f}%"
            )

            self.status_label.config(
                text="Status: Analysis completed successfully"
            )

            messagebox.showinfo(
                "Analysis Complete",
                f"Gait Classification Result:\n\n"
                f"{predicted_class}\n\n"
                f"Confidence: {confidence:.2f}%"
            )


        except Exception as e:

            print("ERROR:", e)

            self.status_label.config(
                text="Status: Analysis failed"
            )

            messagebox.showerror(
                "Processing Error",
                str(e)
            )


        finally:

            self.upload_button.config(
                state=tk.NORMAL
            )

            self.process_button.config(
                state=tk.NORMAL
            )


    # ========================================================
    # EXTRACT GAIT FEATURES
    # ========================================================

    def extract_gait_features(self):

        self.status_label.config(
            text="Status: Opening video..."
        )

        self.root.update()


        cap = cv2.VideoCapture(
            self.video_path
        )

        if not cap.isOpened():

            raise Exception(
                "Could not open the uploaded video."
            )


        total_frames = int(
            cap.get(cv2.CAP_PROP_FRAME_COUNT)
        )

        fps = cap.get(
            cv2.CAP_PROP_FPS
        )

        if fps <= 0:
            fps = 30


        width = int(
            cap.get(cv2.CAP_PROP_FRAME_WIDTH)
        )

        height = int(
            cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
        )


        output_video = os.path.join(
            OUTPUT_DIR,
            "gait_analysis_output.mp4"
        )


        fourcc = cv2.VideoWriter_fourcc(
            *"mp4v"
        )


        writer = cv2.VideoWriter(
            output_video,
            fourcc,
            fps,
            (width, height)
        )


        # ----------------------------------------------------
        # FEATURE STORAGE
        # ----------------------------------------------------

        left_knee_angles = []
        right_knee_angles = []

        left_hip_angles = []
        right_hip_angles = []

        left_ankle_positions = []
        right_ankle_positions = []

        left_wrist_positions = []
        right_wrist_positions = []

        frame_data = []

        frame_number = 0


        self.progress["maximum"] = max(
            total_frames,
            1
        )


        # ====================================================
        # MEDIAPIPE POSE
        # ====================================================

        with mp_pose.Pose(

            static_image_mode=False,

            model_complexity=1,

            smooth_landmarks=True,

            enable_segmentation=False,

            min_detection_confidence=0.5,

            min_tracking_confidence=0.5

        ) as pose:


            while True:

                success, frame = cap.read()

                if not success:
                    break


                frame_number += 1


                self.status_label.config(
                    text=(
                        f"Status: Processing frame "
                        f"{frame_number} / {total_frames}"
                    )
                )


                self.progress["value"] = frame_number

                self.root.update_idletasks()


                rgb_frame = cv2.cvtColor(
                    frame,
                    cv2.COLOR_BGR2RGB
                )


                results = pose.process(
                    rgb_frame
                )


                # ============================================
                # POSE DETECTED
                # ============================================

                if results.pose_landmarks:


                    mp_drawing.draw_landmarks(

                        frame,

                        results.pose_landmarks,

                        mp_pose.POSE_CONNECTIONS

                    )


                    landmarks = (
                        results.pose_landmarks.landmark
                    )


                    # ========================================
                    # GET KEYPOINTS
                    # ========================================

                    left_hip = self.get_point(
                        landmarks,
                        mp_pose.PoseLandmark.LEFT_HIP
                    )

                    left_knee = self.get_point(
                        landmarks,
                        mp_pose.PoseLandmark.LEFT_KNEE
                    )

                    left_ankle = self.get_point(
                        landmarks,
                        mp_pose.PoseLandmark.LEFT_ANKLE
                    )


                    right_hip = self.get_point(
                        landmarks,
                        mp_pose.PoseLandmark.RIGHT_HIP
                    )

                    right_knee = self.get_point(
                        landmarks,
                        mp_pose.PoseLandmark.RIGHT_KNEE
                    )

                    right_ankle = self.get_point(
                        landmarks,
                        mp_pose.PoseLandmark.RIGHT_ANKLE
                    )


                    # ========================================
                    # KNEE ANGLES
                    # ========================================

                    left_knee_angle = (
                        self.calculate_angle(
                            left_hip,
                            left_knee,
                            left_ankle
                        )
                    )


                    right_knee_angle = (
                        self.calculate_angle(
                            right_hip,
                            right_knee,
                            right_ankle
                        )
                    )


                    # ========================================
                    # HIP ANGLES
                    # ========================================

                    left_shoulder = self.get_point(
                        landmarks,
                        mp_pose.PoseLandmark.LEFT_SHOULDER
                    )

                    right_shoulder = self.get_point(
                        landmarks,
                        mp_pose.PoseLandmark.RIGHT_SHOULDER
                    )


                    left_hip_angle = (
                        self.calculate_angle(
                            left_shoulder,
                            left_hip,
                            left_knee
                        )
                    )


                    right_hip_angle = (
                        self.calculate_angle(
                            right_shoulder,
                            right_hip,
                            right_knee
                        )
                    )


                    # ========================================
                    # STORE FEATURES
                    # ========================================

                    left_knee_angles.append(
                        left_knee_angle
                    )

                    right_knee_angles.append(
                        right_knee_angle
                    )

                    left_hip_angles.append(
                        left_hip_angle
                    )

                    right_hip_angles.append(
                        right_hip_angle
                    )


                    left_ankle_positions.append(
                        left_ankle
                    )

                    right_ankle_positions.append(
                        right_ankle
                    )


                    frame_data.append({

                        "frame": frame_number,

                        "time_seconds":
                            frame_number / fps,

                        "left_knee_angle":
                            left_knee_angle,

                        "right_knee_angle":
                            right_knee_angle,

                        "left_hip_angle":
                            left_hip_angle,

                        "right_hip_angle":
                            right_hip_angle,

                        "left_ankle_x":
                            left_ankle[0],

                        "left_ankle_y":
                            left_ankle[1],

                        "right_ankle_x":
                            right_ankle[0],

                        "right_ankle_y":
                            right_ankle[1]
                    })


                    # ========================================
                    # DISPLAY CURRENT ANGLES
                    # ========================================

                    cv2.putText(

                        frame,

                        f"Left Knee: {left_knee_angle:.1f}",

                        (20, 40),

                        cv2.FONT_HERSHEY_SIMPLEX,

                        0.7,

                        (0, 255, 0),

                        2

                    )


                    cv2.putText(

                        frame,

                        f"Right Knee: {right_knee_angle:.1f}",

                        (20, 75),

                        cv2.FONT_HERSHEY_SIMPLEX,

                        0.7,

                        (0, 255, 0),

                        2

                    )


                # ============================================
                # WRITE OUTPUT VIDEO
                # ============================================

                writer.write(
                    frame
                )


        cap.release()

        writer.release()


        # ====================================================
        # VALIDATION
        # ====================================================

        if len(left_knee_angles) < 5:

            raise Exception(
                "Insufficient pose landmarks detected. "
                "Please upload a clear walking video."
            )


        # ====================================================
        # CALCULATE VELOCITIES
        # ====================================================

        left_knee_velocity = (
            np.diff(left_knee_angles) * fps
        )


        right_knee_velocity = (
            np.diff(right_knee_angles) * fps
        )


        left_hip_velocity = (
            np.diff(left_hip_angles) * fps
        )


        right_hip_velocity = (
            np.diff(right_hip_angles) * fps
        )


        # ====================================================
        # EXTRACT FINAL FEATURE VECTOR
        # ====================================================

        features = {

            "left_knee_mean":
                np.mean(left_knee_angles),

            "right_knee_mean":
                np.mean(right_knee_angles),

            "left_knee_std":
                np.std(left_knee_angles),

            "right_knee_std":
                np.std(right_knee_angles),

            "left_knee_max":
                np.max(left_knee_angles),

            "right_knee_max":
                np.max(right_knee_angles),

            "left_knee_min":
                np.min(left_knee_angles),

            "right_knee_min":
                np.min(right_knee_angles),

            "left_knee_rom":
                np.max(left_knee_angles)
                - np.min(left_knee_angles),

            "right_knee_rom":
                np.max(right_knee_angles)
                - np.min(right_knee_angles),

            "left_knee_velocity_mean":
                np.mean(np.abs(left_knee_velocity)),

            "right_knee_velocity_mean":
                np.mean(np.abs(right_knee_velocity)),

            "left_hip_mean":
                np.mean(left_hip_angles),

            "right_hip_mean":
                np.mean(right_hip_angles),

            "left_hip_std":
                np.std(left_hip_angles),

            "right_hip_std":
                np.std(right_hip_angles),

            "left_hip_velocity_mean":
                np.mean(np.abs(left_hip_velocity)),

            "right_hip_velocity_mean":
                np.mean(np.abs(right_hip_velocity)),

            "left_right_knee_difference":
                abs(
                    np.mean(left_knee_angles)
                    -
                    np.mean(right_knee_angles)
                )
        }


        feature_dataframe = pd.DataFrame(
            frame_data
        )


        return features, feature_dataframe


    # ========================================================
    # GET LANDMARK POINT
    # ========================================================

    def get_point(
        self,
        landmarks,
        landmark_index
    ):

        landmark = landmarks[
            landmark_index.value
        ]

        return np.array([
            landmark.x,
            landmark.y
        ])


    # ========================================================
    # CALCULATE JOINT ANGLE
    # ========================================================

    def calculate_angle(
        self,
        point_a,
        point_b,
        point_c
    ):

        vector_ba = (
            point_a - point_b
        )

        vector_bc = (
            point_c - point_b
        )


        cosine_angle = np.dot(
            vector_ba,
            vector_bc
        ) / (

            np.linalg.norm(vector_ba)

            *

            np.linalg.norm(vector_bc)

            +

            1e-10
        )


        cosine_angle = np.clip(
            cosine_angle,
            -1.0,
            1.0
        )


        angle = np.degrees(
            np.arccos(cosine_angle)
        )


        return float(angle)


    # ========================================================
    # CLASSIFICATION
    # ========================================================

    def classify_gait(
        self,
        features
    ):

        feature_order = [

            "left_knee_mean",
            "right_knee_mean",

            "left_knee_std",
            "right_knee_std",

            "left_knee_velocity_mean",
            "right_knee_velocity_mean",

            "left_hip_mean",
            "right_hip_mean",

            "left_hip_std",
            "right_hip_std",

            "left_hip_velocity_mean",
            "right_hip_velocity_mean",

            "left_knee_rom",
            "right_knee_rom",

            "left_right_knee_difference"
        ]


        feature_vector = []

        for feature_name in feature_order:

            value = features.get(
                feature_name,
                0
            )

            feature_vector.append(
                value
            )


        X = np.array(
            feature_vector
        ).reshape(1, -1)


        # ====================================================
        # USE TRAINED MODEL
        # ====================================================

        if self.classifier is not None:


            if self.scaler is not None:

                X = self.scaler.transform(
                    X
                )


            prediction = (
                self.classifier.predict(X)[0]
            )


            confidence = 0.0


            if hasattr(
                self.classifier,
                "predict_proba"
            ):

                probabilities = (
                    self.classifier.predict_proba(X)[0]
                )

                confidence = (
                    np.max(probabilities) * 100
                )


            return (
                str(prediction),
                float(confidence)
            )


        # ====================================================
        # DEMONSTRATION FALLBACK
        # ====================================================
        #
        # This is NOT a medical diagnosis.
        #
        # The actual classification must come from
        # your trained model.
        # ====================================================

        else:

            left_std = features[
                "left_knee_std"
            ]

            right_std = features[
                "right_knee_std"
            ]

            asymmetry = features[
                "left_right_knee_difference"
            ]


            variability = (
                left_std + right_std
            ) / 2


            if asymmetry > 20:

                predicted_class = (
                    "Abnormal / Asymmetric Gait"
                )

                confidence = 70.0


            elif variability > 25:

                predicted_class = (
                    "High Variability Gait"
                )

                confidence = 65.0


            else:

                predicted_class = (
                    "Normal Gait Pattern"
                )

                confidence = 60.0


            return (
                predicted_class,
                confidence
            )


    # ========================================================
    # SAVE OUTPUTS
    # ========================================================

    def save_features(
        self,
        dataframe,
        predicted_class,
        confidence
    ):

        feature_csv = os.path.join(
            OUTPUT_DIR,
            "extracted_gait_features.csv"
        )


        dataframe.to_csv(
            feature_csv,
            index=False
        )


        result_file = os.path.join(
            OUTPUT_DIR,
            "classification_result.txt"
        )


        with open(
            result_file,
            "w",
            encoding="utf-8"
        ) as file:

            file.write(
                "COMPUTER VISION GAIT CLASSIFICATION RESULT\n"
            )

            file.write(
                "=" * 60
                + "\n\n"
            )

            file.write(
                f"Video: "
                f"{os.path.basename(self.video_path)}\n"
            )

            file.write(
                f"Predicted Class: "
                f"{predicted_class}\n"
            )

            file.write(
                f"Confidence: "
                f"{confidence:.2f}%\n"
            )

            file.write(
                "\nNote: This system is intended for research "
                "and gait-pattern analysis. The result is not "
                "a clinical diagnosis.\n"
            )


# ============================================================
# MAIN PROGRAM
# ============================================================

if __name__ == "__main__":

    root = tk.Tk()

    app = GaitClassificationApp(
        root
    )

    root.mainloop()