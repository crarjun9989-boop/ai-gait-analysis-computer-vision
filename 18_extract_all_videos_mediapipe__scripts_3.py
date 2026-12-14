import os
import cv2
import pandas as pd
import numpy as np
import yt_dlp

import mediapipe as mp

from mediapipe.tasks import python
from mediapipe.tasks.python import vision


# ============================================================
# PATHS
# ============================================================

BASE_DIR = r"C:\Users\vicky\Gait_Analysis_Project"


VIDEO_LIST = os.path.join(
    BASE_DIR,
    "output",
    "chapter4_results",
    "gavd_video_list.csv"
)


VIDEO_DIR = os.path.join(
    BASE_DIR,
    "output",
    "chapter4_results",
    "videos"
)


LANDMARK_DIR = os.path.join(
    BASE_DIR,
    "output",
    "chapter4_results",
    "mediapipe_landmarks"
)


MODEL_PATH = os.path.join(
    BASE_DIR,
    "models",
    "pose_landmarker_full.task"
)


os.makedirs(VIDEO_DIR, exist_ok=True)
os.makedirs(LANDMARK_DIR, exist_ok=True)



# ============================================================
# MEDIAPIPE INITIALIZATION
# ============================================================


base_options = python.BaseOptions(
    model_asset_path=MODEL_PATH
)


options = vision.PoseLandmarkerOptions(
    base_options=base_options,
    running_mode=vision.RunningMode.VIDEO,
    num_poses=1
)


def create_pose_detector():

    base_options = python.BaseOptions(
        model_asset_path=MODEL_PATH
    )


    options = vision.PoseLandmarkerOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.VIDEO,
        num_poses=1
    )


    detector = vision.PoseLandmarker.create_from_options(
        options
    )

    return detector



# ============================================================
# LANDMARK NAMES
# ============================================================


LANDMARK_NAMES = [

"nose",
"left_eye_inner",
"left_eye",
"left_eye_outer",
"right_eye_inner",
"right_eye",
"right_eye_outer",
"left_ear",
"right_ear",
"mouth_left",
"mouth_right",

"left_shoulder",
"right_shoulder",
"left_elbow",
"right_elbow",
"left_wrist",
"right_wrist",
"left_pinky",
"right_pinky",
"left_index",
"right_index",
"left_thumb",
"right_thumb",

"left_hip",
"right_hip",
"left_knee",
"right_knee",
"left_ankle",
"right_ankle",

"left_heel",
"right_heel",
"left_foot_index",
"right_foot_index"

]



print("\n======================================")
print("CHAPTER 4 MEDIAPIPE EXTRACTION")
print("======================================")
# ============================================================
# DOWNLOAD VIDEO FUNCTION
# ============================================================


def download_video(url, output_path):

    try:

        if os.path.exists(output_path):
            return True


        options = {

            "format": "best[ext=mp4]/best",
            "outtmpl": output_path,
            "quiet": True,
            "noplaylist": True

        }


        with yt_dlp.YoutubeDL(options) as ydl:

            ydl.download([url])


        return True


    except Exception as e:

        print("Download error:", e)

        return False



# ============================================================
# MEDIAPIPE EXTRACTION FUNCTION
# ============================================================


def extract_landmarks(video_path, output_csv):
    pose_detector = create_pose_detector()

    cap = cv2.VideoCapture(video_path)


    if not cap.isOpened():

        print("Cannot open:", video_path)

        return False



    fps = cap.get(
        cv2.CAP_PROP_FPS
    )


    if fps == 0:

        fps = 30



    frame_number = 0

    rows = []



    while True:


        ret, frame = cap.read()


        if not ret:

            break



        rgb = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )



        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb
        )
        timestamp = int(
            frame_number * (1000 / fps)
        )

        if timestamp <= 0:
            timestamp = 1


        results = pose_detector.detect_for_video(
            mp_image,
            timestamp
        )



        row = {

            "frame": frame_number,

            "time": frame_number / fps

        }



        if results.pose_landmarks:


            landmarks = results.pose_landmarks[0]


            for i, name in enumerate(LANDMARK_NAMES):


                row[name+"_x"] = landmarks[i].x

                row[name+"_y"] = landmarks[i].y

                row[name+"_z"] = landmarks[i].z

                row[name+"_visibility"] = (
                    landmarks[i].visibility
                )


        else:


            for name in LANDMARK_NAMES:

                row[name+"_x"] = np.nan

                row[name+"_y"] = np.nan

                row[name+"_z"] = np.nan

                row[name+"_visibility"] = np.nan



        rows.append(row)


        frame_number += 1



        if frame_number % 100 == 0:

            print(
                "Frames processed:",
                frame_number
            )



    cap.release()



    df = pd.DataFrame(rows)


    df.to_csv(
        output_csv,
        index=False
    )


    print(
        "Saved:",
        output_csv
    )


    return True
# ============================================================
# MAIN PROGRAM
# ============================================================


if __name__ == "__main__":


    print("\nLoading video list...")


    videos = pd.read_csv(
        VIDEO_LIST
    )


    print(
        "Total videos:",
        len(videos)
    )



    completed = []



    for index, video in videos.iterrows():


        print("\n======================================")
        print(
            f"Video {index+1} / {len(videos)}"
        )
        print("======================================")


        video_id = video["seq"]

        url = video["url"]



        video_path = os.path.join(
            VIDEO_DIR,
            video_id + ".mp4"
        )


        landmark_path = os.path.join(
            LANDMARK_DIR,
            video_id + "_landmarks.csv"
        )



        # --------------------------------
        # Download
        # --------------------------------


        if not os.path.exists(video_path):


            print("Downloading video...")


            success = download_video(
                url,
                video_path
            )


            if not success:

                print(
                    "Skipping video"
                )

                continue


        else:

            print(
                "Video already exists"
            )



        # --------------------------------
        # Extract MediaPipe landmarks
        # --------------------------------


        if not os.path.exists(landmark_path):


            print(
                "Extracting landmarks..."
            )


            success = extract_landmarks(
                video_path,
                landmark_path
            )


            if not success:

                continue


        else:

            print(
                "Landmarks already extracted"
            )



        completed.append(video_id)



    # ========================================================
    # SUMMARY
    # ========================================================


    summary = pd.DataFrame(
        {
            "processed_videos": completed
        }
    )


    summary_path = os.path.join(
        BASE_DIR,
        "output",
        "chapter4_results",
        "mediapipe_extraction_summary.csv"
    )


    summary.to_csv(
        summary_path,
        index=False
    )


    print("\n======================================")
    print("MEDIAPIPE EXTRACTION COMPLETE")
    print("======================================")


    print(
        "Videos processed:",
        len(completed)
    )


    print(
        "Output folder:"
    )


    print(
        LANDMARK_DIR
    )


    print(
        "Summary:",
        summary_path
    )