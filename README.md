# Data-Driven Gait Variability and Symmetry Analysis Using Video

## 1. Project Overview

This project explores human gait analysis using computer vision, machine learning and video-based pose estimation.

The system processes walking videos to extract biomechanical movement features, analyse gait variability and symmetry, and identify data-driven gait pattern groups using an unsupervised machine learning approach.

The project uses MediaPipe Pose Landmarker for human pose detection and a trained K-Means clustering model for gait pattern analysis.

The project was developed as part of my MSc Applied Artificial Intelligence at the University of Greenwich, UK.

## 2. Project Objectives

- Develop a video-based human gait analysis system.
- Detect human body landmarks using computer vision.
- Extract spatial and temporal gait-related features.
- Analyse left-right knee movement symmetry and variability.
- Apply machine learning to identify gait pattern groups.
- Develop a graphical application for analysing new walking videos.

## 3. Technologies Used

| Category | Technologies |
|---|---|
| Programming | Python |
| Computer Vision | OpenCV, MediaPipe |
| Pose Estimation | MediaPipe Pose Landmarker |
| Machine Learning | Scikit-learn, K-Means |
| Data Processing | Pandas, NumPy |
| Visualisation | Matplotlib, Seaborn |
| Model Storage | Joblib |
| GUI | Tkinter |
| Development | VS Code, Jupyter Notebook, GitHub |

## 4. Methodology

### Step 1: Video Input

The application accepts walking videos and processes individual frames for gait analysis.

### Step 2: Human Pose Estimation

MediaPipe Pose Landmarker detects human body landmarks from video frames.

The extracted landmarks are used to calculate knee joint angles and movement-related measurements.

### Step 3: Gait Feature Extraction

The system extracts 14 features, including:

- Total video frames.
- Walking duration.
- Left and right knee angle means.
- Left and right knee angle standard deviations.
- Knee angular velocity.
- Knee angular acceleration.
- Mean and standard deviation of step width.
- Centre of mass X and Y coordinates.

### Step 4: Feature Scaling

The extracted features are transformed using the trained scaler to maintain consistency with the original machine learning training pipeline.

### Step 5: Machine Learning Classification

A trained K-Means clustering model predicts the data-driven gait pattern group.

The application also calculates distances to the cluster centres and generates confidence-related measurements.

### Step 6: Results and Reporting

The application displays:

- Predicted cluster.
- Data-driven gait pattern group.
- Confidence measurements.
- Pose detection rate.
- Gait screening observations.
- Extracted gait features.
- Distances to individual cluster centres.

## 5. Machine Learning Approach

The project uses unsupervised learning with K-Means clustering.

The trained K-Means model and feature scaler are loaded from the project directory.

The application extracts the same 14 features in the same order used during the original clustering process.

The predicted cluster represents a data-driven grouping rather than a clinically validated gait category.

## 6. Application

The project includes a graphical user interface developed using Tkinter.

Users can:

1. Open the application.
2. Browse and select a walking video.
3. Start gait analysis.
4. View the predicted cluster.
5. Review extracted gait features and screening observations.
6. Access generated CSV files and the text report.

## 7. Example Application Results

A test video was successfully processed by the application.

| Measurement | Example Result |
|---|---:|
| Video duration | 99.83 seconds |
| Total frames | 2,995 |
| Successful pose frames | 2,988 |
| Pose detection rate | 99.77% |
| Predicted cluster | 2 |
| Relative confidence | 0.00% |
| Separation confidence | 0.00% |

The confidence values are implementation-specific and require further validation. The predicted cluster should not be interpreted as a medical diagnosis.

## 8. Generated Output Files

After analysing a walking video, the application generates four files:

| Output file | Description |
|---|---|
| `new_video_extracted_features.csv` | Extracted gait features |
| `new_video_scaled_features.csv` | Scaled machine learning features |
| `new_video_classification_result.csv` | Predicted cluster and confidence measurements |
| `new_video_classification_report.txt` | Human-readable gait analysis report |

These files are saved in:

`06_datasets_and_results/new_video_classification/`

## 9. Project Structure

```text
GITHUB_READY_PROJECT/
│
├── 04_machine_learning_and_clustering/
│
├── 06_datasets_and_results/
│   └── new_video_classification/
│
├── 07_applications_and_interfaces/
│   └── gait_classification_app.py
│
├── 08_trained_models/
│   ├── kmeans_model.pkl
│   ├── scaler.pkl
│   └── mediapipe/
│       └── pose_landmarker_full.task
│
├── README.md
├── requirements.txt
└── .gitignore
```

Additional research scripts and supporting directories are included where applicable.

## 10. Installation and Execution

### Prerequisites

- Python 3.10 or another version compatible with the installed dependencies.
- Windows, Linux or macOS.
- A webcam or pre-recorded walking video.
- Required trained models.

### Step 1: Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### Step 2: Navigate into the project

```bash
cd GITHUB_READY_PROJECT
```

### Step 3: Install dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Verify trained models

Ensure the following files are available:

```text
08_trained_models/
    kmeans_model.pkl
    scaler.pkl
    mediapipe/
        pose_landmarker_full.task
```

### Step 5: Run the application

```bash
python 07_applications_and_interfaces/gait_classification_app.py
```

Select a walking video and click the Analyse Video button.

## 11. Limitations

- Results depend on video quality, camera positioning and visibility of body landmarks.
- Monocular video provides limited information compared with laboratory-based 3D motion capture.
- K-Means clusters are data-driven groups and are not confirmed clinical categories.
- Confidence measurements require additional validation.
- The system is intended for research and educational purposes, not medical diagnosis.

## 12. Future Improvements

- Improve gait event detection and temporal analysis.
- Investigate additional machine learning approaches.
- Validate clustering stability and confidence calculations.
- Explore multi-view gait analysis.
- Improve visualisation and reporting.
- Investigate real-time gait analysis.

## 13. Author
Arjun Chinnaramannagari

MSc Applied Artificial Intelligence (Merit)
University of Greenwich, London, United Kingdom.

Technical Interests:

Artificial Intelligence and Machine Learning

Computer Vision and Deep Learning

Human Gait Analysis

Robotics and Autonomous Systems

Data Science and Python Development

GitHub:https://github.com/crarjun9989-boop

Project: Data-Driven Gait Variability and Symmetry Analysis Using Video

**MSc Applied Artificial Intelligence Project**

University of Greenwich, London, United Kingdom.

Areas of interest:
- Artificial Intelligence
- Machine Learning
- Computer Vision
- Human Movement Analysis
- Robotics

## 14. Disclaimer

This project is an academic research and software development project.

It does not provide medical diagnoses, identify diseases or replace professional clinical gait assessment.
