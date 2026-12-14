# ============================================================
# CHAPTER 4 - CREATE FINAL COMBINED GAIT DATASET
# ============================================================

import os
import pandas as pd


# ============================================================
# PATHS
# ============================================================


BASE_DIR = r"C:\Users\vicky\Gait_Analysis_Project"


CHAPTER4_DIR = os.path.join(
    BASE_DIR,
    "output",
    "chapter4_results"
)



# Input files

VIDEO_LIST = os.path.join(
    CHAPTER4_DIR,
    "gavd_video_list.csv"
)


FEATURE_FILE = os.path.join(
    CHAPTER4_DIR,
    "chapter4_feature_dataset.csv"
)


CLUSTER_FILE = os.path.join(
    CHAPTER4_DIR,
    "gait_clusters.csv"
)


PCA_FILE = os.path.join(
    CHAPTER4_DIR,
    "pca_cluster_results.csv"
)



# Output file

FINAL_FILE = os.path.join(
    CHAPTER4_DIR,
    "Chapter4_Final_Gait_Dataset.csv"
)



# ============================================================
# LOAD DATA
# ============================================================


print("\n")
print("="*70)
print("CREATING FINAL CHAPTER 4 GAIT DATASET")
print("="*70)



print("\nLoading feature dataset...")

features = pd.read_csv(
    FEATURE_FILE
)


print(
    "Feature dataset:",
    features.shape
)



print("\nLoading video information...")

videos = pd.read_csv(
    VIDEO_LIST
)


print(
    "Video list:",
    videos.shape
)



print("\nLoading clustering results...")

clusters = pd.read_csv(
    CLUSTER_FILE
)


print(
    "Clusters:",
    clusters.shape
)



print("\nLoading PCA results...")

pca = pd.read_csv(
    PCA_FILE
)


print(
    "PCA:",
    pca.shape
)



# ============================================================
# MERGE DATASETS
# ============================================================


print("\nMerging datasets...")



# Merge video information

final = features.merge(

    videos,

    left_on="video_id",

    right_on="seq",

    how="left"

)



# Merge cluster labels

final = final.merge(

    clusters[

        [
            "video_id",
            "cluster"
        ]

    ],

    on="video_id",

    how="left"

)



# Add PCA coordinates

pca_merge = pd.concat(

    [

        clusters[["video_id"]],

        pca[["PCA1","PCA2"]]

    ],

    axis=1

)



final = final.merge(

    pca_merge,

    on="video_id",

    how="left"

)



# ============================================================
# REMOVE DUPLICATES
# ============================================================


final = final.drop_duplicates(
    subset=[
        "video_id"
    ]
)



# ============================================================
# ORGANISE IMPORTANT COLUMNS
# ============================================================


preferred_columns = [

    # Identification

    "video_id",
    "seq",
    "gait_category",
    "youtube_url",


    # Video information

    "frames",
    "duration_seconds",


    # Knee features

    "left_knee_mean",
    "right_knee_mean",

    "left_knee_std",
    "right_knee_std",

    "left_knee_velocity_mean",
    "right_knee_velocity_mean",

    "left_knee_acceleration_mean",
    "right_knee_acceleration_mean",


    # Spatial features

    "mean_step_width",
    "std_step_width",


    # COM

    "com_x_mean",
    "com_y_mean",


    # ML outputs

    "cluster",
    "PCA1",
    "PCA2"

]



# Keep only available columns

preferred_columns = [

    c for c in preferred_columns

    if c in final.columns

]



final = final[
    preferred_columns
]



# ============================================================
# SAVE FINAL DATASET
# ============================================================


final.to_csv(

    FINAL_FILE,

    index=False

)



print("\n")
print("="*70)
print("FINAL DATASET CREATED")
print("="*70)



print(
    "Rows:",
    final.shape[0]
)


print(
    "Columns:",
    final.shape[1]
)



print("\nSaved:")
print(FINAL_FILE)



print("\nPreview:")
print(
    final.head()
)



print("\nDONE")