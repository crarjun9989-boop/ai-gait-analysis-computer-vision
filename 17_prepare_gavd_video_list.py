# ============================================================
# 17_prepare_gavd_video_list.py
# Chapter 4 - GAVD Full Dataset Preparation
#
# Purpose:
#   - Read GAVD annotation Excel file
#   - Extract all unique videos
#   - Create video list for further processing
#
# Output:
#   output/chapter4_results/
#       gavd_video_list.csv
#       gavd_dataset_summary.csv
# ============================================================

import os
import pandas as pd


# ------------------------------------------------------------
# PATHS
# ------------------------------------------------------------

EXCEL_PATH = r"C:\Users\vicky\Gait_Analysis_Project\output\GAVD_Clinical_Annotations_1 (2).xlsx"

OUTPUT_DIR = r"C:\Users\vicky\Gait_Analysis_Project\output\chapter4_results"

os.makedirs(OUTPUT_DIR, exist_ok=True)


# ------------------------------------------------------------
# LOAD DATASET
# ------------------------------------------------------------

print("\n======================================")
print("CHAPTER 4 DATASET PREPARATION")
print("======================================\n")

print("Loading GAVD annotation file...")

df = pd.read_excel(EXCEL_PATH)

print("Dataset loaded")
print("Total frames:", len(df))


# ------------------------------------------------------------
# CHECK COLUMNS
# ------------------------------------------------------------

required_columns = [
    "seq",
    "frame_num",
    "gait_pat",
    "url"
]

for col in required_columns:
    if col not in df.columns:
        raise Exception(f"Missing column: {col}")


# ------------------------------------------------------------
# CREATE VIDEO LEVEL DATASET
# ------------------------------------------------------------

print("\nExtracting unique videos...")

video_df = (
    df.groupby(
        ["seq", "gait_pat", "url"]
    )
    .agg(
        total_frames=("frame_num", "count"),
        start_frame=("frame_num", "min"),
        end_frame=("frame_num", "max")
    )
    .reset_index()
)


# Add video index

video_df.insert(
    0,
    "video_index",
    range(1, len(video_df)+1)
)


# ------------------------------------------------------------
# SAVE VIDEO LIST
# ------------------------------------------------------------

video_output = os.path.join(
    OUTPUT_DIR,
    "gavd_video_list.csv"
)

video_df.to_csv(
    video_output,
    index=False
)

print("\nVideo list saved:")
print(video_output)


# ------------------------------------------------------------
# DATASET SUMMARY
# ------------------------------------------------------------

summary = pd.DataFrame({

    "Total frames": [
        len(df)
    ],

    "Total videos": [
        df["seq"].nunique()
    ],

    "Total gait categories": [
        df["gait_pat"].nunique()
    ]
})


category_summary = (
    df.groupby("gait_pat")["seq"]
    .nunique()
    .reset_index()
)

category_summary.columns = [
    "gait_category",
    "number_of_videos"
]


summary_output = os.path.join(
    OUTPUT_DIR,
    "gavd_dataset_summary.csv"
)


summary.to_csv(
    summary_output,
    index=False
)


category_output = os.path.join(
    OUTPUT_DIR,
    "gavd_category_video_count.csv"
)


category_summary.to_csv(
    category_output,
    index=False
)


# ------------------------------------------------------------
# PRINT RESULTS
# ------------------------------------------------------------

print("\n======================================")
print("DATASET SUMMARY")
print("======================================")

print(summary)

print("\nVideos per gait category:")
print(category_summary)


print("\nGenerated files:")

print(video_output)
print(summary_output)
print(category_output)


print("\n======================================")
print("CHAPTER 4 VIDEO LIST COMPLETE")
print("======================================")