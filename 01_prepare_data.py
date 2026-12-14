"""
=========================================================
PROJECT:
Data-Driven Gait Variability and Symmetry Analysis

SCRIPT:
01_prepare_data.py

PURPOSE
-------
Loads gait CSV files
Validates required columns
Removes duplicate rows
Checks missing values
Detects continuous walking trials
Estimates frame rate
Creates clean datasets for later analysis

AUTHOR:
Arjun Dissertation Project

=========================================================
"""

import os
import numpy as np
import pandas as pd

# =========================================================
# PATHS
# =========================================================

PROJECT_DIR = r"C:\Users\vicky\Gait_Analysis_Project"

DATA_DIR = os.path.join(
    PROJECT_DIR,
    "analysis_v2",
    "data"
)

OUTPUT_DIR = os.path.join(
    PROJECT_DIR,
    "analysis_v2",
    "reports"
)

LOG_DIR = os.path.join(
    PROJECT_DIR,
    "analysis_v2",
    "reports"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(LOG_DIR, exist_ok=True)

GAIT_DATA_FILE = os.path.join(
    DATA_DIR,
    "gait_data.csv"
)

GAIT_EVENTS_FILE = os.path.join(
    DATA_DIR,
    "gait_events.csv"
)

# =========================================================
# CHECK FILES
# =========================================================

print("=" * 60)
print("CHECKING INPUT FILES")
print("=" * 60)

required_files = [
    GAIT_DATA_FILE,
    GAIT_EVENTS_FILE
]

missing = []

for file in required_files:

    if os.path.exists(file):
        print("FOUND :", file)

    else:
        print("MISSING :", file)
        missing.append(file)

if len(missing) > 0:

    print("\nERROR")
    print("Some required files are missing.")
    print("Copy the CSV files into:")
    print(DATA_DIR)

    raise FileNotFoundError

print("\nLoading CSV files...")

gait_data = pd.read_csv(GAIT_DATA_FILE)
gait_events = pd.read_csv(GAIT_EVENTS_FILE)

print("Done.\n")

# =========================================================
# DISPLAY BASIC INFORMATION
# =========================================================

print("=" * 60)
print("GAIT DATA INFORMATION")
print("=" * 60)

print("Rows :", len(gait_data))
print("Columns :", len(gait_data.columns))

print("\nColumn Names")

for col in gait_data.columns:
    print(" -", col)

print("\n")

print("=" * 60)
print("GAIT EVENTS INFORMATION")
print("=" * 60)

print("Rows :", len(gait_events))
print("Columns :", len(gait_events.columns))

print("\nColumn Names")

for col in gait_events.columns:
    print(" -", col)

print()

# =========================================================
# REQUIRED COLUMNS
# =========================================================

required_gait_columns = [

    "frame",
    "time",

    "left_hip_x",
    "left_hip_y",

    "right_hip_x",
    "right_hip_y",

    "left_knee_x",
    "left_knee_y",

    "right_knee_x",
    "right_knee_y",

    "left_ankle_x",
    "left_ankle_y",

    "right_ankle_x",
    "right_ankle_y"

]

missing_columns = []

for column in required_gait_columns:

    if column not in gait_data.columns:
        missing_columns.append(column)

if len(missing_columns):

    print("=" * 60)
    print("MISSING REQUIRED COLUMNS")
    print("=" * 60)

    for c in missing_columns:
        print(c)

    raise Exception("Required columns missing")

print("\nAll required gait columns found.")

# =========================================================
# EVENT COLUMN
# =========================================================

possible_columns = [

    "event",
    "gait_event",
    "Event"

]

event_column = None

for col in possible_columns:

    if col in gait_events.columns:
        event_column = col
        break

if event_column is None:

    raise Exception(
        "Cannot locate gait event column."
    )

print("\nUsing event column:", event_column)

# =========================================================
# REMOVE DUPLICATES
# =========================================================

before = len(gait_data)

gait_data = gait_data.drop_duplicates()

after = len(gait_data)

print("\nDuplicate rows removed :", before - after)

before_events = len(gait_events)

gait_events = gait_events.drop_duplicates()

after_events = len(gait_events)

print("Duplicate event rows removed :", before_events - after_events)

# =========================================================
# MISSING VALUES
# =========================================================

print("\nChecking missing values...\n")

missing_summary = gait_data.isnull().sum()

print(missing_summary)

print()

missing_events = gait_events.isnull().sum()

print(missing_events)

print()

print("=" * 60)
print("PART 1A COMPLETED")
print("=" * 60)

# =========================================================
# FPS ESTIMATION
# =========================================================

print("\n")
print("=" * 60)
print("VIDEO INFORMATION")
print("=" * 60)

time_difference = gait_data["time"].diff().dropna()

if len(time_difference) == 0:

    raise Exception(
        "Cannot estimate frame rate."
    )

average_frame_time = time_difference.mean()

FPS = round(
    1 / average_frame_time,
    2
)

print("Estimated FPS :", FPS)

video_duration = gait_data["time"].max()

print("Video Duration :", round(video_duration, 2), "seconds")

total_frames = gait_data["frame"].max()

print("Total Frames :", total_frames)

# =========================================================
# SORT DATA
# =========================================================

print("\nSorting data...")

gait_data = gait_data.sort_values(
    by="frame"
).reset_index(drop=True)

gait_events = gait_events.sort_values(
    by="frame"
).reset_index(drop=True)

print("Sorting completed.")

# =========================================================
# REMOVE INVALID FRAMES
# =========================================================

print("\nRemoving invalid frames...")

before_rows = len(gait_data)

gait_data = gait_data[
    gait_data["frame"] >= 0
]

gait_data = gait_data.reset_index(
    drop=True
)

after_rows = len(gait_data)

print(
    "Removed",
    before_rows - after_rows,
    "invalid rows."
)

# =========================================================
# CONTINUOUS WALKING SEGMENTS
# =========================================================

print("\nDetecting walking segments...")

frame_gap = gait_data["frame"].diff()

segment = 1

segments = []

segments.append(segment)

for gap in frame_gap.iloc[1:]:

    if gap > 10:

        segment += 1

    segments.append(segment)

gait_data["segment"] = segments

segment_summary = (

    gait_data

    .groupby("segment")

    .agg(

        start_frame=("frame", "min"),

        end_frame=("frame", "max"),

        total_frames=("frame", "count")

    )

)

print("\nWalking Segments")

print(segment_summary)

# =========================================================
# SELECT LONGEST WALKING SEGMENT
# =========================================================

largest_segment = (

    segment_summary

    ["total_frames"]

    .idxmax()

)

print("\nUsing Segment :", largest_segment)

clean_gait_data = gait_data[
    gait_data["segment"] == largest_segment
].copy()

start_frame = clean_gait_data[
    "frame"
].min()

end_frame = clean_gait_data[
    "frame"
].max()

print("Start Frame :", start_frame)
print("End Frame   :", end_frame)

# =========================================================
# FILTER EVENTS
# =========================================================

clean_events = gait_events[

    (gait_events["frame"] >= start_frame)

    &

    (gait_events["frame"] <= end_frame)

].copy()

print()

print("Events retained :", len(clean_events))

# =========================================================
# EVENT SUMMARY
# =========================================================

print("\nEvent Summary")

print(

    clean_events[event_column]

    .value_counts()

)

# =========================================================
# HEEL STRIKES
# =========================================================

heel_keywords = [

    "heel",

    "hs",

    "heel strike"

]

heel_events = clean_events[

    clean_events[event_column]

    .astype(str)

    .str.lower()

    .str.contains(

        "|".join(heel_keywords),

        na=False

    )

]

print()

print("Heel Strike Events :", len(heel_events))

# =========================================================
# TOE OFF EVENTS
# =========================================================

toe_keywords = [

    "toe",

    "to",

    "toe off"

]

toe_events = clean_events[

    clean_events[event_column]

    .astype(str)

    .str.lower()

    .str.contains(

        "|".join(toe_keywords),

        na=False

    )

]

print("Toe Off Events :", len(toe_events))

# =========================================================
# REMOVE EMPTY ROWS
# =========================================================

clean_gait_data = clean_gait_data.dropna()

clean_events = clean_events.dropna()

clean_gait_data.reset_index(
    drop=True,
    inplace=True
)

clean_events.reset_index(
    drop=True,
    inplace=True
)

print()

print("Remaining gait rows :", len(clean_gait_data))
print("Remaining event rows:", len(clean_events))

# =========================================================
# SUMMARY
# =========================================================

print("\n")
print("=" * 60)
print("PART 1B COMPLETED")
print("=" * 60)

# =========================================================
# SAVE CLEANED DATA
# =========================================================

print("\nSaving cleaned datasets...")

CLEAN_GAIT_DATA = os.path.join(
    DATA_DIR,
    "clean_gait_data.csv"
)

CLEAN_GAIT_EVENTS = os.path.join(
    DATA_DIR,
    "clean_gait_events.csv"
)

clean_gait_data.to_csv(
    CLEAN_GAIT_DATA,
    index=False
)

clean_events.to_csv(
    CLEAN_GAIT_EVENTS,
    index=False
)

print("Saved:", CLEAN_GAIT_DATA)
print("Saved:", CLEAN_GAIT_EVENTS)

# =========================================================
# PREPARATION SUMMARY
# =========================================================

summary = pd.DataFrame({

    "Parameter":[

        "Original gait rows",
        "Clean gait rows",
        "Original event rows",
        "Clean event rows",
        "Estimated FPS",
        "Video duration (s)",
        "Start frame",
        "End frame",
        "Heel strike events",
        "Toe off events"

    ],

    "Value":[

        len(gait_data),
        len(clean_gait_data),
        len(gait_events),
        len(clean_events),
        FPS,
        round(video_duration,2),
        start_frame,
        end_frame,
        len(heel_events),
        len(toe_events)

    ]

})

SUMMARY_FILE = os.path.join(
    OUTPUT_DIR,
    "prepare_data_summary.csv"
)

summary.to_csv(
    SUMMARY_FILE,
    index=False
)

print("\nPreparation summary saved.")
print(SUMMARY_FILE)

# =========================================================
# LOG FILE
# =========================================================

LOG_FILE = os.path.join(
    LOG_DIR,
    "prepare_data_log.txt"
)

with open(LOG_FILE,"w") as f:

    f.write("="*60 + "\n")
    f.write("PREPARE DATA LOG\n")
    f.write("="*60 + "\n\n")

    f.write(f"Estimated FPS : {FPS}\n")
    f.write(f"Video Duration : {video_duration:.2f} sec\n")
    f.write(f"Start Frame : {start_frame}\n")
    f.write(f"End Frame : {end_frame}\n")
    f.write(f"Clean Gait Rows : {len(clean_gait_data)}\n")
    f.write(f"Clean Event Rows : {len(clean_events)}\n")
    f.write(f"Heel Strike Events : {len(heel_events)}\n")
    f.write(f"Toe Off Events : {len(toe_events)}\n")

print("Log file created.")

# =========================================================
# BASIC STATISTICS
# =========================================================

print("\nGenerating statistics...")

statistics = clean_gait_data.describe()

STATISTICS_FILE = os.path.join(
    OUTPUT_DIR,
    "prepare_data_statistics.csv"
)

statistics.to_csv(
    STATISTICS_FILE
)

print("Statistics saved.")

# =========================================================
# FINAL REPORT
# =========================================================

print("\n")
print("="*60)
print("DATA PREPARATION COMPLETED")
print("="*60)

print(f"Estimated FPS          : {FPS}")
print(f"Video Duration         : {video_duration:.2f} sec")
print(f"Walking Segment        : {largest_segment}")
print(f"Frames                : {start_frame} - {end_frame}")
print(f"Clean Gait Rows        : {len(clean_gait_data)}")
print(f"Clean Event Rows       : {len(clean_events)}")
print(f"Heel Strike Events     : {len(heel_events)}")
print(f"Toe Off Events         : {len(toe_events)}")

print("\nOutput Files")

print(CLEAN_GAIT_DATA)
print(CLEAN_GAIT_EVENTS)
print(SUMMARY_FILE)
print(STATISTICS_FILE)
print(LOG_FILE)

print("\nReady for Script 02: Temporal Gait Parameters")
print("="*60)